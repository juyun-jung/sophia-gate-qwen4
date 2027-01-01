use std::collections::{HashSet, VecDeque};
use std::sync::OnceLock;

use chrono::Utc;
use regex::Regex;

use crate::config::Config;
use crate::embedder::{cosine_similarity, Embedder};
use crate::logger::{HardPairRecord, LoggedBlock};
use crate::verifier::{LoopVerifier, VerifyInput};

/// English and Korean discourse markers that commonly start a new self-reflection/verification step.
/// Ordered longest-first so multi-word markers match before shorter prefixes.
const DISCOURSE_MARKERS: &[&str] = &[
    // English
    "on second thought",
    "let's double",
    "let's check",
    "alternatively",
    "but wait",
    "actually",
    "hold on",
    "hold up",
    "let me",
    "wait",
    "hmm",
    // Korean
    "다시 생각해 보면",
    "다시 생각해보면",
    "검산해 보자",
    "검산해보자",
    "확인해 보자",
    "확인해보자",
    "잠깐만요",
    "검산하면",
    "잠깐만",
    "아니다",
    "아니야",
    "그런데",
    "잠깐",
    "혹시",
];

#[derive(Debug, Clone, PartialEq)]
pub enum TriggerReason {
    SemanticLoop {
        similarity: f32,
        streak: usize,
        matched_block: usize,
        trigger_marker: Option<String>,
    },
    AnswerConvergence {
        answer: String,
        streak: usize,
        trigger_marker: Option<String>,
    },
    VerifierLoop {
        similarity: f32,
        revisit: usize,
        verifier_prob: f32,
        hits: usize,
        matched_block: usize,
        trigger_marker: Option<String>,
        safety_net: bool,
    },
    ThinkingBudgetExhausted {
        tokens_used: u64,
        budget: u64,
    },
    MacroZlibLoop {
        novelty: f32,
        consec: usize,
        chars: usize,
    },
}

impl TriggerReason {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::SemanticLoop { .. } => "semantic_loop",
            Self::AnswerConvergence { .. } => "answer_convergence",
            Self::VerifierLoop { safety_net: true, .. } => "verifier_safetynet",
            Self::VerifierLoop { safety_net: false, .. } => "verifier_loop",
            Self::ThinkingBudgetExhausted { .. } => "thinking_budget_exhausted",
            Self::MacroZlibLoop { .. } => "macro_zlib_loop",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateDecision {
    Continue,
    SoftPivot {
        reason: TriggerReason,
        pivot_index: usize,
        trigger_char_offset: usize,
    },
    HardEscape {
        reason: TriggerReason,
        trigger_char_offset: usize,
    },
}

#[derive(Debug, Clone)]
pub struct GateOptions {
    pub sim_threshold: f32,
    pub streak_trigger: usize,
    pub min_block_chars: usize,
    pub history_window: usize,
    pub max_block_chars: usize,
    pub answer_convergence_trigger: usize,
    pub max_pivots: usize,
    pub stage1_lookback_window: usize,
    pub stage1_sim_threshold: f32,
    pub stage1_revisit_min: usize,
    pub verifier_soft_threshold: f32,
    pub verifier_hit_threshold: f32,
    pub verifier_soft_hits: usize,
    pub verifier_hard_hits: usize,
    pub verifier_hit_window: usize,
    pub verifier_hit_cooldown: usize,
    pub verifier_hit_bucket_sim: f32,
    pub min_blocks_before_hard: usize,
    pub early_hard_hits_blocks: usize,
    pub safetynet_revisit: usize,
    pub safetynet_min_prob: f32,
    pub safetynet_streak: usize,
    pub novelty_guard_ntr: f32,
    pub novelty_guard_sim: f32,
    pub macro_zlib_threshold: f32,
    pub macro_zlib_consec: usize,
    pub macro_zlib_min_chars: usize,
    pub macro_zlib_hist_chars: usize,
    pub macro_zlib_tail_chars: usize,
    pub macro_zlib_step_chars: usize,
    pub collect_hard_pairs: bool,
}

impl GateOptions {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            sim_threshold: cfg.sim_threshold,
            streak_trigger: cfg.streak_trigger,
            min_block_chars: cfg.min_block_chars,
            history_window: cfg.history_window,
            max_block_chars: cfg.max_block_chars,
            answer_convergence_trigger: cfg.answer_convergence_trigger,
            max_pivots: cfg.max_pivots,
            stage1_lookback_window: cfg.stage1_lookback_window,
            stage1_sim_threshold: cfg.stage1_sim_threshold,
            stage1_revisit_min: cfg.stage1_revisit_min,
            verifier_soft_threshold: cfg.verifier_soft_threshold,
            verifier_hit_threshold: cfg.verifier_hit_threshold,
            verifier_soft_hits: cfg.verifier_soft_hits,
            verifier_hard_hits: cfg.verifier_hard_hits,
            verifier_hit_window: cfg.verifier_hit_window,
            verifier_hit_cooldown: cfg.verifier_hit_cooldown,
            verifier_hit_bucket_sim: cfg.verifier_hit_bucket_sim,
            min_blocks_before_hard: cfg.min_blocks_before_hard,
            early_hard_hits_blocks: cfg.early_hard_hits_blocks,
            safetynet_revisit: cfg.safetynet_revisit,
            safetynet_min_prob: cfg.safetynet_min_prob,
            safetynet_streak: cfg.safetynet_streak,
            novelty_guard_ntr: cfg.novelty_guard_ntr,
            novelty_guard_sim: cfg.novelty_guard_sim,
            macro_zlib_threshold: cfg.macro_zlib_threshold,
            macro_zlib_consec: cfg.macro_zlib_consec,
            macro_zlib_min_chars: cfg.macro_zlib_min_chars,
            macro_zlib_hist_chars: cfg.macro_zlib_hist_chars,
            macro_zlib_tail_chars: cfg.macro_zlib_tail_chars,
            macro_zlib_step_chars: cfg.macro_zlib_step_chars,
            collect_hard_pairs: cfg.log_uncertain,
        }
    }
}

impl Default for GateOptions {
    fn default() -> Self {
        Self {
            sim_threshold: 0.85,
            streak_trigger: 2,
            min_block_chars: 40,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_lookback_window: 100,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_soft_threshold: 0.59,
            verifier_hit_threshold: 0.60,
            verifier_soft_hits: 2,
            verifier_hard_hits: 3,
            verifier_hit_window: 20,
            verifier_hit_cooldown: 1,
            verifier_hit_bucket_sim: 0.0,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            safetynet_revisit: 0,
            safetynet_min_prob: 0.45,
            safetynet_streak: 0,
            novelty_guard_ntr: 0.60,
            novelty_guard_sim: 0.92,
            macro_zlib_threshold: 0.46,
            macro_zlib_consec: 2,
            macro_zlib_min_chars: 20_000,
            macro_zlib_hist_chars: 30_000,
            macro_zlib_tail_chars: 3_000,
            macro_zlib_step_chars: 2_000,
            collect_hard_pairs: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlockMeta {
    pub index: usize,
    pub char_offset: usize,
    pub split_marker: Option<String>,
    pub max_similarity: Option<f32>,
    pub matched_block: Option<usize>,
    pub extracted_answer: Option<String>,
    pub verifier_prob: Option<f32>,
    pub text: String,
}

impl BlockMeta {
    pub fn to_logged(&self) -> LoggedBlock {
        LoggedBlock {
            index: self.index,
            char_offset: self.char_offset,
            split_marker: self.split_marker.clone(),
            max_similarity: self.max_similarity,
            matched_block: self.matched_block,
            extracted_answer: self.extracted_answer.clone(),
            verifier_prob: self.verifier_prob,
            text: self.text.clone(),
        }
    }
}

const MAX_HIT_BUCKETS: usize = 8;

#[derive(Debug, Clone)]
struct HitBucket {
    indices: Vec<usize>,
    embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct TwoStageGate {
    opts: GateOptions,

    pub accumulated_reasoning: String,
    accumulated_chars: usize,
    current_block: String,
    current_block_start_char: usize,
    current_block_marker: Option<String>,
    marker_scan_from: usize,

    pub blocks: Vec<String>,
    pub block_details: Vec<BlockMeta>,
    recent_embeddings: VecDeque<(usize, Vec<f32>)>,
    recent_hit82: VecDeque<bool>,
    recent_hit_look: VecDeque<bool>,

    pub same_state_streak: usize,
    pub verifier_hits: usize,
    verifier_hit_indices: VecDeque<usize>,
    verifier_hit_buckets: Vec<HitBucket>,
    /// Unix seconds when the most recent verifier hit was recorded.
    pub last_hit_at: Option<u64>,
    /// Unix seconds when the most recent hard escape fired.
    pub last_hard_escape_at: Option<u64>,
    pub similarities: Vec<f32>,

    last_answer: Option<String>,
    last_answer_block: Option<usize>,
    pub answer_streak: usize,

    pub pivots_used: usize,
    pub triggered: bool,
    macro_zlib_next_check_chars: usize,
    macro_zlib_consec_hits: usize,
    pending_hard_pairs: Vec<HardPairRecord>,
    pending_hit_notices: Vec<String>,
}

impl Default for TwoStageGate {
    fn default() -> Self {
        Self::new(GateOptions::default())
    }
}

/// Current wall-clock time in whole Unix seconds.
fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Carry over last_hit_at / last_hard_escape_at from the previous live-state
/// snapshot so the statusline time persists across thinking restarts
/// (until a new hit/hard escape, or 1h idle — enforced by the statusline).
pub fn seed_event_times(gate: &mut TwoStageGate, path: &std::path::Path) {
    if let Ok(txt) = std::fs::read_to_string(path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(h) = val.get("last_hit_at").and_then(|v| v.as_u64()) {
                gate.last_hit_at = Some(h);
            }
            if let Some(e) = val.get("last_hard_escape_at").and_then(|v| v.as_u64()) {
                gate.last_hard_escape_at = Some(e);
            }
        }
    }
}

impl TwoStageGate {
    pub fn new(opts: GateOptions) -> Self {
        let macro_zlib_next_check_chars = opts.macro_zlib_min_chars;
        Self {
            opts: GateOptions {
                streak_trigger: opts.streak_trigger.max(1),
                history_window: opts.history_window.max(1),
                max_block_chars: opts.max_block_chars.max(opts.min_block_chars.saturating_add(1)),
                ..opts
            },
            accumulated_reasoning: String::new(),
            accumulated_chars: 0,
            current_block: String::new(),
            current_block_start_char: 0,
            current_block_marker: None,
            marker_scan_from: 0,
            blocks: Vec::new(),
            block_details: Vec::new(),
            recent_embeddings: VecDeque::new(),
            recent_hit82: VecDeque::new(),
            recent_hit_look: VecDeque::new(),
            same_state_streak: 0,
            verifier_hits: 0,
            verifier_hit_indices: VecDeque::new(),
            verifier_hit_buckets: Vec::new(),
            last_hit_at: None,
            last_hard_escape_at: None,
            similarities: Vec::new(),
            last_answer: None,
            last_answer_block: None,
            answer_streak: 0,
            pivots_used: 0,
            triggered: false,
            macro_zlib_next_check_chars,
            macro_zlib_consec_hits: 0,
            pending_hard_pairs: Vec::new(),
            pending_hit_notices: Vec::new(),
        }
    }

    /// Record injected pivot text into accumulated reasoning without scoring it as a model block.
    pub fn record_pivot_text(&mut self, text: &str) {
        self.accumulated_reasoning.push_str(text);
        self.accumulated_chars += text.chars().count();
        // Start a fresh current block right after the pivot text
        self.current_block.clear();
        self.current_block_start_char = self.accumulated_chars;
        self.current_block_marker = None;
        self.marker_scan_from = 0;
    }

    /// Mark a hard escape as fired and stamp the moment it happened.
    ///
    /// Callers that build a `GateDecision::HardEscape` outside `score_block`
    /// (e.g. thinking-budget exhaustion) use this so the statusline shows the
    /// real escape time rather than the latest block-scoring time.
    pub fn note_hard_escape(&mut self) {
        self.triggered = true;
        self.last_hard_escape_at = Some(now_unix_secs());
    }

    /// Append a reasoning delta and report whether a thought-block boundary is ready
    /// for embedding/verification (without running any model inference).
    pub fn push_delta_needs_eval(&mut self, delta: &str) -> bool {
        if self.triggered || delta.is_empty() {
            return false;
        }
        self.accumulated_reasoning.push_str(delta);
        self.accumulated_chars += delta.chars().count();
        self.current_block.push_str(delta);

        if find_next_valid_marker_boundary(
            &self.current_block,
            &mut self.marker_scan_from,
            self.opts.min_block_chars,
        )
        .is_some()
        {
            return true;
        } else {
            let mut next_from = self.current_block.len().saturating_sub(80);
            while next_from > 0 && !self.current_block.is_char_boundary(next_from) {
                next_from -= 1;
            }
            if next_from > self.marker_scan_from {
                self.marker_scan_from = next_from;
            }
        }
        self.current_block.chars().count() >= self.opts.max_block_chars
    }

    /// Run split + Stage-1/Stage-2 scoring on all pending complete blocks in `current_block`.
    pub fn drain_pending_blocks(
        &mut self,
        embedder: &dyn Embedder,
        verifier: Option<&dyn LoopVerifier>,
    ) -> GateDecision {
        if self.triggered {
            return GateDecision::Continue;
        }

        loop {
            let split = find_next_valid_marker_boundary(
                &self.current_block,
                &mut self.marker_scan_from,
                self.opts.min_block_chars,
            )
                .map(|(pos, marker)| (pos, Some(marker.to_string())))
                .or_else(|| {
                    let cur_chars = self.current_block.chars().count();
                    if cur_chars >= self.opts.max_block_chars {
                        find_length_fallback_boundary(
                            &self.current_block,
                            self.opts.min_block_chars,
                            self.opts.max_block_chars,
                        )
                        .map(|pos| (pos, None))
                    } else {
                        None
                    }
                });

            let Some((split_pos, next_marker)) = split else {
                break;
            };

            let candidate = self.current_block[..split_pos].to_string();
            let candidate_trimmed = candidate.trim();
            if candidate_trimmed.chars().count() < self.opts.min_block_chars {
                // Keep accumulating until the block is substantial enough; check if we hit max_block_chars
                if self.current_block.chars().count() < self.opts.max_block_chars {
                    break;
                }
            }

            let consumed_chars = candidate.chars().count();
            let trigger_char_offset = self.current_block_start_char + consumed_chars;
            let remainder = self.current_block[split_pos..].to_string();
            let block_offset = self.current_block_start_char;
            let block_marker = self.current_block_marker.take();

            self.current_block = remainder;
            self.current_block_start_char = trigger_char_offset;
            self.current_block_marker = next_marker.clone();
            self.marker_scan_from = 0;

            let trimmed = candidate_trimmed.to_string();
            if trimmed.is_empty() {
                continue;
            }

            let decision = self.score_block(
                trimmed,
                block_offset,
                block_marker,
                next_marker,
                trigger_char_offset,
                embedder,
                verifier,
            );
            if !matches!(decision, GateDecision::Continue) {
                return decision;
            }
        }

        GateDecision::Continue
    }

    /// Async wrapper that checks block boundaries inline and offloads CPU-bound
    /// ONNX embedding/verifier inference to `tokio::task::spawn_blocking`.
    pub async fn push_reasoning_async(
        gate: &mut TwoStageGate,
        delta: &str,
        embedder: &std::sync::Arc<dyn Embedder>,
        verifier: &Option<std::sync::Arc<dyn LoopVerifier>>,
    ) -> GateDecision {
        if !gate.push_delta_needs_eval(delta) {
            return GateDecision::Continue;
        }
        let mut owned = std::mem::take(gate);
        let emb = embedder.clone();
        let ver = verifier.clone();
        match tokio::task::spawn_blocking(move || {
            let decision = owned.drain_pending_blocks(emb.as_ref(), ver.as_deref());
            (owned, decision)
        })
        .await
        {
            Ok((updated, decision)) => {
                *gate = updated;
                decision
            }
            Err(e) => {
                tracing::warn!("spawn_blocking gate evaluation failed: {e}");
                GateDecision::Continue
            }
        }
    }

    /// Feed a new chunk of reasoning text using legacy cosine streak detection.
    #[allow(dead_code)]
    pub fn push_reasoning(&mut self, delta: &str, embedder: &dyn Embedder) -> GateDecision {
        self.push_reasoning_with_verifier(delta, embedder, None)
    }

    /// Feed a new chunk of reasoning text. Splits thought blocks at English/Korean discourse
    /// markers or length fallback boundaries, then checks:
    /// 1) Answer convergence early-stop (immediate Hard Escape)
    /// 2) When `verifier` is `Some`: Stage-1 (w=25, sim>=0.82, rev>=2, action-regex exemption)
    ///    -> Stage-2 ONNX DeBERTa `OptB-3Hit + SafetyNet`
    /// 3) When `verifier` is `None`: legacy w=10 cosine streak Soft Pivot -> Hard Escape
    pub fn push_reasoning_with_verifier(
        &mut self,
        delta: &str,
        embedder: &dyn Embedder,
        verifier: Option<&dyn LoopVerifier>,
    ) -> GateDecision {
        if !self.push_delta_needs_eval(delta) {
            return GateDecision::Continue;
        }
        self.drain_pending_blocks(embedder, verifier)
    }

    /// Return whether every code-bearing block in `start_idx..=end_idx` is a near-verbatim
    /// repeat (`token_jaccard >= 0.85`) of an earlier block before `start_idx`.
    fn is_verbatim_code_repeat(&self, start_idx: usize, end_idx: usize) -> bool {
        if start_idx >= self.block_details.len() {
            return false;
        }
        let end = end_idx.min(self.block_details.len() - 1);
        let win_start = start_idx.saturating_sub(self.opts.history_window);
        let mut checked_any = false;
        for k in start_idx..=end {
            let b = &self.block_details[k];
            if !b.text.contains("```") && !is_code_block(&b.text) {
                continue;
            }
            checked_any = true;
            let matched_prev = b
                .matched_block
                .filter(|&m| m < start_idx)
                .map(|m| token_jaccard(&self.block_details[m].text, &b.text) >= 0.85)
                .unwrap_or(false)
                || (win_start..start_idx)
                    .any(|m| token_jaccard(&self.block_details[m].text, &b.text) >= 0.85);
            if !matched_prev {
                return false;
            }
        }
        checked_any
    }

    /// Return the reasoning prefix to keep in the KV cache when a HardEscape fires.
    ///
    /// For loop-based escapes (`VerifierLoop` / `SemanticLoop`), rolls back to just before
    /// the first hit / repeated block so the poisoned repetition loop is excised from the
    /// continuation prompt while preserving Splash's prefix KV cache hit. For `VerifierLoop`,
    /// preserves newly drafted/modified fenced code blocks that close at or after the first hit
    /// (cutting at the first verifier hit strictly after the closing fence), never cuts inside
    /// an unclosed fence, and ignores verbatim copy-paste code loops (`token_jaccard >= 0.85`).
    /// Never mutates `self.accumulated_reasoning` so full trace logs remain intact.
    pub fn reasoning_for_hard_escape(&self, reason: &TriggerReason) -> &str {
        let cut_block_idx = match reason {
            TriggerReason::VerifierLoop { matched_block, .. } => {
                let first_hit = self
                    .verifier_hit_indices
                    .front()
                    .copied()
                    .unwrap_or_else(|| matched_block.saturating_add(1));
                let mut in_fence = false;
                let mut span_start: Option<usize> = None;
                let mut fence_start_at_block: Vec<Option<usize>> =
                    Vec::with_capacity(self.block_details.len());
                let mut last_valid_code_end: Option<usize> = None;
                for (idx, b) in self.block_details.iter().enumerate() {
                    fence_start_at_block.push(if in_fence { span_start } else { None });
                    for line in b.text.lines() {
                        if line.trim_start().starts_with("```") {
                            if !in_fence {
                                in_fence = true;
                                span_start = Some(idx);
                            } else {
                                in_fence = false;
                                let s_idx = span_start.take().unwrap_or(idx);
                                if idx >= first_hit && !self.is_verbatim_code_repeat(s_idx, idx) {
                                    last_valid_code_end = Some(idx);
                                }
                            }
                        }
                    }
                }
                let mut cut = first_hit;
                if let Some(code_end) = last_valid_code_end {
                    cut = self
                        .verifier_hit_indices
                        .iter()
                        .find(|&&h| h > code_end)
                        .copied()
                        .unwrap_or_else(|| code_end.saturating_add(1));
                }
                // Never cut inside an open/unclosed code fence; snap back to its opening block.
                if let Some(Some(open_s)) = fence_start_at_block.get(cut).copied() {
                    cut = open_s;
                }
                cut
            }
            TriggerReason::SemanticLoop { matched_block, .. } => matched_block.saturating_add(1),
            TriggerReason::AnswerConvergence { .. }
            | TriggerReason::ThinkingBudgetExhausted { .. }
            | TriggerReason::MacroZlibLoop { .. } => {
                return &self.accumulated_reasoning;
            }
        };
        if cut_block_idx == 0 {
            return &self.accumulated_reasoning;
        }
        let Some(char_offset) = self.block_details.get(cut_block_idx).map(|b| b.char_offset) else {
            return &self.accumulated_reasoning;
        };
        if char_offset == 0 {
            return &self.accumulated_reasoning;
        }
        if let Some((byte_idx, _)) = self.accumulated_reasoning.char_indices().nth(char_offset) {
            if byte_idx > 0 && byte_idx < self.accumulated_reasoning.len() {
                return &self.accumulated_reasoning[..byte_idx];
            }
        }
        &self.accumulated_reasoning
    }

    /// Return all finalized block texts plus any trailing unclosed block for logging.
    pub fn finalize_blocks_for_log(&self) -> Vec<String> {
        let mut out = self.blocks.clone();
        let tail = self.current_block.trim();
        if !tail.is_empty() {
            out.push(tail.to_string());
        }
        out
    }

    /// Return detailed block metadata (including trailing unclosed block) for Path-A LoRA training.
    pub fn finalize_block_details_for_log(&self) -> Vec<LoggedBlock> {
        let mut out: Vec<LoggedBlock> = self.block_details.iter().map(|b| b.to_logged()).collect();
        let tail = self.current_block.trim();
        if !tail.is_empty() {
            out.push(LoggedBlock {
                index: out.len(),
                char_offset: self.current_block_start_char,
                split_marker: self.current_block_marker.clone(),
                max_similarity: None,
                matched_block: None,
                extracted_answer: extract_candidate_answer(tail),
                verifier_prob: None,
                text: tail.to_string(),
            });
        }
        out
    }

    /// Stamp session metadata + implicit user feedback onto collected hard pairs and drain them.
    pub fn take_hard_pairs_for_log(
        &mut self,
        session_id: &str,
        model: &str,
        implicit_feedback: Option<&str>,
    ) -> Vec<HardPairRecord> {
        let ts = Utc::now().to_rfc3339();
        let mut out = std::mem::take(&mut self.pending_hard_pairs);
        for rec in &mut out {
            rec.timestamp = ts.clone();
            rec.session_id = session_id.to_string();
            rec.model = model.to_string();
            rec.implicit_feedback = implicit_feedback.map(|s| s.to_string());
        }
        out
    }

    /// Drain formatted inline hit notices for `/tmp/sophia_live_thinking.log`.
    pub fn take_live_hit_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_hit_notices)
    }

    /// Build a live statusline snapshot reflecting the current block count, hits, and effective threshold.
    pub fn live_snapshot(&self, active: bool) -> crate::logger::LiveStateSnapshot {
        let blocks = self.blocks.len();
        let threshold = if blocks < self.opts.early_hard_hits_blocks {
            self.opts.verifier_hard_hits.max(4)
        } else {
            self.opts.verifier_hard_hits
        };
        let last_prob = self
            .block_details
            .iter()
            .rev()
            .find_map(|b| b.verifier_prob);
        crate::logger::LiveStateSnapshot {
            active,
            blocks,
            hits: self.verifier_hits,
            threshold,
            last_prob,
            triggered: self.triggered,
            updated_at: now_unix_secs(),
            last_hit_at: self.last_hit_at,
            last_hard_escape_at: self.last_hard_escape_at,
        }
    }

    /// Sync `verifier_hits` and `verifier_hit_indices` to the bucket with the largest
    /// hit count (breaking ties by most recent hit block).
    fn sync_dominant_hit_bucket(&mut self) {
        if let Some(best) = self
            .verifier_hit_buckets
            .iter()
            .max_by_key(|b| (b.indices.len(), b.indices.last().copied().unwrap_or(0)))
        {
            self.verifier_hits = best.indices.len();
            self.verifier_hit_indices = best.indices.iter().copied().collect();
        } else {
            self.verifier_hits = 0;
            self.verifier_hit_indices.clear();
        }
    }

    fn check_macro_zlib(&mut self, index: usize, trigger_char_offset: usize) -> Option<GateDecision> {
        const MACRO_ZLIB_VERBATIM_CODE_CEIL: f32 = 0.15;
        if self.opts.macro_zlib_threshold <= 0.0
            || self.opts.macro_zlib_consec == 0
            || self.opts.macro_zlib_step_chars == 0
        {
            return None;
        }
        while self.accumulated_chars >= self.macro_zlib_next_check_chars {
            let end = self.macro_zlib_next_check_chars;
            self.macro_zlib_next_check_chars = self
                .macro_zlib_next_check_chars
                .saturating_add(self.opts.macro_zlib_step_chars);
            let t_start = end.saturating_sub(self.opts.macro_zlib_tail_chars);
            let h_start = t_start.saturating_sub(self.opts.macro_zlib_hist_chars);
            let Some((h_sb, h_eb)) = char_range_bytes(&self.accumulated_reasoning, h_start, t_start)
            else {
                continue;
            };
            let Some((t_sb, t_eb)) = char_range_bytes(&self.accumulated_reasoning, t_start, end)
            else {
                continue;
            };
            let hist = &self.accumulated_reasoning.as_bytes()[h_sb..h_eb];
            let tail = &self.accumulated_reasoning.as_bytes()[t_sb..t_eb];
            let tail_str = &self.accumulated_reasoning[t_sb..t_eb];
            let in_open_fence = is_inside_open_code_fence(&self.accumulated_reasoning[..t_eb]);
            let is_code_tail = in_open_fence || tail_str.contains("```") || is_code_block(tail_str);
            if let Some(zn) = macro_zlib_novelty(hist, tail) {
                if is_code_tail && zn > MACRO_ZLIB_VERBATIM_CODE_CEIL {
                    self.macro_zlib_consec_hits = 0;
                    continue;
                }
                if zn <= self.opts.macro_zlib_threshold {
                    self.macro_zlib_consec_hits += 1;
                    self.pending_hit_notices.push(format!(
                        "\n[sophia-gate: macro_zlib {}/{} chars={} zn={:.3}]\n",
                        self.macro_zlib_consec_hits, self.opts.macro_zlib_consec, end, zn
                    ));
                    if index >= self.opts.min_blocks_before_hard
                        && self.macro_zlib_consec_hits >= self.opts.macro_zlib_consec
                    {
                        self.note_hard_escape();
                        return Some(GateDecision::HardEscape {
                            reason: TriggerReason::MacroZlibLoop {
                                novelty: zn,
                                consec: self.macro_zlib_consec_hits,
                                chars: end,
                            },
                            trigger_char_offset,
                        });
                    }
                } else {
                    self.macro_zlib_consec_hits = 0;
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn score_block(
        &mut self,
        block: String,
        char_offset: usize,
        split_marker: Option<String>,
        trigger_marker: Option<String>,
        trigger_char_offset: usize,
        embedder: &dyn Embedder,
        verifier: Option<&dyn LoopVerifier>,
    ) -> GateDecision {
        let index = self.blocks.len();
        let extracted_answer = extract_candidate_answer(&block);

        // Check answer convergence first (low false-positive early exit)
        const ANSWER_CONVERGENCE_MAX_GAP: usize = 15;
        let mut converged_reason: Option<TriggerReason> = None;
        if self.opts.answer_convergence_trigger > 0 {
            if let Some(ref ans) = extracted_answer {
                let within_gap = self
                    .last_answer_block
                    .map(|prev| index.saturating_sub(prev) <= ANSWER_CONVERGENCE_MAX_GAP)
                    .unwrap_or(false);
                if self.last_answer.as_deref() == Some(ans.as_str()) && within_gap {
                    self.answer_streak += 1;
                } else {
                    self.last_answer = Some(ans.clone());
                    self.answer_streak = 1;
                }
                self.last_answer_block = Some(index);
                if self.answer_streak >= self.opts.answer_convergence_trigger {
                    converged_reason = Some(TriggerReason::AnswerConvergence {
                        answer: ans.clone(),
                        streak: self.answer_streak,
                        trigger_marker: trigger_marker.clone(),
                    });
                }
            }
        }

        // Compute decoupled sliding-window similarities:
        // - lookback (up to max(stage1_lookback_window, history_window)) for long-cycle Stage-1 triggering
        // - w25 (last opts.history_window blocks) for calibrated DeBERTa `rev82_w25` feature (fixed 0.82 threshold)
        // - w10 (last 10 blocks) for same_state_streak (sim_threshold=0.85)
        // - sim_prev (cosine vs immediately preceding block index - 1)
        const REV82_SIM_THRESHOLD: f32 = 0.82;
        let lookback_win = self
            .opts
            .stage1_lookback_window
            .max(self.opts.history_window);
        let mut max_sim_look: Option<f32> = None;
        let mut matched_look: Option<usize> = None;
        let mut max_sim_w25: Option<f32> = None;
        let mut max_sim_w10: Option<f32> = None;
        let mut sim_prev: f32 = 0.0;
        let n_rec = self.recent_embeddings.len();
        let w25_skip = n_rec.saturating_sub(self.opts.history_window);
        let w10_skip = n_rec.saturating_sub(10);
        if let Ok(emb) = embedder.embed(&block) {
            for (pos, (prev_idx, prev_emb)) in self.recent_embeddings.iter().enumerate() {
                let sim = cosine_similarity(prev_emb, &emb);
                if max_sim_look.map(|m| sim > m).unwrap_or(true) {
                    max_sim_look = Some(sim);
                    matched_look = Some(*prev_idx);
                }
                if pos >= w25_skip && max_sim_w25.map(|m| sim > m).unwrap_or(true) {
                    max_sim_w25 = Some(sim);
                }
                if pos >= w10_skip && max_sim_w10.map(|m| sim > m).unwrap_or(true) {
                    max_sim_w10 = Some(sim);
                }
                if index > 0 && *prev_idx == index - 1 {
                    sim_prev = sim;
                }
            }
            if let Some(sim10) = max_sim_w10 {
                self.similarities.push(sim10);
                if sim10 >= self.opts.sim_threshold {
                    self.same_state_streak += 1;
                } else {
                    self.same_state_streak = 0;
                }
            }
            let hit82 = max_sim_w25
                .map(|m| m >= REV82_SIM_THRESHOLD)
                .unwrap_or(false);
            self.recent_hit82.push_back(hit82);
            while self.recent_hit82.len() > self.opts.history_window {
                self.recent_hit82.pop_front();
            }
            let hit_look = max_sim_look
                .map(|m| m >= self.opts.stage1_sim_threshold)
                .unwrap_or(false);
            self.recent_hit_look.push_back(hit_look);
            while self.recent_hit_look.len() > lookback_win {
                self.recent_hit_look.pop_front();
            }
            self.recent_embeddings.push_back((index, emb));
            while self.recent_embeddings.len() > lookback_win {
                self.recent_embeddings.pop_front();
            }
        }
        let rev82_w25: usize = self.recent_hit82.iter().filter(|&&h| h).count();
        let rev_look: usize = self.recent_hit_look.iter().filter(|&&h| h).count();

        // Expire each context hit bucket independently after a quiet gap exceeding
        // verifier_hit_window since that bucket's most recent counted hit.
        if self.opts.verifier_hit_window > 0 && !self.verifier_hit_buckets.is_empty() {
            let win = self.opts.verifier_hit_window;
            self.verifier_hit_buckets.retain(|b| {
                b.indices
                    .last()
                    .map(|&last| index.saturating_sub(last) <= win)
                    .unwrap_or(false)
            });
            self.sync_dominant_hit_bucket();
        }

        // Optional Stage-2 ONNX DeBERTa verifier (OptB-3Hit + SafetyNet)
        let mut verifier_prob: Option<f32> = None;
        let mut verifier_decision: Option<GateDecision> = None;
        if let (Some(v), Some(sim), Some(m_idx)) = (verifier, max_sim_look, matched_look) {
            if converged_reason.is_none()
                && sim >= self.opts.stage1_sim_threshold
                && rev_look >= self.opts.stage1_revisit_min
            {
                let matched_text = self.blocks.get(m_idx).map(|s| s.as_str()).unwrap_or("");
                let prev2_text = if index >= 2 && index - 2 != m_idx {
                    self.blocks.get(index - 2).map(|s| s.as_str()).unwrap_or("")
                } else {
                    ""
                };
                let prev1_text = if index > 0 && index - 1 != m_idx {
                    self.blocks.get(index - 1).map(|s| s.as_str()).unwrap_or("")
                } else {
                    ""
                };
                let nnr = new_num_ratio(matched_text, &block);
                let jac = token_jaccard(matched_text, &block);
                let dist = index.saturating_sub(m_idx);
                let inp = VerifyInput {
                    sim_w25: sim,
                    sim_prev,
                    st85_w10: self.same_state_streak,
                    rev82_w25,
                    nnr_w25: nnr,
                    token_jaccard: jac,
                    dist,
                    matched_text,
                    prev2_text,
                    prev1_text,
                    current_text: &block,
                };
                match v.score_loop(&inp) {
                    Ok(p_loop) => {
                        verifier_prob = Some(p_loop);
                        let code_draft_exempt = is_code_block(&block) && jac < 0.85;
                        let is_verbatim = sim >= 0.94 || jac >= 0.55;
                        let novelty_exempt = self.opts.novelty_guard_ntr > 0.0
                            && !is_verbatim
                            && sim < self.opts.novelty_guard_sim
                            && novel_token_ratio(&[matched_text, prev2_text, prev1_text], &block)
                                >= self.opts.novelty_guard_ntr;
                        let hit_exempt = code_draft_exempt || novelty_exempt;
                        let effective_hard_hits = if index < self.opts.early_hard_hits_blocks {
                            self.opts.verifier_hard_hits.max(4)
                        } else {
                            self.opts.verifier_hard_hits
                        };
                        let mut hit_bucket_hits: Option<usize> = None;
                        if !hit_exempt && p_loop >= self.opts.verifier_hit_threshold {
                            let curr_emb = self
                                .recent_embeddings
                                .back()
                                .filter(|(i, _)| *i == index)
                                .map(|(_, e)| e.clone());
                            let matched_bucket_idx = if self.opts.verifier_hit_bucket_sim <= 0.0 {
                                if self.verifier_hit_buckets.is_empty() {
                                    None
                                } else {
                                    Some(0)
                                }
                            } else if let Some(ref emb) = curr_emb {
                                let mut best: Option<(usize, f32)> = None;
                                for (bi, b) in self.verifier_hit_buckets.iter().enumerate() {
                                    let bsim = b
                                        .embeddings
                                        .iter()
                                        .map(|e| cosine_similarity(emb, e))
                                        .fold(-1.0_f32, f32::max);
                                    if best.map(|(_, s)| bsim > s).unwrap_or(true) {
                                        best = Some((bi, bsim));
                                    }
                                }
                                best.filter(|&(_, s)| s >= self.opts.verifier_hit_bucket_sim)
                                    .map(|(bi, _)| bi)
                            } else {
                                None
                            };

                            let mut recorded_bucket_idx: Option<usize> = None;
                            if let Some(bi) = matched_bucket_idx {
                                let in_cooldown = self.opts.verifier_hit_cooldown > 0
                                    && self.verifier_hit_buckets[bi]
                                        .indices
                                        .last()
                                        .map(|&last| {
                                            index.saturating_sub(last)
                                                <= self.opts.verifier_hit_cooldown
                                        })
                                        .unwrap_or(false);
                                if !in_cooldown {
                                    self.verifier_hit_buckets[bi].indices.push(index);
                                    if let Some(emb) = curr_emb {
                                        self.verifier_hit_buckets[bi].embeddings.push(emb);
                                    }
                                    recorded_bucket_idx = Some(bi);
                                }
                            } else {
                                self.verifier_hit_buckets.push(HitBucket {
                                    indices: vec![index],
                                    embeddings: curr_emb.into_iter().collect(),
                                });
                                if self.verifier_hit_buckets.len() > MAX_HIT_BUCKETS {
                                    self.verifier_hit_buckets.remove(0);
                                }
                                recorded_bucket_idx = Some(self.verifier_hit_buckets.len() - 1);
                            }

                            if let Some(bi) = recorded_bucket_idx {
                                let b_hits = self.verifier_hit_buckets[bi].indices.len();
                                hit_bucket_hits = Some(b_hits);
                                let max_hits = self
                                    .verifier_hit_buckets
                                    .iter()
                                    .map(|b| b.indices.len())
                                    .max()
                                    .unwrap_or(b_hits);
                                self.verifier_hits = max_hits;
                                if b_hits >= effective_hard_hits || b_hits >= max_hits {
                                    self.verifier_hit_indices =
                                        self.verifier_hit_buckets[bi].indices.iter().copied().collect();
                                } else if let Some(best) = self
                                    .verifier_hit_buckets
                                    .iter()
                                    .max_by_key(|b| (b.indices.len(), b.indices.last().copied().unwrap_or(0)))
                                {
                                    self.verifier_hits = best.indices.len();
                                    self.verifier_hit_indices = best.indices.iter().copied().collect();
                                }
                                self.last_hit_at = Some(now_unix_secs());
                                self.pending_hit_notices.push(format!(
                                    "\n[sophia-gate: hit {}/{} b{} p={:.3} sim={:.3} rev={}]\n",
                                    b_hits, effective_hard_hits, index, p_loop, sim, rev82_w25
                                ));
                            }
                        }
                        let hard_allowed = index >= self.opts.min_blocks_before_hard;
                        let is_hard_hits = hard_allowed
                            && !hit_exempt
                            && hit_bucket_hits
                                .map(|h| h >= effective_hard_hits)
                                .unwrap_or(false);
                        let is_hard_revisit = hard_allowed
                            && !hit_exempt
                            && self.opts.safetynet_revisit > 0
                            && rev82_w25 >= self.opts.safetynet_revisit
                            && p_loop >= self.opts.safetynet_min_prob;
                        let is_hard_streak = hard_allowed
                            && !hit_exempt
                            && self.opts.safetynet_streak > 0
                            && self.same_state_streak >= self.opts.safetynet_streak
                            && p_loop >= self.opts.safetynet_min_prob;
                        let mut action_taken = "continue";
                        if is_hard_hits || is_hard_revisit || is_hard_streak {
                            action_taken = if is_hard_hits {
                                "hard_escape"
                            } else {
                                "safetynet_escape"
                            };
                            let reason = TriggerReason::VerifierLoop {
                                similarity: sim,
                                revisit: rev82_w25,
                                verifier_prob: p_loop,
                                hits: hit_bucket_hits.unwrap_or(self.verifier_hits),
                                matched_block: m_idx,
                                trigger_marker: trigger_marker.clone(),
                                safety_net: !is_hard_hits,
                            };
                            // Field assignment (not `note_hard_escape`) so the borrow of
                            // `self.blocks` behind `matched_text` stays valid.
                            self.triggered = true;
                            self.last_hard_escape_at = Some(now_unix_secs());
                            verifier_decision = Some(GateDecision::HardEscape {
                                reason,
                                trigger_char_offset,
                            });
                        } else if !hit_exempt
                            && self.pivots_used < self.opts.max_pivots
                            && (p_loop >= self.opts.verifier_soft_threshold
                                || self.verifier_hits >= self.opts.verifier_soft_hits)
                        {
                            action_taken = "soft_pivot";
                            self.pivots_used += 1;
                            let reason = TriggerReason::VerifierLoop {
                                similarity: sim,
                                revisit: rev82_w25,
                                verifier_prob: p_loop,
                                hits: self.verifier_hits,
                                matched_block: m_idx,
                                trigger_marker: trigger_marker.clone(),
                                safety_net: false,
                            };
                            verifier_decision = Some(GateDecision::SoftPivot {
                                reason,
                                pivot_index: self.pivots_used,
                                trigger_char_offset,
                            });
                        }

                        // Selective lightweight hard-pair collection for incremental retraining (opt-in)
                        if self.opts.collect_hard_pairs {
                            let collect_reason = if action_taken != "continue" {
                                Some("intervention")
                            } else if (0.15..=0.85).contains(&p_loop) {
                                Some("uncertain_band")
                            } else if rev82_w25 >= 6 && p_loop < 0.15 {
                                Some("high_rev_low_p")
                            } else if ((index.wrapping_mul(2654435761))
                                ^ (rev82_w25.wrapping_mul(31))
                                ^ block.len())
                                % 20
                                == 0
                            {
                                Some("random_bg")
                            } else {
                                None
                            };
                            if let Some(reason_tag) = collect_reason {
                                self.pending_hard_pairs.push(HardPairRecord {
                                    timestamp: String::new(),
                                    session_id: String::new(),
                                    model: String::new(),
                                    block_idx: index,
                                    matched_idx: m_idx,
                                    sim_w25: sim,
                                    sim_prev,
                                    st85_w10: self.same_state_streak,
                                    rev82_w25,
                                    nnr_w25: nnr,
                                    token_jaccard: jac,
                                    dist,
                                    len_b: block.chars().count(),
                                    matched_text: matched_text.chars().take(360).collect(),
                                    prev2_text: prev2_text.chars().take(200).collect(),
                                    prev1_text: prev1_text.chars().take(220).collect(),
                                    current_text: block.chars().take(420).collect(),
                                    p_loop,
                                    action_taken: action_taken.to_string(),
                                    collect_reason: reason_tag.to_string(),
                                    implicit_feedback: None,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Stage-2 verifier inference error (continuing): {e}");
                    }
                }
            }
        }

        self.blocks.push(block.clone());
        self.block_details.push(BlockMeta {
            index,
            char_offset,
            split_marker,
            max_similarity: max_sim_look,
            matched_block: matched_look,
            extracted_answer,
            verifier_prob,
            text: block,
        });

        // 1) Answer convergence -> immediate Hard Escape
        if let Some(reason) = converged_reason {
            self.note_hard_escape();
            return GateDecision::HardEscape {
                reason,
                trigger_char_offset,
            };
        }

        // 2) Verifier mode (OptB-3Hit + SafetyNet + optional MacroZlib)
        if verifier.is_some() {
            if let Some(decision) = verifier_decision {
                return decision;
            }
            if let Some(decision) = self.check_macro_zlib(index, trigger_char_offset) {
                return decision;
            }
            return GateDecision::Continue;
        }

        // 3) Legacy cosine streak mode (when verifier is None)
        if let (Some(sim), Some(m_idx)) = (max_sim_w10, matched_look) {
            if self.same_state_streak >= self.opts.streak_trigger {
                let reason = TriggerReason::SemanticLoop {
                    similarity: sim,
                    streak: self.same_state_streak,
                    matched_block: m_idx,
                    trigger_marker,
                };
                if self.pivots_used < self.opts.max_pivots {
                    self.pivots_used += 1;
                    self.same_state_streak = 0;
                    return GateDecision::SoftPivot {
                        reason,
                        pivot_index: self.pivots_used,
                        trigger_char_offset,
                    };
                }
                if index < self.opts.min_blocks_before_hard {
                    return GateDecision::Continue;
                }
                self.note_hard_escape();
                return GateDecision::HardEscape {
                    reason,
                    trigger_char_offset,
                };
            }
        }

        if let Some(decision) = self.check_macro_zlib(index, trigger_char_offset) {
            return decision;
        }
        GateDecision::Continue
    }
}

/// Post-`HardEscape` ultra-conservative verbatim suffix loop guard for `ParsedEvent::Content` ONLY.
///
/// Guarantees zero interference with fenced code blocks, code-like snippets, or tool calls:
/// - Skips everything inside ```` ``` ```` fences (including fences split across SSE chunks).
/// - Refuses to fire if the prose buffer looks like code, JSON, or XML tool markup.
/// - Resets immediately whenever a `ParsedEvent::ToolCall` is emitted.
#[derive(Debug, Default, Clone)]
pub struct VerbatimLoopGuard {
    in_code_fence: bool,
    line_buf: String,
    norm_prose: String,
    raw_prose: String,
    triggered: bool,
}

impl VerbatimLoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.in_code_fence = false;
        self.line_buf.clear();
        self.norm_prose.clear();
        self.raw_prose.clear();
        self.triggered = false;
    }

    fn trim_raw_bytes(s: &mut String, max_bytes: usize) {
        if s.len() <= max_bytes {
            return;
        }
        let mut drop_to = s.len() - max_bytes;
        while drop_to < s.len() && !s.is_char_boundary(drop_to) {
            drop_to += 1;
        }
        s.drain(..drop_to);
    }

    fn trim_norm_chars(s: &mut String, max_chars: usize) {
        let cnt = s.chars().count();
        if cnt <= max_chars {
            return;
        }
        let drop_n = cnt - max_chars;
        if let Some((b, _)) = s.char_indices().nth(drop_n) {
            s.drain(..b);
        }
    }

    fn append_norm_ws(dst: &mut String, src: &str) {
        for word in src.split_whitespace() {
            if !dst.is_empty() {
                dst.push(' ');
            }
            dst.push_str(word);
        }
    }

    fn looks_like_code_or_markup(raw: &str) -> bool {
        if is_code_block(raw) {
            return true;
        }
        const MARKERS: &[&str] = &[
            "```",
            "<tool_call",
            "<function=",
            "</function>",
            "<parameter=",
        ];
        if MARKERS.iter().any(|m| raw.contains(m)) {
            return true;
        }
        let mut codeish_lines = 0usize;
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let indented = line.starts_with("    ") || line.starts_with('\t');
            let t = line.trim();
            let punct = t.starts_with('{')
                || t.starts_with('}')
                || t.ends_with('{')
                || t.ends_with('}')
                || t.ends_with(");")
                || t.ends_with("],")
                || t.ends_with("\",");
            if indented || punct {
                codeish_lines += 1;
                if codeish_lines >= 2 {
                    return true;
                }
            }
        }
        false
    }

    fn has_verbatim_loop(norm: &str, raw: &str) -> bool {
        const NEEDLE_CHARS: usize = 160;
        const SHORT_MIN: usize = 40;
        const SHORT_MAX: usize = 159;

        if Self::looks_like_code_or_markup(raw) {
            return false;
        }

        let norm_chars = norm.chars().count();
        // Condition A: long-cycle exact repeat (>= 160 normalized chars reappearing earlier)
        if norm_chars >= 2 * NEEDLE_CHARS {
            let split_at = norm_chars - NEEDLE_CHARS;
            if let Some((split_byte, _)) = norm.char_indices().nth(split_at) {
                let prefix = &norm[..split_byte];
                let needle = &norm[split_byte..];
                if prefix.contains(needle) {
                    return true;
                }
            }
        }

        // Condition B: short-cycle 3x strictly consecutive repeat (period 40..=159 chars)
        let tail_start = norm_chars.saturating_sub(3 * (SHORT_MAX + 1));
        let mut tail: Vec<char> = if tail_start > 0 {
            norm.chars().skip(tail_start).collect()
        } else {
            norm.chars().collect()
        };
        if !matches!(tail.last(), Some(' ')) {
            tail.push(' ');
        }
        let n = tail.len();
        if n >= 3 * SHORT_MIN {
            let max_p = (n / 3).min(SHORT_MAX);
            for p in SHORT_MIN..=max_p {
                if tail[n - p..] == tail[n - 2 * p..n - p]
                    && tail[n - 2 * p..n - p] == tail[n - 3 * p..n - 2 * p]
                {
                    return true;
                }
            }
        }

        false
    }

    fn commit_line(&mut self, line: &str) -> bool {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            self.in_code_fence = !self.in_code_fence;
            self.norm_prose.clear();
            self.raw_prose.clear();
            return false;
        }
        if self.in_code_fence {
            return false;
        }
        self.raw_prose.push_str(line);
        Self::trim_raw_bytes(&mut self.raw_prose, 8192);
        Self::append_norm_ws(&mut self.norm_prose, line);
        Self::trim_norm_chars(&mut self.norm_prose, 16384);

        if Self::has_verbatim_loop(&self.norm_prose, &self.raw_prose) {
            self.triggered = true;
            return true;
        }
        false
    }

    pub fn push_content(&mut self, delta: &str) -> bool {
        if self.triggered || delta.is_empty() {
            return self.triggered;
        }
        let mut rest = delta;
        while let Some(nl) = rest.find('\n') {
            let mut full_line = std::mem::take(&mut self.line_buf);
            full_line.push_str(&rest[..=nl]);
            if self.commit_line(&full_line) {
                return true;
            }
            rest = &rest[nl + 1..];
        }
        if !rest.is_empty() {
            self.line_buf.push_str(rest);
        }

        // Also check partial trailing prose (unless inside a fence or possibly starting a fence)
        if !self.in_code_fence
            && !self.line_buf.is_empty()
            && !self.line_buf.trim_start().starts_with('`')
        {
            let mut tent_raw = self.raw_prose.clone();
            tent_raw.push_str(&self.line_buf);
            Self::trim_raw_bytes(&mut tent_raw, 8192);
            let mut tent_norm = self.norm_prose.clone();
            Self::append_norm_ws(&mut tent_norm, &self.line_buf);
            Self::trim_norm_chars(&mut tent_norm, 16384);
            if Self::has_verbatim_loop(&tent_norm, &tent_raw) {
                self.triggered = true;
                return true;
            }
        }
        false
    }
}

/// Return true when a block appears to be code drafting or refactoring
/// (contains a fenced code block or at least 3 indented / code-statement lines).
pub fn is_code_block(text: &str) -> bool {
    if text.contains("```") {
        return true;
    }
    const PREFIXES: &[&str] = &[
        "def ",
        "class ",
        "import ",
        "from ",
        "for ",
        "while ",
        "if ",
        "elif ",
        "else:",
        "return ",
        "try:",
        "except",
        "fn ",
        "let ",
        "pub ",
        "const ",
        "function ",
        "struct ",
        "impl ",
        "match ",
    ];
    let mut code_lines = 0usize;
    for line in text.lines() {
        let indented = line.starts_with("    ") || line.starts_with('\t');
        let trimmed = line.trim_start();
        let kw = PREFIXES.iter().any(|p| trimmed.starts_with(p));
        if indented || kw {
            code_lines += 1;
            if code_lines >= 3 {
                return true;
            }
        }
    }
    false
}

/// Extract numeric tokens matching Python `NUM_RE = r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])"`.
fn extract_numbers(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let is_word = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let mut i = 0;
    while i < len {
        let neg = bytes[i] == b'-' && i + 1 < len && bytes[i + 1].is_ascii_digit();
        if bytes[i].is_ascii_digit() || neg {
            if i > 0 && is_word(bytes[i - 1]) {
                i += 1;
                continue;
            }
            let start = i;
            if neg {
                i += 1;
            }
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < len && is_word(bytes[i]) {
                // Skip trailing word char to avoid extracting sub-slices of identifiers like `1abc`
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                continue;
            }
            out.insert(text[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

/// Ratio of numeric tokens in `current_text` that did not appear in `matched_text`.
pub fn new_num_ratio(matched_text: &str, current_text: &str) -> f32 {
    let cur = extract_numbers(current_text);
    if cur.is_empty() {
        return 0.0;
    }
    let prev = extract_numbers(matched_text);
    let novel = cur.iter().filter(|n| !prev.contains(*n)).count();
    novel as f32 / cur.len() as f32
}

/// Lowercased Unicode alphanumeric (`[\p{L}\p{N}]+`) word-set Jaccard similarity
/// (preserves English `[a-z0-9]+` behavior while also scoring Korean/Unicode tokens).
pub fn token_jaccard(a: &str, b: &str) -> f32 {
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    let re = WORD_RE.get_or_init(|| Regex::new(r"[\p{L}\p{N}]+").expect("valid word regex"));
    let al = a.to_lowercase();
    let bl = b.to_lowercase();
    let sa: HashSet<&str> = re.find_iter(&al).map(|m| m.as_str()).collect();
    let sb: HashSet<&str> = re.find_iter(&bl).map(|m| m.as_str()).collect();
    if sa.is_empty() && sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    inter as f32 / union as f32
}

/// Content-token regex matching Python `WORD_RE = r"[a-zA-Z0-9_]+|[가-힣]+"`.
fn content_tokens(text: &str) -> Vec<String> {
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
        "been", "will", "would", "could", "should", "what", "when", "where", "which", "then",
        "than", "also", "just", "only", "more", "some", "into", "over", "after", "before",
        "about", "wait", "hmm", "actually", "okay", "let", "check", "maybe", "there", "their",
        "they", "them", "does", "done", "still", "again", "need", "make", "sure", "here",
        "both", "each", "other", "much", "very", "well", "good", "even", "such", "not",
        "but", "can", "may", "our", "you", "your", "all", "any", "one", "two",
    ];
    let re = WORD_RE.get_or_init(|| Regex::new(r"[a-zA-Z0-9_]+|[가-힣]+").expect("valid word regex"));
    re.find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .filter(|t| t.chars().count() >= 3 && !STOPWORDS.contains(&t.as_str()))
        .collect()
}

/// Fraction of unique content tokens in `cur_text` not present in any of `ctx_texts`.
pub fn novel_token_ratio(ctx_texts: &[&str], cur_text: &str) -> f32 {
    let cur = content_tokens(cur_text);
    if cur.is_empty() {
        return 0.0;
    }
    let mut ctx_set: HashSet<String> = HashSet::new();
    for c in ctx_texts {
        if !c.is_empty() {
            for t in content_tokens(c) {
                ctx_set.insert(t);
            }
        }
    }
    let uniq_cur: HashSet<String> = cur.into_iter().collect();
    let novel = uniq_cur.iter().filter(|t| !ctx_set.contains(*t)).count();
    novel as f32 / uniq_cur.len() as f32
}

fn zlib_compressed_len(slices: &[&[u8]]) -> usize {
    use std::io::Write;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    for s in slices {
        let _ = enc.write_all(s);
    }
    enc.finish().map(|v| v.len()).unwrap_or(0)
}

fn char_range_bytes(s: &str, start_char: usize, end_char: usize) -> Option<(usize, usize)> {
    if start_char > end_char {
        return None;
    }
    let mut sb: Option<usize> = None;
    let mut eb: Option<usize> = None;
    let mut total = 0usize;
    for (ci, (bi, _)) in s.char_indices().enumerate() {
        if ci == start_char {
            sb = Some(bi);
        }
        if ci == end_char {
            eb = Some(bi);
            break;
        }
        total = ci + 1;
    }
    if sb.is_none() && start_char == total {
        sb = Some(s.len());
    }
    if eb.is_none() && end_char == total {
        eb = Some(s.len());
    }
    match (sb, eb) {
        (Some(a), Some(b)) if a <= b => Some((a, b)),
        _ => None,
    }
}

/// Return true if `prefix` ends inside an unclosed triple-backtick code fence.
fn is_inside_open_code_fence(prefix: &str) -> bool {
    let mut open = false;
    for line in prefix.lines() {
        if line.trim_start().starts_with("```") {
            open = !open;
        }
    }
    open
}

/// Conditional zlib novelty `(len(zlib(hist + tail)) - len(zlib(hist))) / len(zlib(tail))`.
/// Returns `None` when `tail.len() < 200` or `hist.len() < 2000`.
pub fn macro_zlib_novelty(hist: &[u8], tail: &[u8]) -> Option<f32> {
    if tail.len() < 200 || hist.len() < 2000 {
        return None;
    }
    let lh = zlib_compressed_len(&[hist]);
    let lt = zlib_compressed_len(&[tail]);
    let lht = zlib_compressed_len(&[hist, tail]);
    Some(lht.saturating_sub(lh) as f32 / lt.max(1) as f32)
}

/// Find the byte offset and matched marker of the first English/Korean discourse marker in `text`
/// that begins after a sentence/line boundary and is preceded by non-whitespace content.
/// Starts scanning from a UTF-8-safe offset near `scan_from` to avoid repeated O(L²) allocations.
fn find_next_marker_boundary(text: &str, scan_from: usize) -> Option<(usize, &'static str)> {
    let mut base = scan_from.saturating_sub(2);
    while base > 0 && !text.is_char_boundary(base) {
        base -= 1;
    }
    // ASCII lowercasing preserves byte indices for all UTF-8 characters.
    let lower = text[base..].to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = if base == 0 { 1 } else { 2 };

    while i < bytes.len() {
        let prev = bytes[i - 1];
        let is_line_start = prev == b'\n' || prev == b'\r';
        let is_after_punct_space = prev == b' '
            && i >= 2
            && matches!(bytes[i - 2], b'.' | b'!' | b'?');

        if is_line_start || is_after_punct_space {
            let mut pos = i;
            while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
                pos += 1;
            }
            let abs_pos = base + pos;
            if !text.is_char_boundary(abs_pos) {
                i += 1;
                continue;
            }
            if text[..abs_pos].trim().is_empty() {
                i = pos + 1;
                continue;
            }
            let tail = &lower[pos..];
            for marker in DISCOURSE_MARKERS {
                if let Some(rest) = tail.strip_prefix(marker) {
                    // Require at least one char after the marker so we don't split mid-word
                    // (e.g. "waiting" or "잠깐동안").
                    if let Some(next_ch) = rest.chars().next() {
                        if !next_ch.is_alphanumeric() {
                            return Some((abs_pos, *marker));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Advance `scan_from` past any discourse marker whose prefix is shorter than
/// `min_block_chars`, returning the first marker boundary that yields a trimmed
/// block of at least `min_block_chars` characters.
fn find_next_valid_marker_boundary(
    text: &str,
    scan_from: &mut usize,
    min_block_chars: usize,
) -> Option<(usize, &'static str)> {
    loop {
        let (pos, marker) = find_next_marker_boundary(text, *scan_from)?;
        if text[..pos].trim().chars().count() >= min_block_chars {
            return Some((pos, marker));
        }
        let mut next = pos.saturating_add(marker.len());
        while next < text.len() && !text.is_char_boundary(next) {
            next += 1;
        }
        if next <= *scan_from {
            break;
        }
        *scan_from = next;
    }
    None
}

/// Fallback UTF-8-safe split when a block exceeds `max_chars` without any discourse marker.
fn find_length_fallback_boundary(text: &str, min_chars: usize, max_chars: usize) -> Option<usize> {
    let mut last_sent: Option<usize> = None;
    let mut last_ws: Option<usize> = None;
    let mut hard_cut: Option<usize> = None;

    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (ci, &(bi, ch)) in chars.iter().enumerate() {
        if ci == max_chars {
            hard_cut = Some(bi);
            break;
        }
        if ci < min_chars {
            continue;
        }
        if ch == '\n' {
            let next_bi = bi + ch.len_utf8();
            if next_bi < text.len() {
                last_sent = Some(next_bi);
            }
        } else if matches!(ch, '。' | '！' | '？') {
            let next_bi = bi + ch.len_utf8();
            if next_bi < text.len() {
                last_sent = Some(next_bi);
            }
        } else if matches!(ch, '.' | '!' | '?') {
            if let Some(&(_, next_ch)) = chars.get(ci + 1) {
                if next_ch.is_whitespace() {
                    let next_bi = bi + ch.len_utf8();
                    last_sent = Some(next_bi);
                }
            }
        } else if ch.is_whitespace() {
            last_ws = Some(bi + ch.len_utf8());
        }
    }

    last_sent.or(last_ws).or(hard_cut).filter(|&pos| pos > 0 && pos < text.len())
}

/// Lightweight extractor for repeated intermediate/final answers inside a thought block.
pub fn extract_candidate_answer(block: &str) -> Option<String> {
    // 1. Last \boxed{...} expression (handles nested braces)
    if let Some(boxed) = extract_last_boxed(block) {
        let norm = normalize_answer(&boxed);
        if !norm.is_empty() && norm.len() <= 64 {
            return Some(norm);
        }
    }

    // 2. Explicit English / Korean final-answer phrases
    let lower = block.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "the final answer is ",
        "final answer is ",
        "final answer:",
        "최종 답은 ",
        "정답은 ",
    ];

    let mut best: Option<(usize, String)> = None;
    for pat in PATTERNS {
        if let Some(idx) = lower.rfind(pat) {
            let after_start = idx + pat.len();
            if !block.is_char_boundary(after_start) {
                continue;
            }
            let after = block[after_start..].trim_start();
            let raw = take_answer_token(after);
            let norm = normalize_answer(raw);
            if !norm.is_empty() && norm.len() <= 48 {
                if best.as_ref().map(|(p, _)| idx > *p).unwrap_or(true) {
                    best = Some((idx, norm));
                }
            }
        }
    }
    best.map(|(_, v)| v)
}

fn extract_last_boxed(text: &str) -> Option<String> {
    let needle = "\\boxed{";
    let start = text.rfind(needle)? + needle.len();
    let rest = &text[start..];
    let mut depth = 1usize;
    for (bi, ch) in rest.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(rest[..bi].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

fn take_answer_token(s: &str) -> &str {
    // Take until newline or sentence terminator, keeping at most a short phrase/value
    let end = s
        .char_indices()
        .find(|&(_, ch)| matches!(ch, '\n' | '\r' | ',' | ';' | '!' | '?'))
        .map(|(bi, _)| bi)
        .unwrap_or(s.len());
    let slice = s[..end].trim();
    // Stop at trailing period if it's followed by space or end (keep decimals like 3.14)
    let mut cut = slice.len();
    let chars: Vec<(usize, char)> = slice.char_indices().collect();
    for (i, &(bi, ch)) in chars.iter().enumerate() {
        if ch == '.' {
            let prev_digit = i > 0 && chars[i - 1].1.is_ascii_digit();
            let next_digit = chars.get(i + 1).map(|(_, c)| c.is_ascii_digit()).unwrap_or(false);
            if !(prev_digit && next_digit) {
                cut = bi;
                break;
            }
        }
    }
    slice[..cut].trim()
}

fn normalize_answer(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    for ch in ['$', '*', '`', '"', '\'', '(', ')'] {
        s = s.replace(ch, "");
    }
    let s = s.trim();
    // Strip common Korean copula suffixes
    let s = s
        .strip_suffix("입니다")
        .or_else(|| s.strip_suffix("이므로"))
        .or_else(|| s.strip_suffix("이다"))
        .or_else(|| s.strip_suffix("임"))
        .unwrap_or(s)
        .trim();
    // Collapse whitespace
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::HeuristicEmbedder;

    #[test]
    fn allows_first_repeat_and_triggers_soft_pivot_then_hard_escape() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.80,
            streak_trigger: 2,
            min_block_chars: 30,
            history_window: 10,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            min_blocks_before_hard: 0,
            ..GateOptions::default()
        });

        let b1 = "First I need to verify the JSON schema fields and check required keys carefully.\n";
        let b2 = "Wait, I need to verify the JSON schema fields and check required keys carefully.\n";
        let b3 = "Wait, I need to verify the JSON schema fields and check required keys carefully.\n";
        let b4 = "Wait, I need to verify the JSON schema fields and check required keys carefully.\n";
        let b5 = "Wait, I need to verify the JSON schema fields and check required keys carefully.\n";
        let b6 = "Wait, I need to verify the JSON schema fields and check required keys carefully.\n";
        let b7 = "Wait, still repeating forever.";

        assert_eq!(gate.push_reasoning(b1, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b2, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b3, &embedder), GateDecision::Continue);
        assert_eq!(gate.same_state_streak, 1);

        // 2nd consecutive same-state transition -> SoftPivot #1
        let d1 = gate.push_reasoning(b4, &embedder);
        match d1 {
            GateDecision::SoftPivot { reason, pivot_index, .. } => {
                assert_eq!(pivot_index, 1);
                assert!(matches!(reason, TriggerReason::SemanticLoop { .. }));
            }
            other => panic!("expected SoftPivot, got {other:?}"),
        }
        gate.record_pivot_text("\n[pivot]\n");

        // Repeats twice more after pivot -> HardEscape
        assert_eq!(gate.push_reasoning(b5, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b6, &embedder), GateDecision::Continue);
        let d2 = gate.push_reasoning(b7, &embedder);
        assert!(matches!(d2, GateDecision::HardEscape { .. }), "expected HardEscape, got {d2:?}");
    }

    #[test]
    fn detects_non_adjacent_ab_ab_cycle() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.78,
            streak_trigger: 2,
            min_block_chars: 25,
            history_window: 8,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            min_blocks_before_hard: 0,
            ..GateOptions::default()
        });

        let a1 = "Analyzing database connection pool timeouts and idle eviction metrics carefully.\n";
        let b1 = "Wait, checking frontend CSS grid alignment and responsive mobile breakpoints now.\n";
        let a2 = "Actually, analyzing database connection pool timeouts and idle eviction metrics carefully.\n";
        let b2 = "Wait, checking frontend CSS grid alignment and responsive mobile breakpoints now.\n";
        let end = "Hmm, one more check.";

        assert_eq!(gate.push_reasoning(a1, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b1, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(a2, &embedder), GateDecision::Continue);
        // a2 matches a1 in window -> streak=1
        assert_eq!(gate.push_reasoning(b2, &embedder), GateDecision::Continue);
        assert_eq!(gate.same_state_streak, 1);
        // b2 matches b1 in window -> streak=2 -> HardEscape (max_pivots=0)
        match gate.push_reasoning(end, &embedder) {
            GateDecision::HardEscape {
                reason: TriggerReason::SemanticLoop { matched_block, streak, .. },
                ..
            } => {
                assert_eq!(streak, 2);
                assert_eq!(matched_block, 1);
            }
            other => panic!("expected cycle HardEscape, got {other:?}"),
        }
    }

    #[test]
    fn splits_korean_markers_and_length_fallback() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.85,
            streak_trigger: 2,
            min_block_chars: 10,
            history_window: 5,
            max_block_chars: 60,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            ..GateOptions::default()
        });

        let ko = "먼저 입력 스키마와 필수 필드 값을 꼼꼼히 확인합니다.\n잠깐, 다시 계산해 보면 결과 값이 이상합니다.\n";
        let _ = gate.push_reasoning(ko, &embedder);
        assert!(gate.blocks.len() >= 1);
        assert!(gate.blocks[0].contains("입력 스키마"));

        // Long markerless block should trigger fallback length chunking
        let long_text = "This is a continuous reasoning paragraph without any discourse marker at all. It simply keeps elaborating on the mathematical derivation step by step.";
        let _ = gate.push_reasoning(long_text, &embedder);
        assert!(gate.blocks.len() >= 2, "expected length fallback split, got {:?}", gate.blocks);
    }

    #[test]
    fn detects_answer_convergence_early_exit() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            streak_trigger: 5,
            min_block_chars: 15,
            history_window: 5,
            max_block_chars: 500,
            answer_convergence_trigger: 3,
            max_pivots: 1,
            ..GateOptions::default()
        });

        assert_eq!(
            gate.push_reasoning("Using algebra I get \\boxed{42} as the value.\n", &embedder),
            GateDecision::Continue
        );
        assert_eq!(
            gate.push_reasoning("Wait, by geometry the result is still \\boxed{42}.\n", &embedder),
            GateDecision::Continue
        );
        assert_eq!(
            gate.push_reasoning("Actually, checking modulo arithmetic gives \\boxed{42}.\n", &embedder),
            GateDecision::Continue
        );
        match gate.push_reasoning("Hmm, let me finalize.", &embedder) {
            GateDecision::HardEscape {
                reason: TriggerReason::AnswerConvergence { answer, streak, .. },
                ..
            } => {
                assert_eq!(answer, "42");
                assert_eq!(streak, 3);
            }
            other => panic!("expected AnswerConvergence HardEscape, got {other:?}"),
        }
    }

    #[test]
    fn dissimilar_block_resets_streak() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.80,
            streak_trigger: 2,
            min_block_chars: 30,
            history_window: 10,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            ..GateOptions::default()
        });

        let b1 = "Checking the Python async event loop shutdown behavior and pending task cancellation.\n";
        let b2 = "Wait, checking the Python async event loop shutdown behavior and pending task cancellation.\n";
        let b3 = "Actually, looking at the SQLite WAL checkpoint pragma and disk fsync latency settings instead.\n";
        let b4 = "Hmm, now verifying the final HTTP response headers and status code formatting.";

        assert_eq!(gate.push_reasoning(b1, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b2, &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning(b3, &embedder), GateDecision::Continue);
        assert_eq!(gate.same_state_streak, 1);
        assert_eq!(gate.push_reasoning(b4, &embedder), GateDecision::Continue);
        assert_eq!(gate.same_state_streak, 0);
    }

    #[test]
    fn ignores_word_prefixes_like_waiting() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.80,
            streak_trigger: 1,
            min_block_chars: 20,
            history_window: 5,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            ..GateOptions::default()
        });
        let text = "This step completed cleanly.\nWaiting for the next tool response now.";
        assert_eq!(gate.push_reasoning(text, &embedder), GateDecision::Continue);
        assert!(gate.blocks.is_empty());
    }

    #[test]
    fn extracts_korean_and_english_answers() {
        assert_eq!(extract_candidate_answer("따라서 최종 답은 42입니다.").as_deref(), Some("42"));
        assert_eq!(extract_candidate_answer("So the final answer is B.").as_deref(), Some("b"));
        assert_eq!(extract_candidate_answer("We obtain \\boxed{\\frac{1}{2}}.").as_deref(), Some("\\frac{1}{2}"));
    }

    struct SeqVerifier {
        scores: std::sync::Mutex<VecDeque<f32>>,
    }

    impl SeqVerifier {
        fn new(items: Vec<f32>) -> Self {
            Self {
                scores: std::sync::Mutex::new(VecDeque::from(items)),
            }
        }
    }

    impl LoopVerifier for SeqVerifier {
        fn score_loop(&self, _input: &VerifyInput<'_>) -> anyhow::Result<f32> {
            Ok(self.scores.lock().unwrap().pop_front().unwrap_or(0.0))
        }
    }

    #[test]
    fn verifier_3hit_soft_on_high_prob_then_hard_on_3rd_hit() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.70, 0.30, 0.28]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99, // prevent streak safetynet from interfering
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            verifier_hit_cooldown: 0,
            ..GateOptions::default()
        });

        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        // With `recent_hit82`: block 0 -> rev=0, block 1 -> rev=1, block 2 -> rev=2 (1st verifier call!).
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 0 (`base`)
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 1 (`Wait, base`, rev=1)
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 2 (`Actually, base`, rev=2) -> p=0.70 >= 0.59 (hits=1) -> SoftPivot
        match gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)) {
            GateDecision::SoftPivot { reason: TriggerReason::VerifierLoop { hits, safety_net, .. }, .. } => {
                assert_eq!(hits, 1);
                assert!(!safety_net);
            }
            other => panic!("expected SoftPivot, got {other:?}"),
        }
        gate.record_pivot_text("\n[pivot]\n");
        // Starts post-pivot block 3; then `Hmm,` finalizes block 3 -> p=0.30 >= 0.25 (hits=2) -> Continue
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // `Wait, still stuck repeating.` finalizes block 4 -> p=0.28 >= 0.25 (hits=3) -> HardEscape!
        match gate.push_reasoning_with_verifier("Wait, still stuck repeating.", &embedder, Some(&verifier)) {
            GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { hits, safety_net, .. }, .. } => {
                assert_eq!(hits, 3);
                assert!(!safety_net);
            }
            other => panic!("expected HardEscape, got {other:?}"),
        }
    }

    #[test]
    fn verifier_3hit_soft_on_2nd_hit_then_hard_on_3rd_hit() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.35, 0.30, 0.26]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            verifier_hit_cooldown: 0,
            ..GateOptions::default()
        });

        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 0 (`base`, rev=0)
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 1 (rev=1)
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 2 (rev=2) -> p=0.35 (hits=1) -> Continue
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Finalizes block 3 (rev=3) -> p=0.30 (hits=2) -> SoftPivot
        assert!(matches!(
            gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)),
            GateDecision::SoftPivot { .. }
        ));
        // Finalizes block 4 (rev=4) -> p=0.26 (hits=3) -> HardEscape
        assert!(matches!(
            gate.push_reasoning_with_verifier("Wait, still stuck repeating.", &embedder, Some(&verifier)),
            GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { hits: 3, safety_net: false, .. }, .. }
        ));
    }

    #[test]
    fn verifier_safetynet_fires_on_high_revisit_and_streak4() {
        let embedder = HeuristicEmbedder::new();
        // Low prob (< safetynet_min_prob=0.15) must NOT trigger streak4 safetynet
        let verifier_low = SeqVerifier::new(vec![0.10; 10]);
        let mut gate_low = TwoStageGate::new(GateOptions {
            sim_threshold: 0.80,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            safetynet_streak: 4,
            safetynet_min_prob: 0.15,
            ..GateOptions::default()
        });
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        let mut low_hard = None;
        for _ in 0..7 {
            let d = gate_low.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier_low));
            if matches!(d, GateDecision::HardEscape { .. }) {
                low_hard = Some(d);
                break;
            }
        }
        assert!(low_hard.is_none(), "low verifier prob must block streak4 safetynet, got {low_hard:?}");

        // Prob >= safetynet_min_prob (0.18 >= 0.15) SHOULD trigger streak4 safetynet
        let verifier = SeqVerifier::new(vec![0.18; 10]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.80,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            safetynet_streak: 4,
            safetynet_min_prob: 0.15,
            min_blocks_before_hard: 0,
            ..GateOptions::default()
        });
        let mut got_hard = None;
        for _ in 0..7 {
            let d = gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
            if matches!(d, GateDecision::HardEscape { .. }) {
                got_hard = Some(d);
                break;
            }
        }
        assert!(matches!(
            got_hard,
            Some(GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { safety_net: true, .. }, .. })
        ));

        // High revisit safety net (rev>=10 & p>=0.15)
        let verifier2 = SeqVerifier::new(vec![0.0; 8].into_iter().chain(vec![0.18]).collect());
        let mut gate2 = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            safetynet_revisit: 10,
            safetynet_min_prob: 0.15,
            min_blocks_before_hard: 0,
            ..GateOptions::default()
        });
        let mut hard_rev = None;
        for _ in 0..13 {
            let d = gate2.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier2));
            if matches!(d, GateDecision::HardEscape { .. }) {
                hard_rev = Some(d);
                break;
            }
        }
        assert!(matches!(
            hard_rev,
            Some(GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { safety_net: true, .. }, .. })
        ));
    }

    #[test]
    fn windowed_verifier_hits_expire_across_long_traces() {
        let embedder = HeuristicEmbedder::new();
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        let fillers = [
            "Wait, analyzing graph connectivity via BFS components and checking isolated vertices independently.\n",
            "Actually, deriving dynamic programming transition equations over prefix sums modulo prime constants carefully.\n",
            "Hmm, tracing matrix multiplication dimensions and verifying boundary indices along rows and columns.\n",
            "Wait, evaluating binary search monotonic predicate on edge weights for minimum spanning tree constraints.\n",
            "Actually, inspecting heap eviction order and memory footprint estimates under worst case input bounds.\n",
            "Hmm, checking hash map collision behavior and integer overflow risks for large coordinate values.\n",
            "Wait, verifying topological sort indegree updates when removing leaf nodes from the functional graph.\n",
            "Actually, computing inclusion exclusion counts over prime factorizations with sieve precomputation tables.\n",
        ];

        // Spread 3 high-prob hits with >5 filler blocks between hits under window=5
        let verifier = SeqVerifier::new(vec![0.40, 0.40, 0.40]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_soft_threshold: 0.59,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            verifier_hit_window: 5,
            verifier_hit_cooldown: 0,
            ..GateOptions::default()
        });
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        for f in &fillers {
            assert_eq!(gate.push_reasoning_with_verifier(f, &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        for f in &fillers {
            assert_eq!(gate.push_reasoning_with_verifier(f, &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier("Hmm, end.", &embedder, Some(&verifier)), GateDecision::Continue);
        assert!(!gate.triggered, "spread-out hits beyond verifier_hit_window must not trigger HardEscape");

        // Now verify 3 hits within window=5 DO trigger HardEscape
        let verifier_dense = SeqVerifier::new(vec![0.40, 0.40, 0.40]);
        let mut gate_dense = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_soft_threshold: 0.59,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            verifier_hit_window: 5,
            verifier_hit_cooldown: 0,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            ..GateOptions::default()
        });
        assert_eq!(gate_dense.push_reasoning_with_verifier(base, &embedder, Some(&verifier_dense)), GateDecision::Continue);
        assert_eq!(gate_dense.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier_dense)), GateDecision::Continue);
        assert_eq!(gate_dense.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier_dense)), GateDecision::Continue);
        assert_eq!(gate_dense.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier_dense)), GateDecision::Continue);
        assert_eq!(gate_dense.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier_dense)), GateDecision::Continue);
        assert!(matches!(
            gate_dense.push_reasoning_with_verifier("Hmm, end.", &embedder, Some(&verifier_dense)),
            GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { hits: 3, safety_net: false, .. }, .. }
        ));
    }

    #[test]
    fn answer_convergence_ignores_sample_answers_and_expires_over_gap() {
        assert_eq!(extract_candidate_answer("But actual answer is 4! Why?"), None);
        assert_eq!(extract_candidate_answer("But the expected answer is 2."), None);
        assert_eq!(extract_candidate_answer("답은 3인 것 같은데 다시 보자."), None);
        assert_eq!(extract_candidate_answer("So the final answer is 42.").as_deref(), Some("42"));

        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            streak_trigger: 99,
            min_block_chars: 15,
            history_window: 5,
            max_block_chars: 500,
            answer_convergence_trigger: 3,
            max_pivots: 0,
            ..GateOptions::default()
        });
        assert_eq!(gate.push_reasoning("First derivation gives \\boxed{42} here.\n", &embedder), GateDecision::Continue);
        for i in 0..17 {
            let filler = format!("Wait, checking intermediate step number {i} for completely separate edge case.\n");
            assert_eq!(gate.push_reasoning(&filler, &embedder), GateDecision::Continue);
        }
        assert_eq!(gate.push_reasoning("Actually, second derivation gives \\boxed{42}.\n", &embedder), GateDecision::Continue);
        assert_eq!(gate.answer_streak, 1, "streak must reset after >15 block gap");
        assert_eq!(gate.push_reasoning("Hmm, third derivation gives \\boxed{42}.\n", &embedder), GateDecision::Continue);
        assert_eq!(gate.push_reasoning("Wait, finalizing.", &embedder), GateDecision::Continue);
        assert!(!gate.triggered);
    }

    #[test]
    fn code_block_guard_exempts_edits_but_catches_verbatim_repeats() {
        let code_v1 = "```python\ndef solve(arr):\n    dp = [0] * len(arr)\n    for i, x in enumerate(arr):\n        dp[i] = x + 1\n    return dp[-1]\n```\n";
        let code_v2 = "```python\ndef solve(arr):\n    best = 0\n    prefix = 1\n    for val in arr:\n        best = max(best, val * prefix)\n        prefix += 2\n    return best\n```\n";
        let code_v3 = "```python\ndef solve(nums):\n    memo = {}\n    total = 0\n    while total < len(nums):\n        memo[total] = nums[total] ^ 7\n        total += 1\n    return sum(memo.values())\n```\n";
        assert!(is_code_block(code_v1));
        assert!(token_jaccard(code_v1, code_v2) < 0.85);
        assert!(token_jaccard(code_v2, code_v3) < 0.85);

        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.95; 10]);
        let mut gate_edit = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 40,
            history_window: 25,
            max_block_chars: 600,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.10, // force Stage-2 calls so we test code_draft_exempt directly
            stage1_revisit_min: 1,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            ..GateOptions::default()
        });
        assert_eq!(gate_edit.push_reasoning_with_verifier(code_v1, &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate_edit.push_reasoning_with_verifier(&format!("Wait, {code_v2}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate_edit.push_reasoning_with_verifier(&format!("Actually, {code_v3}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate_edit.push_reasoning_with_verifier("Hmm, end.", &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate_edit.verifier_hits, 0, "edited code blocks (jaccard < 0.85) must not accumulate hits");
        assert!(!gate_edit.triggered);

        // Verbatim repeated code blocks (jaccard >= 0.85) SHOULD accumulate hits and trigger HardEscape
        let verifier_rep = SeqVerifier::new(vec![0.95; 10]);
        let mut gate_rep = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 40,
            history_window: 25,
            max_block_chars: 600,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            verifier_hit_cooldown: 0,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            ..GateOptions::default()
        });
        let mut triggered = false;
        for prefix in ["", "Wait, ", "Actually, ", "Hmm, ", "Wait, ", "Actually, "] {
            let d = gate_rep.push_reasoning_with_verifier(&format!("{prefix}{code_v1}"), &embedder, Some(&verifier_rep));
            if matches!(d, GateDecision::HardEscape { .. }) {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "verbatim repeated code blocks (jaccard >= 0.85) must trigger HardEscape");
    }

    #[test]
    fn suppresses_hard_escape_before_min_blocks_before_hard() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.95; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 40,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            verifier_hit_window: 30,
            verifier_hit_cooldown: 0,
            min_blocks_before_hard: 8,
            early_hard_hits_blocks: 0,
            ..GateOptions::default()
        });
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        let mut early_hard = false;
        for _ in 0..7 {
            let d = gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
            if matches!(d, GateDecision::HardEscape { .. }) {
                early_hard = true;
            }
        }
        assert!(!early_hard, "must not HardEscape before block index 8");
        assert!(gate.verifier_hits >= 3, "hits should still accumulate during warm-up blocks");

        let mut fired_after = false;
        for _ in 0..5 {
            let d = gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier));
            if matches!(d, GateDecision::HardEscape { .. }) {
                fired_after = true;
                break;
            }
        }
        assert!(fired_after, "should HardEscape once index >= min_blocks_before_hard");
    }

    #[test]
    fn requires_four_hits_before_early_block_threshold() {
        let embedder = HeuristicEmbedder::new();
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        let mk_filler = |i: usize| -> String {
            let p = match i % 3 {
                0 => "Wait",
                1 => "Actually",
                _ => "Hmm",
            };
            format!("{p}, exploring distinct subcase {i} with unique variables alpha_{i}, beta_{i}, gamma_{i} and fresh derivation.\n")
        };

        // Even with min_blocks_before_hard=0, early_hard_hits_blocks=20 requires 4 hits before block 20
        let verifier = SeqVerifier::new(vec![0.40; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 40,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            verifier_hit_window: 10,
            verifier_hit_cooldown: 0,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 20,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });
        let _ = mk_filler;
        let mut got_4hit = None;
        let mut saw_3hits_no_escape = false;
        for _ in 0..10 {
            let d = gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
            if gate.verifier_hits == 3 && matches!(d, GateDecision::Continue) {
                saw_3hits_no_escape = true;
            }
            if matches!(d, GateDecision::HardEscape { .. }) {
                got_4hit = Some(d);
                break;
            }
        }
        assert!(gate.blocks.len() < 20, "should fire at 4th hit even before block 20, got {}", gate.blocks.len());
        assert!(saw_3hits_no_escape, "3 hits before block 20 must not trigger HardEscape");
        assert!(matches!(
            got_4hit,
            Some(GateDecision::HardEscape { reason: TriggerReason::VerifierLoop { hits: 4, safety_net: false, .. }, .. })
        ), "expected 4-hit HardEscape before block 20, got {got_4hit:?}");
    }

    #[test]
    fn new_num_ratio_behaves_accurately() {
        assert!((new_num_ratio("x2 = 10 and y = -3.14", "a_1 is 10 and -3.14 and 20!") - (1.0 / 3.0)).abs() < 1e-5);
        assert_eq!(new_num_ratio("no numbers", "still no numbers"), 0.0);
        assert_eq!(new_num_ratio("value 42", "value 42 again"), 0.0);
        assert!((token_jaccard("Wait, check X=10!", "check x 20") - (2.0 / 5.0)).abs() < 1e-5);
        assert_eq!(token_jaccard("...", "---"), 0.0);
    }

    #[test]
    fn collects_selective_hard_pairs_and_stamps_metadata() {
        let embedder = HeuristicEmbedder::new();
        // Call 1 (rev=2): 0.42 -> uncertain_band
        // Call 2 (rev=3): 0.05 -> skip or random_bg
        // Call 3 (rev=4): 0.65 -> intervention (soft_pivot)
        let verifier = SeqVerifier::new(vec![0.42, 0.05, 0.65]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            collect_hard_pairs: true,
            ..GateOptions::default()
        });
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier("Wait, end.", &embedder, Some(&verifier));

        let pairs = gate.take_hard_pairs_for_log("sid-42", "local/test", Some("completed_after_intervention"));
        assert!(pairs.iter().any(|p| p.collect_reason == "uncertain_band" && (p.p_loop - 0.42).abs() < 1e-5));
        assert!(pairs.iter().any(|p| p.collect_reason == "intervention" && p.action_taken == "soft_pivot"));
        for p in &pairs {
            assert_eq!(p.session_id, "sid-42");
            assert_eq!(p.model, "local/test");
            assert_eq!(p.implicit_feedback.as_deref(), Some("completed_after_intervention"));
            assert!(!p.timestamp.is_empty());
            assert!(p.matched_text.chars().count() <= 360);
            assert!(p.current_text.chars().count() <= 420);
        }
        // Drained after take
        assert!(gate.take_hard_pairs_for_log("sid-42", "local/test", None).is_empty());

        // Disabled by default: collects zero hard pairs
        let verifier_off = SeqVerifier::new(vec![0.42, 0.05, 0.65]);
        let mut gate_off = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 1,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            ..GateOptions::default()
        });
        gate_off.push_reasoning_with_verifier(base, &embedder, Some(&verifier_off));
        gate_off.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier_off));
        gate_off.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier_off));
        gate_off.push_reasoning_with_verifier(&format!("Hmm, {base}"), &embedder, Some(&verifier_off));
        gate_off.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier_off));
        gate_off.push_reasoning_with_verifier("Wait, end.", &embedder, Some(&verifier_off));
        assert!(gate_off.take_hard_pairs_for_log("sid-off", "local/test", None).is_empty());
    }

    #[test]
    fn incremental_marker_scan_matches_single_shot_streaming() {
        let text = "이 부분은 마커가 없는 매우 긴 사고 과정을 시뮬레이션하기 위해 작성된 한국어 및 영어 혼합 문장입니다. \
            We keep carefully exploring the problem space with intermediate numeric derivations 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 \
            and verifying each assumption step by step without triggering any discourse boundary yet. \
            Wait, let us check that assumption again carefully now.\n\
            잠깐, 여기는 한국어 경계 테스트 문장입니다. 마지막 문장입니다.\n";
        let opts = GateOptions {
            min_block_chars: 30,
            max_block_chars: 600,
            streak_trigger: 99,
            answer_convergence_trigger: 0,
            ..GateOptions::default()
        };
        let embedder = HeuristicEmbedder::new();
        let mut g_once = TwoStageGate::new(opts.clone());
        g_once.push_reasoning_with_verifier(text, &embedder, None);

        let mut g_char = TwoStageGate::new(opts);
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            g_char.push_reasoning_with_verifier(s, &embedder, None);
        }

        assert_eq!(g_char.finalize_blocks_for_log(), g_once.finalize_blocks_for_log());
        assert!(g_char.blocks.len() >= 2);
    }

    #[test]
    fn live_snapshot_and_hit_notices_reflect_effective_threshold() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.40, 0.45]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            early_hard_hits_blocks: 20,
            min_blocks_before_hard: 0,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let base = "I should double check the database connection pool timeout setting carefully before writing code.\n";
        gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
        let s0 = gate.live_snapshot(true);
        assert!(s0.active);
        assert_eq!(s0.blocks, 1);
        assert_eq!(s0.hits, 0);
        assert_eq!(s0.threshold, 4);

        gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier("Wait, end.", &embedder, Some(&verifier));
        let notices = gate.take_live_hit_notices();
        assert!(!notices.is_empty());
        assert!(notices[0].contains("[sophia-gate: hit 1/4 b"));
        assert!(gate.take_live_hit_notices().is_empty());
        let s1 = gate.live_snapshot(true);
        assert!(s1.hits >= 1);
        assert_eq!(s1.threshold, 4);
        assert!(s1.last_prob.is_some());
    }

    #[test]
    fn live_snapshot_stamps_hit_and_hard_escape_times_separately() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.40, 0.45]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.25,
            verifier_hard_hits: 3,
            early_hard_hits_blocks: 20,
            min_blocks_before_hard: 0,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let before = now_unix_secs();
        // No hit and no escape yet: both event stamps must stay absent so the
        // statusline shows no time rather than a per-block timestamp.
        let s0 = gate.live_snapshot(true);
        assert_eq!(s0.last_hit_at, None);
        assert_eq!(s0.last_hard_escape_at, None);

        let base = "I should double check the database connection pool timeout setting carefully before writing code.\n";
        gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));

        // Warm-up blocks only: still no hit, so no stamp yet.
        let s_warm = gate.live_snapshot(true);
        assert_eq!(s_warm.hits, 0);
        assert_eq!(s_warm.last_hit_at, None);

        gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier("Wait, end.", &embedder, Some(&verifier));
        gate.take_live_hit_notices();

        // A hit has now been recorded; the stamp must reflect that moment, not
        // the later snapshot time.
        let s1 = gate.live_snapshot(true);
        let hit_at = s1.last_hit_at.expect("a hit was recorded, last_hit_at must be set");
        assert!(hit_at >= before, "hit stamp must not predate the run");
        assert!(s1.updated_at >= hit_at);

        // Keep scoring blocks: `updated_at` moves on every state change but the
        // hit stamp must not.
        gate.push_reasoning_with_verifier(&format!("Actually, {base}"), &embedder, Some(&verifier));
        gate.push_reasoning_with_verifier("Wait, end.", &embedder, Some(&verifier));
        gate.take_live_hit_notices();
        let s2 = gate.live_snapshot(true);
        assert_eq!(s2.last_hit_at, Some(hit_at), "hit stamp must not move on unrelated block scoring");
        assert!(s2.updated_at >= s1.updated_at);

        // Drive it to a hard escape and confirm the escape gets its own stamp.
        for i in 0..8 {
            gate.push_reasoning_with_verifier(
                &format!("Hmm, revisiting the connection pool timeout once more, step {i}."),
                &embedder,
                Some(&verifier),
            );
            gate.take_live_hit_notices();
        }
        let s3 = gate.live_snapshot(true);
        if gate.triggered {
            let esc = s3.last_hard_escape_at.expect("hard escape must stamp its own time");
            assert!(esc >= before);
            assert_eq!(s3.last_hit_at, Some(hit_at), "hard escape must not overwrite the hit stamp");
        } else {
            // Verifier path did not escalate here; the stamp stays absent.
            assert_eq!(s3.last_hard_escape_at, None);
        }
    }

    #[test]
    fn supports_korean_token_jaccard() {
        let a = "데이터베이스 커넥션 풀 설정을 확인하고 마이그레이션 스크립트를 점검하자";
        let b = "데이터베이스 커넥션 풀 설정을 다시 확인하고 타임아웃을 점검하자";
        let c = "프론트엔드 상태표시줄 색상을 초록색에서 노란색으로 바꾸는 패치";
        assert!((token_jaccard(a, a) - 1.0).abs() < 1e-6);
        assert!(token_jaccard(a, b) > 0.3, "similar Korean sentences should have non-zero Jaccard");
        assert!(token_jaccard(a, b) > token_jaccard(a, c));
        assert!((token_jaccard("Check foo_123 bar", "check foo_123 baz") - 0.6).abs() < 1e-6);
    }

    #[test]
    fn short_marker_stubs_merge_without_stalling_to_max_block_chars() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            ..GateOptions::default()
        });
        let text = "hmm.\nActually, I think I'm misremembering.\nLet me look it up. I should use WebFetch or just be careful.\nActually — I recall now. Lagarias's criterion is RH <=> sigma(n) <= H_n + e^{H_n}.\nLet me check.\n";
        let chars: Vec<char> = text.chars().collect();
        let mut first_emit_total_chars = None;
        for chunk in chars.chunks(5) {
            let delta: String = chunk.iter().collect();
            if gate.push_delta_needs_eval(&delta) {
                gate.drain_pending_blocks(&embedder, None);
                if first_emit_total_chars.is_none() && !gate.blocks.is_empty() {
                    first_emit_total_chars = Some(gate.accumulated_chars);
                }
            }
        }
        let emitted_at = first_emit_total_chars.expect("expected first block to emit before max_block_chars");
        assert!(
            emitted_at < 200,
            "first block should emit promptly upon valid marker (<200 chars), emitted at {emitted_at}"
        );
        assert!(!gate.blocks.is_empty());
        for b in &gate.blocks {
            let n = b.trim().chars().count();
            assert!(n >= 60, "expected emitted block >= 60 chars, got {n}: {b:?}");
            assert_ne!(b.trim(), "hmm.");
            assert_ne!(b.trim(), "Let me check.");
        }
    }

    #[test]
    fn short_marker_chain_over_max_block_chars_never_flushes_tiny_stubs() {
        let embedder = HeuristicEmbedder::new();
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            ..GateOptions::default()
        });
        let text = concat!(
            "hmm.\nLet me recheck.\nLet me check.\n",
            "Actually, we can analyze the sum of divisors function sigma(n) and compare it against H_n + exp(H_n) * ln(H_n) carefully for composite integers. ",
            "For n=12, sigma(12) = 1+2+3+4+6+12 = 28 while H_12 is roughly 3.1032, so checking the logarithmic term resolves the apparent violation completely. ",
            "Let me verify n=6: sigma(6) = 12, H_6 = 2.45, exp(2.45) = 11.588, and ln(2.45) = 0.896 so the bound is comfortably above 12. ",
            "Wait, let me also check n=1, n=2, and n=3 just to make sure every small case holds without missing any subtle boundary condition.\n",
            "Hmm, everything checks out for the small composite numbers we tested so far and we can now summarize the exact Lagarias criterion clearly.\n",
        );
        assert!(text.chars().count() > 600);
        gate.push_reasoning_with_verifier(text, &embedder, None);
        assert!(!gate.blocks.is_empty());
        for b in &gate.blocks {
            let n = b.trim().chars().count();
            assert!(n >= 60, "expected emitted block >= 60 chars, got {n}: {b:?}");
        }
    }

    #[test]
    fn action_paralysis_loop_reaches_verifier_and_escapes() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.92; 10]);
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            history_window: 25,
            stage1_sim_threshold: 0.82,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.20,
            verifier_hard_hits: 3,
            verifier_hit_cooldown: 0,
            early_hard_hits_blocks: 0,
            min_blocks_before_hard: 0,
            max_pivots: 0,
            answer_convergence_trigger: 0,
            ..GateOptions::default()
        });
        let chunk = "Let me write.\nProducing.\nWriting.\nGo.\nLet me write.\nNow.\nOK.\n\n";
        assert!((60..105).contains(&chunk.trim().chars().count()));
        let mut escaped = false;
        for _ in 0..8 {
            let d = gate.push_reasoning_with_verifier(chunk, &embedder, Some(&verifier));
            if matches!(
                d,
                GateDecision::HardEscape {
                    reason: TriggerReason::VerifierLoop { hits: 3, .. },
                    ..
                }
            ) {
                escaped = true;
                break;
            }
        }
        assert!(escaped, "expected action-paralysis loop to reach verifier and trigger HardEscape");
    }

    #[test]
    fn reasoning_for_hard_escape_rolls_back_to_first_verifier_hit() {
        let embedder = HeuristicEmbedder::new();
        // Hits on verifier calls 1, 2, 3 -> HardEscape at 3rd hit; rollback must cut at 1st hit block.
        let verifier = SeqVerifier::new(vec![0.90; 10]);
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            history_window: 25,
            stage1_sim_threshold: 0.82,
            stage1_revisit_min: 2,
            verifier_hit_threshold: 0.20,
            verifier_hard_hits: 3,
            verifier_hit_cooldown: 0,
            early_hard_hits_blocks: 0,
            min_blocks_before_hard: 0,
            max_pivots: 0,
            answer_convergence_trigger: 0,
            ..GateOptions::default()
        });
        let intro = "초기 정상 추론 블록입니다. Lagarias 조건을 먼저 정리하고 n=12 사례를 계산해 봅시다.\n";
        let loop_blk = "Actually, let me reconsider: maybe sigma(n) <= H_n + e^{H_n} fails at n=12 again and again.\n";
        let _ = gate.push_reasoning_with_verifier(intro, &embedder, Some(&verifier));
        let mut escape_reason = None;
        for _ in 0..8 {
            if let GateDecision::HardEscape { reason, .. } =
                gate.push_reasoning_with_verifier(loop_blk, &embedder, Some(&verifier))
            {
                escape_reason = Some(reason);
                break;
            }
        }
        let reason = escape_reason.expect("expected HardEscape");
        let kept = gate.reasoning_for_hard_escape(&reason);
        assert!(kept.starts_with(intro));
        assert!(kept.len() < gate.accumulated_reasoning.len());
        let first_hit_idx = *gate.verifier_hit_indices.front().expect("first hit recorded");
        let expected_chars = gate.block_details[first_hit_idx].char_offset;
        assert_eq!(kept.chars().count(), expected_chars);
        // Full accumulated_reasoning stays untouched for logging.
        assert!(gate.accumulated_reasoning.len() > kept.len());

        // AnswerConvergence must NOT roll back.
        let conv = TriggerReason::AnswerConvergence {
            answer: "42".to_string(),
            streak: 3,
            trigger_marker: None,
        };
        assert_eq!(gate.reasoning_for_hard_escape(&conv), gate.accumulated_reasoning.as_str());
    }

    #[test]
    fn verbatim_loop_guard_catches_prose_loops_and_never_flags_code_or_tools() {
        // 1. Exact [2, -3] SMT prose loop must trigger on cycle 2
        let smt_cycle = concat!(
            "But then the clause is [2, -3]. Both unassigned. The unit propagation doesn't propagate.\n\n",
            "The issue: the clause is binary. After the backjump, both literals are unassigned. The clause is not unit.\n\n",
            "The fix: the conflict analysis should learn a clause that's unit after the backjump. ",
            "The standard 1-UIP: the learned clause has the UIP and the literals at or below the UIP's level.\n\n",
        );
        let mut g = VerbatimLoopGuard::new();
        assert!(!g.push_content(smt_cycle), "single occurrence must not trigger");
        assert!(g.push_content(smt_cycle), "second verbatim cycle must trigger");

        // 2. Short 3x consecutive prose loop triggers
        let short_p = "Checking the exact same binary clause [2, -3] again without changing anything. ";
        let mut g2 = VerbatimLoopGuard::new();
        assert!(!g2.push_content(short_p));
        assert!(!g2.push_content(short_p));
        assert!(g2.push_content(short_p));

        // 3. Repeated fenced code blocks (including split fence chunks) NEVER trigger
        let code_body = concat!(
            "def solve_unit_prop(clauses, trail, level):\n",
            "    while True:\n",
            "        changed = False\n",
            "        for c in clauses:\n",
            "            if len(c) == 1:\n",
            "                changed = True\n",
            "        if not changed:\n",
            "            return True\n",
        );
        let mut g3 = VerbatimLoopGuard::new();
        assert!(!g3.push_content("``"));
        assert!(!g3.push_content("`python\n"));
        assert!(!g3.push_content(code_body));
        assert!(!g3.push_content(code_body));
        assert!(!g3.push_content("```\n"));

        // 4. Un-fenced indented code & tool markup NEVER trigger
        let mut g4 = VerbatimLoopGuard::new();
        assert!(!g4.push_content(code_body));
        assert!(!g4.push_content(code_body));

        let tool_like = concat!(
            "<function=Write>\n",
            "<parameter=content>\n",
            "same long tool parameter payload repeated over and over again for testing zero false positives on tool calls.\n",
            "same long tool parameter payload repeated over and over again for testing zero false positives on tool calls.\n",
            "same long tool parameter payload repeated over and over again for testing zero false positives on tool calls.\n",
            "</function>\n",
        );
        let mut g5 = VerbatimLoopGuard::new();
        assert!(!g5.push_content(tool_like));
        assert!(!g5.push_content(tool_like));

        // 5. Reset clears state cleanly after a ToolCall
        g.reset();
        assert!(!g.push_content(smt_cycle));
    }

    fn count_fence_lines(text: &str) -> usize {
        text.lines()
            .filter(|l| l.trim_start().starts_with("```"))
            .count()
    }

    fn make_gate_with_blocks(
        blocks: &[&str],
        hit_indices: &[usize],
        matched: &[(usize, usize)],
    ) -> TwoStageGate {
        let mut gate = TwoStageGate::new(GateOptions {
            history_window: 25,
            ..GateOptions::default()
        });
        let mut full = String::new();
        for (idx, text) in blocks.iter().enumerate() {
            let char_offset = full.chars().count();
            full.push_str(text);
            let matched_block = matched
                .iter()
                .find(|&&(b, _)| b == idx)
                .map(|&(_, m)| m);
            gate.block_details.push(BlockMeta {
                index: idx,
                char_offset,
                split_marker: None,
                max_similarity: None,
                matched_block,
                extracted_answer: None,
                verifier_prob: None,
                text: (*text).to_string(),
            });
            gate.blocks.push((*text).to_string());
        }
        gate.accumulated_chars = full.chars().count();
        gate.accumulated_reasoning = full;
        gate.verifier_hit_indices = hit_indices.iter().copied().collect();
        gate.verifier_hits = gate.verifier_hit_indices.len();
        gate
    }

    #[test]
    fn reasoning_for_hard_escape_preserves_new_multiline_code_draft_and_cuts_at_next_hit() {
        let blocks = [
            "Initial plan: implement an exact solver for the Lagarias inequality.\n",
            "Actually, let me double-check the divisor bound again before coding.\n",
            "```python\ndef divisor_sum(n: int) -> int:\n    total = 0\n",
            "    for d in range(1, int(n ** 0.5) + 1):\n        if n % d == 0:\n            total += d\n",
            "    return total\n```\n",
            "Wait, maybe I should re-verify n=12 and the harmonic sum bound again.\n",
            "Wait, maybe I should re-verify n=12 and the harmonic sum bound again.\n",
        ];
        // Hit at b1 (first_hit), intermediate hit at b3 (inside open fence), trailing hit at b5.
        let gate = make_gate_with_blocks(&blocks, &[1, 3, 5], &[(5, 1)]);
        let reason = TriggerReason::VerifierLoop {
            verifier_prob: 0.91,
            similarity: 0.88,
            revisit: 3,
            matched_block: 1,
            hits: 3,
            safety_net: false,
            trigger_marker: None,
        };
        let kept = gate.reasoning_for_hard_escape(&reason);
        assert!(kept.contains("def divisor_sum(n: int) -> int:"));
        assert!(kept.contains("return total\n```\n"));
        assert!(!kept.contains("re-verify n=12"));
        assert_eq!(count_fence_lines(kept), 2);
        assert_eq!(kept.chars().count(), gate.block_details[5].char_offset);
    }

    #[test]
    fn reasoning_for_hard_escape_does_not_preserve_verbatim_code_copy_loop() {
        let repeated_code = "```python\ndef compute_sigma(n: int) -> int:\n    return sum(d for d in range(1, n + 1) if n % d == 0)\n```\n";
        let blocks = [
            "Initial analysis of the sum-of-divisors function and harmonic numbers.\n",
            repeated_code,
            "Actually, let me reconsider whether this helper is correct.\n",
            repeated_code,
            "Actually, let me reconsider whether this helper is correct again.\n",
        ];
        // Verbatim code repeat at b3 matches b1 (jac=1.0 >= 0.85); must roll back to first_hit b2.
        let gate = make_gate_with_blocks(&blocks, &[2, 3, 4], &[(3, 1), (4, 2)]);
        let reason = TriggerReason::VerifierLoop {
            verifier_prob: 0.92,
            similarity: 0.95,
            revisit: 3,
            matched_block: 1,
            hits: 3,
            safety_net: false,
            trigger_marker: None,
        };
        let kept = gate.reasoning_for_hard_escape(&reason);
        assert_eq!(kept.chars().count(), gate.block_details[2].char_offset);
        assert!(kept.contains("Initial analysis"));
        assert!(!kept.contains("reconsider whether this helper"));
        assert_eq!(count_fence_lines(kept), 2);
    }

    #[test]
    fn reasoning_for_hard_escape_never_cuts_inside_unclosed_fence() {
        let blocks = [
            "Initial reasoning before trying helper implementations.\n",
            "Actually, let me check the boundary condition again.\n",
            "```python\ndef helper(a: int, b: int) -> int:\n    return a + b\n```\n",
            "```python\ndef unfinished_solver(clauses, trail):\n",
            "    for clause in clauses:\n        if len(clause) == 1:\n            pass\n",
            "    return trail\n",
        ];
        // Valid closed code at b2; next hit at b4 sits inside the unclosed fence opened at b3.
        let gate = make_gate_with_blocks(&blocks, &[1, 4], &[(4, 1)]);
        let reason = TriggerReason::VerifierLoop {
            verifier_prob: 0.90,
            similarity: 0.86,
            revisit: 2,
            matched_block: 1,
            hits: 2,
            safety_net: false,
            trigger_marker: None,
        };
        let kept = gate.reasoning_for_hard_escape(&reason);
        assert!(kept.contains("def helper(a: int, b: int) -> int:"));
        assert!(!kept.contains("unfinished_solver"));
        assert_eq!(count_fence_lines(kept) % 2, 0);
        assert_eq!(kept.chars().count(), gate.block_details[3].char_offset);

        // Also check when there is NO valid closed code block and first_hit itself is inside an unclosed fence.
        let unclosed_blocks = [
            "Initial setup before drafting the function.\n",
            "```python\ndef draft_loop(x):\n",
            "    return x + 1\n",
            "    # repeating draft logic\n",
        ];
        let gate2 = make_gate_with_blocks(&unclosed_blocks, &[2, 3], &[(3, 2)]);
        let kept2 = gate2.reasoning_for_hard_escape(&reason);
        assert_eq!(kept2.chars().count(), gate2.block_details[1].char_offset);
        assert!(!kept2.contains("draft_loop"));
        assert_eq!(count_fence_lines(kept2) % 2, 0);
    }

    #[test]
    fn verifier_hit_cooldown_absorbs_burst_and_requires_spaced_hits() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.65; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99, // disable streak safetynet so only hit counting triggers
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            safetynet_revisit: 0,
            safetynet_streak: 0,
            ..GateOptions::default()
        });
        assert_eq!(gate.opts.stage1_lookback_window, 100);
        assert!((gate.opts.stage1_sim_threshold - 0.80).abs() < 1e-6);
        assert!((gate.opts.verifier_hit_threshold - 0.60).abs() < 1e-6);
        assert!((gate.opts.safetynet_min_prob - 0.45).abs() < 1e-6);
        assert_eq!(gate.opts.verifier_hit_cooldown, 1);
        assert_eq!(gate.opts.safetynet_revisit, 0);
        assert_eq!(gate.opts.safetynet_streak, 0);
        assert_eq!(gate.opts.verifier_hit_window, 20);
        assert!((gate.opts.verifier_hit_bucket_sim - 0.0).abs() < 1e-6);
        assert_eq!(gate.opts.early_hard_hits_blocks, 0);

        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        // Warm up block 0 and block 1 (rev=0, rev=1), then score blocks 2..7.
        // Expected counted hits with C=1: b2 (1/3), b4 (2/3), b6 (3/3 -> HardEscape).
        // Burst blocks b3 and b5 must be absorbed by cooldown.
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        let mut escaped_at = None;
        for step in 0..12 {
            let d = gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
            if step == 3 {
                // Finalized b2 (hit #1) and b3 (cooldown); still 1 hit
                assert_eq!(gate.verifier_hits, 1, "b3 must be absorbed by C=1 cooldown");
            }
            if let GateDecision::HardEscape {
                reason: TriggerReason::VerifierLoop { hits, safety_net, .. },
                ..
            } = d
            {
                assert_eq!(hits, 3);
                assert!(!safety_net);
                escaped_at = Some(gate.blocks.len().saturating_sub(1));
                break;
            }
        }
        assert_eq!(
            gate.verifier_hit_indices.iter().copied().collect::<Vec<_>>(),
            vec![2, 4, 6],
            "cooldown=1 must space hits at b2, b4, b6"
        );
        assert_eq!(escaped_at, Some(6));
    }

    #[test]
    fn verifier_hit_window_resets_all_hits_after_quiet_gap_from_last_hit() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.65; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_window: 9,
            verifier_hit_cooldown: 3,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        let fillers = [
            "Wait, analyzing graph connectivity via BFS components and checking isolated vertices independently.\n",
            "Actually, deriving dynamic programming transition equations over prefix sums modulo prime constants carefully.\n",
            "Hmm, tracing matrix multiplication dimensions and verifying boundary indices along rows and columns.\n",
            "Wait, evaluating binary search monotonic predicate on edge weights for minimum spanning tree constraints.\n",
            "Actually, inspecting heap eviction order and memory footprint estimates under worst case input bounds.\n",
            "Hmm, checking hash map collision behavior and integer overflow risks for large coordinate values.\n",
            "Wait, verifying topological sort indegree updates when removing leaf nodes from the functional graph.\n",
            "Actually, computing inclusion exclusion counts over prime factorizations with sieve precomputation tables.\n",
            "Hmm, checking segment tree lazy propagation ordering across overlapping range updates carefully.\n",
            "Wait, verifying bipartite matching augmenting paths inside the alternating BFS queue.\n",
        ];

        // Hit 1 at b2, cooldown b3..b5, Hit 2 at b6 (so front=2, back=6, hits=2).
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        for _ in 0..7 {
            assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.verifier_hit_indices.iter().copied().collect::<Vec<_>>(), vec![2, 6]);
        assert_eq!(gate.verifier_hits, 2);

        // Next 9 pushes finalize b7 (in cooldown) through b15: 15 - last_hit(6) == 9 (<= W=9), so hits stay intact.
        for f in &fillers[..9] {
            assert_eq!(gate.push_reasoning_with_verifier(f, &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.verifier_hits, 2, "quiet gap == 9 (<= W=9) from last hit must keep both hits");

        // Next push finalizes b16: 16 - last_hit(6) == 10 > 9 -> clears ALL hits at once!
        assert_eq!(gate.push_reasoning_with_verifier(fillers[9], &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hits, 0, "quiet gap > 9 from last hit must clear all hits");
        assert!(gate.verifier_hit_indices.is_empty());

        // Subsequent loop block (b18) should restart at hit 1/3 (NOT 2/3 or 3/3).
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier("Hmm, end.", &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hits, 1, "first hit after full reset must count as 1/3");
        assert!(!gate.triggered);
    }

    #[test]
    fn verifier_context_buckets_isolate_unrelated_hits_and_merge_same_context() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.65; 30]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            verifier_hit_bucket_sim: 0.55,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let topic_a = "Database connection pool timeout configuration retries exhausted waiting postgresql socket acquisition.\n";
        let topic_b = "Fourier spectral decomposition eigenvalue matrix hermitian orthogonal basis transformation theorem.\n";
        let topic_c = "Frontend stylesheet flexbox padding viewport typography color gradient animation transition layout.\n";

        let ea = embedder.embed(topic_a).unwrap();
        let eb = embedder.embed(topic_b).unwrap();
        let ec = embedder.embed(topic_c).unwrap();
        assert!(cosine_similarity(&ea, &eb) < 0.50);
        assert!(cosine_similarity(&ea, &ec) < 0.50);
        assert!(cosine_similarity(&eb, &ec) < 0.50);

        // Push topic_a 3x -> finalizes 2x, plus topic_b 3x -> 1 hit in A, 1 hit in B.
        // Every push starts with a discourse marker so each block boundary flushes cleanly.
        let mut topic_a_hits: Vec<usize> = Vec::new();
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Pushing topic_b finalizes b2 (3rd topic_a block, rev=2 -> hit #1 in bucket A).
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_b}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hit_buckets.len(), 1);
        topic_a_hits.push(gate.verifier_hit_buckets[0].indices[0]);

        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {topic_b}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {topic_b}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_c}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hit_buckets.len(), 2);

        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {topic_c}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {topic_c}"), &embedder, Some(&verifier)), GateDecision::Continue);
        // Pushing topic_a finalizes b8 (3rd topic_c block, cooldown in C) -> 3 distinct buckets.
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hit_buckets.len(), 3, "three unrelated topics must live in separate buckets");
        assert_eq!(gate.verifier_hits, 1, "unrelated hits across topics must not sum");
        assert!(!gate.triggered);

        // Finalize topic_a again (b9, past C=3 and within W=20) -> bucket A hits 2/3.
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        topic_a_hits.push(gate.verifier_hit_buckets[0].indices[1]);
        assert_eq!(gate.verifier_hits, 2);
        assert!(!gate.triggered);

        // 3 cooldown/spacer blocks then one more topic_a hit -> bucket A reaches 3/3.
        let spacers = [
            "Wait, inspecting compiler borrow checker lifetime elision rules on slice references.\n",
            "Actually, auditing authentication bearer signature expiry timestamps across gateway nodes.\n",
            "Hmm, profiling garbage collector pause latency spikes during batch serialization workloads.\n",
        ];
        for s in &spacers {
            assert_eq!(gate.push_reasoning_with_verifier(s, &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Hmm, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        let esc = gate.push_reasoning_with_verifier("Wait, done.", &embedder, Some(&verifier));
        match esc {
            GateDecision::HardEscape {
                reason: TriggerReason::VerifierLoop { hits, safety_net, .. },
                ..
            } => {
                assert_eq!(hits, 3);
                assert!(!safety_net);
            }
            other => panic!("expected HardEscape from topic_a bucket reaching 3 hits, got {other:?}"),
        }
        let final_indices: Vec<usize> = gate.verifier_hit_indices.iter().copied().collect();
        assert_eq!(final_indices.len(), 3);
        assert_eq!(&final_indices[..2], &topic_a_hits[..]);
        assert!(final_indices[2] > final_indices[1] + 3);
    }

    #[test]
    fn verifier_context_buckets_expire_independently_after_window_20() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.65; 30]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 1, // allow single revisit to open bucket cleanly in test
            verifier_hit_cooldown: 3,
            verifier_hit_bucket_sim: 0.55,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let topic_a = "Database connection pool timeout configuration retries exhausted waiting postgresql socket acquisition.\n";
        let topic_b = "Fourier spectral decomposition eigenvalue matrix hermitian orthogonal basis transformation theorem.\n";

        // Build 2 hits in topic_a (b2 and b6, spaced by C=3), then record 1 hit in topic_b later.
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        for _ in 0..7 {
            assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_a}"), &embedder, Some(&verifier)), GateDecision::Continue);
        }
        // Push topic_b (with marker) to finalize the 7th topic_a block (cooldown); bucket A has hits [2, 6].
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_b}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hit_buckets.len(), 1);
        assert_eq!(gate.verifier_hit_buckets[0].indices.len(), 2);
        let topic_a_last = *gate.verifier_hit_buckets[0].indices.last().unwrap();

        // Feed distinct filler blocks to advance past topic_a's quiet window later,
        // inserting topic_b hit mid-way so topic_a expires while topic_b survives.
        let make_filler = |k: usize| -> String {
            let p = match k % 3 {
                0 => "Wait",
                1 => "Actually",
                _ => "Hmm",
            };
            format!("{p}, exploring independent module_{k} subsystem with unique symbol_{k} metric_{k} artifact_{k} verification.\n")
        };

        for k in 0..10 {
            assert_eq!(gate.push_reasoning_with_verifier(&make_filler(k), &embedder, Some(&verifier)), GateDecision::Continue);
        }
        // Revisit topic_b (creates topic_b bucket cleanly after gap from topic_a)
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {topic_b}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&make_filler(10), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.verifier_hit_buckets.len(), 2);
        let topic_b_hit = gate.verifier_hit_buckets[1].indices[0];
        assert!(topic_b_hit > topic_a_last);

        // Advance until index - topic_a_last > 20 while index - topic_b_hit <= 20
        for k in 11..20 {
            assert_eq!(gate.push_reasoning_with_verifier(&make_filler(k), &embedder, Some(&verifier)), GateDecision::Continue);
        }
        let last_idx = gate.blocks.len() - 1;
        assert!(last_idx - topic_a_last > 20, "topic_a gap must exceed W=20 (got {})", last_idx - topic_a_last);
        assert!(last_idx - topic_b_hit <= 20, "topic_b gap must stay <= W=20 (got {})", last_idx - topic_b_hit);

        assert_eq!(gate.verifier_hit_buckets.len(), 1, "expired topic_a bucket must be pruned");
        assert_eq!(gate.verifier_hits, 1, "surviving topic_b bucket must remain with 1 hit");
        assert_eq!(gate.verifier_hit_indices.iter().copied().collect::<Vec<_>>(), vec![topic_b_hit]);
        assert!(!gate.triggered);
    }

    #[test]
    fn stage1_long_lookback_detects_cycle_beyond_w25_while_keeping_rev82_calibrated() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.65; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            sim_threshold: 0.99,
            min_block_chars: 60,
            history_window: 25,
            stage1_lookback_window: 100,
            stage1_sim_threshold: 0.80,
            stage1_revisit_min: 2,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            safetynet_revisit: 99,
            safetynet_streak: 99,
            ..GateOptions::default()
        });

        let target = "Database connection pool timeout configuration retries exhausted waiting postgresql socket acquisition.\n";
        let make_filler = |k: usize| -> String {
            let p = match k % 3 {
                0 => "Wait",
                1 => "Actually",
                _ => "Hmm",
            };
            format!("{p}, exploring independent module_{k} subsystem with unique symbol_{k} metric_{k} artifact_{k} verification.\n")
        };

        // Place target twice at b0 and b1, then insert 30 unrelated filler blocks (> history_window=25, < lookback=100).
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Wait, {target}"), &embedder, Some(&verifier)), GateDecision::Continue);
        assert_eq!(gate.push_reasoning_with_verifier(&format!("Actually, {target}"), &embedder, Some(&verifier)), GateDecision::Continue);
        for k in 0..30 {
            assert_eq!(gate.push_reasoning_with_verifier(&make_filler(k), &embedder, Some(&verifier)), GateDecision::Continue);
        }
        assert_eq!(gate.verifier_hits, 0, "unrelated fillers must not produce hits");
        assert!(gate.recent_hit82.len() <= 25, "rev82_w25 buffer must remain bounded by history_window=25");
        assert_eq!(gate.recent_hit82.iter().filter(|&&h| h).count(), 0, "calibrated rev82_w25 must have expired");
        assert!(gate.recent_hit_look.iter().filter(|&&h| h).count() >= 1, "long lookback must retain earlier target revisit");

        // Re-emitting target >25 blocks later (inside lookback=100) must now invoke Stage 2 and trigger HardEscape after 3 spaced hits (C=2).
        let mut escaped = false;
        let mut hit_count_seen = 0;
        for step in 0..10 {
            let d = gate.push_reasoning_with_verifier(&format!("Hmm, {target}"), &embedder, Some(&verifier));
            hit_count_seen = hit_count_seen.max(gate.verifier_hits);
            if step == 0 {
                assert!(gate.recent_hit82.len() <= 25);
            }
            if matches!(
                d,
                GateDecision::HardEscape {
                    reason: TriggerReason::VerifierLoop { hits: 3, safety_net: false, .. },
                    ..
                }
            ) {
                escaped = true;
                break;
            }
        }
        assert!(escaped, "long-cycle repeat inside lookback=100 must trigger HardEscape (max hits={hit_count_seen})");
    }

    #[test]
    fn verifier_safetynet_disabled_when_zero() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.40; 25]);
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            safetynet_min_prob: 0.35,
            ..GateOptions::default()
        });
        assert_eq!(gate.opts.safetynet_revisit, 0);
        assert_eq!(gate.opts.safetynet_streak, 0);
        assert_eq!(gate.opts.answer_convergence_trigger, 0);
        assert!((gate.opts.verifier_hit_threshold - 0.60).abs() < 1e-6);
        assert!((gate.opts.novelty_guard_ntr - 0.60).abs() < 1e-6);
        assert!((gate.opts.macro_zlib_threshold - 0.46).abs() < 1e-6);
        assert_eq!(gate.opts.macro_zlib_consec, 2);

        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
        assert_eq!(gate.push_reasoning_with_verifier(base, &embedder, Some(&verifier)), GateDecision::Continue);
        for _ in 0..14 {
            let d = gate.push_reasoning_with_verifier(&format!("Wait, {base}"), &embedder, Some(&verifier));
            assert_eq!(d, GateDecision::Continue, "disabled safetynet must not fire when p=0.40 >= safetynet_min_prob=0.35 and < hit_th=0.60");
        }
        assert!(gate.same_state_streak >= 4, "streak must exceed legacy safetynet threshold");
        assert!(gate.verifier_hits == 0, "p=0.40 < 0.60 must not record cumulative hits");
        assert!(!gate.triggered);
    }

    struct FixedSimEmbedder {
        vec_map: std::collections::HashMap<String, Vec<f32>>,
    }

    impl Embedder for FixedSimEmbedder {
        fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
            for (k, v) in &self.vec_map {
                if text.contains(k) {
                    return Ok(v.clone());
                }
            }
            Ok(vec![1.0, 0.0])
        }
    }

    #[test]
    fn novelty_guard_exempts_fuzzy_high_novelty_but_not_verbatim() {
        // cos([1,0,0,0], [0.85, s, 0, 0]) == 0.85 (< 0.92, >= 0.80)
        // pairwise cos among orthogonal fuzzy vectors == 0.85^2 == 0.7225 (< 0.80)
        // cos([1,0,0,0], [0.96, v, 0, 0]) == 0.96 (>= 0.94 verbatim)
        let mut vec_map = std::collections::HashMap::new();
        let fuzzy_y = (1.0_f32 - 0.85_f32 * 0.85_f32).sqrt();
        let verb_y = (1.0_f32 - 0.96_f32 * 0.96_f32).sqrt();
        vec_map.insert("FUZZY_1".to_string(), vec![0.85, fuzzy_y, 0.0, 0.0]);
        vec_map.insert("FUZZY_2".to_string(), vec![0.85, 0.0, fuzzy_y, 0.0]);
        vec_map.insert("FUZZY_3".to_string(), vec![0.85, 0.0, 0.0, fuzzy_y]);
        vec_map.insert("FUZZY_4".to_string(), vec![0.85, -fuzzy_y, 0.0, 0.0]);
        vec_map.insert("VERB_TAG".to_string(), vec![0.96, verb_y, 0.0, 0.0]);
        let embedder = FixedSimEmbedder { vec_map };

        struct Dim4DefaultEmbedder {
            inner: FixedSimEmbedder,
        }
        impl Embedder for Dim4DefaultEmbedder {
            fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
                for (k, v) in &self.inner.vec_map {
                    if text.contains(k) {
                        return Ok(v.clone());
                    }
                }
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
        }
        let embedder = Dim4DefaultEmbedder { inner: embedder };

        // 1) Fuzzy blocks with high novel content tokens must be exempted by Novelty Guard.
        let verifier = SeqVerifier::new(vec![0.80; 20]);
        let mut gate = TwoStageGate::new(GateOptions {
            min_block_chars: 40,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            verifier_hit_cooldown: 0,
            novelty_guard_ntr: 0.60,
            novelty_guard_sim: 0.92,
            ..GateOptions::default()
        });
        let base_block = "Wait, analyzing alpha beta gamma delta epsilon zeta theta lambda sigma omega baseline theorem.\n";
        assert_eq!(gate.push_reasoning_with_verifier(base_block, &embedder, Some(&verifier)), GateDecision::Continue);
        let fuzzy_blocks = [
            "Actually, FUZZY_1 investigating neutrino quark boson lepton hadron proton neutron collider data.\n",
            "Hmm, FUZZY_2 evaluating compiler register allocator graph coloring instruction scheduling latency.\n",
            "Wait, FUZZY_3 reviewing database vacuum freeze horizon wal checkpoint replication archive policy.\n",
            "Actually, FUZZY_4 computing eigenvalue decomposition singular vector orthogonal projection norm.\n",
            "Hmm, trailing sentinel block to flush the fourth fuzzy block through drain_pending_blocks now.\n",
        ];
        for b in fuzzy_blocks {
            assert_eq!(
                gate.push_reasoning_with_verifier(b, &embedder, Some(&verifier)),
                GateDecision::Continue,
                "fuzzy high-novelty block must not trigger HardEscape"
            );
        }
        assert_eq!(gate.verifier_hits, 0, "fuzzy high-novelty blocks must be exempted from hit count");

        // Verify novel_token_ratio helper directly (Korean + English + stopwords).
        let ntr_hi = novel_token_ratio(&["alpha beta gamma"], "Wait, the delta epsilon zeta alpha.");
        assert!((ntr_hi - 0.75).abs() < 1e-4, "expected 3/4 novel tokens, got {ntr_hi}");
        let ntr_lo = novel_token_ratio(&["검증 루프 반복"], "Wait, check 검증 루프 반복.");
        assert_eq!(ntr_lo, 0.0);

        // 2) Verbatim blocks (sim >= 0.94) must NOT be exempted even if tokens differ.
        let mut gate_verb = TwoStageGate::new(GateOptions {
            min_block_chars: 40,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            verifier_hit_cooldown: 0,
            novelty_guard_ntr: 0.60,
            novelty_guard_sim: 0.92,
            ..GateOptions::default()
        });
        assert_eq!(gate_verb.push_reasoning_with_verifier(base_block, &embedder, Some(&verifier)), GateDecision::Continue);
        let verb_blocks = [
            "Actually, VERB_TAG investigating neutrino quark boson lepton hadron proton neutron collider data.\n",
            "Hmm, VERB_TAG evaluating compiler register allocator graph coloring instruction scheduling latency.\n",
            "Wait, VERB_TAG reviewing database vacuum freeze horizon wal checkpoint replication archive policy.\n",
            "Actually, VERB_TAG computing eigenvalue decomposition singular vector orthogonal projection norm.\n",
            "Hmm, trailing sentinel block to flush the fourth verbatim block through drain_pending_blocks now.\n",
        ];
        let mut escaped = false;
        for b in verb_blocks {
            if matches!(
                gate_verb.push_reasoning_with_verifier(b, &embedder, Some(&verifier)),
                GateDecision::HardEscape { .. }
            ) {
                escaped = true;
                break;
            }
        }
        assert!(escaped, "verbatim sim >= 0.94 must bypass novelty guard and trigger HardEscape");
    }

    #[test]
    fn macro_zlib_triggers_on_repetitive_long_tail_and_ignores_novel_long_text() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.10; 200]);

        // 1) Repetitive long text >= 20K chars -> triggers MacroZlibLoop after consec=2.
        let mut gate_rep = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            macro_zlib_threshold: 0.46,
            macro_zlib_consec: 2,
            macro_zlib_min_chars: 20_000,
            macro_zlib_hist_chars: 30_000,
            macro_zlib_tail_chars: 3_000,
            macro_zlib_step_chars: 2_000,
            ..GateOptions::default()
        });
        let unit = "Wait, let us re-verify hypothesis A against constraint B: x^2 + 3x - 7 = 0 implies the candidate branch stays inconclusive and needs checking again.\n";
        let mut macro_reason: Option<TriggerReason> = None;
        for _ in 0..220 {
            match gate_rep.push_reasoning_with_verifier(unit, &embedder, Some(&verifier)) {
                GateDecision::HardEscape { reason, .. } => {
                    macro_reason = Some(reason);
                    break;
                }
                GateDecision::Continue => {}
                other => panic!("unexpected decision: {other:?}"),
            }
        }
        let reason = macro_reason.expect("expected MacroZlibLoop HardEscape on repetitive >=20K trace");
        assert!(
            matches!(reason, TriggerReason::MacroZlibLoop { consec: 2, .. }),
            "expected MacroZlibLoop consec=2, got {reason:?}"
        );
        assert_eq!(reason.kind_str(), "macro_zlib_loop");
        assert_eq!(
            gate_rep.reasoning_for_hard_escape(&reason),
            gate_rep.accumulated_reasoning.as_str(),
            "MacroZlibLoop must preserve full prefix reasoning"
        );

        // 2) High-entropy novel long text >= 24K chars -> must NOT trigger MacroZlibLoop.
        let mut gate_nov = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            macro_zlib_threshold: 0.46,
            macro_zlib_consec: 2,
            macro_zlib_min_chars: 20_000,
            macro_zlib_hist_chars: 30_000,
            macro_zlib_tail_chars: 3_000,
            macro_zlib_step_chars: 2_000,
            ..GateOptions::default()
        });
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_word = || -> String {
            let mut s = String::with_capacity(8);
            for _ in 0..8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let ch = (b'a' + ((seed >> 33) as u8 % 26)) as char;
                s.push(ch);
            }
            s
        };
        for k in 0..160 {
            let mut blk = format!("Wait, step_{k}");
            for _ in 0..18 {
                blk.push(' ');
                blk.push_str(&next_word());
            }
            blk.push_str(".\n");
            let d = gate_nov.push_reasoning_with_verifier(&blk, &embedder, Some(&verifier));
            assert_eq!(d, GateDecision::Continue, "novel high-entropy trace must not trigger macro_zlib");
        }
        assert!(gate_nov.accumulated_chars >= 24_000);
        assert!(!gate_nov.triggered);
    }

    #[test]
    fn macro_zlib_exempts_code_drafting_but_catches_verbatim_code_loop() {
        let embedder = HeuristicEmbedder::new();
        let verifier = SeqVerifier::new(vec![0.10; 250]);

        // Part A: Iterative fenced Python code drafting (>= 24K chars) with realisticzn ~0.20..0.45
        // must be exempted while staying above MACRO_ZLIB_VERBATIM_CODE_CEIL (0.15).
        let mut gate_code = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            ..GateOptions::default()
        });
        let mut saw_mid_zn_window = false;
        let mut last_zn = None;
        for k in 0..105 {
            let phase = match k % 4 {
                0 => "forward",
                1 => "inverse",
                2 => "convolve",
                _ => "verify",
            };
            let blk = format!(
                "Wait, revising the {phase} NTT solver implementation for iteration {k}.\n```python\ndef solve_ntt_module(values, modulus=998244353):\n    n = len(values)\n    bitrev = [0] * n\n    for i in range(1, n):\n        bitrev[i] = (bitrev[i >> 1] >> 1) | ((i & 1) << 10)\n    # Variant {k}: {phase} pass adjustment offset={off} scale={sc}\n    values[0] = (values[0] + {off}) % modulus\n    return values\n```\n",
                off = k * 3 + 1,
                sc = k * 7 + 5,
            );
            let d = gate_code.push_reasoning_with_verifier(&blk, &embedder, Some(&verifier));
            assert_eq!(d, GateDecision::Continue, "iterative fenced code drafting must not trigger macro_zlib");
            if gate_code.accumulated_chars >= 22_000 && !saw_mid_zn_window {
                let s = &gate_code.accumulated_reasoning;
                if let Some((hb, he)) = char_range_bytes(s, 0, 17_000) {
                    if let Some((tb, te)) = char_range_bytes(s, 17_000, 20_000) {
                        if let Some(zn) = macro_zlib_novelty(&s.as_bytes()[hb..he], &s.as_bytes()[tb..te]) {
                            last_zn = Some(zn);
                            saw_mid_zn_window = zn > 0.15 && zn <= 0.46;
                        }
                    }
                }
            }
        }
        assert!(gate_code.accumulated_chars >= 24_000, "chars={}", gate_code.accumulated_chars);
        assert!(saw_mid_zn_window, "test fixture should exercise 0.15 < zn <= 0.46 code drafting window (last_zn={last_zn:?})");
        assert!(!gate_code.triggered);

        // Part B: Exact verbatim copy-paste code loop (>= 24K chars, zn <= 0.15) MUST still trigger.
        let mut gate_copy = TwoStageGate::new(GateOptions {
            min_block_chars: 60,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            ..GateOptions::default()
        });
        let pasted = "Wait, let me emit the exact same helper implementation again without changing anything.\n```python\ndef solve_ntt_transform_helper(values, modulus=998244353):\n    n = len(values)\n    out = [0] * n\n    for i in range(n):\n        acc = (values[i] * 31337 + 1234567) % modulus\n        out[i] = (acc ^ (acc >> 3)) % modulus\n    return out\n```\n";
        let mut caught_copy = false;
        for _ in 0..100 {
            if let GateDecision::HardEscape { reason, .. } =
                gate_copy.push_reasoning_with_verifier(pasted, &embedder, Some(&verifier))
            {
                caught_copy = matches!(reason, TriggerReason::MacroZlibLoop { .. });
                break;
            }
        }
        assert!(caught_copy, "verbatim copy-paste code loop (zn <= 0.15) must still trigger MacroZlibLoop");
    }
}
