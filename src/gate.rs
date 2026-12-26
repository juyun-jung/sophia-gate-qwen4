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
}

impl TriggerReason {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::SemanticLoop { .. } => "semantic_loop",
            Self::AnswerConvergence { .. } => "answer_convergence",
            Self::VerifierLoop { safety_net: true, .. } => "verifier_safetynet",
            Self::VerifierLoop { safety_net: false, .. } => "verifier_loop",
            Self::ThinkingBudgetExhausted { .. } => "thinking_budget_exhausted",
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
    pub stage1_sim_threshold: f32,
    pub stage1_revisit_min: usize,
    pub verifier_soft_threshold: f32,
    pub verifier_hit_threshold: f32,
    pub verifier_soft_hits: usize,
    pub verifier_hard_hits: usize,
    pub safetynet_revisit: usize,
    pub safetynet_min_prob: f32,
    pub safetynet_streak: usize,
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
            stage1_sim_threshold: cfg.stage1_sim_threshold,
            stage1_revisit_min: cfg.stage1_revisit_min,
            verifier_soft_threshold: cfg.verifier_soft_threshold,
            verifier_hit_threshold: cfg.verifier_hit_threshold,
            verifier_soft_hits: cfg.verifier_soft_hits,
            verifier_hard_hits: cfg.verifier_hard_hits,
            safetynet_revisit: cfg.safetynet_revisit,
            safetynet_min_prob: cfg.safetynet_min_prob,
            safetynet_streak: cfg.safetynet_streak,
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
            answer_convergence_trigger: 3,
            max_pivots: 1,
            stage1_sim_threshold: 0.82,
            stage1_revisit_min: 2,
            verifier_soft_threshold: 0.59,
            verifier_hit_threshold: 0.25,
            verifier_soft_hits: 2,
            verifier_hard_hits: 3,
            safetynet_revisit: 10,
            safetynet_min_prob: 0.15,
            safetynet_streak: 4,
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

    pub same_state_streak: usize,
    pub verifier_hits: usize,
    pub similarities: Vec<f32>,

    last_answer: Option<String>,
    pub answer_streak: usize,

    pub pivots_used: usize,
    pub triggered: bool,
    pending_hard_pairs: Vec<HardPairRecord>,
}

impl Default for TwoStageGate {
    fn default() -> Self {
        Self::new(GateOptions::default())
    }
}

impl TwoStageGate {
    pub fn new(opts: GateOptions) -> Self {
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
            same_state_streak: 0,
            verifier_hits: 0,
            similarities: Vec::new(),
            last_answer: None,
            answer_streak: 0,
            pivots_used: 0,
            triggered: false,
            pending_hard_pairs: Vec::new(),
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

    /// Append a reasoning delta and report whether a thought-block boundary is ready
    /// for embedding/verification (without running any model inference).
    pub fn push_delta_needs_eval(&mut self, delta: &str) -> bool {
        if self.triggered || delta.is_empty() {
            return false;
        }
        self.accumulated_reasoning.push_str(delta);
        self.accumulated_chars += delta.chars().count();
        self.current_block.push_str(delta);

        if let Some((pos, _)) = find_next_marker_boundary(&self.current_block, self.marker_scan_from) {
            if self.current_block[..pos].trim().chars().count() >= self.opts.min_block_chars {
                return true;
            }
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
            let split = find_next_marker_boundary(&self.current_block, self.marker_scan_from)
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
        let mut converged_reason: Option<TriggerReason> = None;
        if self.opts.answer_convergence_trigger > 0 {
            if let Some(ref ans) = extracted_answer {
                if self.last_answer.as_deref() == Some(ans.as_str()) {
                    self.answer_streak += 1;
                } else {
                    self.last_answer = Some(ans.clone());
                    self.answer_streak = 1;
                }
                if self.answer_streak >= self.opts.answer_convergence_trigger {
                    converged_reason = Some(TriggerReason::AnswerConvergence {
                        answer: ans.clone(),
                        streak: self.answer_streak,
                        trigger_marker: trigger_marker.clone(),
                    });
                }
            }
        }

        // Compute sliding-window similarities:
        // - w25 (up to opts.history_window) for Stage-1 revisit + max similarity
        // - w10 (last 10 blocks) for same_state_streak (sim_threshold=0.85)
        // - sim_prev (cosine vs immediately preceding block index - 1)
        // - rev82_w25 matches Python `sum(h82_w25[-25:])` over per-block max_sim_w25 >= stage1_sim_threshold
        let mut max_sim_w25: Option<f32> = None;
        let mut matched_w25: Option<usize> = None;
        let mut max_sim_w10: Option<f32> = None;
        let mut sim_prev: f32 = 0.0;
        let w10_skip = self.recent_embeddings.len().saturating_sub(10);
        if let Ok(emb) = embedder.embed(&block) {
            for (pos, (prev_idx, prev_emb)) in self.recent_embeddings.iter().enumerate() {
                let sim = cosine_similarity(prev_emb, &emb);
                if max_sim_w25.map(|m| sim > m).unwrap_or(true) {
                    max_sim_w25 = Some(sim);
                    matched_w25 = Some(*prev_idx);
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
                .map(|m| m >= self.opts.stage1_sim_threshold)
                .unwrap_or(false);
            self.recent_hit82.push_back(hit82);
            while self.recent_hit82.len() > self.opts.history_window {
                self.recent_hit82.pop_front();
            }
            self.recent_embeddings.push_back((index, emb));
            while self.recent_embeddings.len() > self.opts.history_window {
                self.recent_embeddings.pop_front();
            }
        }
        let rev82_w25: usize = self.recent_hit82.iter().filter(|&&h| h).count();

        // Optional Stage-2 ONNX DeBERTa verifier (OptB-3Hit + SafetyNet)
        let mut verifier_prob: Option<f32> = None;
        let mut verifier_decision: Option<GateDecision> = None;
        if let (Some(v), Some(sim), Some(m_idx)) = (verifier, max_sim_w25, matched_w25) {
            if converged_reason.is_none()
                && sim >= self.opts.stage1_sim_threshold
                && rev82_w25 >= self.opts.stage1_revisit_min
                && !is_short_action_block(&block)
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
                        if p_loop >= self.opts.verifier_hit_threshold {
                            self.verifier_hits += 1;
                        }
                        let is_hard_hits = self.verifier_hits >= self.opts.verifier_hard_hits;
                        let is_hard_revisit = rev82_w25 >= self.opts.safetynet_revisit
                            && p_loop >= self.opts.safetynet_min_prob;
                        let is_hard_streak = self.same_state_streak >= self.opts.safetynet_streak;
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
                                hits: self.verifier_hits,
                                matched_block: m_idx,
                                trigger_marker: trigger_marker.clone(),
                                safety_net: !is_hard_hits,
                            };
                            self.triggered = true;
                            verifier_decision = Some(GateDecision::HardEscape {
                                reason,
                                trigger_char_offset,
                            });
                        } else if self.pivots_used < self.opts.max_pivots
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
            max_similarity: max_sim_w25,
            matched_block: matched_w25,
            extracted_answer,
            verifier_prob,
            text: block,
        });

        // 1) Answer convergence -> immediate Hard Escape
        if let Some(reason) = converged_reason {
            self.triggered = true;
            return GateDecision::HardEscape {
                reason,
                trigger_char_offset,
            };
        }

        // 2) Verifier mode (OptB-3Hit + SafetyNet)
        if verifier.is_some() {
            return verifier_decision.unwrap_or(GateDecision::Continue);
        }

        // 3) Legacy cosine streak mode (when verifier is None)
        if let (Some(sim), Some(m_idx)) = (max_sim_w10, matched_w25) {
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
                self.triggered = true;
                return GateDecision::HardEscape {
                    reason,
                    trigger_char_offset,
                };
            }
        }

        GateDecision::Continue
    }
}

/// Exempt short tool/action transition lines (matching Python `is_short_action`).
pub fn is_short_action_block(text: &str) -> bool {
    static ACTION_RE: OnceLock<Regex> = OnceLock::new();
    let s = text.trim();
    let n = s.chars().count();
    if n < 60 {
        return true;
    }
    if n < 105 {
        let re = ACTION_RE.get_or_init(|| {
            Regex::new(
                r"(?i)^(?:wait[,.]?\s+|okay[,.]?\s+|ok[,.]?\s+|now[,.]?\s+|first[,.]?\s+|next[,.]?\s+|hmm[,.]?\s+|so[,.]?\s+)*(?:let me|let's|i'll|i will|i should|i need to|we should|we can)\s+(?:read|check|see|inspect|look|verify|open|run|examine|review|find|search|test|try|write|edit|update|list|view|grep|cat|go back and)\b",
            )
            .expect("valid ACTION_RE")
        });
        if re.is_match(s) {
            return true;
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

/// Lowercased alphanumeric (`[a-z0-9]+`) word-set Jaccard similarity matching Python `token_jaccard`.
pub fn token_jaccard(a: &str, b: &str) -> f32 {
    static WORD_RE: OnceLock<Regex> = OnceLock::new();
    let re = WORD_RE.get_or_init(|| Regex::new(r"[a-z0-9]+").expect("valid word regex"));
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

    // 2. Explicit English / Korean answer phrases
    let lower = block.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "the final answer is ",
        "final answer is ",
        "final answer:",
        "the answer is ",
        "answer is ",
        "최종 답은 ",
        "정답은 ",
        "답은 ",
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
        let verifier = SeqVerifier::new(vec![0.10, 0.10, 0.10, 0.10]);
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
            ..GateOptions::default()
        });
        let base = "Checking the exact same schema invariant and repeated reasoning assumption across blocks.\n";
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
    fn action_regex_and_new_num_ratio_behave_accurately() {
        assert!(is_short_action_block("Let me read the config file."));
        assert!(is_short_action_block("Wait, let's check src/gate.rs and verify the exact boundary condition."));
        assert!(!is_short_action_block("Wait, if x equals 2 then the denominator vanishes and this still fails."));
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
}
