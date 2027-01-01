use std::path::PathBuf;

use clap::{ArgAction, Parser, ValueEnum};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EmbedderKind {
    /// CPU-only INT8 ONNX all-MiniLM-L6-v2 via fastembed (~23MB model)
    Onnx,
    /// Zero-dependency hashed word/bigram/char-ngram cosine embedder
    Heuristic,
}

fn default_cache_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("sophia-gate")
}

fn default_verifier_model_dir() -> PathBuf {
    let local = PathBuf::from("models").join("deberta-v3-loop-v25");
    if local.join("model.onnx").exists() {
        local
    } else {
        default_cache_dir().join("models").join("deberta-v3-loop-v25")
    }
}

fn default_log_path() -> PathBuf {
    default_cache_dir().join("sophia_traces.jsonl")
}

fn default_hard_pairs_path() -> PathBuf {
    default_cache_dir().join("sophia_hard_pairs.jsonl")
}

fn default_metrics_path() -> PathBuf {
    default_cache_dir().join("dflash_metrics.jsonl")
}

#[derive(Debug, Clone, Parser)]
#[command(name = "sophia-gate", about = "Path-C 2-stage semantic loop gate proxy for Splash + Claude Code / OpenAI clients")]
pub struct Config {
    /// Local address to listen on (Claude Code / OpenAI clients connect here)
    #[arg(long, env = "SOPHIA_LISTEN", default_value = "127.0.0.1:8000")]
    pub listen: String,

    /// Upstream Splash server base URL
    #[arg(long, env = "SOPHIA_UPSTREAM", default_value = "http://127.0.0.1:8001")]
    pub upstream: String,

    /// Embedding backend used for semantic similarity between thought blocks
    #[arg(long, env = "SOPHIA_EMBEDDER", value_enum, default_value_t = EmbedderKind::Onnx)]
    pub embedder: EmbedderKind,

    /// Cosine similarity threshold to consider two thought blocks the same state
    #[arg(long, env = "SOPHIA_SIM_THRESHOLD", default_value_t = 0.85)]
    pub sim_threshold: f32,

    /// Same-state transitions required to trigger intervention (3 = allow 1st & 2nd check, act on 3rd)
    #[arg(long, env = "SOPHIA_STREAK_TRIGGER", default_value_t = 3)]
    pub streak_trigger: usize,

    /// Minimum characters in a thought block before scoring it
    #[arg(long, env = "SOPHIA_MIN_BLOCK_CHARS", default_value_t = 60)]
    pub min_block_chars: usize,

    /// Sliding window of recent thought blocks for non-adjacent cycle detection (A->B->A->B)
    #[arg(long, env = "SOPHIA_HISTORY_WINDOW", default_value_t = 25)]
    pub history_window: usize,

    /// Enable Stage-2 ONNX DeBERTa-v3-xsmall loop verifier (OptB-3Hit + SafetyNet)
    #[arg(
        long,
        env = "SOPHIA_VERIFIER",
        default_value_t = true,
        action = ArgAction::Set
    )]
    pub verifier: bool,

    /// Disable Stage-2 ONNX loop verifier (fall back to legacy cosine streak gate)
    #[arg(long, conflicts_with = "verifier", default_value_t = false)]
    pub no_verifier: bool,

    /// Directory containing Stage-2 verifier model.onnx and tokenizer.json
    #[arg(
        long,
        env = "SOPHIA_VERIFIER_MODEL_DIR",
        default_value_os_t = default_verifier_model_dir()
    )]
    pub verifier_model_dir: PathBuf,

    /// CPU intra-op threads for Stage-2 ONNX verifier
    #[arg(long, env = "SOPHIA_VERIFIER_THREADS", default_value_t = 4)]
    pub verifier_threads: usize,

    /// Stage-1 cosine lookback window for detecting long-cycle revisits (clamped >= history_window)
    #[arg(long, env = "SOPHIA_STAGE1_LOOKBACK_WINDOW", default_value_t = 100)]
    pub stage1_lookback_window: usize,

    /// Stage-1 cosine threshold over stage1_lookback_window to invoke Stage-2 verifier
    #[arg(long, env = "SOPHIA_STAGE1_SIM_THRESHOLD", default_value_t = 0.80)]
    pub stage1_sim_threshold: f32,

    /// Stage-1 minimum revisit count (including current block) within stage1_lookback_window
    #[arg(long, env = "SOPHIA_STAGE1_REVISIT_MIN", default_value_t = 2)]
    pub stage1_revisit_min: usize,

    /// Verifier P(LOOP) threshold for immediate Soft Pivot
    #[arg(long, env = "SOPHIA_VERIFIER_SOFT_THRESHOLD", default_value_t = 0.59)]
    pub verifier_soft_threshold: f32,

    /// Verifier P(LOOP) threshold counted as a cumulative hit
    #[arg(long, env = "SOPHIA_VERIFIER_HIT_THRESHOLD", default_value_t = 0.60)]
    pub verifier_hit_threshold: f32,

    /// Cumulative verifier hits required for Soft Pivot (if not already triggered by soft threshold)
    #[arg(long, env = "SOPHIA_VERIFIER_SOFT_HITS", default_value_t = 2)]
    pub verifier_soft_hits: usize,

    /// Cumulative verifier hits required for Hard Escape
    #[arg(long, env = "SOPHIA_VERIFIER_HARD_HITS", default_value_t = 3)]
    pub verifier_hard_hits: usize,

    /// Quiet-window block gap after a hit bucket's last counted hit that expires that bucket (0 = unbounded)
    #[arg(long, env = "SOPHIA_VERIFIER_HIT_WINDOW", default_value_t = 20)]
    pub verifier_hit_window: usize,

    /// Per-bucket cooldown blocks after a counted verifier hit during which subsequent hits are ignored (0 disables)
    #[arg(long, env = "SOPHIA_VERIFIER_HIT_COOLDOWN", default_value_t = 1)]
    pub verifier_hit_cooldown: usize,

    /// Minimum embedding cosine similarity to group a verifier hit into an existing context bucket (<= 0.0 uses one global bucket)
    #[arg(long, env = "SOPHIA_VERIFIER_HIT_BUCKET_SIM", default_value_t = 0.0)]
    pub verifier_hit_bucket_sim: f32,

    /// Minimum completed thought blocks required before loop/safetynet Hard Escape can fire (0 disables)
    #[arg(long, env = "SOPHIA_MIN_BLOCKS_BEFORE_HARD", default_value_t = 0)]
    pub min_blocks_before_hard: usize,

    /// Block index threshold below which verifier Hard Escape requires at least 4 hits (0 disables)
    #[arg(long, env = "SOPHIA_EARLY_HARD_HITS_BLOCKS", default_value_t = 0)]
    pub early_hard_hits_blocks: usize,

    /// SafetyNet revisit count within history_window that forces Hard Escape (with min prob; 0 disables)
    #[arg(long, env = "SOPHIA_SAFETYNET_REVISIT", default_value_t = 0)]
    pub safetynet_revisit: usize,

    /// SafetyNet minimum verifier P(LOOP) required alongside safetynet_revisit and safetynet_streak
    #[arg(long, env = "SOPHIA_SAFETYNET_MIN_PROB", default_value_t = 0.45)]
    pub safetynet_min_prob: f32,

    /// SafetyNet w=10 consecutive sim_threshold streak that forces Hard Escape (0 disables)
    #[arg(long, env = "SOPHIA_SAFETYNET_STREAK", default_value_t = 0)]
    pub safetynet_streak: usize,

    /// Fuzzy-match novel content-token ratio threshold for Novelty Guard (<= 0.0 disables)
    #[arg(long, env = "SOPHIA_NOVELTY_GUARD_NTR", default_value_t = 0.60)]
    pub novelty_guard_ntr: f32,

    /// Cosine similarity ceiling below which Novelty Guard applies (verbatim matches are never exempted)
    #[arg(long, env = "SOPHIA_NOVELTY_GUARD_SIM", default_value_t = 0.92)]
    pub novelty_guard_sim: f32,

    /// Rolling conditional zlib novelty threshold for macro loop Hard Escape (<= 0.0 disables)
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_THRESHOLD", default_value_t = 0.46)]
    pub macro_zlib_threshold: f32,

    /// Consecutive low-novelty macro zlib windows required to trigger Hard Escape
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_CONSEC", default_value_t = 2)]
    pub macro_zlib_consec: usize,

    /// Minimum accumulated reasoning characters before macro zlib checks begin
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_MIN_CHARS", default_value_t = 20000)]
    pub macro_zlib_min_chars: usize,

    /// Prior history window size (in chars) for macro conditional zlib compression
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_HIST_CHARS", default_value_t = 30000)]
    pub macro_zlib_hist_chars: usize,

    /// Tail window size (in chars) for macro conditional zlib compression
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_TAIL_CHARS", default_value_t = 3000)]
    pub macro_zlib_tail_chars: usize,

    /// Stride (in chars) between consecutive macro conditional zlib checks
    #[arg(long, env = "SOPHIA_MACRO_ZLIB_STEP_CHARS", default_value_t = 2000)]
    pub macro_zlib_step_chars: usize,

    /// Fallback max characters per thought block when no discourse marker appears
    #[arg(long, env = "SOPHIA_MAX_BLOCK_CHARS", default_value_t = 500)]
    pub max_block_chars: usize,

    /// Consecutive identical extracted candidate answers to trigger early Hard Escape (0 disables)
    #[arg(long, env = "SOPHIA_ANSWER_CONVERGENCE_TRIGGER", default_value_t = 0)]
    pub answer_convergence_trigger: usize,

    /// Maximum Soft Pivot interventions before escalating to Hard Escape
    /// (0 = jump straight to Hard Escape; recommended default for Splash whose
    /// /v1/completions strips </think> special tokens. Set 1 only on upstreams
    /// that preserve </think>.)
    #[arg(long, env = "SOPHIA_MAX_PIVOTS", default_value_t = 0)]
    pub max_pivots: usize,

    /// Continuation text injected on Soft Pivot to redirect thinking without closing </think>
    #[arg(
        long,
        env = "SOPHIA_PIVOT_TEXT",
        default_value = "\n[Stop repeating the previous check. Commit to one assumption and move directly to the next step.]\n"
    )]
    pub pivot_text: String,

    /// presence_penalty applied during Soft Pivot thinking continuation (0.0 leaves original)
    #[arg(long, env = "SOPHIA_PIVOT_PRESENCE_PENALTY", default_value_t = 0.25)]
    pub pivot_presence_penalty: f32,

    /// Dynamically inject thinking_token_budget when client omits it
    #[arg(
        long,
        env = "SOPHIA_DYNAMIC_BUDGET",
        default_value_t = true,
        action = ArgAction::Set
    )]
    pub dynamic_budget: bool,

    /// Disable dynamic thinking_token_budget injection
    #[arg(long, conflicts_with = "dynamic_budget", default_value_t = false)]
    pub no_dynamic_budget: bool,

    /// Continuation prefill injected when a Hard Escape is triggered
    #[arg(
        long,
        env = "SOPHIA_ESCAPE_TEXT",
        default_value = "I have already verified this step. Now I will finalize the response.\n</think>\n"
    )]
    pub escape_text: String,

    /// Continuation prefill injected on Hard Escape when the request declares tools (agentic turns)
    #[arg(
        long,
        env = "SOPHIA_ESCAPE_TEXT_TOOLS",
        default_value = "I have thought enough about this step. Now I will immediately invoke the next tool call or take the next concrete action to continue the task.\n</think>\n"
    )]
    pub escape_text_tools: String,

    /// Default max_tokens used for /v1/completions continuation when the client omits max_tokens
    #[arg(long, env = "SOPHIA_ESCAPE_MAX_TOKENS", default_value_t = 4096)]
    pub escape_max_tokens: u64,

    /// Automatically replace replayed loop-tail thinking and strip proxy notices after Hard Escape
    #[arg(
        long,
        env = "SOPHIA_CROSS_TURN_CLEANUP",
        default_value_t = true,
        action = ArgAction::Set
    )]
    pub cross_turn_cleanup: bool,

    /// Enable cross-turn same-context loop escalation (Turn 3 pivot, Turn 4 history strip & full clear)
    #[arg(
        long,
        env = "SOPHIA_CROSS_TURN_ESCALATION",
        default_value_t = true,
        action = ArgAction::Set
    )]
    pub cross_turn_escalation: bool,

    /// Minimum embedding cosine similarity to treat consecutive Hard Escapes as the same context
    #[arg(long, env = "SOPHIA_CROSS_TURN_TOPIC_SIM", default_value_t = 0.45)]
    pub cross_turn_topic_sim: f32,

    /// Short direction-change instruction appended on Turn 3+ after 2 consecutive same-context Hard Escapes
    #[arg(
        long,
        env = "SOPHIA_CROSS_TURN_PIVOT_TEXT",
        default_value = "\n[Note: Previous attempts hit a reasoning loop on this same step. Do NOT repeat the prior hypothesis or re-verify the same assumption. Switch to a genuinely different approach, inspect new evidence, or simplify.]"
    )]
    pub cross_turn_pivot_text: String,

    /// Forced escape prefill used on 4th+ consecutive same-context Hard Escape (plain turns)
    #[arg(
        long,
        env = "SOPHIA_ESCALATED_ESCAPE_TEXT",
        default_value = "Stop repeating this blocked reasoning. Briefly state the exact blocker or provide the best concise answer now.\n</think>\n"
    )]
    pub escalated_escape_text: String,

    /// Forced escape prefill used on 4th+ consecutive same-context Hard Escape (tool turns)
    #[arg(
        long,
        env = "SOPHIA_ESCALATED_ESCAPE_TEXT_TOOLS",
        default_value = "Stop repeating this blocked approach. Do not retry the same step—either switch to a completely different tool/strategy right now or briefly report the exact blocker to the user.\n</think>\n"
    )]
    pub escalated_escape_text_tools: String,

    /// JSONL trace log output path for Path-A LoRA training data collection
    #[arg(
        long,
        env = "SOPHIA_LOG_PATH",
        default_value_os_t = default_log_path()
    )]
    pub log_path: PathBuf,

    /// Log all thinking requests (default logs triggered or pivoted requests)
    #[arg(long, env = "SOPHIA_LOG_ALL", default_value_t = false)]
    pub log_all: bool,

    /// Opt-in lightweight selective sidecar logging (`sophia_hard_pairs.jsonl`)
    /// for uncertain/intervention/high-revisit verifier pairs (default: false)
    #[arg(
        long,
        env = "SOPHIA_LOG_UNCERTAIN",
        default_value_t = false,
        action = ArgAction::Set
    )]
    pub log_uncertain: bool,

    /// Output JSONL sidecar path for selected hard verifier pairs
    #[arg(
        long,
        env = "SOPHIA_HARD_PAIRS_PATH",
        default_value_os_t = default_hard_pairs_path()
    )]
    pub hard_pairs_path: PathBuf,

    /// Cache directory for ONNX embedding model files
    #[arg(
        long,
        env = "SOPHIA_CACHE_DIR",
        default_value_os_t = default_cache_dir()
    )]
    pub cache_dir: PathBuf,

    /// Optional live streaming log path for watching intercepted thinking in real time (e.g. via c.sh)
    #[arg(
        long,
        env = "SOPHIA_LIVE_LOG",
        default_value = "/tmp/sophia_live_thinking.log"
    )]
    pub live_log: PathBuf,

    /// Atomic JSON snapshot of current thinking blocks & verifier hits for live statusline display
    #[arg(
        long,
        env = "SOPHIA_LIVE_STATE",
        default_value = "/tmp/sophia_live_state.json"
    )]
    pub live_state: PathBuf,

    /// JSONL sidecar recording DFLASH speculative-decode counters (draft_n / draft_n_accepted)
    /// per response — Claude Code's typed Usage struct drops these fields, so the
    /// statusline reads them from this file instead of the transcript.
    #[arg(
        long,
        env = "SOPHIA_METRICS_PATH",
        default_value_os_t = default_metrics_path()
    )]
    pub metrics_path: PathBuf,
}

impl Config {
    pub fn dynamic_budget_enabled(&self) -> bool {
        self.dynamic_budget && !self.no_dynamic_budget
    }

    pub fn verifier_enabled(&self) -> bool {
        self.verifier && !self.no_verifier
    }

    pub fn escape_text_for(&self, has_tools: bool) -> &str {
        if has_tools {
            &self.escape_text_tools
        } else {
            &self.escape_text
        }
    }

    pub fn escalated_escape_text_for(&self, has_tools: bool) -> &str {
        if has_tools {
            &self.escalated_escape_text_tools
        } else {
            &self.escalated_escape_text
        }
    }
}
