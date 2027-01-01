use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::{json, Value};

use crate::config::Config;
use crate::embedder::cosine_similarity;
use crate::gate::{TriggerReason, TwoStageGate};

const IDLE_RESET_MS: u64 = 600_000; // 10 minutes
const MAX_EXCISED_RECORDS: usize = 16;
const MAX_CHAIN_EMBEDDINGS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiDialect {
    Anthropic,
    OpenAi,
}

#[derive(Debug, Clone)]
pub struct ExcisedThinkingRecord {
    pub assistant_msg_idx: usize,
    pub kept_thinking: String,
    pub orig_prefix_fingerprint: String,
}

#[derive(Debug, Clone, Default)]
pub struct CrossTurnState {
    pub conv_fingerprint: u64,
    pub updated_at_ms: u64,
    pub consecutive_same_context_escapes: usize,
    pub loop_start_msg_idx: Option<usize>,
    pub escape_chain_embeddings: Vec<Vec<f32>>,
    pub excised_turns: Vec<ExcisedThinkingRecord>,
}

#[derive(Debug, Clone, Default)]
pub struct TurnPrepareResult {
    pub modified: bool,
    pub prior_escapes: usize,
    pub stripped_history_count: usize,
    pub cleaned_turns_count: usize,
    pub injected_pivot: bool,
    pub entry_msg_len: usize,
    pub conv_fingerprint: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EscapeRecordOutcome {
    pub consecutive_escapes: usize,
    pub clear_current_thinking: bool,
    pub use_escalated_escape: bool,
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

/// Strip inline `[sophia-gate: ...]` proxy notices from replayed thinking text.
pub fn strip_sophia_notices(text: &str) -> String {
    if !text.contains("[sophia-gate:") {
        return text.to_string();
    }
    static NOTICE_RE: OnceLock<Regex> = OnceLock::new();
    let re = NOTICE_RE.get_or_init(|| {
        Regex::new(r"\n?\[sophia-gate:[^\n]*\]\n?").expect("valid sophia notice regex")
    });
    re.replace_all(text, "\n").into_owned()
}

/// FNV-1a 64-bit conversation fingerprint over top-level `system` and `messages[0]`.
pub fn hash_conversation_fingerprint(body: &Value) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    if let Some(sys) = body.get("system") {
        fnv1a_update(&mut h, sys.to_string().as_bytes());
    }
    fnv1a_update(&mut h, b"|");
    if let Some(first) = body
        .get("messages")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
    {
        if let Some(role) = first.get("role").and_then(|v| v.as_str()) {
            fnv1a_update(&mut h, role.as_bytes());
        }
        fnv1a_update(&mut h, b":");
        if let Some(content) = first.get("content") {
            fnv1a_update(&mut h, content.to_string().as_bytes());
        }
    }
    h
}

fn thinking_prefix_fingerprint(text: &str) -> String {
    let stripped = strip_sophia_notices(text);
    stripped.trim().chars().take(120).collect()
}

pub fn is_loop_escape_reason(reason: &TriggerReason) -> bool {
    matches!(
        reason,
        TriggerReason::VerifierLoop { .. }
            | TriggerReason::MacroZlibLoop { .. }
            | TriggerReason::SemanticLoop { .. }
    )
}

/// Build representative text describing the triggering loop context for same-context cosine matching.
pub fn extract_escape_topic_text(gate: &TwoStageGate, reason: &TriggerReason) -> String {
    let mut parts: Vec<&str> = Vec::new();
    match reason {
        TriggerReason::VerifierLoop { matched_block, .. }
        | TriggerReason::SemanticLoop { matched_block, .. } => {
            if let Some(m) = gate.blocks.get(*matched_block) {
                parts.push(m.as_str());
            }
            if let Some(last) = gate.blocks.last() {
                if !parts.contains(&last.as_str()) {
                    parts.push(last.as_str());
                }
            }
        }
        _ => {}
    }
    if parts.is_empty() {
        let chars: Vec<char> = gate.accumulated_reasoning.chars().collect();
        let start = chars.len().saturating_sub(600);
        return chars[start..].iter().collect();
    }
    let joined = parts.join("\n");
    joined.chars().take(1000).collect()
}

fn extract_msg_thinking(msg: &Value, dialect: ApiDialect) -> Option<String> {
    match dialect {
        ApiDialect::Anthropic => {
            let blocks = msg.get("content")?.as_array()?;
            let mut parts: Vec<&str> = Vec::new();
            for b in blocks {
                if b.get("type").and_then(|t| t.as_str()) == Some("thinking") {
                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                        if !t.is_empty() {
                            parts.push(t);
                        }
                    }
                }
            }
            if parts.is_empty() {
                None
            } else {
                Some(parts.join(""))
            }
        }
        ApiDialect::OpenAi => msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
    }
}

/// Replace or strip thinking/reasoning on an `assistant` message.
/// Returns `true` if the message was modified.
fn set_msg_thinking(msg: &mut Value, dialect: ApiDialect, replacement: &str) -> bool {
    let Some(obj) = msg.as_object_mut() else {
        return false;
    };
    match dialect {
        ApiDialect::Anthropic => {
            let Some(Value::Array(blocks)) = obj.get_mut("content") else {
                return false;
            };
            let had_thinking = blocks
                .iter()
                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("thinking"));
            if !had_thinking {
                return false;
            }
            if replacement.is_empty() {
                blocks.retain(|b| b.get("type").and_then(|t| t.as_str()) != Some("thinking"));
                if blocks.is_empty() {
                    blocks.push(json!({ "type": "text", "text": "" }));
                }
                return true;
            }
            let mut updated = false;
            let mut kept_first = false;
            blocks.retain_mut(|b| {
                if b.get("type").and_then(|t| t.as_str()) != Some("thinking") {
                    return true;
                }
                if !kept_first {
                    kept_first = true;
                    if let Some(bo) = b.as_object_mut() {
                        let prev = bo.get("thinking").and_then(|v| v.as_str()).unwrap_or("");
                        if prev != replacement {
                            bo.insert("thinking".to_string(), json!(replacement));
                            updated = true;
                        }
                    }
                    true
                } else {
                    updated = true;
                    false
                }
            });
            updated
        }
        ApiDialect::OpenAi => {
            let mut changed = false;
            for key in ["reasoning_content", "reasoning"] {
                if let Some(val) = obj.get(key).and_then(|v| v.as_str()) {
                    if replacement.is_empty() {
                        obj.remove(key);
                        changed = true;
                    } else if val != replacement {
                        obj.insert(key.to_string(), json!(replacement));
                        changed = true;
                    }
                }
            }
            changed
        }
    }
}

fn append_pivot_to_last_msg(messages: &mut [Value], pivot_text: &str) -> bool {
    if pivot_text.is_empty() {
        return false;
    }
    let Some(last) = messages.last_mut() else {
        return false;
    };
    let role = last.get("role").and_then(|v| v.as_str()).unwrap_or("");
    if role == "assistant" {
        return false;
    }
    let Some(obj) = last.as_object_mut() else {
        return false;
    };
    match obj.get_mut("content") {
        Some(Value::String(s)) => {
            if !s.contains(pivot_text) {
                s.push_str(pivot_text);
                return true;
            }
            false
        }
        Some(Value::Array(arr)) => {
            let already = arr.iter().any(|b| {
                b.get("type").and_then(|t| t.as_str()) == Some("text")
                    && b.get("text")
                        .and_then(|t| t.as_str())
                        .map(|t| t.contains(pivot_text))
                        .unwrap_or(false)
            });
            if !already {
                arr.push(json!({ "type": "text", "text": pivot_text }));
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Apply cross-turn cleanup (starting after 1st Hard Escape) and escalation
/// (Turn 3: pivot injection; Turn 4+: strip all assistant thinking from `loop_start_msg_idx`
/// onward + keep pivot) to a proxied request body before sending upstream.
pub fn prepare_request_for_turn(
    tracker: &Mutex<CrossTurnState>,
    body: &mut Value,
    dialect: ApiDialect,
    cfg: &Config,
) -> TurnPrepareResult {
    let conv_fingerprint = hash_conversation_fingerprint(body);
    let now_ms = now_unix_ms();
    let entry_msg_len = body
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    let (prior_escapes, loop_start_msg_idx, excised_snapshot) = {
        let mut st = match tracker.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if st.conv_fingerprint != conv_fingerprint {
            *st = CrossTurnState {
                conv_fingerprint,
                updated_at_ms: now_ms,
                ..CrossTurnState::default()
            };
        } else {
            // Prune excised records past the current message length (conversation rewind).
            st.excised_turns
                .retain(|r| r.assistant_msg_idx < entry_msg_len);
            if st
                .loop_start_msg_idx
                .map(|idx| entry_msg_len < idx)
                .unwrap_or(false)
            {
                st.consecutive_same_context_escapes = 0;
                st.loop_start_msg_idx = None;
                st.escape_chain_embeddings.clear();
            } else if st.consecutive_same_context_escapes > 0
                && now_ms.saturating_sub(st.updated_at_ms) > IDLE_RESET_MS
            {
                st.consecutive_same_context_escapes = 0;
                st.loop_start_msg_idx = None;
                st.escape_chain_embeddings.clear();
            }
        }
        (
            st.consecutive_same_context_escapes,
            st.loop_start_msg_idx,
            st.excised_turns.clone(),
        )
    };

    let mut result = TurnPrepareResult {
        prior_escapes,
        entry_msg_len,
        conv_fingerprint,
        ..TurnPrepareResult::default()
    };

    let Some(messages) = body.get_mut("messages").and_then(|v| v.as_array_mut()) else {
        return result;
    };

    // Stage 0: Always-on cleanup after 1st Hard Escape (excised tail + proxy notice stripping).
    if cfg.cross_turn_cleanup {
        let mut cleaned_indices: Vec<usize> = Vec::new();
        for rec in &excised_snapshot {
            let Some(msg) = messages.get_mut(rec.assistant_msg_idx) else {
                continue;
            };
            if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
                continue;
            }
            let Some(cur_thinking) = extract_msg_thinking(msg, dialect) else {
                continue;
            };
            let matches_orig = (!rec.orig_prefix_fingerprint.is_empty()
                && thinking_prefix_fingerprint(&cur_thinking) == rec.orig_prefix_fingerprint)
                || cur_thinking.contains("[sophia-gate:");
            if matches_orig && set_msg_thinking(msg, dialect, &rec.kept_thinking) {
                result.cleaned_turns_count += 1;
                result.modified = true;
                cleaned_indices.push(rec.assistant_msg_idx);
            }
        }
        // Defensively strip leaked `[sophia-gate: ...]` notices from any other assistant message.
        for (idx, msg) in messages.iter_mut().enumerate() {
            if cleaned_indices.contains(&idx)
                || msg.get("role").and_then(|v| v.as_str()) != Some("assistant")
            {
                continue;
            }
            if let Some(cur_thinking) = extract_msg_thinking(msg, dialect) {
                if cur_thinking.contains("[sophia-gate:") {
                    let stripped = strip_sophia_notices(&cur_thinking);
                    if set_msg_thinking(msg, dialect, stripped.trim()) {
                        result.cleaned_turns_count += 1;
                        result.modified = true;
                    }
                }
            }
        }
    }

    // Stage 1: Same-context cross-turn escalation (NO presence_penalty).
    if cfg.cross_turn_escalation {
        // Turn 4+ (after 3 consecutive same-context Hard Escapes): strip all assistant thinking
        // from the loop start turn onward (localized KV invalidation).
        if prior_escapes >= 3 {
            if let Some(start_idx) = loop_start_msg_idx {
                for msg in messages.iter_mut().skip(start_idx) {
                    if msg.get("role").and_then(|v| v.as_str()) == Some("assistant")
                        && set_msg_thinking(msg, dialect, "")
                    {
                        result.stripped_history_count += 1;
                        result.modified = true;
                    }
                }
            }
        }
        // Turn 3+ (after 2 consecutive same-context Hard Escapes): append short direction-change pivot.
        if prior_escapes >= 2 && append_pivot_to_last_msg(messages, &cfg.cross_turn_pivot_text) {
            result.injected_pivot = true;
            result.modified = true;
        }
    }

    result
}

/// Reset escalation counters when a turn finishes cleanly without a Hard Escape.
/// Preserves `excised_turns` so earlier turns stay clean across the conversation.
pub fn record_clean_turn(tracker: &Mutex<CrossTurnState>, conv_fingerprint: u64) {
    let mut st = match tracker.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if st.conv_fingerprint == conv_fingerprint {
        st.consecutive_same_context_escapes = 0;
        st.loop_start_msg_idx = None;
        st.escape_chain_embeddings.clear();
        st.updated_at_ms = now_unix_ms();
    }
}

/// Record a loop-based Hard Escape and return the escalation action for this escape.
pub fn record_hard_escape(
    tracker: &Mutex<CrossTurnState>,
    conv_fingerprint: u64,
    entry_msg_len: usize,
    topic_embedding: Option<Vec<f32>>,
    cfg: &Config,
) -> EscapeRecordOutcome {
    let now_ms = now_unix_ms();
    let mut st = match tracker.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };

    let same_conv = st.conv_fingerprint == conv_fingerprint
        && st.consecutive_same_context_escapes > 0
        && now_ms.saturating_sub(st.updated_at_ms) <= IDLE_RESET_MS;

    let same_topic = same_conv
        && match &topic_embedding {
            Some(curr) if !st.escape_chain_embeddings.is_empty() => {
                let max_cos = st
                    .escape_chain_embeddings
                    .iter()
                    .map(|prev| cosine_similarity(prev, curr))
                    .fold(-1.0_f32, f32::max);
                max_cos >= cfg.cross_turn_topic_sim
            }
            _ => false,
        };

    if st.conv_fingerprint != conv_fingerprint {
        st.excised_turns.clear();
        st.conv_fingerprint = conv_fingerprint;
    }

    if same_topic {
        st.consecutive_same_context_escapes += 1;
        if st.loop_start_msg_idx.is_none() {
            st.loop_start_msg_idx = Some(entry_msg_len);
        }
        if let Some(curr) = topic_embedding {
            st.escape_chain_embeddings.push(curr);
            if st.escape_chain_embeddings.len() > MAX_CHAIN_EMBEDDINGS {
                st.escape_chain_embeddings.remove(0);
            }
        }
    } else {
        st.consecutive_same_context_escapes = 1;
        st.loop_start_msg_idx = Some(entry_msg_len);
        st.escape_chain_embeddings = topic_embedding.into_iter().collect();
    }
    st.updated_at_ms = now_ms;

    let escalate_max = cfg.cross_turn_escalation && st.consecutive_same_context_escapes >= 4;
    EscapeRecordOutcome {
        consecutive_escapes: st.consecutive_same_context_escapes,
        clear_current_thinking: escalate_max,
        use_escalated_escape: escalate_max,
    }
}

/// Save the rolled-back thinking prefix for `assistant_msg_idx` so future turns replace
/// the client-replayed poisoned loop tail (and proxy notices).
pub fn record_excised_thinking(
    tracker: &Mutex<CrossTurnState>,
    conv_fingerprint: u64,
    assistant_msg_idx: usize,
    orig_reasoning: &str,
    kept_reasoning: &str,
) {
    if orig_reasoning.is_empty() {
        return;
    }
    let mut st = match tracker.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if st.conv_fingerprint != conv_fingerprint {
        st.conv_fingerprint = conv_fingerprint;
        st.excised_turns.clear();
    }
    let rec = ExcisedThinkingRecord {
        assistant_msg_idx,
        kept_thinking: kept_reasoning.to_string(),
        orig_prefix_fingerprint: thinking_prefix_fingerprint(orig_reasoning),
    };
    if let Some(existing) = st
        .excised_turns
        .iter_mut()
        .find(|r| r.assistant_msg_idx == assistant_msg_idx)
    {
        *existing = rec;
    } else {
        st.excised_turns.push(rec);
        if st.excised_turns.len() > MAX_EXCISED_RECORDS {
            st.excised_turns.remove(0);
        }
    }
    st.updated_at_ms = now_unix_ms();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::anthropic_to_template_payload;
    use crate::config::EmbedderKind;
    use std::path::PathBuf;

    fn test_cfg() -> Config {
        Config {
            listen: "127.0.0.1:0".to_string(),
            upstream: "http://127.0.0.1:1".to_string(),
            embedder: EmbedderKind::Heuristic,
            sim_threshold: 0.85,
            streak_trigger: 3,
            min_block_chars: 60,
            history_window: 25,
            verifier: false,
            no_verifier: true,
            verifier_model_dir: PathBuf::from("."),
            verifier_threads: 1,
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
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots: 0,
            pivot_text: "\n[PIVOT]\n".to_string(),
            pivot_presence_penalty: 0.25,
            dynamic_budget: true,
            no_dynamic_budget: false,
            escape_text: "ESC\n</think>\n".to_string(),
            escape_text_tools: "ESC_TOOLS\n</think>\n".to_string(),
            escape_max_tokens: 4096,
            cross_turn_cleanup: true,
            cross_turn_escalation: true,
            cross_turn_topic_sim: 0.45,
            cross_turn_pivot_text: "\n[CROSS_TURN_PIVOT]".to_string(),
            escalated_escape_text: "ESC_MAX\n</think>\n".to_string(),
            escalated_escape_text_tools: "ESC_MAX_TOOLS\n</think>\n".to_string(),
            log_path: PathBuf::from("/tmp/x.jsonl"),
            log_all: false,
            log_uncertain: false,
            hard_pairs_path: PathBuf::from("/tmp/hp.jsonl"),
            cache_dir: PathBuf::from("/tmp"),
            live_log: PathBuf::from("/tmp/live.log"),
            live_state: PathBuf::from("/tmp/live.json"),
            metrics_path: PathBuf::from("/tmp/metrics.jsonl"),
        }
    }

    #[test]
    fn strip_sophia_notices_removes_all_inline_variants() {
        let raw = "Step 1 done.\n[sophia-gate: hit 1/3 b12 p=0.710 sim=0.830 rev=2]\nChecking.\n[sophia-gate: macro_zlib 1/2 chars=20000 zn=0.400]\n[sophia-gate: hard escape (verifier p=0.800), finalizing]\n";
        let cleaned = strip_sophia_notices(raw);
        assert!(!cleaned.contains("[sophia-gate:"));
        assert!(cleaned.contains("Step 1 done."));
        assert!(cleaned.contains("Checking."));
    }

    #[test]
    fn cleanup_replaces_excised_thinking_after_first_escape_on_both_dialects() {
        let cfg = test_cfg();
        let tracker = Mutex::new(CrossTurnState::default());

        // Turn 1 Anthropic: messages.len() == 1, assistant will land at index 1.
        let mut t1 = json!({
            "system": "sys",
            "messages": [{ "role": "user", "content": "fix bug" }]
        });
        let p1 = prepare_request_for_turn(&tracker, &mut t1, ApiDialect::Anthropic, &cfg);
        let orig = "Clean prefix thought. Repeated loop suffix A. Repeated loop suffix B.\n[sophia-gate: hard escape (verifier), finalizing]\n";
        record_hard_escape(&tracker, p1.conv_fingerprint, p1.entry_msg_len, Some(vec![1.0, 0.0]), &cfg);
        record_excised_thinking(&tracker, p1.conv_fingerprint, p1.entry_msg_len, orig, "Clean prefix thought.");

        // Turn 2 Anthropic replays full poisoned thinking at index 1.
        let mut t2 = json!({
            "system": "sys",
            "messages": [
                { "role": "user", "content": "fix bug" },
                { "role": "assistant", "content": [
                    { "type": "thinking", "thinking": orig },
                    { "type": "text", "text": "trying step" }
                ]},
                { "role": "user", "content": "next" }
            ]
        });
        let p2 = prepare_request_for_turn(&tracker, &mut t2, ApiDialect::Anthropic, &cfg);
        assert!(p2.modified);
        assert_eq!(p2.cleaned_turns_count, 1);
        assert!(!p2.injected_pivot);
        assert_eq!(
            t2["messages"][1]["content"][0]["thinking"].as_str(),
            Some("Clean prefix thought.")
        );

        // OpenAI dialect cleanup + notice sweep on unrelated assistant turn.
        let tracker_oai = Mutex::new(CrossTurnState::default());
        let mut o1 = json!({
            "messages": [{ "role": "user", "content": "fix bug" }]
        });
        let op1 = prepare_request_for_turn(&tracker_oai, &mut o1, ApiDialect::OpenAi, &cfg);
        record_hard_escape(&tracker_oai, op1.conv_fingerprint, op1.entry_msg_len, Some(vec![1.0, 0.0]), &cfg);
        record_excised_thinking(&tracker_oai, op1.conv_fingerprint, op1.entry_msg_len, orig, "Clean prefix.");

        let mut o2 = json!({
            "messages": [
                { "role": "user", "content": "fix bug" },
                { "role": "assistant", "reasoning_content": orig, "content": "ok" },
                { "role": "user", "content": "more" },
                { "role": "assistant", "reasoning_content": "Other thought\n[sophia-gate: hit 1/3 b4 p=0.650 sim=0.810 rev=2]\nMore.", "content": "ok2" },
                { "role": "user", "content": "go" }
            ]
        });
        let op2 = prepare_request_for_turn(&tracker_oai, &mut o2, ApiDialect::OpenAi, &cfg);
        assert_eq!(op2.cleaned_turns_count, 2);
        assert_eq!(o2["messages"][1]["reasoning_content"].as_str(), Some("Clean prefix."));
        assert!(!o2["messages"][3]["reasoning_content"].as_str().unwrap().contains("[sophia-gate:"));
    }

    #[test]
    fn full_four_turn_same_context_escalation_ladder() {
        let cfg = test_cfg();
        let tracker = Mutex::new(CrossTurnState::default());
        let topic = vec![1.0_f32, 0.0];

        // Turn 1 -> Hard Escape #1 (normal)
        let mut b1 = json!({ "system": "s", "messages": [{ "role": "user", "content": "start" }] });
        let p1 = prepare_request_for_turn(&tracker, &mut b1, ApiDialect::Anthropic, &cfg);
        assert!(!p1.injected_pivot);
        let e1 = record_hard_escape(&tracker, p1.conv_fingerprint, p1.entry_msg_len, Some(topic.clone()), &cfg);
        assert_eq!(e1.consecutive_escapes, 1);
        assert!(!e1.clear_current_thinking);
        record_excised_thinking(&tracker, p1.conv_fingerprint, p1.entry_msg_len, "t1 full loop", "t1 clean");

        // Turn 2 -> Hard Escape #2 (drifted embedding cos ~ 0.55 vs turn 1 stays in chain!)
        let drifted = vec![0.55_f32, (1.0_f32 - 0.55_f32 * 0.55_f32).sqrt()];
        let mut b2 = json!({
            "system": "s",
            "messages": [
                { "role": "user", "content": "start" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t1 full loop" }, { "type": "text", "text": "a1" }] },
                { "role": "user", "content": "u2" }
            ]
        });
        let p2 = prepare_request_for_turn(&tracker, &mut b2, ApiDialect::Anthropic, &cfg);
        assert!(!p2.injected_pivot);
        assert_eq!(p2.stripped_history_count, 0);
        let e2 = record_hard_escape(&tracker, p2.conv_fingerprint, p2.entry_msg_len, Some(drifted), &cfg);
        assert_eq!(e2.consecutive_escapes, 2);
        assert!(!e2.clear_current_thinking);
        record_excised_thinking(&tracker, p2.conv_fingerprint, p2.entry_msg_len, "t2 full loop", "t2 clean");

        // Turn 3 entry -> pivot injected, history NOT yet stripped!
        let mut b3 = json!({
            "system": "s",
            "messages": [
                { "role": "user", "content": "start" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t1 full loop" }, { "type": "text", "text": "a1" }] },
                { "role": "user", "content": "u2" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t2 full loop" }, { "type": "text", "text": "a2" }] },
                { "role": "user", "content": "u3" }
            ]
        });
        let p3 = prepare_request_for_turn(&tracker, &mut b3, ApiDialect::Anthropic, &cfg);
        assert!(p3.injected_pivot);
        assert_eq!(p3.stripped_history_count, 0);
        assert!(b3["messages"][4]["content"].as_str().unwrap().contains("[CROSS_TURN_PIVOT]"));
        assert_eq!(b3["messages"][1]["content"][0]["thinking"].as_str(), Some("t1 clean"));
        let e3 = record_hard_escape(&tracker, p3.conv_fingerprint, p3.entry_msg_len, Some(topic.clone()), &cfg);
        assert_eq!(e3.consecutive_escapes, 3);
        assert!(!e3.clear_current_thinking);
        record_excised_thinking(&tracker, p3.conv_fingerprint, p3.entry_msg_len, "t3 full loop", "t3 clean");

        // Turn 4 entry -> ALL assistant thinking from loop start (idx 1) onward stripped + pivot kept!
        let mut b4 = json!({
            "system": "s",
            "messages": [
                { "role": "user", "content": "start" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t1 full loop" }, { "type": "text", "text": "a1" }] },
                { "role": "user", "content": "u2" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t2 full loop" }, { "type": "text", "text": "a2" }] },
                { "role": "user", "content": "u3" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "t3 full loop" }, { "type": "text", "text": "a3" }] },
                { "role": "user", "content": "u4" }
            ]
        });
        let p4 = prepare_request_for_turn(&tracker, &mut b4, ApiDialect::Anthropic, &cfg);
        assert!(p4.injected_pivot);
        assert_eq!(p4.stripped_history_count, 3);
        for a_idx in [1, 3, 5] {
            let blocks = b4["messages"][a_idx]["content"].as_array().unwrap();
            assert!(blocks.iter().all(|b| b.get("type").and_then(|t| t.as_str()) != Some("thinking")));
        }
        assert!(b4["messages"][6]["content"].as_str().unwrap().contains("[CROSS_TURN_PIVOT]"));

        // Turn 4 escape -> clears current <think> entirely + uses escalated escape text!
        let e4 = record_hard_escape(&tracker, p4.conv_fingerprint, p4.entry_msg_len, Some(topic), &cfg);
        assert_eq!(e4.consecutive_escapes, 4);
        assert!(e4.clear_current_thinking);
        assert!(e4.use_escalated_escape);
    }

    #[test]
    fn resets_on_clean_turn_different_topic_new_conversation_and_rewind() {
        let cfg = test_cfg();
        let tracker = Mutex::new(CrossTurnState::default());

        let mut b1 = json!({ "system": "s1", "messages": [{ "role": "user", "content": "hello" }] });
        let p1 = prepare_request_for_turn(&tracker, &mut b1, ApiDialect::OpenAi, &cfg);
        record_hard_escape(&tracker, p1.conv_fingerprint, p1.entry_msg_len, Some(vec![1.0, 0.0]), &cfg);
        record_excised_thinking(&tracker, p1.conv_fingerprint, p1.entry_msg_len, "loop1", "clean1");

        // Clean turn resets escalation counter while keeping excised_turns.
        record_clean_turn(&tracker, p1.conv_fingerprint);
        {
            let st = tracker.lock().unwrap();
            assert_eq!(st.consecutive_same_context_escapes, 0);
            assert_eq!(st.excised_turns.len(), 1);
        }

        // Different topic resets consecutive count to 1.
        let e_a = record_hard_escape(&tracker, p1.conv_fingerprint, 2, Some(vec![1.0, 0.0]), &cfg);
        let e_b = record_hard_escape(&tracker, p1.conv_fingerprint, 4, Some(vec![0.0, 1.0]), &cfg);
        assert_eq!(e_a.consecutive_escapes, 1);
        assert_eq!(e_b.consecutive_escapes, 1);

        // Rewind (messages.len() < loop_start_msg_idx=4) resets tracker.
        let mut rewound = json!({ "system": "s1", "messages": [{ "role": "user", "content": "hello" }] });
        let pr = prepare_request_for_turn(&tracker, &mut rewound, ApiDialect::OpenAi, &cfg);
        assert_eq!(pr.prior_escapes, 0);

        // New conversation resets everything.
        record_hard_escape(&tracker, pr.conv_fingerprint, 1, Some(vec![1.0, 0.0]), &cfg);
        let mut other_conv = json!({ "system": "s2", "messages": [{ "role": "user", "content": "brand new" }] });
        let po = prepare_request_for_turn(&tracker, &mut other_conv, ApiDialect::OpenAi, &cfg);
        assert_eq!(po.prior_escapes, 0);
        assert!(tracker.lock().unwrap().excised_turns.is_empty());
    }

    #[test]
    fn anthropic_tool_result_pivot_and_thinking_only_strip_render_cleanly() {
        let cfg = test_cfg();
        let tracker = Mutex::new(CrossTurnState::default());
        let topic = vec![1.0_f32, 0.0];

        let fp = hash_conversation_fingerprint(&json!({
            "system": "sys",
            "messages": [{ "role": "user", "content": "run" }]
        }));
        for i in 0..3 {
            record_hard_escape(&tracker, fp, 1 + i * 2, Some(topic.clone()), &cfg);
        }

        let mut req = json!({
            "system": "sys",
            "messages": [
                { "role": "user", "content": "run" },
                { "role": "assistant", "content": [{ "type": "thinking", "thinking": "only thinking" }] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "call_1", "content": "err" }] }
            ]
        });
        let prep = prepare_request_for_turn(&tracker, &mut req, ApiDialect::Anthropic, &cfg);
        assert!(prep.injected_pivot);
        assert_eq!(prep.stripped_history_count, 1);
        // Empty assistant array guarded with empty text block.
        assert_eq!(req["messages"][1]["content"], json!([{ "type": "text", "text": "" }]));
        // Pivot appended as text block after tool_result.
        assert_eq!(req["messages"][2]["content"][1]["type"].as_str(), Some("text"));
        assert!(req["messages"][2]["content"][1]["text"].as_str().unwrap().contains("[CROSS_TURN_PIVOT]"));

        // Must convert cleanly through anthropic_to_template_payload.
        let tpl = anthropic_to_template_payload(&req);
        let msgs = tpl["messages"].as_array().unwrap();
        assert!(msgs.iter().any(|m| m["role"] == "tool"));
        assert!(msgs.iter().any(|m| m["role"] == "user" && m["content"].as_str().unwrap_or("").contains("[CROSS_TURN_PIVOT]")));
    }
}
