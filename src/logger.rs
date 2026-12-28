use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::fs::OpenOptions;
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone, Serialize)]
pub struct LoggedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoggedBlock {
    pub index: usize,
    pub char_offset: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_marker: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_similarity: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_block: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extracted_answer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_prob: Option<f32>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InterventionEvent {
    pub kind: String,
    pub reason: String,
    pub trigger_char_offset: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_marker: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity: Option<f32>,
    pub streak: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_block: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub converged_answer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_prob: Option<f32>,
    pub injected_text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceRecord {
    pub timestamp: String,
    pub model: String,
    pub upstream: String,
    pub triggered: bool,
    pub pivots_used: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_thinking_budget: Option<u64>,
    pub sim_threshold: f32,
    pub streak_trigger: usize,
    pub similarities: Vec<f32>,
    pub messages: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    pub reasoning_blocks: Vec<String>,
    pub block_details: Vec<LoggedBlock>,
    pub interventions: Vec<InterventionEvent>,
    pub accumulated_reasoning: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub escape_text: Option<String>,
    pub escaped_content: String,
    pub escaped_tool_calls: Vec<LoggedToolCall>,
    /// Sampling parameters the client actually sent, so the effective
    /// temperature of each turn can be verified after the fact.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

impl TraceRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: String,
        upstream: String,
        triggered: bool,
        pivots_used: usize,
        trigger_reason: Option<String>,
        dynamic_thinking_budget: Option<u64>,
        sim_threshold: f32,
        streak_trigger: usize,
        similarities: Vec<f32>,
        messages: Value,
        tools: Option<Value>,
        reasoning_blocks: Vec<String>,
        block_details: Vec<LoggedBlock>,
        interventions: Vec<InterventionEvent>,
        accumulated_reasoning: String,
        escape_text: Option<String>,
        escaped_content: String,
        escaped_tool_calls: Vec<LoggedToolCall>,
        temperature: Option<f64>,
        top_p: Option<f64>,
    ) -> Self {
        Self {
            timestamp: Utc::now().to_rfc3339(),
            model,
            upstream,
            triggered,
            pivots_used,
            trigger_reason,
            dynamic_thinking_budget,
            sim_threshold,
            streak_trigger,
            similarities,
            messages,
            tools,
            reasoning_blocks,
            block_details,
            interventions,
            accumulated_reasoning,
            escape_text,
            escaped_content,
            escaped_tool_calls,
            temperature,
            top_p,
        }
    }
}

pub async fn append_trace(path: &Path, record: &TraceRecord) -> Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create log directory {}", parent.display()))?;
    }
    let mut line = serde_json::to_string(record).context("failed to serialize trace record")?;
    line.push('\n');

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .with_context(|| format!("failed to open trace log {}", path.display()))?;
    file.write_all(line.as_bytes())
        .await
        .with_context(|| format!("failed to write trace log {}", path.display()))?;
    file.flush().await.ok();
    Ok(())
}

/// Lightweight sidecar snapshot (~2 KB) of a single Stage-2 verifier pair
/// selected for incremental retraining (`sophia_hard_pairs.jsonl`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardPairRecord {
    pub timestamp: String,
    pub session_id: String,
    pub model: String,
    pub block_idx: usize,
    pub matched_idx: usize,
    pub sim_w25: f32,
    pub sim_prev: f32,
    pub st85_w10: usize,
    pub rev82_w25: usize,
    pub nnr_w25: f32,
    pub token_jaccard: f32,
    pub dist: usize,
    pub len_b: usize,
    pub matched_text: String,
    pub prev2_text: String,
    pub prev1_text: String,
    pub current_text: String,
    pub p_loop: f32,
    pub action_taken: String,
    pub collect_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub implicit_feedback: Option<String>,
}

pub async fn append_hard_pairs(path: &Path, records: &[HardPairRecord]) -> Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create hard pairs dir {}", parent.display()))?;
    }
    let mut buf = String::new();
    for rec in records {
        let line =
            serde_json::to_string(rec).context("failed to serialize hard pair record")?;
        buf.push_str(&line);
        buf.push('\n');
    }

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .with_context(|| format!("failed to open hard pairs log {}", path.display()))?;
    file.write_all(buf.as_bytes())
        .await
        .with_context(|| format!("failed to write hard pairs log {}", path.display()))?;
    file.flush().await.ok();
    Ok(())
}

const LIVE_LOG_MAX_BYTES: u64 = 10 * 1024 * 1024;
const LIVE_LOG_CHANNEL_CAP: usize = 2048;
const LIVE_LOG_COALESCE_BYTES: usize = 64 * 1024;

/// Append a single DFLASH speculative-decode metrics line asynchronously,
/// ensuring the parent directory exists.
pub async fn append_metrics_line(path: &Path, draft_n: u64, draft_n_accepted: u64) -> Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create metrics dir {}", parent.display()))?;
    }
    let ts = chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let line = format!("{{\"ts\":\"{ts}\",\"draft_n\":{draft_n},\"draft_n_accepted\":{draft_n_accepted}}}\n");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .with_context(|| format!("failed to open metrics log {}", path.display()))?;
    file.write_all(line.as_bytes())
        .await
        .with_context(|| format!("failed to write metrics log {}", path.display()))?;
    Ok(())
}

/// Spawn a non-blocking, bounded, coalescing, size-capped background writer
/// for real-time thinking inspection (`c.sh`).
/// Rotates `<path>` -> `<path>.1` once size reaches 10 MiB.
pub fn spawn_live_writer(path: std::path::PathBuf) -> tokio::sync::mpsc::Sender<String> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(LIVE_LOG_CHANNEL_CAP);
    tokio::spawn(async move {
        if let Some(parent) = path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        let mut rotated = path.clone();
        let mut os_name = path.as_os_str().to_os_string();
        os_name.push(".1");
        rotated.set_file_name(std::path::Path::new(&os_name).file_name().unwrap_or_default());

        let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
        else {
            return;
        };
        let mut written_bytes = file.metadata().await.map(|m| m.len()).unwrap_or(0);
        let mut batch = String::with_capacity(LIVE_LOG_COALESCE_BYTES);

        while let Some(chunk) = rx.recv().await {
            batch.clear();
            batch.push_str(&chunk);
            while batch.len() < LIVE_LOG_COALESCE_BYTES {
                match rx.try_recv() {
                    Ok(more) => batch.push_str(&more),
                    Err(_) => break,
                }
            }
            if written_bytes >= LIVE_LOG_MAX_BYTES {
                let _ = file.flush().await;
                drop(file);
                let _ = tokio::fs::rename(&path, &rotated).await;
                match OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .write(true)
                    .open(&path)
                    .await
                {
                    Ok(f) => {
                        file = f;
                        written_bytes = 0;
                    }
                    Err(_) => return,
                }
            }
            if file.write_all(batch.as_bytes()).await.is_ok() {
                written_bytes += batch.len() as u64;
                let _ = file.flush().await;
            }
        }
    });
    tx
}

pub fn live_emit(tx: &Option<tokio::sync::mpsc::Sender<String>>, text: &str) {
    if !text.is_empty() {
        if let Some(sender) = tx {
            let _ = sender.try_send(text.to_string());
        }
    }
}

/// Atomic JSON snapshot of current thinking blocks & verifier hits
/// consumed by Claude Code's 1s-refresh statusline.
///
/// `updated_at` is stamped on every state change (each scored block), so the
/// statusline must not use it for display. The two `*_at` fields carry the
/// actual event times: `last_hit_at` when a verifier hit is recorded, and
/// `last_hard_escape_at` when a hard escape fires.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LiveStateSnapshot {
    pub active: bool,
    pub blocks: usize,
    pub hits: usize,
    pub threshold: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_prob: Option<f32>,
    pub triggered: bool,
    pub updated_at: u64,
    /// Unix seconds of the most recent verifier hit; absent until the first hit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_hit_at: Option<u64>,
    /// Unix seconds of the most recent hard escape; absent until one fires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_hard_escape_at: Option<u64>,
}

pub async fn write_live_state_atomic(path: &Path, snapshot: &LiveStateSnapshot) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            tokio::fs::create_dir_all(parent)
                .await
                .with_context(|| format!("failed to create live state dir {}", parent.display()))?;
        }
    }
    let body = serde_json::to_vec(snapshot).context("failed to serialize live state snapshot")?;
    let mut tmp = path.to_path_buf();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sophia_live_state.json");
    tmp.set_file_name(format!("{file_name}.tmp.{}", uuid::Uuid::new_v4().simple()));
    tokio::fs::write(&tmp, &body)
        .await
        .with_context(|| format!("failed to write temp live state {}", tmp.display()))?;
    if let Err(e) = tokio::fs::rename(&tmp, path).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(e).with_context(|| format!("failed to rename live state to {}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn hard_pairs_ndjson_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "sophia_hard_pairs_test_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let recs = vec![HardPairRecord {
            timestamp: "2026-12-26T00:00:00Z".to_string(),
            session_id: "sess-1".to_string(),
            model: "local/test".to_string(),
            block_idx: 7,
            matched_idx: 3,
            sim_w25: 0.87,
            sim_prev: 0.72,
            st85_w10: 1,
            rev82_w25: 4,
            nnr_w25: 0.0,
            token_jaccard: 0.41,
            dist: 4,
            len_b: 120,
            matched_text: "matched sample".to_string(),
            prev2_text: "prev2 sample".to_string(),
            prev1_text: "prev1 sample".to_string(),
            current_text: "current sample".to_string(),
            p_loop: 0.52,
            action_taken: "continue".to_string(),
            collect_reason: "uncertain_band".to_string(),
            implicit_feedback: Some("ok".to_string()),
        }];
        append_hard_pairs(&path, &recs).await.unwrap();
        let text = tokio::fs::read_to_string(&path).await.unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: HardPairRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed, recs[0]);
        let _ = tokio::fs::remove_file(&path).await;
    }

    #[tokio::test]
    async fn live_state_atomic_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "sophia_live_state_test_{}.json",
            uuid::Uuid::new_v4().simple()
        ));
        let snap = LiveStateSnapshot {
            active: true,
            blocks: 18,
            hits: 2,
            threshold: 4,
            last_prob: Some(0.63),
            triggered: false,
            updated_at: 1_700_000_000,
            last_hit_at: Some(1_699_999_900),
            last_hard_escape_at: None,
        };
        write_live_state_atomic(&path, &snap).await.unwrap();
        let bytes = tokio::fs::read(&path).await.unwrap();
        let parsed: LiveStateSnapshot = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed, snap);
        let _ = tokio::fs::remove_file(&path).await;
    }
}
