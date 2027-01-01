use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, post};
use axum::Router;
use bytes::Bytes;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, info, warn};

use crate::config::Config;
use crate::embedder::Embedder;
use crate::gate::{GateDecision, GateOptions, TriggerReason, TwoStageGate, VerbatimLoopGuard};
use crate::logger::{
    append_hard_pairs, append_trace, live_emit, write_live_state_atomic, InterventionEvent,
    LoggedToolCall, TraceRecord,
};
use crate::tool_parser::{ParsedEvent, ToolCallStreamParser};
use crate::verifier::LoopVerifier;

#[derive(Debug, Clone)]
pub struct LastRequestMeta {
    pub timestamp_ms: u64,
    pub prompt_hash: u64,
    pub had_intervention: bool,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub embedder: Arc<dyn Embedder>,
    pub verifier: Option<Arc<dyn LoopVerifier>>,
    pub client: reqwest::Client,
    pub live_tx: Option<tokio::sync::mpsc::Sender<String>>,
    pub last_req: Arc<std::sync::Mutex<Option<LastRequestMeta>>>,
    pub cross_turn: Arc<std::sync::Mutex<crate::cross_turn::CrossTurnState>>,
}

/// FNV-1a 64-bit hash over the last user message JSON (zero extra deps).
pub(crate) fn hash_last_user_prompt(messages: &Value) -> u64 {
    let payload = messages
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .rev()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        })
        .map(|m| m.to_string())
        .unwrap_or_default();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in payload.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub(crate) fn compute_implicit_feedback(
    last_req: &std::sync::Mutex<Option<LastRequestMeta>>,
    prompt_hash: u64,
    client_aborted: bool,
    had_intervention: bool,
) -> &'static str {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let mut guard = match last_req.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    let label = if client_aborted {
        "client_aborted"
    } else if let Some(prev) = guard.as_ref() {
        if prev.had_intervention
            && prev.prompt_hash == prompt_hash
            && now_ms.saturating_sub(prev.timestamp_ms) <= 45_000
        {
            "rapid_retry_after_intervention"
        } else if had_intervention {
            "completed_after_intervention"
        } else {
            "ok"
        }
    } else if had_intervention {
        "completed_after_intervention"
    } else {
        "ok"
    };
    *guard = Some(LastRequestMeta {
        timestamp_ms: now_ms,
        prompt_hash,
        had_intervention,
    });
    label
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/messages", post(crate::anthropic::handle_messages))
        .route("/v1/responses", post(crate::responses::handle_responses))
        .fallback(any(handle_passthrough))
        .with_state(state)
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

pub(crate) fn forward_request_headers(headers: &HeaderMap) -> reqwest::header::HeaderMap {
    let mut out = reqwest::header::HeaderMap::new();
    for (k, v) in headers.iter() {
        if !is_hop_by_hop(k.as_str()) {
            out.append(k.clone(), v.clone());
        }
    }
    out
}

pub(crate) fn forward_response_headers(headers: &reqwest::header::HeaderMap) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (k, v) in headers.iter() {
        if !is_hop_by_hop(k.as_str()) {
            if let (Ok(name), Ok(val)) = (
                HeaderName::from_bytes(k.as_str().as_bytes()),
                HeaderValue::from_bytes(v.as_bytes()),
            ) {
                out.append(name, val);
            }
        }
    }
    out
}

/// Estimate a sensible thinking_token_budget when the client omits one.
fn estimate_thinking_budget(body: &Value) -> u64 {
    let has_tools = body
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let last_user_text = body
        .get("messages")
        .and_then(|v| v.as_array())
        .and_then(|msgs| {
            msgs.iter().rev().find_map(|m| {
                if m.get("role").and_then(|r| r.as_str()) == Some("user") {
                    match m.get("content") {
                        Some(Value::String(s)) => Some(s.clone()),
                        Some(Value::Array(parts)) => {
                            let joined = parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                                .collect::<Vec<_>>()
                                .join(" ");
                            Some(joined)
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            })
        })
        .unwrap_or_default();

    let char_len = last_user_text.chars().count();
    let lower = last_user_text.to_ascii_lowercase();
    const COMPLEX_KW: &[&str] = &[
        "```",
        "proof",
        "prove",
        "algorithm",
        "debug",
        "refactor",
        "benchmark",
        "architecture",
        "증명",
        "최적화",
        "디버깅",
        "구현",
        "아키텍처",
        "리팩토링",
    ];
    let is_complex = char_len > 800 || COMPLEX_KW.iter().any(|kw| lower.contains(kw));

    if is_complex {
        24576
    } else if has_tools {
        12288
    } else if char_len <= 200 {
        4096
    } else {
        8192
    }
}

async fn handle_passthrough(State(state): State<AppState>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let url = format!("{}{}", state.config.upstream.trim_end_matches('/'), path_and_query);

    let body_bytes = match axum::body::to_bytes(body, 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("failed reading body: {e}")).into_response();
        }
    };

    let req_builder = state
        .client
        .request(parts.method, &url)
        .headers(forward_request_headers(&parts.headers))
        .body(body_bytes);

    match req_builder.send().await {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = forward_response_headers(resp.headers());
            let stream = resp.bytes_stream();
            let mut axum_resp = Response::new(Body::from_stream(stream));
            *axum_resp.status_mut() = status;
            *axum_resp.headers_mut() = resp_headers;
            axum_resp
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            format!("upstream request failed ({url}): {e}"),
        )
            .into_response(),
    }
}

async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut parsed_body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")).into_response();
        }
    };

    // Item 6: Dynamic thinking_token_budget injection when client omits it
    let mut dynamic_budget: Option<u64> = None;
    let mut body_changed = false;
    if state.config.dynamic_budget_enabled()
        && parsed_body.get("thinking_token_budget").is_none()
    {
        let est = estimate_thinking_budget(&parsed_body);
        if let Some(obj) = parsed_body.as_object_mut() {
            obj.insert("thinking_token_budget".to_string(), json!(est));
            dynamic_budget = Some(est);
            body_changed = true;
        }
    }

    let is_stream = parsed_body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let turn_prep = if is_stream {
        let prep = crate::cross_turn::prepare_request_for_turn(
            &state.cross_turn,
            &mut parsed_body,
            crate::cross_turn::ApiDialect::OpenAi,
            &state.config,
        );
        if prep.modified {
            body_changed = true;
            info!(
                api = "openai",
                prior_escapes = prep.prior_escapes,
                cleaned_turns = prep.cleaned_turns_count,
                stripped_history = prep.stripped_history_count,
                injected_pivot = prep.injected_pivot,
                "applied cross-turn thinking cleanup/escalation"
            );
        }
        prep
    } else {
        crate::cross_turn::TurnPrepareResult::default()
    };

    let out_body: Bytes = if body_changed {
        Bytes::from(serde_json::to_vec(&parsed_body).unwrap_or_else(|_| body.to_vec()))
    } else {
        body
    };

    let upstream_url = format!(
        "{}/v1/chat/completions",
        state.config.upstream.trim_end_matches('/')
    );
    let mut fwd_headers = forward_request_headers(&headers);
    fwd_headers.remove(reqwest::header::CONTENT_TYPE);

    if !is_stream {
        return match state
            .client
            .post(&upstream_url)
            .headers(fwd_headers)
            .header("content-type", "application/json")
            .body(out_body)
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                let resp_headers = forward_response_headers(resp.headers());
                let mut axum_resp = Response::new(Body::from_stream(resp.bytes_stream()));
                *axum_resp.status_mut() = status;
                *axum_resp.headers_mut() = resp_headers;
                axum_resp
            }
            Err(e) => (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response(),
        };
    }

    let upstream_resp = match state
        .client
        .post(&upstream_url)
        .headers(fwd_headers.clone())
        .header("content-type", "application/json")
        .body(out_body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response();
        }
    };

    if !upstream_resp.status().is_success() {
        let status = upstream_resp.status();
        let resp_headers = forward_response_headers(upstream_resp.headers());
        let mut axum_resp = Response::new(Body::from_stream(upstream_resp.bytes_stream()));
        *axum_resp.status_mut() = status;
        *axum_resp.headers_mut() = resp_headers;
        return axum_resp;
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
    tokio::spawn(run_gated_stream(
        state,
        fwd_headers,
        parsed_body,
        dynamic_budget,
        turn_prep,
        upstream_resp,
        tx,
    ));

    let stream = ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("connection", "keep-alive")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn sse_data_bytes(payload: &str) -> Bytes {
    Bytes::from(format!("data: {payload}\n\n"))
}

fn make_usage_chunk_json(
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens)
        }
    })
    .to_string()
}

fn make_chunk_json(id: &str, created: u64, model: &str, delta: Value, finish_reason: Value) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
    .to_string()
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Find the earliest SSE event terminator (`\n\n` or `\r\n\r\n`) in raw bytes.
/// Returns `(content_end_offset, separator_len)`.
pub(crate) fn find_sse_event_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] == b'\n' && buf[i + 1] == b'\n' {
            return Some((i, 2));
        }
        if i + 3 < buf.len()
            && buf[i] == b'\r'
            && buf[i + 1] == b'\n'
            && buf[i + 2] == b'\r'
            && buf[i + 3] == b'\n'
        {
            return Some((i, 4));
        }
        i += 1;
    }
    None
}

/// Extract `(event_name, data_str)` pairs from an incrementally filled byte buffer,
/// decoding UTF-8 only at complete SSE event boundaries so multi-byte characters
/// split across HTTP chunks never get corrupted.
pub(crate) fn drain_named_sse_events(buffer: &mut Vec<u8>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    while let Some((pos, sep_len)) = find_sse_event_end(buffer) {
        let raw_bytes: Vec<u8> = buffer.drain(..pos + sep_len).collect();
        let raw = String::from_utf8_lossy(&raw_bytes[..pos]);
        let mut event_name = String::new();
        let mut data_lines = Vec::new();
        for line in raw.lines() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if let Some(rest) = line.strip_prefix("event:") {
                event_name = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if !data_lines.is_empty() {
            out.push((event_name, data_lines.join("\n")));
        }
    }
    out
}

/// Extract SSE `data: ...` payloads from an incrementally filled byte buffer,
/// decoding UTF-8 only at complete event boundaries so multi-byte characters
/// split across HTTP chunks never get corrupted.
pub(crate) fn drain_sse_events(buffer: &mut Vec<u8>) -> Vec<String> {
    let mut events = Vec::new();
    while let Some((pos, sep_len)) = find_sse_event_end(buffer) {
        let raw_bytes: Vec<u8> = buffer.drain(..pos + sep_len).collect();
        let raw_event = String::from_utf8_lossy(&raw_bytes[..pos]);
        let mut data_lines = Vec::new();
        for line in raw_event.lines() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if !data_lines.is_empty() {
            events.push(data_lines.join("\n"));
        }
    }
    events
}

/// Incremental splitter for `</think>` across chunk boundaries.
pub(crate) struct ThinkEndSplitter {
    buf: String,
    closed: bool,
}

impl ThinkEndSplitter {
    const TAG: &'static str = "</think>";

    pub(crate) fn new() -> Self {
        Self {
            buf: String::new(),
            closed: false,
        }
    }

    /// Returns `(reasoning_part, post_think_part)`.
    pub(crate) fn push(&mut self, piece: &str) -> (String, String) {
        if self.closed {
            return (String::new(), piece.to_string());
        }
        self.buf.push_str(piece);
        if let Some(idx) = self.buf.find(Self::TAG) {
            let before = self.buf[..idx].to_string();
            let after = self.buf[idx + Self::TAG.len()..].to_string();
            self.buf.clear();
            self.closed = true;
            return (before, after);
        }

        // Hold back only a trailing suffix that could be a partial `</think>`.
        let max_hold = Self::TAG.len() - 1;
        let mut hold = 0usize;
        let tail_start = self.buf.len().saturating_sub(max_hold);
        for (bi, _) in self.buf.char_indices() {
            if bi < tail_start {
                continue;
            }
            if Self::TAG.starts_with(&self.buf[bi..]) {
                hold = self.buf.len() - bi;
                break;
            }
        }
        let emit_len = self.buf.len() - hold;
        let emit = self.buf[..emit_len].to_string();
        self.buf.drain(..emit_len);
        (emit, String::new())
    }

    pub(crate) fn flush(&mut self) -> (String, String) {
        if self.closed {
            return (String::new(), String::new());
        }
        let rem = std::mem::take(&mut self.buf);
        (rem, String::new())
    }
}

pub(crate) fn reason_to_event(
    kind: &str,
    reason: &TriggerReason,
    trigger_char_offset: usize,
    injected_text: String,
) -> InterventionEvent {
    match reason {
        TriggerReason::SemanticLoop {
            similarity,
            streak,
            matched_block,
            trigger_marker,
        } => InterventionEvent {
            kind: kind.to_string(),
            reason: reason.kind_str().to_string(),
            trigger_char_offset,
            trigger_marker: trigger_marker.clone(),
            similarity: Some(*similarity),
            streak: *streak,
            matched_block: Some(*matched_block),
            converged_answer: None,
            verifier_prob: None,
            injected_text,
        },
        TriggerReason::AnswerConvergence {
            answer,
            streak,
            trigger_marker,
        } => InterventionEvent {
            kind: kind.to_string(),
            reason: reason.kind_str().to_string(),
            trigger_char_offset,
            trigger_marker: trigger_marker.clone(),
            similarity: None,
            streak: *streak,
            matched_block: None,
            converged_answer: Some(answer.clone()),
            verifier_prob: None,
            injected_text,
        },
        TriggerReason::VerifierLoop {
            similarity,
            revisit,
            verifier_prob,
            hits,
            matched_block,
            trigger_marker,
            ..
        } => InterventionEvent {
            kind: kind.to_string(),
            reason: reason.kind_str().to_string(),
            trigger_char_offset,
            trigger_marker: trigger_marker.clone(),
            similarity: Some(*similarity),
            streak: (*hits).max(*revisit),
            matched_block: Some(*matched_block),
            converged_answer: None,
            verifier_prob: Some(*verifier_prob),
            injected_text,
        },
        TriggerReason::ThinkingBudgetExhausted { .. } => InterventionEvent {
            kind: kind.to_string(),
            reason: reason.kind_str().to_string(),
            trigger_char_offset,
            trigger_marker: None,
            similarity: None,
            streak: 0,
            matched_block: None,
            converged_answer: None,
            verifier_prob: None,
            injected_text,
        },
        TriggerReason::MacroZlibLoop {
            novelty, consec, ..
        } => InterventionEvent {
            kind: kind.to_string(),
            reason: reason.kind_str().to_string(),
            trigger_char_offset,
            trigger_marker: None,
            similarity: Some(*novelty),
            streak: *consec,
            matched_block: None,
            converged_answer: None,
            verifier_prob: None,
            injected_text,
        },
    }
}

pub(crate) fn format_reason_brief(reason: &TriggerReason) -> String {
    match reason {
        TriggerReason::SemanticLoop {
            similarity,
            streak,
            matched_block,
            ..
        } => format!("sim={similarity:.3}, streak={streak}, matched_block={matched_block}"),
        TriggerReason::AnswerConvergence { answer, streak, .. } => {
            format!("answer_converged='{answer}', streak={streak}")
        }
        TriggerReason::VerifierLoop {
            similarity,
            revisit,
            verifier_prob,
            hits,
            matched_block,
            safety_net,
            ..
        } => {
            let tag = if *safety_net { "safetynet" } else { "verifier" };
            format!("{tag} p={verifier_prob:.3}, hits={hits}, rev={revisit}, sim={similarity:.3}, matched_block={matched_block}")
        }
        TriggerReason::ThinkingBudgetExhausted {
            tokens_used,
            budget,
        } => format!("thinking_budget={tokens_used}/{budget}"),
        TriggerReason::MacroZlibLoop {
            novelty,
            consec,
            chars,
        } => format!("macro_zlib zn={novelty:.3}, consec={consec}, chars={chars}"),
    }
}

/// Conservative streaming token estimator for budget enforcement:
/// 0 for empty strings, otherwise `ceil(chars / 4)` with a minimum of 1 token per non-empty SSE delta.
#[cfg(test)]
#[inline]
pub(crate) fn estimate_delta_tokens(piece: &str) -> u64 {
    if piece.is_empty() {
        0
    } else {
        ((piece.chars().count() as u64).div_ceil(4)).max(1)
    }
}

/// Streaming token estimator that accumulates total characters before dividing by 4,
/// avoiding per-chunk ceiling inflation across thousands of short SSE deltas.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct TokenEstimator {
    chars: u64,
    min_tokens: u64,
}

impl TokenEstimator {
    #[inline]
    pub fn add(&mut self, piece: &str) {
        self.chars = self.chars.saturating_add(piece.chars().count() as u64);
    }

    #[inline]
    pub fn sync_min_tokens(&mut self, tokens: u64) {
        if tokens > self.min_tokens {
            self.min_tokens = tokens;
        }
    }

    #[inline]
    pub fn tokens(&self) -> u64 {
        self.chars.div_ceil(4).max(self.min_tokens)
    }
}

#[inline]
fn has_nonempty_tools(request_body: &Value) -> bool {
    request_body
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
}

pub(crate) fn build_completion_body(
    model: &str,
    prompt: Value,
    request_body: &Value,
    default_max_tokens: u64,
    presence_penalty_floor: Option<f32>,
    tokens_already_generated: u64,
) -> Value {
    let mut comp_body = Map::new();
    comp_body.insert("model".to_string(), json!(model));
    comp_body.insert("prompt".to_string(), prompt);
    comp_body.insert("stream".to_string(), json!(true));
    let orig_max = request_body
        .get("max_tokens")
        .or_else(|| request_body.get("max_completion_tokens"))
        .or_else(|| request_body.get("max_output_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(default_max_tokens);
    let min_floor: u64 = if presence_penalty_floor.is_some() {
        64
    } else if has_nonempty_tools(request_body) {
        2048
    } else {
        512
    };
    let rem_max = orig_max
        .saturating_sub(tokens_already_generated)
        .max(min_floor)
        .min(orig_max);
    comp_body.insert("max_tokens".to_string(), json!(rem_max));

    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "cache_salt",
    ] {
        if let Some(val) = request_body.get(key) {
            if !val.is_null() {
                comp_body.insert(key.to_string(), val.clone());
            }
        }
    }

    if let Some(floor) = presence_penalty_floor {
        if floor > 0.0 {
            let current = comp_body
                .get("presence_penalty")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            if floor > current {
                comp_body.insert("presence_penalty".to_string(), json!(floor));
            }
        }
    }

    Value::Object(comp_body)
}

pub(crate) fn build_continuation_prompt(rendered_prompt: &str, accumulated_reasoning: &str, tail: &str) -> String {
    let mut prompt = rendered_prompt.to_string();
    if !prompt.ends_with("<think>") && !prompt.ends_with("<think>\n") {
        prompt.push_str("<think>\n");
    }
    prompt.push_str(accumulated_reasoning);
    if !prompt.ends_with('\n') && !tail.starts_with('\n') {
        prompt.push('\n');
    }
    prompt.push_str(tail);
    prompt
}

/// Send POST `/v1/completions` while emitting SSE comment keepalives (`: keepalive\n\n`)
/// every 2s so OpenAI clients do not hit idle stream timeouts during long prefills.
pub(crate) async fn send_openai_completion_with_keepalive(
    client: &reqwest::Client,
    url: &str,
    headers: reqwest::header::HeaderMap,
    body: &Value,
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut req_fut = Box::pin(client.post(url).headers(headers).json(body).send());
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(2));
    tick.tick().await; // skip immediate first tick
    loop {
        tokio::select! {
            res = &mut req_fut => return res,
            _ = tick.tick() => {
                let _ = tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await;
            }
        }
    }
}

async fn run_gated_stream(
    state: AppState,
    fwd_headers: reqwest::header::HeaderMap,
    request_body: Value,
    dynamic_budget: Option<u64>,
    turn_prep: crate::cross_turn::TurnPrepareResult,
    upstream_resp: reqwest::Response,
    tx: mpsc::Sender<Result<Bytes, Infallible>>,
) {
    let model = request_body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let messages = request_body
        .get("messages")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let tools = request_body
        .get("tools")
        .filter(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
        .cloned();

    let mut gate = TwoStageGate::new(GateOptions::from_config(&state.config));
    crate::gate::seed_event_times(&mut gate, &state.config.live_state);

    let mut chunk_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let mut created = now_unix_secs();
    let mut inline_think_open = false;
    let mut sse_buf: Vec<u8> = Vec::new();
    let mut byte_stream = upstream_resp.bytes_stream();
    let mut interventions: Vec<InterventionEvent> = Vec::new();
    let mut pending_decision: Option<GateDecision> = None;
    let mut live_header_sent = false;
    let mut client_aborted = false;
    let include_usage = request_body
        .pointer("/stream_options/include_usage")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut prompt_tokens: u64 = 0;
    let thinking_budget: Option<u64> = request_body
        .get("thinking_token_budget")
        .and_then(|v| v.as_u64())
        .or(dynamic_budget);
    let mut generated_est = TokenEstimator::default();
    let mut reasoning_est = TokenEstimator::default();

    'outer: while let Some(item) = byte_stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                warn!("upstream SSE stream read error: {e}");
                break;
            }
        };
        sse_buf.extend_from_slice(&bytes);

        for data in drain_sse_events(&mut sse_buf) {
            if data.trim() == "[DONE]" {
                if tx.send(Ok(sse_data_bytes("[DONE]"))).await.is_err() {
                    client_aborted = true;
                }
                break 'outer;
            }

            let Ok(chunk_json) = serde_json::from_str::<Value>(&data) else {
                if tx.send(Ok(sse_data_bytes(&data))).await.is_err() {
                    client_aborted = true;
                    break 'outer;
                }
                continue;
            };

            if let Some(id) = chunk_json.get("id").and_then(|v| v.as_str()) {
                chunk_id = id.to_string();
            }
            if let Some(ts) = chunk_json.get("created").and_then(|v| v.as_u64()) {
                created = ts;
            }

            let delta = chunk_json
                .pointer("/choices/0/delta")
                .cloned()
                .unwrap_or(Value::Null);

            if tx.send(Ok(sse_data_bytes(&data))).await.is_err() {
                debug!("client disconnected mid-stream");
                client_aborted = true;
                break 'outer;
            }

            if let Some(pt) = chunk_json
                .pointer("/usage/prompt_tokens")
                .and_then(|v| v.as_u64())
            {
                if pt > prompt_tokens {
                    prompt_tokens = pt;
                }
            }
            if let Some(comp_tok) = chunk_json
                .pointer("/usage/completion_tokens")
                .and_then(|v| v.as_u64())
            {
                generated_est.sync_min_tokens(comp_tok);
            }

            let mut reasoning_piece: Option<String> = delta
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            if reasoning_piece.is_none() {
                if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                    if let Some(idx) = content.find("<think>") {
                        inline_think_open = true;
                        let after = &content[idx + "<think>".len()..];
                        if let Some(end) = after.find("</think>") {
                            inline_think_open = false;
                            reasoning_piece = Some(after[..end].to_string());
                        } else {
                            reasoning_piece = Some(after.to_string());
                        }
                    } else if inline_think_open {
                        if let Some(end) = content.find("</think>") {
                            inline_think_open = false;
                            reasoning_piece = Some(content[..end].to_string());
                        } else {
                            reasoning_piece = Some(content.to_string());
                        }
                    } else if !content.is_empty() {
                        generated_est.add(content);
                    }
                }
            }

            if let Some(piece) = reasoning_piece {
                reasoning_est.add(&piece);
                generated_est.add(&piece);
                if !live_header_sent {
                    live_header_sent = true;
                    let ts = chrono::Local::now().format("%H:%M:%S");
                    live_emit(&state.live_tx, &format!("\n\n=== [{ts}] {model} (openai) ===\n"));
                    let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(true)).await;
                }
                live_emit(&state.live_tx, &piece);
                let prev_blocks = gate.blocks.len();
                let decision = TwoStageGate::push_reasoning_async(
                    &mut gate,
                    &piece,
                    &state.embedder,
                    &state.verifier,
                )
                .await;
                for hit_notice in gate.take_live_hit_notices() {
                    live_emit(&state.live_tx, &hit_notice);
                }
                if gate.blocks.len() != prev_blocks || !matches!(decision, GateDecision::Continue) {
                    let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(true)).await;
                }
                if !matches!(decision, GateDecision::Continue) {
                    pending_decision = Some(decision);
                    break 'outer;
                }
            }
        }
    }

    drop(byte_stream);

    // No intervention triggered on initial stream (including mid-stream client aborts)
    if pending_decision.is_none() || client_aborted {
        if !client_aborted && !tx.is_closed() && pending_decision.is_none() {
            crate::cross_turn::record_clean_turn(&state.cross_turn, turn_prep.conv_fingerprint);
        }
        if live_header_sent {
            let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(false)).await;
        }
        let should_log_hard = state.config.log_uncertain;
        let should_log_trace = state.config.log_all && !gate.accumulated_reasoning.is_empty();
        if should_log_hard || should_log_trace {
            let prompt_hash = hash_last_user_prompt(&messages);
            let had_intervention = gate.triggered || gate.pivots_used > 0;
            let feedback = compute_implicit_feedback(
                &state.last_req,
                prompt_hash,
                client_aborted || tx.is_closed(),
                had_intervention,
            );
            if should_log_hard {
                let sid = uuid::Uuid::new_v4().to_string();
                let pairs = gate.take_hard_pairs_for_log(&sid, &model, Some(feedback));
                if let Err(e) = append_hard_pairs(&state.config.hard_pairs_path, &pairs).await {
                    warn!("failed to append hard pairs log: {e}");
                }
            }
            if should_log_trace {
                let record = TraceRecord::new(
                    model,
                    state.config.upstream.clone(),
                    false,
                    gate.pivots_used,
                    None,
                    dynamic_budget,
                    state.config.sim_threshold,
                    state.config.streak_trigger,
                    gate.similarities.clone(),
                    messages,
                    tools,
                    gate.finalize_blocks_for_log(),
                    gate.finalize_block_details_for_log(),
                    interventions,
                    gate.accumulated_reasoning,
                    None,
                    String::new(),
                    Vec::new(),
                    request_body.get("temperature").and_then(|v| v.as_f64()),
                    request_body.get("top_p").and_then(|v| v.as_f64()),
                );
                if let Err(e) = append_trace(&state.config.log_path, &record).await {
                    warn!("failed to append trace log: {e}");
                }
            }
        }
        return;
    }

    // Cache rendered template across Soft Pivot and Hard Escape
    let rendered_prompt = match call_apply_template(&state, &fwd_headers, &request_body).await {
        Ok(p) => p,
        Err(e) => {
            warn!("apply-template failed: {e}");
            let err_chunk = make_chunk_json(
                &chunk_id,
                created,
                &model,
                json!({ "content": format!("\n[sophia-gate error: {e}]") }),
                json!("stop"),
            );
            let _ = tx.send(Ok(sse_data_bytes(&err_chunk))).await;
            let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
            return;
        }
    };

    let comp_url = format!(
        "{}/v1/completions",
        state.config.upstream.trim_end_matches('/')
    );
    let mut escaped_content = String::new();
    let mut escaped_tool_calls: Vec<LoggedToolCall> = Vec::new();
    let mut tool_index: usize = 0;
    let mut hard_escape_reason: Option<String> = None;

    // Loop handles 0..=max_pivots Soft Pivots and at most 1 Hard Escape
    'intervene: while let Some(decision) = pending_decision.take() {
        match decision {
            GateDecision::Continue => break,
            GateDecision::SoftPivot {
                reason,
                pivot_index,
                trigger_char_offset,
            } => {
                let brief = format_reason_brief(&reason);
                info!(
                    model = %model,
                    pivot = pivot_index,
                    reason = %reason.kind_str(),
                    detail = %brief,
                    "loop detected; injecting soft pivot"
                );
                interventions.push(reason_to_event(
                    "soft_pivot",
                    &reason,
                    trigger_char_offset,
                    state.config.pivot_text.clone(),
                ));

                let notice = format!(
                    "\n[sophia-gate: soft pivot #{pivot_index} ({brief}), redirecting]\n"
                );
                live_emit(&state.live_tx, &notice);
                let notice_chunk = make_chunk_json(
                    &chunk_id,
                    created,
                    &model,
                    json!({ "reasoning_content": notice }),
                    Value::Null,
                );
                if tx.send(Ok(sse_data_bytes(&notice_chunk))).await.is_err() {
                    client_aborted = true;
                    break 'intervene;
                }

                // Build continuation prompt with pivot text and elevated presence_penalty (Item 5)
                let continuation_prompt = build_continuation_prompt(
                    &rendered_prompt.prompt,
                    &gate.accumulated_reasoning,
                    &state.config.pivot_text,
                );
                let resolved_prompt = resolve_completion_prompt(
                    &state,
                    &fwd_headers,
                    &continuation_prompt,
                    rendered_prompt.sentinel.as_deref(),
                )
                .await;
                gate.record_pivot_text(&state.config.pivot_text);
                reasoning_est.add(&state.config.pivot_text);
                generated_est.add(&state.config.pivot_text);

                let comp_body = build_completion_body(
                    &model,
                    resolved_prompt,
                    &request_body,
                    state.config.escape_max_tokens,
                    Some(state.config.pivot_presence_penalty),
                    generated_est.tokens(),
                );
                let comp_resp = match send_openai_completion_with_keepalive(
                    &state.client,
                    &comp_url,
                    fwd_headers.clone(),
                    &comp_body,
                    &tx,
                )
                .await
                {
                    Ok(r) if r.status().is_success() => r,
                    Ok(r) => {
                        let status = r.status();
                        let err_text = r.text().await.unwrap_or_default();
                        warn!("soft pivot /v1/completions returned {status}: {err_text}");
                        let err_chunk = make_chunk_json(
                            &chunk_id,
                            created,
                            &model,
                            json!({ "content": format!("\n[sophia-gate pivot HTTP {status}]") }),
                            json!("stop"),
                        );
                        let _ = tx.send(Ok(sse_data_bytes(&err_chunk))).await;
                        let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("soft pivot /v1/completions failed: {e}");
                        let err_chunk = make_chunk_json(
                            &chunk_id,
                            created,
                            &model,
                            json!({ "content": format!("\n[sophia-gate pivot error: {e}]") }),
                            json!("stop"),
                        );
                        let _ = tx.send(Ok(sse_data_bytes(&err_chunk))).await;
                        let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                        break 'intervene;
                    }
                };

                let mut splitter = ThinkEndSplitter::new();
                let mut parser = ToolCallStreamParser::with_tools(tools.as_ref());
                let mut comp_sse_buf: Vec<u8> = Vec::new();
                let mut comp_stream = comp_resp.bytes_stream();
                let mut escalated = false;

                let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(2));
                keepalive.tick().await;
                'pivot_loop: loop {
                    let item = tokio::select! {
                        next = comp_stream.next() => match next {
                            Some(it) => it,
                            None => break,
                        },
                        _ = keepalive.tick() => {
                            if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                                client_aborted = true;
                                break 'intervene;
                            }
                            continue;
                        }
                    };
                    let bytes = match item {
                        Ok(b) => b,
                        Err(e) => {
                            warn!("soft pivot SSE read error: {e}");
                            break;
                        }
                    };
                    comp_sse_buf.extend_from_slice(&bytes);

                    for data in drain_sse_events(&mut comp_sse_buf) {
                        if data.trim() == "[DONE]" {
                            break 'pivot_loop;
                        }
                        let Ok(v) = serde_json::from_str::<Value>(&data) else {
                            continue;
                        };
                        let piece = v
                            .pointer("/choices/0/text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("");
                        if piece.is_empty() {
                            continue;
                        }
                        keepalive.reset();
                        let (r_part, c_part) = splitter.push(piece);
                        if !r_part.is_empty() {
                            reasoning_est.add(&r_part);
                            generated_est.add(&r_part);
                            live_emit(&state.live_tx, &r_part);
                            let rc = make_chunk_json(
                                &chunk_id,
                                created,
                                &model,
                                json!({ "reasoning_content": r_part }),
                                Value::Null,
                            );
                            if tx.send(Ok(sse_data_bytes(&rc))).await.is_err() {
                                client_aborted = true;
                                break 'intervene;
                            }
                            let prev_blocks = gate.blocks.len();
                            let next_d = TwoStageGate::push_reasoning_async(
                                &mut gate,
                                &r_part,
                                &state.embedder,
                                &state.verifier,
                            )
                            .await;
                            for hit_notice in gate.take_live_hit_notices() {
                                live_emit(&state.live_tx, &hit_notice);
                            }
                            if gate.blocks.len() != prev_blocks || !matches!(next_d, GateDecision::Continue) {
                                let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(true)).await;
                            }
                            if !matches!(next_d, GateDecision::Continue) {
                                pending_decision = Some(next_d);
                                escalated = true;
                                break 'pivot_loop;
                            }
                            if let Some(budget) = thinking_budget {
                                let r_tok = reasoning_est.tokens();
                                if r_tok >= budget {
                                    gate.note_hard_escape();
                                    pending_decision = Some(GateDecision::HardEscape {
                                        reason: TriggerReason::ThinkingBudgetExhausted {
                                            tokens_used: r_tok,
                                            budget,
                                        },
                                        trigger_char_offset: gate
                                            .accumulated_reasoning
                                            .chars()
                                            .count(),
                                    });
                                    escalated = true;
                                    break 'pivot_loop;
                                }
                            }
                        }
                        if !c_part.is_empty() {
                            generated_est.add(&c_part);
                            let events = parser.push(&c_part);
                            if !emit_parsed_events(
                                events,
                                &tx,
                                &chunk_id,
                                created,
                                &model,
                                &mut escaped_content,
                                &mut escaped_tool_calls,
                                &mut tool_index,
                            )
                            .await
                            {
                                client_aborted = true;
                                break 'intervene;
                            }
                        }
                    }
                }

                drop(comp_stream);
                if escalated {
                    continue;
                }

                let (tail_r, _) = splitter.flush();
                if !tail_r.is_empty() {
                    generated_est.add(&tail_r);
                    let rc = make_chunk_json(
                        &chunk_id,
                        created,
                        &model,
                        json!({ "reasoning_content": tail_r }),
                        Value::Null,
                    );
                    if tx.send(Ok(sse_data_bytes(&rc))).await.is_err() {
                        client_aborted = true;
                        break 'intervene;
                    }
                }
                let remaining = parser.flush();
                if !emit_parsed_events(
                    remaining,
                    &tx,
                    &chunk_id,
                    created,
                    &model,
                    &mut escaped_content,
                    &mut escaped_tool_calls,
                    &mut tool_index,
                )
                .await
                {
                    client_aborted = true;
                    break 'intervene;
                }

                let finish_reason = if escaped_tool_calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                };
                let final_chunk = make_chunk_json(&chunk_id, created, &model, json!({}), json!(finish_reason));
                let _ = tx.send(Ok(sse_data_bytes(&final_chunk))).await;
                if include_usage {
                    let usage_chunk = make_usage_chunk_json(&chunk_id, created, &model, prompt_tokens, generated_est.tokens());
                    let _ = tx.send(Ok(sse_data_bytes(&usage_chunk))).await;
                }
                let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                break;
            }
            GateDecision::HardEscape {
                reason,
                trigger_char_offset,
            } => {
                let brief = format_reason_brief(&reason);
                hard_escape_reason = Some(reason.kind_str().to_string());
                let is_loop_esc = crate::cross_turn::is_loop_escape_reason(&reason);
                let esc_outcome = if is_loop_esc {
                    let topic_text = crate::cross_turn::extract_escape_topic_text(&gate, &reason);
                    let emb_clone = state.embedder.clone();
                    let topic_emb = tokio::task::spawn_blocking(move || emb_clone.embed(&topic_text).ok())
                        .await
                        .ok()
                        .flatten();
                    Some(crate::cross_turn::record_hard_escape(
                        &state.cross_turn,
                        turn_prep.conv_fingerprint,
                        turn_prep.entry_msg_len,
                        topic_emb,
                        &state.config,
                    ))
                } else {
                    None
                };
                let clear_curr_think = esc_outcome
                    .map(|o| o.clear_current_thinking)
                    .unwrap_or(false);
                let use_escalated_esc = esc_outcome
                    .map(|o| o.use_escalated_escape)
                    .unwrap_or(false);
                let escape_text = if use_escalated_esc {
                    state.config.escalated_escape_text_for(tools.is_some())
                } else {
                    state.config.escape_text_for(tools.is_some())
                };
                let reasoning_for_escape = if clear_curr_think {
                    ""
                } else {
                    gate.reasoning_for_hard_escape(&reason)
                };
                if is_loop_esc && state.config.cross_turn_cleanup {
                    crate::cross_turn::record_excised_thinking(
                        &state.cross_turn,
                        turn_prep.conv_fingerprint,
                        turn_prep.entry_msg_len,
                        &gate.accumulated_reasoning,
                        reasoning_for_escape,
                    );
                }
                let notice = if let Some(o) = esc_outcome {
                    if o.clear_current_thinking {
                        info!(
                            model = %model,
                            reason = %reason.kind_str(),
                            detail = %brief,
                            blocks = gate.blocks.len(),
                            consecutive_escapes = o.consecutive_escapes,
                            "escalated hard escape; clearing entire <think> and forcing strategy switch"
                        );
                        format!("\n[sophia-gate: hard escape #{n} ({brief}), clearing <think> and forcing strategy switch]\n", n = o.consecutive_escapes)
                    } else {
                        info!(
                            model = %model,
                            reason = %reason.kind_str(),
                            detail = %brief,
                            blocks = gate.blocks.len(),
                            consecutive_escapes = o.consecutive_escapes,
                            "hard escape triggered; closing </think> and finalizing"
                        );
                        format!("\n[sophia-gate: hard escape ({brief}), finalizing]\n")
                    }
                } else {
                    info!(
                        model = %model,
                        reason = %reason.kind_str(),
                        detail = %brief,
                        blocks = gate.blocks.len(),
                        "hard escape triggered; closing </think> and finalizing"
                    );
                    format!("\n[sophia-gate: hard escape ({brief}), finalizing]\n")
                };
                interventions.push(reason_to_event(
                    "hard_escape",
                    &reason,
                    trigger_char_offset,
                    escape_text.to_string(),
                ));

                live_emit(&state.live_tx, &notice);
                let notice_chunk = make_chunk_json(
                    &chunk_id,
                    created,
                    &model,
                    json!({ "reasoning_content": notice }),
                    Value::Null,
                );
                if tx.send(Ok(sse_data_bytes(&notice_chunk))).await.is_err() {
                    client_aborted = true;
                    break 'intervene;
                }

                if reasoning_for_escape.len() < gate.accumulated_reasoning.len() {
                    info!(
                        model = %model,
                        api = "openai",
                        kept_bytes = reasoning_for_escape.len(),
                        orig_bytes = gate.accumulated_reasoning.len(),
                        cleared_all = clear_curr_think,
                        "KV rollback excised loop tail before HardEscape"
                    );
                }
                let continuation_prompt = build_continuation_prompt(
                    &rendered_prompt.prompt,
                    reasoning_for_escape,
                    escape_text,
                );
                let resolved_prompt = resolve_completion_prompt(
                    &state,
                    &fwd_headers,
                    &continuation_prompt,
                    rendered_prompt.sentinel.as_deref(),
                )
                .await;
                generated_est.add(escape_text);

                // Keep original presence_penalty for final answer generation
                let comp_body = build_completion_body(
                    &model,
                    resolved_prompt,
                    &request_body,
                    state.config.escape_max_tokens,
                    None,
                    generated_est.tokens(),
                );
                let comp_resp = match send_openai_completion_with_keepalive(
                    &state.client,
                    &comp_url,
                    fwd_headers.clone(),
                    &comp_body,
                    &tx,
                )
                .await
                {
                    Ok(r) if r.status().is_success() => r,
                    Ok(r) => {
                        let status = r.status();
                        let err_text = r.text().await.unwrap_or_default();
                        warn!("continuation /v1/completions returned {status}: {err_text}");
                        let err_chunk = make_chunk_json(
                            &chunk_id,
                            created,
                            &model,
                            json!({ "content": format!("\n[sophia-gate continuation HTTP {status}]") }),
                            json!("stop"),
                        );
                        let _ = tx.send(Ok(sse_data_bytes(&err_chunk))).await;
                        let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("continuation /v1/completions failed: {e}");
                        let err_chunk = make_chunk_json(
                            &chunk_id,
                            created,
                            &model,
                            json!({ "content": format!("\n[sophia-gate continuation error: {e}]") }),
                            json!("stop"),
                        );
                        let _ = tx.send(Ok(sse_data_bytes(&err_chunk))).await;
                        let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                        break 'intervene;
                    }
                };

                let mut parser = ToolCallStreamParser::with_tools(tools.as_ref());
                let mut verbatim_guard = VerbatimLoopGuard::new();
                let mut verbatim_stopped = false;
                let mut comp_sse_buf: Vec<u8> = Vec::new();
                let mut comp_stream = comp_resp.bytes_stream();

                let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(2));
                keepalive.tick().await;
                'comp_loop: loop {
                    let item = tokio::select! {
                        next = comp_stream.next() => match next {
                            Some(it) => it,
                            None => break,
                        },
                        _ = keepalive.tick() => {
                            if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                                client_aborted = true;
                                break 'intervene;
                            }
                            continue;
                        }
                    };
                    let bytes = match item {
                        Ok(b) => b,
                        Err(e) => {
                            warn!("continuation SSE read error: {e}");
                            break;
                        }
                    };
                    comp_sse_buf.extend_from_slice(&bytes);

                    for data in drain_sse_events(&mut comp_sse_buf) {
                        if data.trim() == "[DONE]" {
                            break;
                        }
                        let Ok(v) = serde_json::from_str::<Value>(&data) else {
                            continue;
                        };
                        let piece = v
                            .pointer("/choices/0/text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("");
                        if piece.is_empty() {
                            continue;
                        }
                        keepalive.reset();
                        generated_est.add(piece);
                        let events = parser.push(piece);
                        let mut to_emit = Vec::with_capacity(events.len());
                        for ev in events {
                            match ev {
                                ParsedEvent::ToolCall { .. } => {
                                    verbatim_guard.reset();
                                    to_emit.push(ev);
                                }
                                ParsedEvent::Content(ref text) => {
                                    if verbatim_guard.push_content(text) {
                                        verbatim_stopped = true;
                                        break;
                                    }
                                    to_emit.push(ev);
                                }
                            }
                        }
                        if !to_emit.is_empty()
                            && !emit_parsed_events(
                                to_emit,
                                &tx,
                                &chunk_id,
                                created,
                                &model,
                                &mut escaped_content,
                                &mut escaped_tool_calls,
                                &mut tool_index,
                            )
                            .await
                        {
                            client_aborted = true;
                            break 'intervene;
                        }
                        if verbatim_stopped {
                            warn!(
                                model = %model,
                                api = "openai",
                                "post-escape content verbatim loop detected; stopping stream"
                            );
                            live_emit(
                                &state.live_tx,
                                "\n[sophia-gate: post-escape content verbatim loop stopped]\n",
                            );
                            break 'comp_loop;
                        }
                    }
                }

                if !verbatim_stopped {
                    let remaining = parser.flush();
                    if !emit_parsed_events(
                        remaining,
                        &tx,
                        &chunk_id,
                        created,
                        &model,
                        &mut escaped_content,
                        &mut escaped_tool_calls,
                        &mut tool_index,
                    )
                    .await
                    {
                        client_aborted = true;
                        break 'intervene;
                    }
                }

                let finish_reason = if escaped_tool_calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                };
                let final_chunk = make_chunk_json(&chunk_id, created, &model, json!({}), json!(finish_reason));
                let _ = tx.send(Ok(sse_data_bytes(&final_chunk))).await;
                if include_usage {
                    let usage_chunk = make_usage_chunk_json(&chunk_id, created, &model, prompt_tokens, generated_est.tokens());
                    let _ = tx.send(Ok(sse_data_bytes(&usage_chunk))).await;
                }
                let _ = tx.send(Ok(sse_data_bytes("[DONE]"))).await;
                break;
            }
        }
    }

    // Log whenever triggered, pivoted, or log_all is enabled
    if live_header_sent {
        let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(false)).await;
    }
    let should_log_hard = state.config.log_uncertain;
    let should_log_trace = gate.triggered || gate.pivots_used > 0 || state.config.log_all;
    if should_log_hard || should_log_trace {
        let prompt_hash = hash_last_user_prompt(&messages);
        let had_intervention = gate.triggered || gate.pivots_used > 0;
        let feedback = compute_implicit_feedback(
            &state.last_req,
            prompt_hash,
            client_aborted || tx.is_closed(),
            had_intervention,
        );
        if should_log_hard {
            let sid = uuid::Uuid::new_v4().to_string();
            let pairs = gate.take_hard_pairs_for_log(&sid, &model, Some(feedback));
            if let Err(e) = append_hard_pairs(&state.config.hard_pairs_path, &pairs).await {
                warn!("failed to write hard pairs log to {}: {e}", state.config.hard_pairs_path.display());
            }
        }
    }
    if should_log_trace {
        let has_tools = tools.is_some();
        let record = TraceRecord::new(
            model,
            state.config.upstream.clone(),
            gate.triggered,
            gate.pivots_used,
            hard_escape_reason,
            dynamic_budget,
            state.config.sim_threshold,
            state.config.streak_trigger,
            gate.similarities.clone(),
            messages,
            tools,
            gate.finalize_blocks_for_log(),
            gate.finalize_block_details_for_log(),
            interventions,
            gate.accumulated_reasoning,
            if gate.triggered {
                Some(state.config.escape_text_for(has_tools).to_string())
            } else {
                None
            },
            escaped_content,
            escaped_tool_calls,
            request_body.get("temperature").and_then(|v| v.as_f64()),
            request_body.get("top_p").and_then(|v| v.as_f64()),
        );
        if let Err(e) = append_trace(&state.config.log_path, &record).await {
            warn!("failed to write trace record to {}: {e}", state.config.log_path.display());
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn emit_parsed_events(
    events: Vec<ParsedEvent>,
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
    chunk_id: &str,
    created: u64,
    model: &str,
    escaped_content: &mut String,
    escaped_tool_calls: &mut Vec<LoggedToolCall>,
    tool_index: &mut usize,
) -> bool {
    for ev in events {
        match ev {
            ParsedEvent::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                escaped_content.push_str(&text);
                let chunk = make_chunk_json(
                    chunk_id,
                    created,
                    model,
                    json!({ "content": text }),
                    Value::Null,
                );
                if tx.send(Ok(sse_data_bytes(&chunk))).await.is_err() {
                    return false;
                }
            }
            ParsedEvent::ToolCall {
                id,
                name,
                arguments_json,
            } => {
                let idx = *tool_index;
                *tool_index += 1;
                escaped_tool_calls.push(LoggedToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments_json.clone(),
                });
                let chunk = make_chunk_json(
                    chunk_id,
                    created,
                    model,
                    json!({
                        "tool_calls": [{
                            "index": idx,
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments_json
                            }
                        }]
                    }),
                    Value::Null,
                );
                if tx.send(Ok(sse_data_bytes(&chunk))).await.is_err() {
                    return false;
                }
            }
        }
    }
    true
}

/// Fallback Qwen ChatML renderer used only when an upstream server lacks `POST /apply-template`
/// (e.g., vLLM, SGLang, LM Studio, Ollama returning 404/405/501).
/// Never runs on Splash / llama-server when `/apply-template` succeeds.
pub(crate) fn render_qwen_chatml_prompt(payload: &Value) -> String {
    let content_to_text = |val: Option<&Value>| -> String {
        match val {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        }
    };

    let mut out = String::new();
    let msgs = payload
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    let tools = payload
        .get("tools")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty());

    let mut sys_parts: Vec<String> = Vec::new();
    let mut start_idx = 0usize;
    if let Some(first) = msgs.first() {
        if first.get("role").and_then(|r| r.as_str()) == Some("system") {
            let s = content_to_text(first.get("content"));
            if !s.is_empty() {
                sys_parts.push(s);
            }
            start_idx = 1;
        }
    }
    if let Some(tool_list) = tools {
        let mut block = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tool_list {
            if let Ok(line) = serde_json::to_string(t) {
                block.push_str(&line);
                block.push('\n');
            }
        }
        block.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        sys_parts.push(block);
    }
    if !sys_parts.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("<|im_end|>\n");
    }

    for m in &msgs[start_idx..] {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        match role {
            "tool" => {
                let body = content_to_text(m.get("content"));
                out.push_str("<|im_start|>user\n<tool_response>\n");
                out.push_str(&body);
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        out.push_str("<think>\n");
                        out.push_str(rc);
                        if !rc.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("</think>\n\n");
                    }
                }
                let text = content_to_text(m.get("content"));
                if !text.is_empty() {
                    out.push_str(&text);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let name = tc
                            .pointer("/function/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("tool");
                        let args_val = match tc.pointer("/function/arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!(s))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        let call_obj = json!({ "name": name, "arguments": args_val });
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("<tool_call>\n");
                        out.push_str(&call_obj.to_string());
                        out.push_str("\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            other => {
                let body = content_to_text(m.get("content"));
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&body);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    out.push_str("<|im_start|>assistant\n<think>\n");
    out
}

/// All 33 Qwen4 added tokens that Splash's `PromptTokenizer.quote` prevents
/// user/tool/template text from turning into real control tokens.
const QWEN_ADDED_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
];

pub(crate) struct RenderedTemplate {
    pub prompt: String,
    pub sentinel: Option<String>,
}

fn quote_string_special_tokens(s: &str, sentinel: &str) -> (String, bool) {
    if !s.contains('<') && !s.contains('\0') {
        return (s.to_string(), false);
    }
    let normalized = if s.contains('\0') {
        s.replace('\0', "\u{FFFD}")
    } else {
        s.to_string()
    };
    let mut quoted_any = false;
    let mut out = String::with_capacity(normalized.len());
    let mut pos = 0usize;
    let bytes = normalized.as_bytes();
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if let Some(&tok) = QWEN_ADDED_TOKENS
                .iter()
                .find(|t| normalized[pos..].starts_with(**t))
            {
                let split_rel = if tok.ends_with("|>") {
                    tok.len() - 2
                } else {
                    tok.len() - 1
                };
                out.push_str(&tok[..split_rel]);
                out.push_str(sentinel);
                out.push_str(&tok[split_rel..]);
                pos += tok.len();
                quoted_any = true;
                continue;
            }
        }
        let ch = normalized[pos..].chars().next().unwrap();
        out.push(ch);
        pos += ch.len_utf8();
    }
    (out, quoted_any)
}

fn quote_value_special_tokens(val: &Value, sentinel: &str) -> (Value, bool) {
    match val {
        Value::String(s) => {
            let (qs, changed) = quote_string_special_tokens(s, sentinel);
            (Value::String(qs), changed)
        }
        Value::Array(arr) => {
            let mut any = false;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let (qi, c) = quote_value_special_tokens(item, sentinel);
                any |= c;
                out.push(qi);
            }
            (Value::Array(out), any)
        }
        Value::Object(map) => {
            let mut any = false;
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let (qk, kc) = quote_string_special_tokens(k, sentinel);
                let (qv, vc) = quote_value_special_tokens(v, sentinel);
                any |= kc || vc;
                out.insert(qk, qv);
            }
            (Value::Object(out), any)
        }
        other => (other.clone(), false),
    }
}

/// Insert a unique sentinel inside any literal Qwen4 added tokens appearing inside
/// `messages`, `tools`, or `chat_template_kwargs` so `/apply-template` emits them
/// intact for split `/tokenize` encoding (matching Splash's `PromptTokenizer.quote`).
pub(crate) fn quote_payload_special_tokens(payload: &Value, sentinel: &str) -> (Value, bool) {
    let Some(map) = payload.as_object() else {
        return (payload.clone(), false);
    };
    let mut quoted_any = false;
    let mut out = Map::with_capacity(map.len());
    for (k, v) in map {
        if matches!(k.as_str(), "messages" | "tools" | "chat_template_kwargs") {
            let (qv, c) = quote_value_special_tokens(v, sentinel);
            quoted_any |= c;
            out.insert(k.clone(), qv);
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    (Value::Object(out), quoted_any)
}

pub(crate) async fn render_template_with_quoting(
    state: &AppState,
    fwd_headers: &reqwest::header::HeaderMap,
    payload: &Value,
    api_label: &str,
) -> anyhow::Result<RenderedTemplate> {
    let sentinel = format!("__sgq_{}__", uuid::Uuid::new_v4().simple());
    let (marked_payload, quoted_any) = quote_payload_special_tokens(payload, &sentinel);
    let body_to_send = if quoted_any { &marked_payload } else { payload };

    let url = format!(
        "{}/apply-template",
        state.config.upstream.trim_end_matches('/')
    );
    let resp = state
        .client
        .post(&url)
        .headers(fwd_headers.clone())
        .json(body_to_send)
        .send()
        .await?;
    let status = resp.status();
    if matches!(
        status,
        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
    ) {
        info!(
            status = %status,
            api = api_label,
            "upstream /apply-template unavailable; falling back to local Qwen ChatML renderer"
        );
        return Ok(RenderedTemplate {
            prompt: render_qwen_chatml_prompt(payload),
            sentinel: None,
        });
    }
    let body: Value = resp.json().await?;
    if !status.is_success() {
        anyhow::bail!("apply-template HTTP {status}: {body}");
    }
    let prompt = body
        .get("prompt")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("apply-template response missing 'prompt' field"))?;
    Ok(RenderedTemplate {
        prompt,
        sentinel: if quoted_any { Some(sentinel) } else { None },
    })
}

/// Convert a continuation prompt carrying `sentinel` marks into exact token IDs via
/// Splash `POST /tokenize` so literal added tokens inside message text match Splash's
/// `PromptTokenizer.encode` KV-cache prefix identically. Falls back cleanly to a raw
/// string prompt when no sentinel is present or `/tokenize` is unavailable.
pub(crate) async fn resolve_completion_prompt(
    state: &AppState,
    fwd_headers: &reqwest::header::HeaderMap,
    continuation_prompt: &str,
    sentinel: Option<&str>,
) -> Value {
    let Some(s) = sentinel else {
        return Value::String(continuation_prompt.to_string());
    };
    if !continuation_prompt.contains(s) {
        return Value::String(continuation_prompt.to_string());
    }

    let url = format!("{}/tokenize", state.config.upstream.trim_end_matches('/'));
    let mut all_tokens: Vec<u64> = Vec::new();
    for chunk in continuation_prompt.split(s) {
        if chunk.is_empty() {
            continue;
        }
        let resp = match state
            .client
            .post(&url)
            .headers(fwd_headers.clone())
            .json(&json!({ "content": chunk, "add_special": false }))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let status = r.status();
                warn!("upstream /tokenize returned {status}; falling back to unquoted string prompt");
                return Value::String(continuation_prompt.replace(s, ""));
            }
            Err(e) => {
                warn!("upstream /tokenize failed: {e}; falling back to unquoted string prompt");
                return Value::String(continuation_prompt.replace(s, ""));
            }
        };
        let body: Value = match resp.json().await {
            Ok(b) => b,
            Err(e) => {
                warn!("invalid JSON from /tokenize: {e}; falling back to unquoted string prompt");
                return Value::String(continuation_prompt.replace(s, ""));
            }
        };
        let Some(tokens) = body.get("tokens").and_then(|v| v.as_array()) else {
            warn!("/tokenize response missing 'tokens' array; falling back to unquoted string prompt");
            return Value::String(continuation_prompt.replace(s, ""));
        };
        for tok in tokens {
            let Some(id) = tok.as_u64() else {
                warn!("/tokenize response contained non-integer token; falling back to unquoted string prompt");
                return Value::String(continuation_prompt.replace(s, ""));
            };
            all_tokens.push(id);
        }
    }

    if all_tokens.is_empty() {
        return Value::String(continuation_prompt.replace(s, ""));
    }
    Value::Array(all_tokens.into_iter().map(Value::from).collect())
}

async fn call_apply_template(
    state: &AppState,
    fwd_headers: &reqwest::header::HeaderMap,
    request_body: &Value,
) -> anyhow::Result<RenderedTemplate> {
    let mut payload = Map::new();
    for key in [
        "model",
        "messages",
        "reasoning_effort",
        "preserve_thinking",
        "enable_thinking",
        "chat_template_kwargs",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "cache_salt",
    ] {
        if let Some(v) = request_body.get(key) {
            if !v.is_null() {
                payload.insert(key.to_string(), v.clone());
            }
        }
    }
    if let Some(tools) = request_body.get("tools") {
        if tools.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
            payload.insert("tools".to_string(), tools.clone());
        }
    }
    payload.insert("add_generation_prompt".to_string(), json!(true));
    let payload_val = Value::Object(payload);

    render_template_with_quoting(state, fwd_headers, &payload_val, "openai").await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::HeuristicEmbedder;
    use tokio::net::TcpListener;

    fn test_config(upstream: String, log_path: std::path::PathBuf, max_pivots: usize) -> Config {
        Config {
            listen: "127.0.0.1:0".to_string(),
            upstream,
            embedder: crate::config::EmbedderKind::Heuristic,
            sim_threshold: 0.80,
            streak_trigger: 2,
            min_block_chars: 30,
            history_window: 10,
            verifier: false,
            no_verifier: true,
            verifier_model_dir: std::env::temp_dir(),
            verifier_threads: 1,
            stage1_lookback_window: 100,
            stage1_sim_threshold: 0.82,
            stage1_revisit_min: 2,
            verifier_soft_threshold: 0.59,
            verifier_hit_threshold: 0.25,
            verifier_soft_hits: 2,
            verifier_hard_hits: 3,
            verifier_hit_window: 30,
            verifier_hit_cooldown: 0,
            verifier_hit_bucket_sim: 0.80,
            min_blocks_before_hard: 0,
            early_hard_hits_blocks: 0,
            safetynet_revisit: 10,
            safetynet_min_prob: 0.15,
            safetynet_streak: 4,
            novelty_guard_ntr: 0.0,
            novelty_guard_sim: 0.92,
            macro_zlib_threshold: 0.0,
            macro_zlib_consec: 2,
            macro_zlib_min_chars: 20_000,
            macro_zlib_hist_chars: 30_000,
            macro_zlib_tail_chars: 3_000,
            macro_zlib_step_chars: 2_000,
            max_block_chars: 500,
            answer_convergence_trigger: 0,
            max_pivots,
            pivot_text: "\n[PIVOT_NOW]\n".to_string(),
            pivot_presence_penalty: 0.25,
            dynamic_budget: true,
            no_dynamic_budget: false,
            escape_text: "I have already verified this step. Now I will finalize.\n</think>\n"
                .to_string(),
            escape_text_tools: "I have thought enough. Now I will invoke the next tool.\n</think>\n"
                .to_string(),
            escape_max_tokens: 1024,
            cross_turn_cleanup: true,
            cross_turn_escalation: true,
            cross_turn_topic_sim: 0.45,
            cross_turn_pivot_text: "\n[Note: Previous attempts hit a reasoning loop on this same step. Do NOT repeat the prior hypothesis or re-verify the same assumption. Switch to a genuinely different approach, inspect new evidence, or simplify.]".to_string(),
            escalated_escape_text: "Stop repeating this blocked reasoning. Briefly state the exact blocker or provide the best concise answer now.\n</think>\n".to_string(),
            escalated_escape_text_tools: "Stop repeating this blocked approach. Do not retry the same step—either switch to a completely different tool/strategy right now or briefly report the exact blocker to the user.\n</think>\n".to_string(),
            log_path,
            log_all: false,
            log_uncertain: false,
            hard_pairs_path: std::env::temp_dir().join("sophia_hard_pairs_test.jsonl"),
            cache_dir: std::env::temp_dir(),
            live_log: std::env::temp_dir().join("sophia_live_test.log"),
            live_state: std::env::temp_dir().join("sophia_live_state_proxy_test.json"),
            metrics_path: std::env::temp_dir().join("sophia_metrics_test.jsonl"),
        }
    }

    async fn mock_chat(axum::Json(body): axum::Json<Value>) -> Response {
        assert!(body.get("thinking_token_budget").is_some());
        let chunks = vec![
            json!({
                "id": "chatcmpl-test",
                "created": 1234,
                "model": "local/test",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
            }),
            json!({
                "id": "chatcmpl-test",
                "created": 1234,
                "model": "local/test",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Checking the schema fields and required JSON keys carefully.\n"}, "finish_reason": null}]
            }),
            json!({
                "id": "chatcmpl-test",
                "created": 1234,
                "model": "local/test",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Wait, checking the schema fields and required JSON keys carefully.\n"}, "finish_reason": null}]
            }),
            json!({
                "id": "chatcmpl-test",
                "created": 1234,
                "model": "local/test",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Wait, checking the schema fields and required JSON keys carefully.\n"}, "finish_reason": null}]
            }),
            json!({
                "id": "chatcmpl-test",
                "created": 1234,
                "model": "local/test",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Wait, still looping forever here."}, "finish_reason": null}]
            }),
        ];
        let mut body = String::new();
        for c in chunks {
            body.push_str(&format!("data: {c}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");

        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(body))
            .unwrap()
    }

    async fn mock_apply_template(axum::Json(body): axum::Json<Value>) -> axum::Json<Value> {
        assert!(body.get("messages").is_some());
        assert_eq!(body.get("add_generation_prompt"), Some(&json!(true)));
        axum::Json(json!({
            "prompt": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        }))
    }

    async fn mock_completions_escape(axum::Json(body): axum::Json<Value>) -> Response {
        assert!(body.get("logit_bias").is_none());
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap();
        assert!(prompt.contains("</think>\n"));
        assert!(body.get("presence_penalty").is_none());
        let chunks = [
            json!({"choices": [{"text": "Running tool. <tool_call>\n<function=list_dir>\n"}]}),
            json!({"choices": [{"text": "<parameter=path>\n/tmp/example\n</parameter>\n</function>\n</tool_call>"}]}),
        ];
        let mut out = String::new();
        for c in chunks {
            out.push_str(&format!("data: {c}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(out))
            .unwrap()
    }

    async fn mock_completions_pivot_then_close(axum::Json(body): axum::Json<Value>) -> Response {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap();
        assert!(prompt.contains("[PIVOT_NOW]"));
        assert_eq!(body.get("presence_penalty"), Some(&json!(0.25)));
        let chunks = [
            json!({"choices": [{"text": "Moving forward with a concrete plan now.\n</th"}]}),
            json!({"choices": [{"text": "ink>\nFinal clean answer!"}]}),
        ];
        let mut out = String::new();
        for c in chunks {
            out.push_str(&format!("data: {c}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(out))
            .unwrap()
    }

    async fn mock_completions_pivot_then_escape(axum::Json(body): axum::Json<Value>) -> Response {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap();
        if prompt.contains("</think>\n") {
            assert!(body.get("presence_penalty").is_none());
            let out = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"choices": [{"text": "Escaped after pivot."}]})
            );
            return Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Body::from(out))
                .unwrap();
        }
        assert!(prompt.contains("[PIVOT_NOW]"));
        assert_eq!(body.get("presence_penalty"), Some(&json!(0.25)));
        let chunks = [
            json!({"choices": [{"text": "Checking the schema fields and required JSON keys carefully.\n"}]}),
            json!({"choices": [{"text": "Wait, checking the schema fields and required JSON keys carefully.\n"}]}),
            json!({"choices": [{"text": "Wait, checking the schema fields and required JSON keys carefully.\n"}]}),
            json!({"choices": [{"text": "Wait, still looping after pivot."}]}),
        ];
        let mut out = String::new();
        for c in chunks {
            out.push_str(&format!("data: {c}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(out))
            .unwrap()
    }

    #[tokio::test]
    async fn end_to_end_escape_and_tool_call_and_logging() {
        let mock_app = Router::new()
            .route("/v1/chat/completions", post(mock_chat))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_escape));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(mock_listener, mock_app).await.unwrap();
        });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_test_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        let state = AppState {
            config: Arc::new(test_config(format!("http://{mock_addr}"), log_path.clone(), 0)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let proxy_app = build_router(state);
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(proxy_listener, proxy_app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "stream_options": { "include_usage": true },
                "messages": [{"role": "user", "content": "list home dir"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("Running tool."));
        assert!(raw_sse.contains("\"name\":\"list_dir\""));
        assert!(raw_sse.contains("\"finish_reason\":\"tool_calls\""));
        assert!(raw_sse.contains("\"completion_tokens\":"));
        assert!(!raw_sse.contains("\"completion_tokens\":0"));
        assert!(raw_sse.contains("data: [DONE]"));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], true);
        assert_eq!(rec["pivots_used"], 0);
        assert_eq!(rec["trigger_reason"], "semantic_loop");
        assert_eq!(rec["dynamic_thinking_budget"], 4096);
        assert_eq!(rec["interventions"][0]["kind"], "hard_escape");
        assert!(!rec["block_details"].as_array().unwrap().is_empty());
        assert_eq!(rec["escaped_tool_calls"][0]["name"], "list_dir");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[tokio::test]
    async fn end_to_end_soft_pivot_natural_finish() {
        let mock_app = Router::new()
            .route("/v1/chat/completions", post(mock_chat))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_pivot_then_close));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(mock_listener, mock_app).await.unwrap();
        });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_pivot_ok_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        let state = AppState {
            config: Arc::new(test_config(format!("http://{mock_addr}"), log_path.clone(), 1)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let proxy_app = build_router(state);
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(proxy_listener, proxy_app).await.unwrap();
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "messages": [{"role": "user", "content": "list home dir"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: soft pivot #1"));
        assert!(raw_sse.contains("Moving forward with a concrete plan now."));
        assert!(raw_sse.contains("Final clean answer!"));
        assert!(raw_sse.contains("\"finish_reason\":\"stop\""));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], false);
        assert_eq!(rec["pivots_used"], 1);
        assert_eq!(rec["interventions"][0]["kind"], "soft_pivot");
        assert_eq!(rec["escaped_content"], "\nFinal clean answer!");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[tokio::test]
    async fn end_to_end_soft_pivot_escalates_to_hard_escape() {
        let mock_app = Router::new()
            .route("/v1/chat/completions", post(mock_chat))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_pivot_then_escape));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(mock_listener, mock_app).await.unwrap();
        });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_pivot_esc_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        let state = AppState {
            config: Arc::new(test_config(format!("http://{mock_addr}"), log_path.clone(), 1)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let proxy_app = build_router(state);
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(proxy_listener, proxy_app).await.unwrap();
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "messages": [{"role": "user", "content": "list home dir"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: soft pivot #1"));
        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("Escaped after pivot."));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], true);
        assert_eq!(rec["pivots_used"], 1);
        assert_eq!(rec["interventions"].as_array().unwrap().len(), 2);
        assert_eq!(rec["interventions"][0]["kind"], "soft_pivot");
        assert_eq!(rec["interventions"][1]["kind"], "hard_escape");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn estimate_budget_tiers() {
        assert_eq!(
            estimate_thinking_budget(&json!({"messages": [{"role": "user", "content": "hi"}]})),
            4096
        );
        assert_eq!(
            estimate_thinking_budget(&json!({
                "messages": [{"role": "user", "content": "check status"}],
                "tools": [{"type": "function"}]
            })),
            12288
        );
        assert_eq!(
            estimate_thinking_budget(&json!({
                "messages": [{"role": "user", "content": "```python\ndef f(): pass\n``` debug this"}]
            })),
            24576
        );
    }

    #[test]
    fn think_end_splitter_handles_split_tag() {
        let mut sp = ThinkEndSplitter::new();
        assert_eq!(sp.push("hello </th"), ("hello ".to_string(), String::new()));
        assert_eq!(sp.push("ink>\nworld"), (String::new(), "\nworld".to_string()));
        assert_eq!(sp.push("!"), (String::new(), "!".to_string()));
    }

    #[test]
    fn build_completion_body_respects_remaining_max_tokens() {
        let req = json!({
            "max_tokens": 1000,
            "temperature": 0.6,
        });
        let b1 = build_completion_body("m", json!("p"), &req, 4096, Some(0.25), 350);
        assert_eq!(b1["max_tokens"], 650);
        // Soft Pivot floor at 64 when almost exhausted
        let b2 = build_completion_body("m", json!("p"), &req, 4096, Some(0.25), 990);
        assert_eq!(b2["max_tokens"], 64);
        // Plain Hard Escape (no tools) floor at 512
        let b_plain = build_completion_body("m", json!("p"), &req, 4096, None, 990);
        assert_eq!(b_plain["max_tokens"], 512);
        // Tool-turn Hard Escape floor at 2048 so tool XML tags never truncate mid-call
        let req_tools = json!({
            "max_tokens": 32000,
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
        });
        let b_tools = build_completion_body("m", json!("p"), &req_tools, 4096, None, 31950);
        assert_eq!(b_tools["max_tokens"], 2048);
        // Never exceeds orig_max even if orig_max < floor
        let tiny = json!({ "max_completion_tokens": 40 });
        let b3 = build_completion_body("m", json!("p"), &tiny, 4096, None, 35);
        assert_eq!(b3["max_tokens"], 40);
        // Chunk-invariant TokenEstimator vs per-chunk ceiling inflation
        let mut est = TokenEstimator::default();
        let mut inflated = 0u64;
        for _ in 0..1000 {
            est.add("abcde");
            inflated += estimate_delta_tokens("abcde");
        }
        assert_eq!(est.tokens(), 1250);
        assert_eq!(inflated, 2000);
        assert_eq!(estimate_delta_tokens(""), 0);
        assert_eq!(estimate_delta_tokens("a"), 1);
        assert_eq!(estimate_delta_tokens("abcdefgh"), 2);
    }

    #[tokio::test]
    async fn soft_pivot_respects_thinking_token_budget_and_escalates() {
        let max_seen = Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
        let max_seen_comp = max_seen.clone();

        async fn mock_chat_budget() -> Response {
            let b0 = "Wait, checking step alpha with unique context one and values 11.\n";
            let b1 = "Wait, checking step alpha with unique context one and values 11.\n";
            let b2 = "Wait, checking step alpha with unique context one and values 11.\n";
            let chunks = vec![
                json!({"id":"c1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b0},"finish_reason":null}]}),
                json!({"id":"c1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b1},"finish_reason":null}]}),
                json!({"id":"c1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b2},"finish_reason":null}]}),
                json!({"id":"c1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":"Actually, done?"},"finish_reason":null}]}),
            ];
            let body = chunks.into_iter().map(|c| format!("data: {c}\n\n")).collect::<String>();
            Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Body::from(body))
                .unwrap()
        }

        let mock_app = Router::new()
            .route("/v1/chat/completions", post(mock_chat_budget))
            .route("/apply-template", post(|| async { axum::Json(json!({"prompt": "<|im_start|>assistant\n"})) }))
            .route(
                "/v1/completions",
                post(move |axum::Json(body): axum::Json<Value>| {
                    let max_seen_comp = max_seen_comp.clone();
                    async move {
                        let mt = body["max_tokens"].as_u64().unwrap();
                        max_seen_comp.lock().unwrap().push(mt);
                        let p = body["prompt"].as_str().unwrap_or("");
                        let chunk = if p.contains("</think>") {
                            json!({"choices":[{"text":"Final answer after budget cap."}]})
                        } else {
                            // Distinct non-looping text that exceeds the tiny remaining thinking_token_budget
                            json!({"choices":[{"text":"Exploring completely different approach involving prime factorization and modular arithmetic over distinct residue classes."}]})
                        };
                        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                        Response::builder()
                            .status(200)
                            .header("content-type", "text/event-stream")
                            .body(Body::from(body))
                            .unwrap()
                    }
                }),
            );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_budget_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let state = AppState {
            config: Arc::new(test_config(format!("http://{mock_addr}"), log_path.clone(), 1)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let proxy_app = build_router(state);
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(proxy_listener, proxy_app).await.unwrap() });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "local/t",
                "stream": true,
                "max_tokens": 1000,
                "thinking_token_budget": 50,
                "messages": [{"role": "user", "content": "test budget"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: soft pivot #1"));
        assert!(raw_sse.contains("thinking_budget="));
        assert!(raw_sse.contains("Final answer after budget cap."));

        let seen = max_seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "expected Soft Pivot then Hard Escape completions");
        assert!(seen[0] < 1000, "soft pivot max_tokens should subtract generated tokens: {seen:?}");
        assert!(seen[1] < seen[0], "hard escape max_tokens should keep decreasing: {seen:?}");

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["trigger_reason"], "thinking_budget_exhausted");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn drain_sse_events_preserves_split_utf8_multibyte() {
        let full = "data: {\"text\":\"한글 테스트\"}\n\n";
        let bytes = full.as_bytes();
        // Split right inside the 3-byte UTF-8 sequence for '한'
        let pos = full.find("한").unwrap() + 1;
        let mut buf = Vec::new();
        buf.extend_from_slice(&bytes[..pos]);
        assert!(drain_sse_events(&mut buf).is_empty());
        buf.extend_from_slice(&bytes[pos..]);
        let evs = drain_sse_events(&mut buf);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0], "{\"text\":\"한글 테스트\"}");
        assert!(!evs[0].contains('\u{FFFD}'));
    }

    #[tokio::test]
    async fn client_abort_logs_hard_pair_with_aborted_feedback() {
        let hp_path = std::env::temp_dir().join(format!(
            "sophia_abort_hp_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let log_path = std::env::temp_dir().join(format!(
            "sophia_abort_trace_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        struct FixedLoopVerifier;
        impl LoopVerifier for FixedLoopVerifier {
            fn score_loop(&self, _input: &crate::verifier::VerifyInput<'_>) -> anyhow::Result<f32> {
                Ok(0.45) // uncertain_band -> collected as hard pair without triggering Hard Escape
            }
        }

        async fn mock_chat_stream_slow() -> Response {
            let b0 = "Checking the equation steps and verifying the intermediate algebraic identity carefully.\n";
            let b1 = "Wait, checking the equation steps and verifying the intermediate algebraic identity carefully.\n";
            let b2 = "Wait, checking the equation steps and verifying the intermediate algebraic identity carefully.\n";
            let b3 = "Wait, checking the equation steps and verifying the intermediate algebraic identity carefully.\n";
            let s = futures::stream::iter(vec![
                Ok::<_, Infallible>(Bytes::from(format!("data: {}\n\n", json!({"id":"a1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b0},"finish_reason":null}]})))),
                Ok::<_, Infallible>(Bytes::from(format!("data: {}\n\n", json!({"id":"a1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b1},"finish_reason":null}]})))),
                Ok::<_, Infallible>(Bytes::from(format!("data: {}\n\n", json!({"id":"a1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b2},"finish_reason":null}]})))),
                Ok::<_, Infallible>(Bytes::from(format!("data: {}\n\n", json!({"id":"a1","created":1,"model":"local/t","choices":[{"index":0,"delta":{"reasoning_content":b3},"finish_reason":null}]})))),
            ])
            .then(|item| async move {
                tokio::time::sleep(std::time::Duration::from_millis(60)).await;
                item
            });
            Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(s))
                .unwrap()
        }

        let mock_app = Router::new().route("/v1/chat/completions", post(mock_chat_stream_slow));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let mut cfg = test_config(format!("http://{mock_addr}"), log_path.clone(), 1);
        cfg.verifier = true;
        cfg.no_verifier = false;
        cfg.log_uncertain = true;
        cfg.hard_pairs_path = hp_path.clone();
        cfg.stage1_revisit_min = 1;
        cfg.verifier_soft_hits = 10;
        cfg.verifier_hard_hits = 10;
        cfg.safetynet_streak = 10;

        let upstream_resp = reqwest::Client::new()
            .post(format!("http://{mock_addr}/v1/chat/completions"))
            .json(&json!({"model":"local/t","stream":true,"messages":[]}))
            .send()
            .await
            .unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
        let state = AppState {
            config: Arc::new(cfg),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: Some(Arc::new(FixedLoopVerifier)),
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let task = tokio::spawn(run_gated_stream(
            state,
            reqwest::header::HeaderMap::new(),
            json!({"model":"local/t","stream":true,"messages":[{"role":"user","content":"solve"}]}),
            None,
            crate::cross_turn::TurnPrepareResult::default(),
            upstream_resp,
            tx,
        ));
        let mut rx = rx;
        // Receive the first three chunks (so b0+b1 are already finalized & scored into a hard pair),
        // then drop rx before b3 arrives so the server hits a mid-stream send failure.
        let _ = rx.recv().await;
        let _ = rx.recv().await;
        let _ = rx.recv().await;
        drop(rx);
        task.await.unwrap();

        let content = tokio::fs::read_to_string(&hp_path).await.unwrap();
        assert!(!content.trim().is_empty(), "expected hard pair logged on client abort");
        let rec: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();
        assert_eq!(rec["implicit_feedback"], "client_aborted");
        let _ = tokio::fs::remove_file(&hp_path).await;
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn renders_qwen_chatml_fallback_prompt() {
        let payload = json!({
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "check server"},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me call ping.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]
                },
                {"role": "tool", "tool_call_id": "c1", "content": "pong"}
            ]
        });
        let rendered = render_qwen_chatml_prompt(&payload);
        assert!(rendered.starts_with("<|im_start|>system\nYou are concise."));
        assert!(rendered.contains("<tools>"));
        assert!(rendered.contains("\"name\":\"ping\""));
        assert!(rendered.contains("<|im_start|>user\ncheck server<|im_end|>\n"));
        assert!(rendered.contains("<think>\nLet me call ping.\n</think>\n"));
        assert!(rendered.contains("<tool_call>\n"));
        assert!(rendered.contains("<tool_response>\npong\n</tool_response><|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[tokio::test]
    async fn hard_escape_falls_back_to_local_chatml_when_apply_template_404() {
        // Mock upstream intentionally omits `/apply-template` (returns 404 like vLLM/LM Studio/Ollama)
        let mock_app = Router::new()
            .route("/v1/chat/completions", post(mock_chat))
            .route(
                "/v1/completions",
                post(|axum::Json(body): axum::Json<Value>| async move {
                    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    assert!(prompt.contains("<|im_start|>user\nlist home dir<|im_end|>"));
                    assert!(prompt.contains("<|im_start|>assistant\n<think>\n"));
                    assert!(prompt.contains("</think>\n"));
                    let out = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"choices": [{"text": "Recovered via ChatML fallback."}]})
                    );
                    Response::builder()
                        .status(200)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(out))
                        .unwrap()
                }),
            );
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_chatml_fallback_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let state = AppState {
            config: Arc::new(test_config(format!("http://{mock_addr}"), log_path.clone(), 0)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        let proxy_app = build_router(state);
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(proxy_listener, proxy_app).await.unwrap() });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "messages": [{"role": "user", "content": "list home dir"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();
        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("Recovered via ChatML fallback."));
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn quote_payload_special_tokens_marks_only_template_subtrees_at_bpe_boundary() {
        let sentinel = "__SGQ__";
        let plain = json!({
            "model": "</think>",
            "messages": [{"role": "user", "content": "normal text with <div> tag"}]
        });
        let (unchanged, quoted) = quote_payload_special_tokens(&plain, sentinel);
        assert!(!quoted);
        assert_eq!(unchanged["model"], "</think>");
        assert_eq!(unchanged["messages"][0]["content"], "normal text with <div> tag");

        let payload = json!({
            "model": "<|im_end|>",
            "messages": [
                {"role": "user", "content": "a</think>b<|im_end|>c<tool_call>d\0e"}
            ],
            "tools": [
                {"name": "t", "description": "uses </tool_call>", "z": 1, "a": 2}
            ]
        });
        let (marked, quoted) = quote_payload_special_tokens(&payload, sentinel);
        assert!(quoted);
        assert_eq!(marked["model"], "<|im_end|>");
        assert_eq!(
            marked["messages"][0]["content"],
            "a</think__SGQ__>b<|im_end__SGQ__|>c<tool_call__SGQ__>d\u{FFFD}e"
        );
        assert_eq!(marked["tools"][0]["description"], "uses </tool_call__SGQ__>");
        let tool_keys: Vec<&str> = marked["tools"][0]
            .as_object()
            .unwrap()
            .keys()
            .map(|k| k.as_str())
            .collect();
        assert_eq!(tool_keys, vec!["name", "description", "z", "a"]);
    }

    #[tokio::test]
    async fn resolve_completion_prompt_fast_path_tokenize_and_fallback() {
        let mock_app = Router::new().route(
            "/tokenize",
            post(|axum::Json(body): axum::Json<Value>| async move {
                assert_eq!(body["add_special"], false);
                let content = body["content"].as_str().unwrap_or("");
                let toks: Vec<u64> = content.bytes().map(|b| b as u64).collect();
                axum::Json(json!({ "tokens": toks }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock_app).await.unwrap() });

        let log_path = std::env::temp_dir().join("sophia_resolve_tok.jsonl");
        let state = AppState {
            config: Arc::new(test_config(format!("http://{addr}"), log_path.clone(), 0)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };

        // Fast path: None sentinel returns raw string
        let p_none = resolve_completion_prompt(&state, &reqwest::header::HeaderMap::new(), "hello", None).await;
        assert_eq!(p_none, json!("hello"));

        // Sentinel present: splits and concatenates token IDs
        let p_tok = resolve_completion_prompt(
            &state,
            &reqwest::header::HeaderMap::new(),
            "ab__SGQ__cd",
            Some("__SGQ__"),
        )
        .await;
        assert_eq!(p_tok, json!([97, 98, 99, 100]));

        // Fallback when /tokenize returns 404
        let fallback_app = Router::new();
        let fb_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fb_addr = fb_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(fb_listener, fallback_app).await.unwrap() });
        let fb_state = AppState {
            config: Arc::new(test_config(format!("http://{fb_addr}"), log_path, 0)),
            embedder: Arc::new(HeuristicEmbedder::new()),
            verifier: None,
            client: reqwest::Client::new(),
            live_tx: None,
            last_req: Arc::new(std::sync::Mutex::new(None)),
            cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
        };
        let p_fb = resolve_completion_prompt(
            &fb_state,
            &reqwest::header::HeaderMap::new(),
            "ab__SGQ__cd",
            Some("__SGQ__"),
        )
        .await;
        assert_eq!(p_fb, json!("abcd"));
    }
}
