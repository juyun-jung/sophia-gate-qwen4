use std::convert::Infallible;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, info, warn};

use crate::gate::{GateDecision, GateOptions, TriggerReason, TwoStageGate, VerbatimLoopGuard};
use crate::logger::{
    append_hard_pairs, append_metrics_line, append_trace, live_emit, write_live_state_atomic,
    InterventionEvent, LoggedToolCall, TraceRecord,
};
use crate::proxy::{
    build_completion_body, build_continuation_prompt, compute_implicit_feedback,
    drain_named_sse_events, drain_sse_events, format_reason_brief,
    forward_request_headers, forward_response_headers, hash_last_user_prompt, reason_to_event,
    render_template_with_quoting, resolve_completion_prompt, AppState, RenderedTemplate,
    ThinkEndSplitter, TokenEstimator,
};
use crate::tool_parser::{ParsedEvent, ToolCallStreamParser};

fn anthropic_sse_bytes(event: &str, payload: &Value) -> Bytes {
    Bytes::from(format!("event: {event}\ndata: {payload}\n\n"))
}

fn media_content_apart(parts: Vec<Value>) -> Value {
    if parts.len() > 1 {
        Value::Array(parts)
    } else if let Some(first) = parts.into_iter().next() {
        first
            .get("text")
            .cloned()
            .unwrap_or_else(|| json!(""))
    } else {
        json!("")
    }
}

fn convert_system_content(value: &Value) -> Option<Value> {
    let mut parts: Vec<Value> = Vec::new();
    match value {
        Value::String(s) => {
            if !s.starts_with("x-anthropic-billing-header") {
                parts.push(json!({ "type": "text", "text": s }));
            }
        }
        Value::Array(arr) => {
            for p in arr {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        if !t.starts_with("x-anthropic-billing-header") {
                            parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    let has_non_empty = parts.iter().any(|p| {
        p.get("text")
            .and_then(|v| v.as_str())
            .map(|s| !s.is_empty())
            .unwrap_or(false)
    });
    if !has_non_empty {
        return None;
    }
    Some(media_content_apart(parts))
}

fn convert_text_or_blocks(value: &Value) -> Value {
    match value {
        Value::String(s) => json!(s),
        Value::Array(arr) => {
            let mut parts: Vec<Value> = Vec::new();
            for b in arr {
                match b.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                            parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    Some("tool_reference") => {
                        if let Some(name) = b.get("tool_name").and_then(|v| v.as_str()) {
                            parts.push(json!({ "type": "text", "text": format!("\nAvailable tool: {name}\n") }));
                        }
                    }
                    _ => {
                        if let Some(v) = b.get("text").and_then(|v| v.as_str()) {
                            parts.push(json!({ "type": "text", "text": v }));
                        }
                    }
                }
            }
            if parts.is_empty() && !arr.is_empty() {
                Value::String(value.to_string())
            } else {
                media_content_apart(parts)
            }
        }
        Value::Null => json!(""),
        other => json!(other.to_string()),
    }
}

fn is_tool_change_block(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(|t| t.as_str()),
        Some("tool_addition" | "tool_removal")
    )
}

fn convert_anthropic_tool_def(t: &Value) -> Option<(String, Value)> {
    let name = t.get("name").and_then(|v| v.as_str())?;
    // Preserve exact Chat key order: name, description, parameters, strict.
    let mut function = Map::new();
    function.insert("name".to_string(), json!(name));
    if let Some(desc) = t.get("description").and_then(|v| v.as_str()) {
        function.insert("description".to_string(), json!(desc));
    }
    let params = t
        .get("input_schema")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));
    function.insert("parameters".to_string(), params);
    if let Some(strict) = t.get("strict") {
        function.insert("strict".to_string(), strict.clone());
    }
    Some((
        name.to_string(),
        json!({
            "type": "function",
            "function": Value::Object(function)
        }),
    ))
}

fn build_offered_tools(body: &Value) -> Option<Vec<Value>> {
    let declared: Option<Vec<(String, Value)>> = body
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(convert_anthropic_tool_def).collect());

    let changes: Vec<&Value> = body
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|msgs| {
            msgs.iter()
                .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                .filter_map(|m| m.get("content").and_then(|c| c.as_array()))
                .flat_map(|blocks| blocks.iter())
                .filter(|b| is_tool_change_block(b))
                .collect()
        })
        .unwrap_or_default();

    if changes.is_empty() {
        return declared
            .filter(|v| !v.is_empty())
            .map(|v| v.into_iter().map(|(_, tool)| tool).collect());
    }

    let mut offered: Map<String, Value> = Map::new();
    if let Some(list) = declared {
        for (name, tool) in list {
            offered.insert(name, tool);
        }
    }
    let mut removed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for block in changes {
        let kind = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(tool_spec) = block.get("tool") else {
            continue;
        };
        let form = tool_spec.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let name = if kind == "tool_addition" && form == "tool_definition" {
            let Some(def) = tool_spec.get("definition") else {
                continue;
            };
            let Some((def_name, def_val)) = convert_anthropic_tool_def(def) else {
                continue;
            };
            offered.insert(def_name.clone(), def_val);
            def_name
        } else if form == "tool_reference" {
            let Some(n) = tool_spec.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            if !offered.contains_key(n) {
                continue;
            }
            n.to_string()
        } else {
            continue;
        };
        if kind == "tool_removal" {
            removed.insert(name);
        } else {
            removed.remove(&name);
        }
    }
    let out: Vec<Value> = offered
        .into_iter()
        .filter(|(name, _)| !removed.contains(name))
        .map(|(_, tool)| tool)
        .collect();
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn extract_response_format(body: &Value) -> Option<Value> {
    let output_format = body
        .pointer("/output_config/format")
        .or_else(|| body.get("output_format"))?;
    if output_format.get("type").and_then(|v| v.as_str()) != Some("json_schema") {
        return None;
    }
    let schema = output_format.get("schema")?;
    if !matches!(schema, Value::Object(_) | Value::Bool(_)) {
        return None;
    }
    Some(json!({
        "type": "json_schema",
        "json_schema": {
            "schema": schema.clone(),
            "strict": true
        }
    }))
}

fn extract_preserve_thinking(body: &Value) -> bool {
    body.pointer("/context_management/edits")
        .and_then(|v| v.as_array())
        .map(|edits| {
            edits.iter().any(|edit| {
                edit.get("type").and_then(|v| v.as_str()) == Some("clear_thinking_20251015")
                    && edit.get("keep").and_then(|v| v.as_str()) == Some("all")
            })
        })
        .unwrap_or(false)
}

fn convert_tool_choice(choice: &Value) -> Option<(bool, Value)> {
    let kind = choice.get("type").and_then(|v| v.as_str())?;
    let disable_parallel = choice
        .get("disable_parallel_tool_use")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let tc = match kind {
        "auto" => json!("auto"),
        "any" => json!("required"),
        "none" => json!("none"),
        "tool" => {
            let name = choice.get("name").and_then(|v| v.as_str())?;
            json!({ "type": "function", "function": { "name": name } })
        }
        _ => return None,
    };
    Some((!disable_parallel, tc))
}

/// Convert an Anthropic `/v1/messages` request body into an OpenAI-style payload
/// suitable for Splash `POST /apply-template`, matching Splash's `dialects/anthropic.py`
/// 1-to-1 so the rendered KV-cache prefix hits identically.
pub(crate) fn anthropic_to_template_payload(body: &Value) -> Value {
    let mut messages: Vec<Value> = Vec::new();

    // Top-level system (matches Splash `_system_content`: strips billing header, preserves parts)
    if let Some(sys) = body.get("system") {
        if let Some(content) = convert_system_content(sys) {
            messages.push(json!({ "role": "system", "content": content }));
        }
    }

    if let Some(src_msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for m in src_msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            match m.get("content") {
                Some(Value::String(s)) => {
                    if role == "system" {
                        if let Some(content) = convert_system_content(&Value::String(s.clone())) {
                            messages.push(json!({ "role": "system", "content": content }));
                        }
                    } else {
                        messages.push(json!({ "role": role, "content": s }));
                    }
                }
                Some(Value::Array(blocks)) => {
                    if role == "assistant" {
                        let mut text_parts: Vec<Value> = Vec::new();
                        let mut reasoning_parts: Vec<String> = Vec::new();
                        let mut tool_calls: Vec<Value> = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|t| t.as_str()) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        text_parts.push(json!({ "type": "text", "text": t }));
                                    }
                                }
                                Some("thinking") => {
                                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                        if !t.is_empty() {
                                            reasoning_parts.push(t.to_string());
                                        }
                                    }
                                }
                                Some("tool_use") => {
                                    let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("call_0");
                                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                    let mut fn_obj = Map::new();
                                    fn_obj.insert("name".to_string(), json!(name));
                                    fn_obj.insert("arguments".to_string(), input);
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": Value::Object(fn_obj)
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let mut out_msg = Map::new();
                        out_msg.insert("role".to_string(), json!("assistant"));
                        out_msg.insert("content".to_string(), media_content_apart(text_parts));
                        if !reasoning_parts.is_empty() {
                            out_msg.insert(
                                "reasoning_content".to_string(),
                                json!(reasoning_parts.join("")),
                            );
                        }
                        if !tool_calls.is_empty() {
                            out_msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
                        }
                        messages.push(Value::Object(out_msg));
                    } else if role == "system" {
                        let filtered: Vec<Value> = blocks
                            .iter()
                            .filter(|b| !is_tool_change_block(b))
                            .cloned()
                            .collect();
                        if let Some(content) = convert_system_content(&Value::Array(filtered)) {
                            messages.push(json!({ "role": "system", "content": content }));
                        }
                    } else {
                        let mut tool_results: Vec<Value> = Vec::new();
                        let mut user_parts: Vec<Value> = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|t| t.as_str()) {
                                Some("tool_result") => {
                                    let id = b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("call_0");
                                    let is_error = b
                                        .get("is_error")
                                        .and_then(|v| v.as_bool())
                                        .unwrap_or(false);
                                    let mut content = b
                                        .get("content")
                                        .map(convert_text_or_blocks)
                                        .unwrap_or_else(|| json!(""));
                                    if is_error {
                                        let prefix = "Tool execution failed:\n";
                                        content = match content {
                                            Value::String(s) => Value::String(format!("{prefix}{s}")),
                                            Value::Array(mut arr) => {
                                                arr.insert(0, json!({ "type": "text", "text": prefix }));
                                                Value::Array(arr)
                                            }
                                            other => other,
                                        };
                                    }
                                    tool_results.push(json!({
                                        "role": "tool",
                                        "tool_call_id": id,
                                        "content": content
                                    }));
                                }
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        user_parts.push(json!({ "type": "text", "text": t }));
                                    }
                                }
                                _ => {}
                            }
                        }
                        // Match Splash `_message`: emit tool_results before the user message.
                        let has_tool_results = !tool_results.is_empty();
                        messages.extend(tool_results);
                        if !user_parts.is_empty() || !has_tool_results {
                            messages.push(json!({
                                "role": role,
                                "content": media_content_apart(user_parts)
                            }));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut payload = Map::new();
    if let Some(model) = body.get("model") {
        payload.insert("model".to_string(), model.clone());
    }
    payload.insert("messages".to_string(), Value::Array(messages));
    if let Some(oai_tools) = build_offered_tools(body) {
        payload.insert("tools".to_string(), Value::Array(oai_tools));
    }
    if let Some(response_format) = extract_response_format(body) {
        payload.insert("response_format".to_string(), response_format);
    }
    if extract_preserve_thinking(body) {
        payload.insert("preserve_thinking".to_string(), json!(true));
    }
    // Match Splash `_thinking(body.get("thinking"), effort)`: default effort="high",
    // "none" when thinking is absent or disabled.
    let effort = body
        .pointer("/output_config/effort")
        .or_else(|| body.get("effort"))
        .and_then(|v| v.as_str())
        .unwrap_or("high");
    let reasoning_effort = match body.get("thinking") {
        None | Some(Value::Null) => "none",
        Some(t) if t.get("type").and_then(|v| v.as_str()) == Some("disabled") => "none",
        Some(_) => effort,
    };
    payload.insert("reasoning_effort".to_string(), json!(reasoning_effort));
    if let Some(kwargs) = body.get("chat_template_kwargs") {
        if !kwargs.is_null() {
            payload.insert("chat_template_kwargs".to_string(), kwargs.clone());
        }
    }
    if let Some(tc) = body.get("tool_choice").and_then(convert_tool_choice) {
        payload.insert("parallel_tool_calls".to_string(), json!(tc.0));
        payload.insert("tool_choice".to_string(), tc.1);
    }
    if let Some(salt) = body.get("cache_salt") {
        if !salt.is_null() {
            payload.insert("cache_salt".to_string(), salt.clone());
        }
    }
    payload.insert("add_generation_prompt".to_string(), json!(true));
    Value::Object(payload)
}

/// Send POST `/v1/completions` while emitting Anthropic SSE `ping` events every 2s
/// so Claude Code does not hit its network retry timeout during long prefills.
async fn send_completion_with_keepalive(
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
                let ping = json!({ "type": "ping" });
                let _ = tx.send(Ok(anthropic_sse_bytes("ping", &ping))).await;
            }
        }
    }
}

async fn call_apply_template_anthropic(
    state: &AppState,
    fwd_headers: &reqwest::header::HeaderMap,
    request_body: &Value,
) -> anyhow::Result<RenderedTemplate> {
    let payload = anthropic_to_template_payload(request_body);
    render_template_with_quoting(state, fwd_headers, &payload, "anthropic").await
}

/// Rewrite `thinking.display` from `"omitted"` / `"updates"` to `"summarized"`
/// so Splash emits raw `thinking_delta` text to `sophia-gate` instead of suppressing it.
pub(crate) fn force_visible_thinking(parsed_body: &mut Value) -> bool {
    if let Some(thinking) = parsed_body.get_mut("thinking").and_then(|v| v.as_object_mut()) {
        if let Some(display) = thinking.get("display").and_then(|v| v.as_str()) {
            if matches!(display, "omitted" | "updates") {
                thinking.insert("display".to_string(), json!("summarized"));
                return true;
            }
        }
    }
    false
}

pub async fn handle_messages(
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

    let visible_changed = force_visible_thinking(&mut parsed_body);
    let is_stream = parsed_body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let turn_prep = if is_stream {
        let prep = crate::cross_turn::prepare_request_for_turn(
            &state.cross_turn,
            &mut parsed_body,
            crate::cross_turn::ApiDialect::Anthropic,
            &state.config,
        );
        if prep.modified {
            info!(
                api = "anthropic",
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

    let out_body: Bytes = if visible_changed || turn_prep.modified {
        Bytes::from(serde_json::to_vec(&parsed_body).unwrap_or_else(|_| body.to_vec()))
    } else {
        body
    };

    let upstream_url = format!(
        "{}/v1/messages",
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
    tokio::spawn(run_gated_anthropic_stream(
        state,
        fwd_headers,
        parsed_body,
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

async fn emit_anthropic_thinking_delta(
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
    thinking_idx: &mut Option<usize>,
    next_block_idx: &mut usize,
    text: &str,
) -> bool {
    if text.is_empty() {
        return true;
    }
    let idx = match *thinking_idx {
        Some(i) => i,
        None => {
            let i = *next_block_idx;
            *next_block_idx += 1;
            *thinking_idx = Some(i);
            let start = json!({
                "type": "content_block_start",
                "index": i,
                "content_block": { "type": "thinking", "thinking": "" }
            });
            if tx.send(Ok(anthropic_sse_bytes("content_block_start", &start))).await.is_err() {
                return false;
            }
            i
        }
    };
    let delta = json!({
        "type": "content_block_delta",
        "index": idx,
        "delta": { "type": "thinking_delta", "thinking": text }
    });
    tx.send(Ok(anthropic_sse_bytes("content_block_delta", &delta))).await.is_ok()
}

async fn close_anthropic_thinking_block(
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
    thinking_idx: &mut Option<usize>,
) -> bool {
    if let Some(idx) = thinking_idx.take() {
        let stop = json!({ "type": "content_block_stop", "index": idx });
        return tx.send(Ok(anthropic_sse_bytes("content_block_stop", &stop))).await.is_ok();
    }
    true
}

#[allow(clippy::too_many_arguments)]
async fn emit_anthropic_parsed_events(
    events: Vec<ParsedEvent>,
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
    open_text_idx: &mut Option<usize>,
    next_block_idx: &mut usize,
    escaped_content: &mut String,
    escaped_tool_calls: &mut Vec<LoggedToolCall>,
) -> bool {
    for ev in events {
        match ev {
            ParsedEvent::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                escaped_content.push_str(&text);
                let idx = match *open_text_idx {
                    Some(i) => i,
                    None => {
                        let i = *next_block_idx;
                        *next_block_idx += 1;
                        *open_text_idx = Some(i);
                        let start = json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": { "type": "text", "text": "" }
                        });
                        if tx.send(Ok(anthropic_sse_bytes("content_block_start", &start))).await.is_err() {
                            return false;
                        }
                        i
                    }
                };
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": text }
                });
                if tx.send(Ok(anthropic_sse_bytes("content_block_delta", &delta))).await.is_err() {
                    return false;
                }
            }
            ParsedEvent::ToolCall {
                id,
                name,
                arguments_json,
            } => {
                if let Some(ti) = open_text_idx.take() {
                    let stop = json!({ "type": "content_block_stop", "index": ti });
                    if tx.send(Ok(anthropic_sse_bytes("content_block_stop", &stop))).await.is_err() {
                        return false;
                    }
                }
                let idx = *next_block_idx;
                *next_block_idx += 1;
                escaped_tool_calls.push(LoggedToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments_json.clone(),
                });
                let start = json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": {}
                    }
                });
                if tx.send(Ok(anthropic_sse_bytes("content_block_start", &start))).await.is_err() {
                    return false;
                }
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": arguments_json
                    }
                });
                if tx.send(Ok(anthropic_sse_bytes("content_block_delta", &delta))).await.is_err() {
                    return false;
                }
                let stop = json!({ "type": "content_block_stop", "index": idx });
                if tx.send(Ok(anthropic_sse_bytes("content_block_stop", &stop))).await.is_err() {
                    return false;
                }
            }
        }
    }
    true
}

async fn emit_anthropic_finish(
    tx: &mpsc::Sender<Result<Bytes, Infallible>>,
    thinking_idx: &mut Option<usize>,
    open_text_idx: &mut Option<usize>,
    has_tool_calls: bool,
    output_tokens: u64,
) {
    let _ = close_anthropic_thinking_block(tx, thinking_idx).await;
    if let Some(ti) = open_text_idx.take() {
        let stop = json!({ "type": "content_block_stop", "index": ti });
        let _ = tx.send(Ok(anthropic_sse_bytes("content_block_stop", &stop))).await;
    }
    let stop_reason = if has_tool_calls { "tool_use" } else { "end_turn" };
    let msg_delta = json!({
        "type": "message_delta",
        "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
        "usage": { "output_tokens": output_tokens }
    });
    let _ = tx.send(Ok(anthropic_sse_bytes("message_delta", &msg_delta))).await;
    let _ = tx.send(Ok(anthropic_sse_bytes("message_stop", &json!({ "type": "message_stop" })))).await;
}

async fn run_gated_anthropic_stream(
    state: AppState,
    fwd_headers: reqwest::header::HeaderMap,
    request_body: Value,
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

    let mut sse_buf: Vec<u8> = Vec::new();
    let mut byte_stream = upstream_resp.bytes_stream();
    let mut interventions: Vec<InterventionEvent> = Vec::new();
    let mut pending_decision: Option<GateDecision> = None;
    let mut thinking_idx: Option<usize> = None;
    let mut next_block_idx: usize = 0;
    let mut live_header_sent = false;
    let mut client_aborted = false;
    let thinking_budget: Option<u64> = request_body
        .pointer("/thinking/budget_tokens")
        .and_then(|v| v.as_u64())
        .or_else(|| request_body.get("thinking_token_budget").and_then(|v| v.as_u64()));
    let mut generated_est = TokenEstimator::default();
    let mut reasoning_est = TokenEstimator::default();

    'outer: while let Some(item) = byte_stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                warn!("upstream Anthropic SSE read error: {e}");
                break;
            }
        };
        sse_buf.extend_from_slice(&bytes);

        for (event_name, data) in drain_named_sse_events(&mut sse_buf) {
            let Ok(mut v) = serde_json::from_str::<Value>(&data) else {
                let raw = format!("event: {event_name}\ndata: {data}\n\n");
                if tx.send(Ok(Bytes::from(raw))).await.is_err() {
                    client_aborted = true;
                    break 'outer;
                }
                continue;
            };

            let ev_type: String = if !event_name.is_empty() {
                event_name.clone()
            } else {
                v.get("type").and_then(|t| t.as_str()).unwrap_or("").to_string()
            };

            if ev_type == "content_block_start" {
                if let Some(idx) = v.get("index").and_then(|i| i.as_u64()).map(|i| i as usize) {
                    if idx + 1 > next_block_idx {
                        next_block_idx = idx + 1;
                    }
                    if v.pointer("/content_block/type").and_then(|t| t.as_str()) == Some("thinking") {
                        thinking_idx = Some(idx);
                    }
                }
            } else if ev_type == "content_block_stop" {
                if let Some(idx) = v.get("index").and_then(|i| i.as_u64()).map(|i| i as usize) {
                    if thinking_idx == Some(idx) {
                        thinking_idx = None;
                    }
                }
            }

            // Copy spec-decoding (DFLASH) counters from upstream timings into usage
            // (and into output_tokens_details, a carrier Claude Code is known to
            // pass through), so they persist in message.usage for the statusline.
            if ev_type == "message_delta" {
                let draft_n = v.pointer("/timings/draft_n").cloned();
                let draft_acc = v.pointer("/timings/draft_n_accepted").cloned();
                if draft_n.is_some() || draft_acc.is_some() {
                    // Sidecar metrics line: Claude Code's typed Usage struct drops
                    // unknown fields, so the statusline reads this file instead.
                    if let (Some(dn), Some(da)) = (
                        draft_n.as_ref().and_then(|x| x.as_u64()),
                        draft_acc.as_ref().and_then(|x| x.as_u64()),
                    ) {
                        if let Err(e) = append_metrics_line(&state.config.metrics_path, dn, da).await {
                            warn!("failed to append metrics log: {e}");
                        }
                    }
                    if let Some(u) = v.get_mut("usage").and_then(|u| u.as_object_mut()) {
                        if let Some(val) = draft_n.clone() {
                            u.insert("draft_n".to_string(), val.clone());
                        }
                        if let Some(val) = draft_acc.clone() {
                            u.insert("draft_n_accepted".to_string(), val);
                        }
                        let otd = u
                            .entry("output_tokens_details")
                            .or_insert_with(|| json!({}));
                        if let Some(m) = otd.as_object_mut() {
                            if let Some(val) = draft_n {
                                m.insert("draft_n".to_string(), val);
                            }
                            if let Some(val) = draft_acc {
                                m.insert("draft_n_accepted".to_string(), val);
                            }
                        }
                    }
                }
            }

            // Forward chunk immediately to Claude Code
            if tx.send(Ok(anthropic_sse_bytes(&ev_type, &v))).await.is_err() {
                debug!("Claude Code client disconnected mid-stream");
                client_aborted = true;
                break 'outer;
            }

            if ev_type == "content_block_delta"
                && v.pointer("/delta/type").and_then(|t| t.as_str()) == Some("thinking_delta")
            {
                if let Some(piece) = v.pointer("/delta/thinking").and_then(|t| t.as_str()) {
                    reasoning_est.add(piece);
                    generated_est.add(piece);
                    if !live_header_sent {
                        live_header_sent = true;
                        let ts = chrono::Local::now().format("%H:%M:%S");
                        live_emit(&state.live_tx, &format!("\n\n=== [{ts}] {model} (anthropic) ===\n"));
                        let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(true)).await;
                    }
                    live_emit(&state.live_tx, piece);
                    let prev_blocks = gate.blocks.len();
                    let decision = TwoStageGate::push_reasoning_async(
                        &mut gate,
                        piece,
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
            } else if ev_type == "content_block_delta"
                && v.pointer("/delta/type").and_then(|t| t.as_str()) == Some("text_delta")
            {
                if let Some(piece) = v.pointer("/delta/text").and_then(|t| t.as_str()) {
                    generated_est.add(piece);
                }
            }
        }
    }

    drop(byte_stream);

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
                    None,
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

    let rendered_prompt = match call_apply_template_anthropic(&state, &fwd_headers, &request_body).await {
        Ok(p) => p,
        Err(e) => {
            warn!("anthropic apply-template failed: {e}");
            let mut open_text_idx = None;
            let mut ec = String::new();
            let mut et = Vec::new();
            let _ = close_anthropic_thinking_block(&tx, &mut thinking_idx).await;
            let _ = emit_anthropic_parsed_events(
                vec![ParsedEvent::Content(format!("\n[sophia-gate error: {e}]"))],
                &tx,
                &mut open_text_idx,
                &mut next_block_idx,
                &mut ec,
                &mut et,
            )
            .await;
            emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, false, generated_est.tokens()).await;
            return;
        }
    };

    let comp_url = format!(
        "{}/v1/completions",
        state.config.upstream.trim_end_matches('/')
    );
    let mut open_text_idx: Option<usize> = None;
    let mut escaped_content = String::new();
    let mut escaped_tool_calls: Vec<LoggedToolCall> = Vec::new();
    let mut hard_escape_reason: Option<String> = None;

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
                    api = "anthropic",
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
                if !emit_anthropic_thinking_delta(&tx, &mut thinking_idx, &mut next_block_idx, &notice).await {
                    client_aborted = true;
                    break 'intervene;
                }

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
                let comp_resp = match send_completion_with_keepalive(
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
                        warn!("anthropic soft pivot /v1/completions returned {status}");
                        emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, false, generated_est.tokens()).await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("anthropic soft pivot /v1/completions failed: {e}");
                        emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, false, generated_est.tokens()).await;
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
                            let ping = json!({ "type": "ping" });
                            if tx.send(Ok(anthropic_sse_bytes("ping", &ping))).await.is_err() {
                                client_aborted = true;
                                break 'intervene;
                            }
                            continue;
                        }
                    };
                    let bytes = match item {
                        Ok(b) => b,
                        Err(e) => {
                            warn!("anthropic soft pivot SSE read error: {e}");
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
                        let piece = v.pointer("/choices/0/text").and_then(|t| t.as_str()).unwrap_or("");
                        if piece.is_empty() {
                            continue;
                        }
                        keepalive.reset();
                        let (r_part, c_part) = splitter.push(piece);
                        if !r_part.is_empty() {
                            reasoning_est.add(&r_part);
                            generated_est.add(&r_part);
                            live_emit(&state.live_tx, &r_part);
                            if !emit_anthropic_thinking_delta(&tx, &mut thinking_idx, &mut next_block_idx, &r_part).await {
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
                            if !close_anthropic_thinking_block(&tx, &mut thinking_idx).await {
                                client_aborted = true;
                                break 'intervene;
                            }
                            let events = parser.push(&c_part);
                            if !emit_anthropic_parsed_events(
                                events,
                                &tx,
                                &mut open_text_idx,
                                &mut next_block_idx,
                                &mut escaped_content,
                                &mut escaped_tool_calls,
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
                    let _ = emit_anthropic_thinking_delta(&tx, &mut thinking_idx, &mut next_block_idx, &tail_r).await;
                }
                let remaining = parser.flush();
                let _ = emit_anthropic_parsed_events(
                    remaining,
                    &tx,
                    &mut open_text_idx,
                    &mut next_block_idx,
                    &mut escaped_content,
                    &mut escaped_tool_calls,
                )
                .await;
                emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, !escaped_tool_calls.is_empty(), generated_est.tokens()).await;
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
                            api = "anthropic",
                            reason = %reason.kind_str(),
                            detail = %brief,
                            consecutive_escapes = o.consecutive_escapes,
                            "escalated hard escape; clearing entire <think> and forcing strategy switch"
                        );
                        format!("\n[sophia-gate: hard escape #{n} ({brief}), clearing <think> and forcing strategy switch]\n", n = o.consecutive_escapes)
                    } else {
                        info!(
                            model = %model,
                            api = "anthropic",
                            reason = %reason.kind_str(),
                            detail = %brief,
                            consecutive_escapes = o.consecutive_escapes,
                            "hard escape triggered; closing thinking block and finalizing"
                        );
                        format!("\n[sophia-gate: hard escape ({brief}), finalizing]\n")
                    }
                } else {
                    info!(
                        model = %model,
                        api = "anthropic",
                        reason = %reason.kind_str(),
                        detail = %brief,
                        "hard escape triggered; closing thinking block and finalizing"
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
                if !emit_anthropic_thinking_delta(&tx, &mut thinking_idx, &mut next_block_idx, &notice).await {
                    client_aborted = true;
                    break 'intervene;
                }
                if !close_anthropic_thinking_block(&tx, &mut thinking_idx).await {
                    client_aborted = true;
                    break 'intervene;
                }

                if reasoning_for_escape.len() < gate.accumulated_reasoning.len() {
                    info!(
                        model = %model,
                        api = "anthropic",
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
                let comp_body = build_completion_body(
                    &model,
                    resolved_prompt,
                    &request_body,
                    state.config.escape_max_tokens,
                    None,
                    generated_est.tokens(),
                );
                let comp_resp = match send_completion_with_keepalive(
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
                        warn!("anthropic continuation /v1/completions returned {status}");
                        emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, false, generated_est.tokens()).await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("anthropic continuation /v1/completions failed: {e}");
                        emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, false, generated_est.tokens()).await;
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
                            let ping = json!({ "type": "ping" });
                            if tx.send(Ok(anthropic_sse_bytes("ping", &ping))).await.is_err() {
                                client_aborted = true;
                                break 'intervene;
                            }
                            continue;
                        }
                    };
                    let bytes = match item {
                        Ok(b) => b,
                        Err(e) => {
                            warn!("anthropic continuation SSE read error: {e}");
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
                        let piece = v.pointer("/choices/0/text").and_then(|t| t.as_str()).unwrap_or("");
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
                            && !emit_anthropic_parsed_events(
                                to_emit,
                                &tx,
                                &mut open_text_idx,
                                &mut next_block_idx,
                                &mut escaped_content,
                                &mut escaped_tool_calls,
                            )
                            .await
                        {
                            client_aborted = true;
                            break 'intervene;
                        }
                        if verbatim_stopped {
                            warn!(
                                model = %model,
                                api = "anthropic",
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
                    let _ = emit_anthropic_parsed_events(
                        remaining,
                        &tx,
                        &mut open_text_idx,
                        &mut next_block_idx,
                        &mut escaped_content,
                        &mut escaped_tool_calls,
                    )
                    .await;
                }
                emit_anthropic_finish(&tx, &mut thinking_idx, &mut open_text_idx, !escaped_tool_calls.is_empty(), generated_est.tokens()).await;
                break;
            }
        }
    }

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
            None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, EmbedderKind};
    use crate::embedder::HeuristicEmbedder;
    use crate::proxy::build_router;
    use axum::routing::post;
    use axum::Router;
    use std::sync::Arc;
    use tokio::net::TcpListener;

    async fn mock_anthropic_messages(_body: axum::Json<Value>) -> Response {
        let evs = vec![
            ("message_start", json!({"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": []}})),
            ("content_block_start", json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})),
            ("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Checking the schema fields and required JSON keys carefully.\n"}})),
            ("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Wait, checking the schema fields and required JSON keys carefully.\n"}})),
            ("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Wait, checking the schema fields and required JSON keys carefully.\n"}})),
            ("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Wait, still looping forever here."}})),
        ];
        let mut out = String::new();
        for (ev, data) in evs {
            out.push_str(&format!("event: {ev}\ndata: {data}\n\n"));
        }
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(out))
            .unwrap()
    }

    async fn mock_apply_template(axum::Json(body): axum::Json<Value>) -> axum::Json<Value> {
        let msgs = body.get("messages").and_then(|v| v.as_array()).unwrap();
        // Billing header must be stripped
        assert!(!msgs.iter().any(|m| m.get("content").and_then(|c| c.as_str()).unwrap_or("").contains("x-anthropic-billing-header")));
        axum::Json(json!({"prompt": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"}))
    }

    async fn mock_completions_escape(axum::Json(body): axum::Json<Value>) -> Response {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap();
        assert!(prompt.contains("</think>\n"));
        let chunks = [
            json!({"choices": [{"text": "Done thinking. <tool_call>\n<function=Read>\n"}]}),
            json!({"choices": [{"text": "<parameter=file_path>\n/tmp/a.txt\n</parameter>\n</function>\n</tool_call>"}]}),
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
    async fn anthropic_messages_hard_escape_and_tool_use() {
        let mock_app = Router::new()
            .route("/v1/messages", post(mock_anthropic_messages))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_escape));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(mock_listener, mock_app).await.unwrap();
        });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_anthropic_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        let config = Config {
            listen: "127.0.0.1:0".to_string(),
            upstream: format!("http://{mock_addr}"),
            embedder: EmbedderKind::Heuristic,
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
            max_pivots: 0,
            pivot_text: "\n[PIVOT]\n".to_string(),
            pivot_presence_penalty: 0.25,
            dynamic_budget: true,
            no_dynamic_budget: false,
            escape_text: "I have already verified this step. Now I will finalize.\n</think>\n".to_string(),
            escape_text_tools: "I have thought enough. Now I will invoke the next tool.\n</think>\n".to_string(),
            escape_max_tokens: 1024,
            cross_turn_cleanup: true,
            cross_turn_escalation: true,
            cross_turn_topic_sim: 0.45,
            cross_turn_pivot_text: "\n[Note: Previous attempts hit a reasoning loop on this same step. Do NOT repeat the prior hypothesis or re-verify the same assumption. Switch to a genuinely different approach, inspect new evidence, or simplify.]".to_string(),
            escalated_escape_text: "Stop repeating this blocked reasoning. Briefly state the exact blocker or provide the best concise answer now.\n</think>\n".to_string(),
            escalated_escape_text_tools: "Stop repeating this blocked approach. Do not retry the same step—either switch to a completely different tool/strategy right now or briefly report the exact blocker to the user.\n</think>\n".to_string(),
            log_path: log_path.clone(),
            log_all: false,
            log_uncertain: false,
            hard_pairs_path: std::env::temp_dir().join("sophia_hard_pairs_test.jsonl"),
            cache_dir: std::env::temp_dir(),
            live_log: std::env::temp_dir().join("sophia_live_test.log"),
            live_state: std::env::temp_dir().join("sophia_live_state_anth_test.json"),
            metrics_path: std::env::temp_dir().join("sophia_metrics_test.jsonl"),
        };

        let state = AppState {
            config: Arc::new(config),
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
            .post(format!("http://{proxy_addr}/v1/messages"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: abc"},
                    {"type": "text", "text": "You are Claude Code."}
                ],
                "messages": [{"role": "user", "content": "read file"}],
                "tools": [{"name": "Read", "description": "read a file", "input_schema": {"type": "object"}}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("\"type\":\"text_delta\""));
        assert!(raw_sse.contains("Done thinking."));
        assert!(raw_sse.contains("\"type\":\"tool_use\""));
        assert!(raw_sse.contains("\"name\":\"Read\""));
        assert!(raw_sse.contains("\"stop_reason\":\"tool_use\""));
        assert!(!raw_sse.contains("\"output_tokens\":0"), "hard escape must report non-zero output_tokens: {raw_sse}");
        assert!(raw_sse.contains("event: message_stop"));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], true);
        assert_eq!(rec["escaped_tool_calls"][0]["name"], "Read");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn converts_anthropic_system_and_tool_blocks() {
        let out = anthropic_to_template_payload(&json!({
            "model": "local/test",
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "context_management": {
                "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
            },
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: xyz"},
                {"type": "text", "text": "Be concise."}
            ],
            "messages": [
                {"role": "user", "content": "run ls"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "I should list files first."},
                    {"type": "text", "text": "Running."},
                    {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "ls"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "a.txt\nb.txt"}
                ]}
            ]
        }));
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(out["reasoning_effort"], "high");
        assert_eq!(out["preserve_thinking"], true);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "Be concise.");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "I should list files first.");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "Bash");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["arguments"], json!({"command": "ls"}));
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "tu_1");
    }

    #[test]
    fn matches_splash_prefix_parity_for_multipart_system_tools_and_effort() {
        let out = anthropic_to_template_payload(&json!({
            "model": "local/test",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: secret"},
                {"type": "text", "text": "Part A."},
                {"type": "text", "text": "Part B."}
            ],
            "tools": [{
                "name": "Alpha",
                "input_schema": {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "integer"}}},
                "strict": true
            }],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "after"},
                    {"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": "boom"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "first."},
                    {"type": "thinking", "thinking": "second."}
                ]}
            ]
        }));
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(out["reasoning_effort"], "none");
        assert!(out.get("preserve_thinking").is_none());
        assert_eq!(msgs[0]["content"], json!([
            {"type": "text", "text": "Part A."},
            {"type": "text", "text": "Part B."}
        ]));
        // tool_result emitted before user text, with error prefix
        assert_eq!(msgs[1]["role"], "tool");
        assert_eq!(msgs[1]["content"], "Tool execution failed:\nboom");
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[2]["content"], "after");
        // reasoning parts joined with ""
        assert_eq!(msgs[3]["reasoning_content"], "first.second.");
        // tools omit missing description and preserve exact key order
        let fn_keys: Vec<&str> = out["tools"][0]["function"]
            .as_object()
            .unwrap()
            .keys()
            .map(|s| s.as_str())
            .collect();
        assert_eq!(fn_keys, vec!["name", "parameters", "strict"]);
        let prop_keys: Vec<&str> = out["tools"][0]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(|s| s.as_str())
            .collect();
        assert_eq!(prop_keys, vec!["z", "a"]);
    }

    #[test]
    fn rewrites_omitted_and_updates_display_to_summarized() {
        let mut omitted = json!({"thinking": {"type": "adaptive", "display": "omitted"}});
        assert!(force_visible_thinking(&mut omitted));
        assert_eq!(omitted["thinking"]["display"], "summarized");

        let mut updates = json!({"thinking": {"type": "enabled", "display": "updates", "budget_tokens": 2048}});
        assert!(force_visible_thinking(&mut updates));
        assert_eq!(updates["thinking"]["display"], "summarized");

        let mut none_display = json!({"thinking": {"type": "adaptive"}});
        assert!(!force_visible_thinking(&mut none_display));
    }

    async fn mock_completions_escape_bare_fn(axum::Json(body): axum::Json<Value>) -> Response {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap();
        assert!(prompt.contains("</think>\n"));
        assert!(prompt.contains("Now I will invoke the next tool."));
        // Simulate Splash /v1/completions stripping <tool_call> and </tool_call> special tokens
        let chunks = [
            json!({"choices": [{"text": "Running check:\n<function=Bash>\n"}]}),
            json!({"choices": [{"text": "<parameter=command>\necho ok\n</parameter>\n</function>\n"}]}),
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
    async fn anthropic_messages_hard_escape_parses_bare_qwen_function() {
        let mock_app = Router::new()
            .route("/v1/messages", post(mock_anthropic_messages))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_escape_bare_fn));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(mock_listener, mock_app).await.unwrap();
        });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_gate_anthropic_bare_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));

        let config = Config {
            listen: "127.0.0.1:0".to_string(),
            upstream: format!("http://{mock_addr}"),
            embedder: EmbedderKind::Heuristic,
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
            max_pivots: 0,
            pivot_text: "\n[PIVOT]\n".to_string(),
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
            log_path: log_path.clone(),
            log_all: false,
            log_uncertain: false,
            hard_pairs_path: std::env::temp_dir().join("sophia_hard_pairs_bare_test.jsonl"),
            cache_dir: std::env::temp_dir(),
            live_log: std::env::temp_dir().join("sophia_live_bare_test.log"),
            live_state: std::env::temp_dir().join("sophia_live_state_anth_bare_test.json"),
            metrics_path: std::env::temp_dir().join("sophia_metrics_bare_test.jsonl"),
        };

        let state = AppState {
            config: Arc::new(config),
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
            .post(format!("http://{proxy_addr}/v1/messages"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: abc"},
                    {"type": "text", "text": "You are Claude Code."}
                ],
                "messages": [{"role": "user", "content": "run echo"}],
                "tools": [{
                    "name": "Bash",
                    "description": "run a shell command",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"}
                        }
                    }
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("\"type\":\"text_delta\""));
        assert!(raw_sse.contains("Running check:"));
        assert!(raw_sse.contains("\"type\":\"tool_use\""));
        assert!(raw_sse.contains("\"name\":\"Bash\""));
        assert!(raw_sse.contains("\\\"command\\\":\\\"echo ok\\\""));
        assert!(raw_sse.contains("\"stop_reason\":\"tool_use\""));
        assert!(raw_sse.contains("event: message_stop"));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], true);
        assert_eq!(rec["escaped_tool_calls"][0]["name"], "Bash");
        assert_eq!(rec["escaped_tool_calls"][0]["arguments"], "{\"command\":\"echo ok\"}");
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[test]
    fn converts_tool_reference_response_format_and_system_tool_changes() {
        let out = anthropic_to_template_payload(&json!({
            "model": "local/test",
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            },
            "tools": [
                {"name": "Keep", "input_schema": {"type": "object"}},
                {"name": "DropMe", "input_schema": {"type": "object"}}
            ],
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "Extra note."},
                    {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "DropMe"}},
                    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                        "name": "Added",
                        "description": "new tool",
                        "input_schema": {"type": "object"}
                    }}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "tool_reference", "tool_name": "ExitPlanMode"}
                    ]}
                ]}
            ]
        }));
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "Extra note.");
        assert_eq!(msgs[1]["role"], "tool");
        assert_eq!(msgs[1]["content"], "\nAvailable tool: ExitPlanMode\n");
        assert_eq!(
            out["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": {
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": true
                }
            })
        );
        let tool_names: Vec<&str> = out["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(tool_names, vec!["Keep", "Added"]);
    }

    #[tokio::test]
    async fn anthropic_emits_ping_despite_upstream_sse_comments() {
        async fn mock_completions_with_comments(_body: axum::Json<Value>) -> Response {
            let s = futures::stream::iter(vec![
                Ok::<Bytes, Infallible>(Bytes::from_static(b": splash-keepalive\n\n")),
                Ok::<Bytes, Infallible>(Bytes::from_static(b": splash-keepalive\n\n")),
                Ok::<Bytes, Infallible>(Bytes::from_static(b": splash-keepalive\n\n")),
                Ok::<Bytes, Infallible>(Bytes::from_static(b": splash-keepalive\n\n")),
                Ok::<Bytes, Infallible>(Bytes::from_static(b": splash-keepalive\n\n")),
                Ok::<Bytes, Infallible>(Bytes::from_static(
                    b"data: {\"choices\":[{\"text\":\"Final answer.\"}]}\n\ndata: [DONE]\n\n",
                )),
            ])
            .then(|item| async move {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                item
            });
            Response::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(s))
                .unwrap()
        }

        let mock_app = Router::new()
            .route("/v1/messages", post(mock_anthropic_messages))
            .route("/apply-template", post(mock_apply_template))
            .route("/v1/completions", post(mock_completions_with_comments));
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let log_path = std::env::temp_dir().join(format!(
            "sophia_ping_starvation_{}.jsonl",
            uuid::Uuid::new_v4().simple()
        ));
        let config = Config {
            listen: "127.0.0.1:0".to_string(),
            upstream: format!("http://{mock_addr}"),
            embedder: EmbedderKind::Heuristic,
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
            max_pivots: 0,
            pivot_text: "\n[PIVOT]\n".to_string(),
            pivot_presence_penalty: 0.25,
            dynamic_budget: true,
            no_dynamic_budget: false,
            escape_text: "Finalizing.\n</think>\n".to_string(),
            escape_text_tools: "Finalizing.\n</think>\n".to_string(),
            escape_max_tokens: 1024,
            cross_turn_cleanup: true,
            cross_turn_escalation: true,
            cross_turn_topic_sim: 0.45,
            cross_turn_pivot_text: "\n[Note: Previous attempts hit a reasoning loop on this same step. Do NOT repeat the prior hypothesis or re-verify the same assumption. Switch to a genuinely different approach, inspect new evidence, or simplify.]".to_string(),
            escalated_escape_text: "Stop repeating this blocked reasoning. Briefly state the exact blocker or provide the best concise answer now.\n</think>\n".to_string(),
            escalated_escape_text_tools: "Stop repeating this blocked approach. Do not retry the same step—either switch to a completely different tool/strategy right now or briefly report the exact blocker to the user.\n</think>\n".to_string(),
            log_path: log_path.clone(),
            log_all: false,
            log_uncertain: false,
            hard_pairs_path: std::env::temp_dir().join("sophia_hard_pairs_ping_test.jsonl"),
            cache_dir: std::env::temp_dir(),
            live_log: std::env::temp_dir().join("sophia_live_ping_test.log"),
            live_state: std::env::temp_dir().join("sophia_live_state_anth_ping_test.json"),
            metrics_path: std::env::temp_dir().join("sophia_metrics_ping_test.jsonl"),
        };
        let state = AppState {
            config: Arc::new(config),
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
            .post(format!("http://{proxy_addr}/v1/messages"))
            .json(&json!({
                "model": "local/test",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();
        assert!(raw_sse.contains("event: ping"), "expected ping keepalive despite SSE comments: {raw_sse}");
        assert!(raw_sse.contains("Final answer."));
        let _ = tokio::fs::remove_file(&log_path).await;
    }
}
