use std::collections::HashMap;
use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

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
    append_hard_pairs, append_trace, live_emit, write_live_state_atomic, InterventionEvent,
    LoggedToolCall, TraceRecord,
};
use crate::proxy::{
    build_completion_body, build_continuation_prompt, compute_implicit_feedback,
    drain_named_sse_events, drain_sse_events, format_reason_brief,
    forward_request_headers, forward_response_headers, hash_last_user_prompt, reason_to_event,
    render_template_with_quoting, resolve_completion_prompt, send_openai_completion_with_keepalive,
    AppState, RenderedTemplate, ThinkEndSplitter, TokenEstimator,
};
use crate::tool_parser::{ParsedEvent, ToolCallStreamParser};

const CUSTOM_INPUT_FIELD: &str = "input";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResponsesToolMeta {
    pub namespace: Option<String>,
    pub name: String,
    pub is_custom: bool,
}

fn responses_sse_bytes(event: &str, seq: &mut u64, mut payload: Value) -> Bytes {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("type".to_string(), json!(event));
        obj.insert("sequence_number".to_string(), json!(*seq));
    }
    *seq = seq.saturating_add(1);
    Bytes::from(format!("event: {event}\ndata: {payload}\n\n"))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn extract_responses_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn convert_responses_tools(
    tools: &[Value],
) -> (Vec<Value>, HashMap<String, ResponsesToolMeta>) {
    let mut oai_tools = Vec::new();
    let mut meta = HashMap::new();

    let mut push_one = |tool: &Value, ns: Option<&str>| {
        let kind = tool.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(name) = tool.get("name").and_then(|v| v.as_str()) else {
            return;
        };
        let alias = match ns {
            Some(n) => format!("{n}__{name}"),
            None => name.to_string(),
        };
        match kind {
            "function" => {
                let mut fn_obj = Map::new();
                fn_obj.insert("name".to_string(), json!(alias));
                for k in ["description", "parameters", "strict"] {
                    if let Some(v) = tool.get(k) {
                        fn_obj.insert(k.to_string(), v.clone());
                    }
                }
                oai_tools.push(json!({ "type": "function", "function": Value::Object(fn_obj) }));
                meta.insert(
                    alias,
                    ResponsesToolMeta {
                        namespace: ns.map(|s| s.to_string()),
                        name: name.to_string(),
                        is_custom: false,
                    },
                );
            }
            "custom" => {
                let desc = tool
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                oai_tools.push(json!({
                    "type": "function",
                    "function": {
                        "name": alias,
                        "description": desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                CUSTOM_INPUT_FIELD: {
                                    "type": "string",
                                    "description": "The tool's input, as raw text."
                                }
                            },
                            "required": [CUSTOM_INPUT_FIELD],
                            "additionalProperties": false
                        }
                    }
                }));
                meta.insert(
                    alias,
                    ResponsesToolMeta {
                        namespace: ns.map(|s| s.to_string()),
                        name: name.to_string(),
                        is_custom: true,
                    },
                );
            }
            _ => {}
        }
    };

    for t in tools {
        if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = t.get("name").and_then(|v| v.as_str());
            if let Some(children) = t.get("tools").and_then(|v| v.as_array()) {
                for ch in children {
                    push_one(ch, ns);
                }
            }
        } else {
            push_one(t, None);
        }
    }

    (oai_tools, meta)
}

/// Convert an OpenAI `/v1/responses` request body into an OpenAI Chat payload suitable
/// for Splash `POST /apply-template` (or the local Qwen ChatML fallback), mirroring
/// Splash's `dialects/responses.py::to_chat_body`.
pub(crate) fn responses_to_template_payload(
    body: &Value,
) -> (Value, HashMap<String, ResponsesToolMeta>) {
    let mut messages: Vec<Value> = Vec::new();
    let mut tool_meta: HashMap<String, ResponsesToolMeta> = HashMap::new();
    let mut oai_tools_all: Vec<Value> = Vec::new();
    let mut has_past_reasoning = false;

    if let Some(instr) = body.get("instructions").and_then(|v| v.as_str()) {
        if !instr.is_empty() {
            messages.push(json!({ "role": "system", "content": instr }));
        }
    }

    let mut pending_assistant: Option<Map<String, Value>> = None;
    let flush_assistant = |pending: &mut Option<Map<String, Value>>, msgs: &mut Vec<Value>| {
        if let Some(obj) = pending.take() {
            msgs.push(Value::Object(obj));
        }
    };

    fn ensure_assistant(pending: &mut Option<Map<String, Value>>) -> &mut Map<String, Value> {
        pending.get_or_insert_with(|| {
            let mut m = Map::new();
            m.insert("role".to_string(), json!("assistant"));
            m.insert("content".to_string(), json!(""));
            m
        })
    }

    match body.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let kind = item
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("message");
                match kind {
                    "message" => {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let text = extract_responses_text(item.get("content"));
                        match role {
                            "user" => {
                                flush_assistant(&mut pending_assistant, &mut messages);
                                messages.push(json!({ "role": "user", "content": text }));
                            }
                            "system" | "developer" => {
                                flush_assistant(&mut pending_assistant, &mut messages);
                                messages.push(json!({ "role": "system", "content": text }));
                            }
                            "assistant" => {
                                let a = ensure_assistant(&mut pending_assistant);
                                let prev = a
                                    .get("content")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                a.insert("content".to_string(), json!(format!("{prev}{text}")));
                            }
                            _ => {}
                        }
                    }
                    "reasoning" => {
                        let mut text = extract_responses_text(item.get("content"));
                        if text.is_empty() {
                            text = extract_responses_text(item.get("summary"));
                        }
                        if !text.is_empty() {
                            has_past_reasoning = true;
                            let a = ensure_assistant(&mut pending_assistant);
                            let prev = a
                                .get("reasoning_content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            a.insert(
                                "reasoning_content".to_string(),
                                json!(format!("{prev}{text}")),
                            );
                        }
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let raw_name = item.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let name = match item.get("namespace").and_then(|v| v.as_str()) {
                            Some(ns) => format!("{ns}__{raw_name}"),
                            None => raw_name.to_string(),
                        };
                        let args = item
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}");
                        let a = ensure_assistant(&mut pending_assistant);
                        let tcs = a
                            .entry("tool_calls".to_string())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Some(arr) = tcs.as_array_mut() {
                            arr.push(json!({
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            }));
                        }
                    }
                    "custom_tool_call" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let raw_name = item.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let name = match item.get("namespace").and_then(|v| v.as_str()) {
                            Some(ns) => format!("{ns}__{raw_name}"),
                            None => raw_name.to_string(),
                        };
                        let input = item.get("input").and_then(|v| v.as_str()).unwrap_or("");
                        let args_json =
                            serde_json::to_string(&json!({ CUSTOM_INPUT_FIELD: input }))
                                .unwrap_or_else(|_| "{}".to_string());
                        let a = ensure_assistant(&mut pending_assistant);
                        let tcs = a
                            .entry("tool_calls".to_string())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Some(arr) = tcs.as_array_mut() {
                            arr.push(json!({
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": args_json }
                            }));
                        }
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let output_val = match item.get("output") {
                            Some(Value::Object(o)) => o.get("content"),
                            other => other,
                        };
                        let out_text = extract_responses_text(output_val);
                        flush_assistant(&mut pending_assistant, &mut messages);
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": out_text
                        }));
                    }
                    "additional_tools" => {
                        if let Some(ts) = item.get("tools").and_then(|v| v.as_array()) {
                            let (converted, extra_meta) = convert_responses_tools(ts);
                            if !converted.is_empty() {
                                tool_meta.extend(extra_meta);
                                oai_tools_all.extend(converted.clone());
                                flush_assistant(&mut pending_assistant, &mut messages);
                                messages.push(json!({ "role": "system", "tools": converted }));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    flush_assistant(&mut pending_assistant, &mut messages);

    if let Some(ts) = body.get("tools").and_then(|v| v.as_array()) {
        let (converted, top_meta) = convert_responses_tools(ts);
        // Let top-level tools act as defaults; additional_tools in input override same alias.
        for (k, v) in top_meta {
            tool_meta.entry(k).or_insert(v);
        }
        let mut combined = converted;
        combined.extend(oai_tools_all);
        oai_tools_all = combined;
    }

    let mut payload = Map::new();
    if let Some(model) = body.get("model") {
        payload.insert("model".to_string(), model.clone());
    }
    payload.insert("messages".to_string(), Value::Array(messages));
    if !oai_tools_all.is_empty() {
        payload.insert("tools".to_string(), Value::Array(oai_tools_all));
    }
    if let Some(effort) = body.pointer("/reasoning/effort").and_then(|v| v.as_str()) {
        payload.insert("reasoning_effort".to_string(), json!(effort));
    }
    if has_past_reasoning || body.get("preserve_thinking") == Some(&json!(true)) {
        payload.insert("preserve_thinking".to_string(), json!(true));
    }
    if let Some(kwargs) = body.get("chat_template_kwargs") {
        if !kwargs.is_null() {
            payload.insert("chat_template_kwargs".to_string(), kwargs.clone());
        }
    }
    payload.insert("add_generation_prompt".to_string(), json!(true));
    (Value::Object(payload), tool_meta)
}

fn extract_custom_input(arguments_json: &str) -> String {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(arguments_json) {
        if let Some(s) = map.get(CUSTOM_INPUT_FIELD).and_then(|v| v.as_str()) {
            return s.to_string();
        }
    }
    arguments_json.to_string()
}

async fn call_apply_template_responses(
    state: &AppState,
    fwd_headers: &reqwest::header::HeaderMap,
    payload: &Value,
) -> anyhow::Result<RenderedTemplate> {
    render_template_with_quoting(state, fwd_headers, payload, "responses").await
}

pub async fn handle_responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let parsed_body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")).into_response();
        }
    };

    let is_stream = parsed_body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_prev_id = parsed_body
        .get("previous_response_id")
        .and_then(|v| v.as_str())
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    let upstream_url = format!(
        "{}/v1/responses",
        state.config.upstream.trim_end_matches('/')
    );
    let mut fwd_headers = forward_request_headers(&headers);
    fwd_headers.remove(reqwest::header::CONTENT_TYPE);

    // Non-streaming or stateful previous_response_id requests pass through untouched.
    if !is_stream || has_prev_id {
        return match state
            .client
            .post(&upstream_url)
            .headers(fwd_headers)
            .header("content-type", "application/json")
            .body(body)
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
        .body(body)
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
    tokio::spawn(run_gated_responses_stream(
        state,
        fwd_headers,
        parsed_body,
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

struct ResponsesEmitter {
    resp_id: String,
    created_at: u64,
    model: String,
    seq: u64,
    next_output_index: usize,
    open_reasoning: Option<(usize, String, String)>, // (output_index, item_id, text)
    open_msg: Option<(usize, String, String)>,       // (output_index, item_id, text)
    completed_items: Vec<Value>,
}

impl ResponsesEmitter {
    fn new(model: String) -> Self {
        Self {
            resp_id: format!("resp_{}", uuid::Uuid::new_v4().simple()),
            created_at: now_unix_secs(),
            model,
            seq: 0,
            next_output_index: 0,
            open_reasoning: None,
            open_msg: None,
            completed_items: Vec::new(),
        }
    }

    async fn emit_reasoning_delta(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, Infallible>>,
        delta: &str,
    ) -> bool {
        if delta.is_empty() {
            return true;
        }
        if self.open_reasoning.is_none() {
            let idx = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("rs_{}_{}", self.resp_id.trim_start_matches("resp_"), idx);
            let added = json!({
                "output_index": idx,
                "item": {
                    "id": item_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "content": [],
                    "encrypted_content": null
                }
            });
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.output_item.added",
                    &mut self.seq,
                    added,
                )))
                .await
                .is_err()
            {
                return false;
            }
            let part_added = json!({
                "item_id": item_id,
                "output_index": idx,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": "" }
            });
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.reasoning_summary_part.added",
                    &mut self.seq,
                    part_added,
                )))
                .await
                .is_err()
            {
                return false;
            }
            self.open_reasoning = Some((idx, item_id, String::new()));
        }

        let (idx, item_id, text_buf) = self.open_reasoning.as_mut().unwrap();
        text_buf.push_str(delta);
        let payload = json!({
            "item_id": item_id,
            "output_index": *idx,
            "summary_index": 0,
            "delta": delta
        });
        tx.send(Ok(responses_sse_bytes(
            "response.reasoning_summary_text.delta",
            &mut self.seq,
            payload,
        )))
        .await
        .is_ok()
    }

    async fn close_reasoning(&mut self, tx: &mpsc::Sender<Result<Bytes, Infallible>>) -> bool {
        let Some((idx, item_id, full_text)) = self.open_reasoning.take() else {
            return true;
        };
        let done_text = json!({
            "item_id": item_id,
            "output_index": idx,
            "summary_index": 0,
            "text": full_text
        });
        if tx
            .send(Ok(responses_sse_bytes(
                "response.reasoning_summary_text.done",
                &mut self.seq,
                done_text,
            )))
            .await
            .is_err()
        {
            return false;
        }
        let part = json!({ "type": "summary_text", "text": full_text });
        let done_part = json!({
            "item_id": item_id,
            "output_index": idx,
            "summary_index": 0,
            "part": part
        });
        if tx
            .send(Ok(responses_sse_bytes(
                "response.reasoning_summary_part.done",
                &mut self.seq,
                done_part,
            )))
            .await
            .is_err()
        {
            return false;
        }
        let item = json!({
            "id": item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": full_text }],
            "content": [{ "type": "reasoning_text", "text": full_text }],
            "encrypted_content": null
        });
        self.completed_items.push(item.clone());
        tx.send(Ok(responses_sse_bytes(
            "response.output_item.done",
            &mut self.seq,
            json!({ "output_index": idx, "item": item }),
        )))
        .await
        .is_ok()
    }

    async fn emit_text_delta(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, Infallible>>,
        delta: &str,
    ) -> bool {
        if delta.is_empty() {
            return true;
        }
        if !self.close_reasoning(tx).await {
            return false;
        }
        if self.open_msg.is_none() {
            let idx = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("msg_{}_{}", self.resp_id.trim_start_matches("resp_"), idx);
            let item = json!({
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": []
            });
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.output_item.added",
                    &mut self.seq,
                    json!({ "output_index": idx, "item": item }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            let part = json!({ "type": "output_text", "text": "", "annotations": [] });
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.content_part.added",
                    &mut self.seq,
                    json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "part": part }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            self.open_msg = Some((idx, item_id, String::new()));
        }
        let (idx, item_id, text_buf) = self.open_msg.as_mut().unwrap();
        text_buf.push_str(delta);
        tx.send(Ok(responses_sse_bytes(
            "response.output_text.delta",
            &mut self.seq,
            json!({
                "item_id": item_id,
                "output_index": *idx,
                "content_index": 0,
                "delta": delta,
                "logprobs": []
            }),
        )))
        .await
        .is_ok()
    }

    async fn close_msg(&mut self, tx: &mpsc::Sender<Result<Bytes, Infallible>>) -> bool {
        let Some((idx, item_id, full_text)) = self.open_msg.take() else {
            return true;
        };
        if tx
            .send(Ok(responses_sse_bytes(
                "response.output_text.done",
                &mut self.seq,
                json!({
                    "item_id": item_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": full_text,
                    "logprobs": []
                }),
            )))
            .await
            .is_err()
        {
            return false;
        }
        let part = json!({ "type": "output_text", "text": full_text, "annotations": [] });
        if tx
            .send(Ok(responses_sse_bytes(
                "response.content_part.done",
                &mut self.seq,
                json!({ "item_id": item_id, "output_index": idx, "content_index": 0, "part": part }),
            )))
            .await
            .is_err()
        {
            return false;
        }
        let item = json!({
            "id": item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part]
        });
        self.completed_items.push(item.clone());
        tx.send(Ok(responses_sse_bytes(
            "response.output_item.done",
            &mut self.seq,
            json!({ "output_index": idx, "item": item }),
        )))
        .await
        .is_ok()
    }

    async fn emit_tool_call(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, Infallible>>,
        call_id: &str,
        alias_name: &str,
        arguments_json: &str,
        tool_meta: &HashMap<String, ResponsesToolMeta>,
    ) -> bool {
        if !self.close_reasoning(tx).await || !self.close_msg(tx).await {
            return false;
        }
        let idx = self.next_output_index;
        self.next_output_index += 1;
        let meta = tool_meta.get(alias_name);
        let real_name = meta.map(|m| m.name.as_str()).unwrap_or(alias_name);
        let ns = meta.and_then(|m| m.namespace.as_deref());
        let is_custom = meta.map(|m| m.is_custom).unwrap_or(false);

        if is_custom {
            let item_id = format!("ctc_{}_{}", self.resp_id.trim_start_matches("resp_"), idx);
            let input_str = extract_custom_input(arguments_json);
            let mut in_prog = json!({
                "id": item_id,
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": real_name,
                "input": ""
            });
            if let Some(n) = ns {
                in_prog["namespace"] = json!(n);
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.output_item.added",
                    &mut self.seq,
                    json!({ "output_index": idx, "item": in_prog }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.custom_tool_call_input.delta",
                    &mut self.seq,
                    json!({ "item_id": item_id, "output_index": idx, "delta": input_str }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.custom_tool_call_input.done",
                    &mut self.seq,
                    json!({ "item_id": item_id, "output_index": idx, "input": input_str }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            let mut done_item = json!({
                "id": item_id,
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": call_id,
                "name": real_name,
                "input": input_str
            });
            if let Some(n) = ns {
                done_item["namespace"] = json!(n);
            }
            self.completed_items.push(done_item.clone());
            tx.send(Ok(responses_sse_bytes(
                "response.output_item.done",
                &mut self.seq,
                json!({ "output_index": idx, "item": done_item }),
            )))
            .await
            .is_ok()
        } else {
            let item_id = format!("fc_{}_{}", self.resp_id.trim_start_matches("resp_"), idx);
            let mut in_prog = json!({
                "id": item_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": real_name,
                "arguments": ""
            });
            if let Some(n) = ns {
                in_prog["namespace"] = json!(n);
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.output_item.added",
                    &mut self.seq,
                    json!({ "output_index": idx, "item": in_prog }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.function_call_arguments.delta",
                    &mut self.seq,
                    json!({ "item_id": item_id, "output_index": idx, "delta": arguments_json }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            if tx
                .send(Ok(responses_sse_bytes(
                    "response.function_call_arguments.done",
                    &mut self.seq,
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "name": real_name,
                        "arguments": arguments_json
                    }),
                )))
                .await
                .is_err()
            {
                return false;
            }
            let mut done_item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": real_name,
                "arguments": arguments_json
            });
            if let Some(n) = ns {
                done_item["namespace"] = json!(n);
            }
            self.completed_items.push(done_item.clone());
            tx.send(Ok(responses_sse_bytes(
                "response.output_item.done",
                &mut self.seq,
                json!({ "output_index": idx, "item": done_item }),
            )))
            .await
            .is_ok()
        }
    }

    async fn emit_parsed_events(
        &mut self,
        events: Vec<ParsedEvent>,
        tx: &mpsc::Sender<Result<Bytes, Infallible>>,
        tool_meta: &HashMap<String, ResponsesToolMeta>,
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
                    if !self.emit_text_delta(tx, &text).await {
                        return false;
                    }
                }
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    let real_name = tool_meta
                        .get(&name)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| name.clone());
                    escaped_tool_calls.push(LoggedToolCall {
                        id: id.clone(),
                        name: real_name,
                        arguments: arguments_json.clone(),
                    });
                    if !self
                        .emit_tool_call(tx, &id, &name, &arguments_json, tool_meta)
                        .await
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    async fn emit_completed(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, Infallible>>,
        prompt_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
        has_tool_calls: bool,
    ) {
        let _ = self.close_reasoning(tx).await;
        let _ = self.close_msg(tx).await;
        let response = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "completed",
            "incomplete_details": null,
            "error": null,
            "model": self.model,
            "output": self.completed_items,
            "parallel_tool_calls": true,
            "store": false,
            "previous_response_id": null,
            "text": { "format": { "type": "text" } },
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "output_tokens_details": { "reasoning_tokens": reasoning_tokens },
                "total_tokens": prompt_tokens.saturating_add(output_tokens)
            },
            "end_turn": !has_tool_calls
        });
        let _ = tx
            .send(Ok(responses_sse_bytes(
                "response.completed",
                &mut self.seq,
                json!({ "response": response }),
            )))
            .await;
    }
}

async fn run_gated_responses_stream(
    state: AppState,
    fwd_headers: reqwest::header::HeaderMap,
    request_body: Value,
    upstream_resp: reqwest::Response,
    tx: mpsc::Sender<Result<Bytes, Infallible>>,
) {
    let model = request_body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let (template_payload, tool_meta) = responses_to_template_payload(&request_body);
    let log_messages = template_payload
        .get("messages")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let oai_tools = template_payload.get("tools").cloned();

    let mut gate = TwoStageGate::new(GateOptions::from_config(&state.config));
    crate::gate::seed_event_times(&mut gate, &state.config.live_state);
    let mut em = ResponsesEmitter::new(model.clone());
    let mut sse_buf: Vec<u8> = Vec::new();
    let mut byte_stream = upstream_resp.bytes_stream();
    let mut interventions: Vec<InterventionEvent> = Vec::new();
    let mut pending_decision: Option<GateDecision> = None;
    let mut live_header_sent = false;
    let mut client_aborted = false;
    let thinking_budget: Option<u64> = request_body
        .get("thinking_token_budget")
        .and_then(|v| v.as_u64());
    let mut prompt_tokens: u64 = 0;
    let mut generated_est = TokenEstimator::default();
    let mut reasoning_est = TokenEstimator::default();

    'outer: while let Some(item) = byte_stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                warn!("upstream Responses SSE read error: {e}");
                break;
            }
        };
        sse_buf.extend_from_slice(&bytes);

        for (event_name, data) in drain_named_sse_events(&mut sse_buf) {
            let Ok(v) = serde_json::from_str::<Value>(&data) else {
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
                v.get("type")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string()
            };

            if let Some(seq) = v.get("sequence_number").and_then(|s| s.as_u64()) {
                if seq + 1 > em.seq {
                    em.seq = seq + 1;
                }
            }
            if let Some(idx) = v.get("output_index").and_then(|i| i.as_u64()).map(|i| i as usize) {
                if idx + 1 > em.next_output_index {
                    em.next_output_index = idx + 1;
                }
            }

            match ev_type.as_str() {
                "response.created" | "response.in_progress" => {
                    if let Some(id) = v.pointer("/response/id").and_then(|s| s.as_str()) {
                        em.resp_id = id.to_string();
                    }
                    if let Some(ts) = v.pointer("/response/created_at").and_then(|s| s.as_u64()) {
                        em.created_at = ts;
                    }
                }
                "response.output_item.added" => {
                    if v.pointer("/item/type").and_then(|t| t.as_str()) == Some("reasoning") {
                        let idx = v
                            .get("output_index")
                            .and_then(|i| i.as_u64())
                            .unwrap_or(0) as usize;
                        let item_id = v
                            .pointer("/item/id")
                            .and_then(|s| s.as_str())
                            .unwrap_or("rs_0")
                            .to_string();
                        em.open_reasoning = Some((idx, item_id, String::new()));
                    }
                }
                "response.output_item.done" => {
                    if let Some(done_item) = v.get("item") {
                        if done_item.get("type").and_then(|t| t.as_str()) == Some("reasoning") {
                            em.open_reasoning = None;
                        }
                        em.completed_items.push(done_item.clone());
                    }
                }
                "response.completed" => {
                    if let Some(pt) = v.pointer("/response/usage/input_tokens").and_then(|x| x.as_u64())
                    {
                        prompt_tokens = prompt_tokens.max(pt);
                    }
                }
                _ => {}
            }

            let raw_fwd = format!("event: {ev_type}\ndata: {v}\n\n");
            if tx.send(Ok(Bytes::from(raw_fwd))).await.is_err() {
                debug!("Responses client disconnected mid-stream");
                client_aborted = true;
                break 'outer;
            }

            if matches!(
                ev_type.as_str(),
                "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
            ) {
                if let Some(piece) = v.get("delta").and_then(|d| d.as_str()) {
                    reasoning_est.add(piece);
                    generated_est.add(piece);
                    if let Some((_, _, ref mut txt)) = em.open_reasoning {
                        txt.push_str(piece);
                    }
                    if !live_header_sent {
                        live_header_sent = true;
                        let ts = chrono::Local::now().format("%H:%M:%S");
                        live_emit(
                            &state.live_tx,
                            &format!("\n\n=== [{ts}] {model} (responses) ===\n"),
                        );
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
            } else if ev_type == "response.output_text.delta" {
                if let Some(piece) = v.get("delta").and_then(|d| d.as_str()) {
                    generated_est.add(piece);
                }
            }
        }
    }

    drop(byte_stream);

    if pending_decision.is_none() || client_aborted {
        if live_header_sent {
            let _ = write_live_state_atomic(&state.config.live_state, &gate.live_snapshot(false)).await;
        }
        let should_log_hard = state.config.log_uncertain;
        let should_log_trace = state.config.log_all && !gate.accumulated_reasoning.is_empty();
        if should_log_hard || should_log_trace {
            let prompt_hash = hash_last_user_prompt(&log_messages);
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
                    log_messages,
                    oai_tools,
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

    let rendered_prompt =
        match call_apply_template_responses(&state, &fwd_headers, &template_payload).await {
            Ok(p) => p,
            Err(e) => {
                warn!("responses apply-template failed: {e}");
                let mut ec = String::new();
                let mut et = Vec::new();
                let _ = em
                    .emit_parsed_events(
                        vec![ParsedEvent::Content(format!("\n[sophia-gate error: {e}]"))],
                        &tx,
                        &tool_meta,
                        &mut ec,
                        &mut et,
                    )
                    .await;
                em.emit_completed(&tx, prompt_tokens, generated_est.tokens(), reasoning_est.tokens(), false)
                    .await;
                return;
            }
        };

    let comp_url = format!(
        "{}/v1/completions",
        state.config.upstream.trim_end_matches('/')
    );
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
                    api = "responses",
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
                if !em.emit_reasoning_delta(&tx, &notice).await {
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
                        warn!("responses soft pivot /v1/completions returned {status}");
                        em.emit_completed(&tx, prompt_tokens, generated_est.tokens(), reasoning_est.tokens(), false)
                            .await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("responses soft pivot /v1/completions failed: {e}");
                        em.emit_completed(&tx, prompt_tokens, generated_est.tokens(), reasoning_est.tokens(), false)
                            .await;
                        break 'intervene;
                    }
                };

                let mut splitter = ThinkEndSplitter::new();
                let mut parser = ToolCallStreamParser::with_tools(oai_tools.as_ref());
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
                            warn!("responses soft pivot SSE read error: {e}");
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
                            if !em.emit_reasoning_delta(&tx, &r_part).await {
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
                            if !em
                                .emit_parsed_events(
                                    events,
                                    &tx,
                                    &tool_meta,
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
                    reasoning_est.add(&tail_r);
                    generated_est.add(&tail_r);
                    let _ = em.emit_reasoning_delta(&tx, &tail_r).await;
                }
                let remaining = parser.flush();
                let _ = em
                    .emit_parsed_events(
                        remaining,
                        &tx,
                        &tool_meta,
                        &mut escaped_content,
                        &mut escaped_tool_calls,
                    )
                    .await;
                em.emit_completed(
                    &tx,
                    prompt_tokens,
                    generated_est.tokens(),
                    reasoning_est.tokens(),
                    !escaped_tool_calls.is_empty(),
                )
                .await;
                break;
            }
            GateDecision::HardEscape {
                reason,
                trigger_char_offset,
            } => {
                let brief = format_reason_brief(&reason);
                hard_escape_reason = Some(reason.kind_str().to_string());
                info!(
                    model = %model,
                    api = "responses",
                    reason = %reason.kind_str(),
                    detail = %brief,
                    "hard escape triggered; closing reasoning and finalizing"
                );
                let escape_text = state.config.escape_text_for(oai_tools.is_some());
                interventions.push(reason_to_event(
                    "hard_escape",
                    &reason,
                    trigger_char_offset,
                    escape_text.to_string(),
                ));
                let notice = format!("\n[sophia-gate: hard escape ({brief}), finalizing]\n");
                live_emit(&state.live_tx, &notice);
                if !em.emit_reasoning_delta(&tx, &notice).await {
                    client_aborted = true;
                    break 'intervene;
                }
                if !em.close_reasoning(&tx).await {
                    client_aborted = true;
                    break 'intervene;
                }

                let reasoning_for_escape = gate.reasoning_for_hard_escape(&reason);
                if reasoning_for_escape.len() < gate.accumulated_reasoning.len() {
                    info!(
                        model = %model,
                        api = "responses",
                        kept_bytes = reasoning_for_escape.len(),
                        orig_bytes = gate.accumulated_reasoning.len(),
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
                        warn!("responses continuation /v1/completions returned {status}");
                        em.emit_completed(&tx, prompt_tokens, generated_est.tokens(), reasoning_est.tokens(), false)
                            .await;
                        break 'intervene;
                    }
                    Err(e) => {
                        warn!("responses continuation /v1/completions failed: {e}");
                        em.emit_completed(&tx, prompt_tokens, generated_est.tokens(), reasoning_est.tokens(), false)
                            .await;
                        break 'intervene;
                    }
                };

                let mut parser = ToolCallStreamParser::with_tools(oai_tools.as_ref());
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
                            warn!("responses continuation SSE read error: {e}");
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
                            && !em
                                .emit_parsed_events(
                                    to_emit,
                                    &tx,
                                    &tool_meta,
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
                                api = "responses",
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
                    let _ = em
                        .emit_parsed_events(
                            remaining,
                            &tx,
                            &tool_meta,
                            &mut escaped_content,
                            &mut escaped_tool_calls,
                        )
                        .await;
                }
                em.emit_completed(
                    &tx,
                    prompt_tokens,
                    generated_est.tokens(),
                    reasoning_est.tokens(),
                    !escaped_tool_calls.is_empty(),
                )
                .await;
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
        let prompt_hash = hash_last_user_prompt(&log_messages);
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
                warn!("failed to write hard pairs log: {e}");
            }
        }
    }
    if should_log_trace {
        let has_tools = oai_tools.is_some();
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
            log_messages,
            oai_tools,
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
            warn!("failed to write trace record: {e}");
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

    fn test_config(upstream: String, log_path: std::path::PathBuf, max_pivots: usize) -> Config {
        Config {
            listen: "127.0.0.1:0".to_string(),
            upstream,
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
            hard_pairs_path: std::env::temp_dir().join("sophia_resp_hp_test.jsonl"),
            cache_dir: std::env::temp_dir(),
            live_log: std::env::temp_dir().join("sophia_resp_live_test.log"),
            live_state: std::env::temp_dir().join("sophia_live_state_resp_test.json"),
            metrics_path: std::env::temp_dir().join("sophia_resp_metrics_test.jsonl"),
        }
    }

    async fn mock_responses_loop(_body: axum::Json<Value>) -> Response {
        let evs = vec![
            (
                "response.created",
                json!({"type": "response.created", "sequence_number": 0, "response": {"id": "resp_mock1", "created_at": 100, "status": "in_progress"}}),
            ),
            (
                "response.output_item.added",
                json!({"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": {"id": "rs_mock1_0", "type": "reasoning", "status": "in_progress", "summary": [], "content": []}}),
            ),
            (
                "response.reasoning_summary_part.added",
                json!({"type": "response.reasoning_summary_part.added", "sequence_number": 2, "item_id": "rs_mock1_0", "output_index": 0, "summary_index": 0, "part": {"type": "summary_text", "text": ""}}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type": "response.reasoning_summary_text.delta", "sequence_number": 3, "item_id": "rs_mock1_0", "output_index": 0, "summary_index": 0, "delta": "Checking the schema fields and required JSON keys carefully.\n"}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type": "response.reasoning_summary_text.delta", "sequence_number": 4, "item_id": "rs_mock1_0", "output_index": 0, "summary_index": 0, "delta": "Wait, checking the schema fields and required JSON keys carefully.\n"}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type": "response.reasoning_summary_text.delta", "sequence_number": 5, "item_id": "rs_mock1_0", "output_index": 0, "summary_index": 0, "delta": "Wait, checking the schema fields and required JSON keys carefully.\n"}),
            ),
            (
                "response.reasoning_summary_text.delta",
                json!({"type": "response.reasoning_summary_text.delta", "sequence_number": 6, "item_id": "rs_mock1_0", "output_index": 0, "summary_index": 0, "delta": "Wait, still looping forever here."}),
            ),
        ];
        let body = evs
            .into_iter()
            .map(|(ev, v)| format!("event: {ev}\ndata: {v}\n\n"))
            .collect::<String>();
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(body))
            .unwrap()
    }

    #[test]
    fn converts_responses_input_and_custom_tools() {
        let (payload, meta) = responses_to_template_payload(&json!({
            "model": "local/qwen4",
            "instructions": "Be terse.",
            "reasoning": {"effort": "high"},
            "tools": [
                {"type": "function", "name": "shell", "description": "run cmd", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch", "description": "patch file"},
                {"type": "namespace", "name": "fs", "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]}
            ],
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix bug"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking..."}]},
                {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": "ok"}
            ]
        }));
        assert_eq!(payload["reasoning_effort"], "high");
        assert_eq!(payload["preserve_thinking"], true);
        assert_eq!(payload["add_generation_prompt"], true);
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(payload["messages"][1]["content"], "fix bug");
        assert_eq!(payload["messages"][2]["reasoning_content"], "thinking...");
        assert_eq!(payload["messages"][3]["role"], "tool");
        assert_eq!(payload["tools"].as_array().unwrap().len(), 3);
        assert!(meta["apply_patch"].is_custom);
        assert_eq!(meta["fs__read"].namespace.as_deref(), Some("fs"));
        assert_eq!(meta["fs__read"].name, "read");
    }

    #[tokio::test]
    async fn responses_hard_escape_emits_function_and_custom_tool_calls() {
        let mock_app = Router::new()
            .route("/v1/responses", post(mock_responses_loop))
            .route(
                "/apply-template",
                post(|| async { axum::Json(json!({"prompt": "<|im_start|>assistant\n<think>\n"})) }),
            )
            .route(
                "/v1/completions",
                post(|axum::Json(body): axum::Json<Value>| async move {
                    assert!(body["prompt"].as_str().unwrap().contains("</think>\n"));
                    assert_eq!(body["max_tokens"], body["max_tokens"]);
                    let out = [
                        json!({"choices": [{"text": "Applying fix.\n<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>\n"}]}),
                        json!({"choices": [{"text": "<tool_call>{\"name\":\"apply_patch\",\"arguments\":{\"input\":\"*** Patch\"}}</tool_call>"}]}),
                    ]
                    .into_iter()
                    .map(|c| format!("data: {c}\n\n"))
                    .collect::<String>()
                        + "data: [DONE]\n\n";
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
            "sophia_resp_hard_{}.jsonl",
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
            .post(format!("http://{proxy_addr}/v1/responses"))
            .json(&json!({
                "model": "local/qwen4",
                "stream": true,
                "max_output_tokens": 512,
                "input": "patch it",
                "tools": [
                    {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
                    {"type": "custom", "name": "apply_patch"}
                ]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: hard escape"));
        assert!(raw_sse.contains("event: response.output_text.delta"));
        assert!(raw_sse.contains("Applying fix."));
        assert!(raw_sse.contains("event: response.function_call_arguments.done"));
        assert!(raw_sse.contains("\"name\":\"shell\""));
        assert!(raw_sse.contains("event: response.custom_tool_call_input.done"));
        assert!(raw_sse.contains("\"input\":\"*** Patch\""));
        assert!(raw_sse.contains("event: response.completed"));
        assert!(raw_sse.contains("\"end_turn\":false"));
        assert!(!raw_sse.contains("\"output_tokens\":0"));

        let log_content = tokio::fs::read_to_string(&log_path).await.unwrap();
        let rec: Value = serde_json::from_str(log_content.trim()).unwrap();
        assert_eq!(rec["triggered"], true);
        assert_eq!(rec["escaped_tool_calls"].as_array().unwrap().len(), 2);
        let _ = tokio::fs::remove_file(&log_path).await;
    }

    #[tokio::test]
    async fn responses_soft_pivot_natural_finish() {
        let mock_app = Router::new()
            .route("/v1/responses", post(mock_responses_loop))
            .route(
                "/apply-template",
                post(|| async { axum::Json(json!({"prompt": "<|im_start|>assistant\n<think>\n"})) }),
            )
            .route(
                "/v1/completions",
                post(|axum::Json(body): axum::Json<Value>| async move {
                    assert!(body["prompt"].as_str().unwrap().contains("[PIVOT_NOW]"));
                    assert_eq!(body["presence_penalty"], json!(0.25));
                    let out = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"choices": [{"text": "Pivoting cleanly.\n</think>\nFinal Codex answer."}]})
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
            "sophia_resp_pivot_{}.jsonl",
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
            .post(format!("http://{proxy_addr}/v1/responses"))
            .json(&json!({
                "model": "local/qwen4",
                "stream": true,
                "input": "explain briefly"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let raw_sse = resp.text().await.unwrap();

        assert!(raw_sse.contains("sophia-gate: soft pivot #1"));
        assert!(raw_sse.contains("Final Codex answer."));
        assert!(raw_sse.contains("event: response.completed"));
        assert!(raw_sse.contains("\"end_turn\":true"));
        let _ = tokio::fs::remove_file(&log_path).await;
    }
}
