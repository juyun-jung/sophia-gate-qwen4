use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};
use uuid::Uuid;

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const BARE_FN_OPEN: &str = "<function=";
const BARE_FN_CLOSE: &str = "</function>";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ToolBlockMode {
    #[default]
    None,
    Wrapped,      // <tool_call>...</tool_call>
    BareFunction, // <function=KNOWN_NAME>...</function> (Splash stripped <tool_call>)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    Content(String),
    ToolCall {
        id: String,
        name: String,
        arguments_json: String,
    },
}

/// Incremental parser that separates plain assistant content from `<tool_call>...</tool_call>`
/// blocks across arbitrary streaming token chunk boundaries.
/// Supports both Qwen XML format and JSON format inside `<tool_call>`.
#[derive(Debug, Default)]
pub struct ToolCallStreamParser {
    buf: String,
    mode: ToolBlockMode,
    param_types: HashMap<(String, String), String>,
    known_tools: HashSet<String>,
}

impl ToolCallStreamParser {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a parser aware of declared tool parameter types from either OpenAI
    /// (`function.name` + `function.parameters.properties`) or Anthropic
    /// (`name` + `input_schema.properties`) tool schemas.
    pub fn with_tools(tools: Option<&Value>) -> Self {
        let mut param_types = HashMap::new();
        let mut known_tools = HashSet::new();
        if let Some(arr) = tools.and_then(|v| v.as_array()) {
            for t in arr {
                let (name, props) = if let Some(fn_obj) = t.get("function") {
                    (
                        fn_obj.get("name").and_then(|v| v.as_str()),
                        fn_obj.pointer("/parameters/properties").and_then(|v| v.as_object()),
                    )
                } else {
                    (
                        t.get("name").and_then(|v| v.as_str()),
                        t.pointer("/input_schema/properties").and_then(|v| v.as_object()),
                    )
                };
                if let Some(tool_name) = name {
                    if !tool_name.is_empty() {
                        known_tools.insert(tool_name.to_string());
                    }
                    if let Some(props_map) = props {
                        for (k, schema) in props_map {
                            if let Some(ty) = extract_schema_type(schema) {
                                param_types.insert((tool_name.to_string(), k.clone()), ty);
                            }
                        }
                    }
                }
            }
        }
        Self {
            buf: String::new(),
            mode: ToolBlockMode::None,
            param_types,
            known_tools,
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParsedEvent> {
        let mut events = Vec::new();
        self.buf.push_str(chunk);

        loop {
            match self.mode {
                ToolBlockMode::None => {
                    let wrapped_pos = self.buf.find(TOOL_OPEN);
                    let bare_pos = if self.known_tools.is_empty() {
                        None
                    } else {
                        self.buf.find(BARE_FN_OPEN)
                    };

                    let next = match (wrapped_pos, bare_pos) {
                        (Some(w), Some(b)) if w <= b => Some((ToolBlockMode::Wrapped, w)),
                        (Some(_), Some(b)) => Some((ToolBlockMode::BareFunction, b)),
                        (Some(w), None) => Some((ToolBlockMode::Wrapped, w)),
                        (None, Some(b)) => Some((ToolBlockMode::BareFunction, b)),
                        (None, None) => None,
                    };

                    match next {
                        Some((ToolBlockMode::Wrapped, pos)) => {
                            if pos > 0 {
                                events.push(ParsedEvent::Content(self.buf[..pos].to_string()));
                            }
                            self.buf.drain(..pos + TOOL_OPEN.len());
                            self.mode = ToolBlockMode::Wrapped;
                        }
                        Some((ToolBlockMode::BareFunction, pos)) => {
                            let after = &self.buf[pos + BARE_FN_OPEN.len()..];
                            if let Some(gt) = after.find('>') {
                                let cand = after[..gt].trim();
                                if self.known_tools.contains(cand) {
                                    if pos > 0 {
                                        events.push(ParsedEvent::Content(self.buf[..pos].to_string()));
                                    }
                                    self.buf.drain(..pos);
                                    self.mode = ToolBlockMode::BareFunction;
                                } else {
                                    events.push(ParsedEvent::Content(
                                        self.buf[..pos + BARE_FN_OPEN.len()].to_string(),
                                    ));
                                    self.buf.drain(..pos + BARE_FN_OPEN.len());
                                }
                            } else if after.len() <= 128
                                && after.chars().all(|c| {
                                    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')
                                })
                            {
                                if pos > 0 {
                                    events.push(ParsedEvent::Content(self.buf[..pos].to_string()));
                                    self.buf.drain(..pos);
                                }
                                break;
                            } else {
                                events.push(ParsedEvent::Content(
                                    self.buf[..pos + BARE_FN_OPEN.len()].to_string(),
                                ));
                                self.buf.drain(..pos + BARE_FN_OPEN.len());
                            }
                        }
                        _ => {
                            // Hold back any trailing prefix that could start "<tool_call>" or "<function="
                            let mut keep = longest_suffix_prefix_match(&self.buf, TOOL_OPEN);
                            if !self.known_tools.is_empty() {
                                keep = keep.max(longest_suffix_prefix_match(&self.buf, BARE_FN_OPEN));
                            }
                            let emit_len = self.buf.len() - keep;
                            if emit_len > 0 {
                                let safe = self.buf[..emit_len].to_string();
                                self.buf.drain(..emit_len);
                                events.push(ParsedEvent::Content(safe));
                            }
                            break;
                        }
                    }
                }
                ToolBlockMode::Wrapped => {
                    if let Some(pos) = self.buf.find(TOOL_CLOSE) {
                        let raw = self.buf[..pos].to_string();
                        self.buf.drain(..pos + TOOL_CLOSE.len());
                        self.mode = ToolBlockMode::None;
                        if let Some(call) = parse_tool_call_body(&raw, &self.param_types) {
                            events.push(call);
                        } else {
                            // Fallback: don't silently drop malformed tool calls
                            events.push(ParsedEvent::Content(format!(
                                "{TOOL_OPEN}{raw}{TOOL_CLOSE}"
                            )));
                        }
                    } else {
                        break;
                    }
                }
                ToolBlockMode::BareFunction => {
                    if let Some(pos) = self.buf.find(BARE_FN_CLOSE) {
                        let end = pos + BARE_FN_CLOSE.len();
                        let raw = self.buf[..end].to_string();
                        self.buf.drain(..end);
                        self.mode = ToolBlockMode::None;
                        if let Some(call) = parse_tool_call_body(&raw, &self.param_types) {
                            events.push(call);
                        } else {
                            events.push(ParsedEvent::Content(raw));
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        events
    }

    pub fn flush(&mut self) -> Vec<ParsedEvent> {
        let mut events = Vec::new();
        if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            match self.mode {
                ToolBlockMode::Wrapped => {
                    events.push(ParsedEvent::Content(format!("{TOOL_OPEN}{rem}")));
                }
                ToolBlockMode::BareFunction | ToolBlockMode::None => {
                    events.push(ParsedEvent::Content(rem));
                }
            }
            self.mode = ToolBlockMode::None;
        }
        events
    }
}

/// Returns the length of the longest non-empty suffix of `text` that is a prefix of `needle`.
fn longest_suffix_prefix_match(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len() - 1);
    let tb = text.as_bytes();
    let nb = needle.as_bytes();
    for len in (1..=max_len).rev() {
        if tb[tb.len() - len..] == nb[..len] {
            return len;
        }
    }
    0
}

fn extract_schema_type(schema: &Value) -> Option<String> {
    match schema.get("type") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .find(|&s| s == "string")
            .or_else(|| arr.iter().filter_map(|v| v.as_str()).find(|&s| s != "null"))
            .map(|s| s.to_string()),
        _ => None,
    }
}

fn parse_tool_call_body(raw: &str, param_types: &HashMap<(String, String), String>) -> Option<ParsedEvent> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1) JSON format: {"name": "...", "arguments": {...}}
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let name = val.get("name")?.as_str()?.to_string();
            let args = val.get("arguments").cloned().unwrap_or_else(|| Value::Object(Map::new()));
            let arguments_json = match args {
                Value::String(s) => s,
                other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
            };
            return Some(ParsedEvent::ToolCall {
                id: format!("call_{}", Uuid::new_v4().simple()),
                name,
                arguments_json,
            });
        }
    }

    // 2) Qwen XML format:
    // <function=NAME>
    // <parameter=KEY>
    // VALUE
    // </parameter>
    // </function>
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let name = after_eq[..gt].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body_start = &after_eq[gt + 1..];
        let body = if let Some(fn_end) = body_start.find("</function>") {
            &body_start[..fn_end]
        } else {
            body_start
        };

        let mut args = Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let p_gt = match after_p.find('>') {
                Some(idx) => idx,
                None => break,
            };
            let key = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let p_end = match val_rest.find("</parameter>") {
                Some(idx) => idx,
                None => break,
            };
            let raw_val = val_rest[..p_end]
                .strip_prefix('\n')
                .unwrap_or(&val_rest[..p_end]);
            let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);

            // Preserve declared string parameters verbatim; otherwise parse typed JSON values
            // (numbers, booleans, arrays, objects, null) with fallback to string.
            let is_string_param = param_types
                .get(&(name.clone(), key.clone()))
                .map(|t| t == "string")
                .unwrap_or(false);
            let parsed_val = if is_string_param {
                Value::String(raw_val.to_string())
            } else {
                serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()))
            };
            if !key.is_empty() {
                args.insert(key, parsed_val);
            }
            cursor = &val_rest[p_end + "</parameter>".len()..];
        }

        let arguments_json = serde_json::to_string(&Value::Object(args))
            .unwrap_or_else(|_| "{}".to_string());
        return Some(ParsedEvent::ToolCall {
            id: format!("call_{}", Uuid::new_v4().simple()),
            name,
            arguments_json,
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_xml_across_split_chunks() {
        let mut parser = ToolCallStreamParser::new();
        let parts = [
            "Sure, running it. <to",
            "ol_call>\n<function=read_file>\n",
            "<parameter=path>\n/tmp/demo.txt\n</parameter>\n",
            "<parameter=limit>\n42\n</parameter>\n",
            "</function>\n</tool_",
            "call> Done.",
        ];
        let mut all = Vec::new();
        for p in parts {
            all.extend(parser.push(p));
        }
        all.extend(parser.flush());

        let mut content = String::new();
        let mut calls = Vec::new();
        for ev in all {
            match ev {
                ParsedEvent::Content(s) => content.push_str(&s),
                ParsedEvent::ToolCall {
                    name,
                    arguments_json,
                    ..
                } => calls.push((name, arguments_json)),
            }
        }
        assert_eq!(content, "Sure, running it.  Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "read_file");
        let parsed: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(parsed["path"], "/tmp/demo.txt");
        assert_eq!(parsed["limit"], 42);
    }

    #[test]
    fn parses_json_tool_call() {
        let mut parser = ToolCallStreamParser::new();
        let mut all = parser.push(
            r#"<tool_call>{"name":"run_cmd","arguments":{"cmd":"ls -la","dry_run":true}}</tool_call>"#,
        );
        all.extend(parser.flush());
        assert_eq!(all.len(), 1);
        match &all[0] {
            ParsedEvent::ToolCall {
                name,
                arguments_json,
                ..
            } => {
                assert_eq!(name, "run_cmd");
                let v: Value = serde_json::from_str(arguments_json).unwrap();
                assert_eq!(v["cmd"], "ls -la");
                assert_eq!(v["dry_run"], true);
            }
            _ => panic!("expected tool call"),
        }
    }

    #[test]
    fn flushes_plain_content_and_unclosed_prefix() {
        let mut parser = ToolCallStreamParser::new();
        let mut all = parser.push("Hello <to");
        all.extend(parser.flush());
        let joined: String = all
            .into_iter()
            .filter_map(|e| match e {
                ParsedEvent::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(joined, "Hello <to");
    }

    #[test]
    fn preserves_string_typed_params_in_qwen_xml() {
        let tools = serde_json::json!([{
            "name": "Write",
            "input_schema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string" },
                    "flag": { "type": ["string", "null"] },
                    "limit": { "type": "integer" }
                }
            }
        }]);
        let mut parser = ToolCallStreamParser::with_tools(Some(&tools));
        let mut all = parser.push(
            "<tool_call>\n<function=Write>\n\
            <parameter=content>\ntrue\n</parameter>\n\
            <parameter=flag>\n123\n</parameter>\n\
            <parameter=limit>\n42\n</parameter>\n\
            </function>\n</tool_call>",
        );
        all.extend(parser.flush());
        assert_eq!(all.len(), 1);
        match &all[0] {
            ParsedEvent::ToolCall { name, arguments_json, .. } => {
                assert_eq!(name, "Write");
                let v: Value = serde_json::from_str(arguments_json).unwrap();
                assert_eq!(v["content"], Value::String("true".to_string()));
                assert_eq!(v["flag"], Value::String("123".to_string()));
                assert_eq!(v["limit"], serde_json::json!(42));
            }
            _ => panic!("expected tool call"),
        }
    }

    #[test]
    fn parses_bare_qwen_function_across_split_chunks_when_declared() {
        let tools = serde_json::json!([
            {
                "name": "Edit",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    }
                }
            },
            {
                "name": "Bash",
                "input_schema": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } }
                }
            }
        ]);
        let mut parser = ToolCallStreamParser::with_tools(Some(&tools));
        let parts = [
            "Applying edit now:\n<fun",
            "ction=Ed",
            "it>\n<parameter=file_path>\n/tmp/a.sh\n</parameter>\n",
            "<parameter=replace_all>\ntrue\n</parameter>\n</fun",
            "ction>\nDone.",
        ];
        let mut all = Vec::new();
        for p in parts {
            all.extend(parser.push(p));
        }
        all.extend(parser.flush());

        let mut content = String::new();
        let mut calls = Vec::new();
        for ev in all {
            match ev {
                ParsedEvent::Content(s) => content.push_str(&s),
                ParsedEvent::ToolCall {
                    name,
                    arguments_json,
                    ..
                } => calls.push((name, arguments_json)),
            }
        }
        assert_eq!(content, "Applying edit now:\n\nDone.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "Edit");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["file_path"], "/tmp/a.sh");
        assert_eq!(v["replace_all"], true);
    }

    #[test]
    fn ignores_undeclared_bare_function_tags_as_plain_content() {
        let tools = serde_json::json!([{
            "name": "Bash",
            "input_schema": {
                "type": "object",
                "properties": { "command": { "type": "string" } }
            }
        }]);
        let mut parser = ToolCallStreamParser::with_tools(Some(&tools));
        let raw = "Example: <function=not_a_tool><parameter=x>1</parameter></function> ok";
        let mut all = parser.push(raw);
        all.extend(parser.flush());

        assert!(all.iter().all(|e| matches!(e, ParsedEvent::Content(_))));
        let joined: String = all
            .into_iter()
            .filter_map(|e| match e {
                ParsedEvent::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(joined, raw);
    }

    #[test]
    fn wrapped_tool_call_with_known_tools_does_not_double_parse() {
        let tools = serde_json::json!([{
            "name": "Edit",
            "input_schema": {
                "type": "object",
                "properties": { "file_path": { "type": "string" } }
            }
        }]);
        let mut parser = ToolCallStreamParser::with_tools(Some(&tools));
        let raw = "Before <tool_call>\n<function=Edit>\n<parameter=file_path>\n/tmp/b.rs\n</parameter>\n</function>\n</tool_call> After";
        let mut all = parser.push(raw);
        all.extend(parser.flush());

        let mut content = String::new();
        let mut calls = Vec::new();
        for ev in all {
            match ev {
                ParsedEvent::Content(s) => content.push_str(&s),
                ParsedEvent::ToolCall {
                    name,
                    arguments_json,
                    ..
                } => calls.push((name, arguments_json)),
            }
        }
        assert_eq!(content, "Before  After");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "Edit");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["file_path"], "/tmp/b.rs");
    }
}
