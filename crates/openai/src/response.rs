//! Assemble chat completions replies, whole or streamed, and classify failures.

use std::collections::HashSet;
use std::time::Duration;

use serde_json::{Value, json};

use ecociel_agent_core::{
    CallId, Deltas, ErrorClass, FinishReason, ModelError, Response, ToolCall, Usage,
};

/// A reply as far as it has arrived.
#[derive(Default)]
pub(crate) struct Draft {
    text: String,
    refusal: String,
    /// By the provider's `index`, in arrival order.
    calls: Vec<(u64, DraftCall)>,
    finish: Option<String>,
    usage: Usage,
}

#[derive(Default)]
struct DraftCall {
    id: String,
    name: String,
    arguments: String,
}

impl Draft {
    /// Reads a whole response body.
    pub(crate) fn whole(body: &Value) -> Result<Self, ModelError> {
        let Some(choice) = choices(body).first() else {
            return Err(unreadable("the response has no choices"));
        };
        let message = choice.get("message").unwrap_or(&Value::Null);
        let calls = message
            .get("tool_calls")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        Ok(Self {
            text: text_of(message.get("content")),
            refusal: text_of(message.get("refusal")),
            calls: calls
                .iter()
                .enumerate()
                .map(|(position, call)| (index_of(call, position), DraftCall::whole(call)))
                .collect(),
            finish: str_of(choice.get("finish_reason")).map(str::to_owned),
            usage: usage_of(body.get("usage")),
        })
    }

    /// Adds one stream chunk and pushes its reply text to `deltas`.
    pub(crate) fn chunk(&mut self, chunk: &Value, deltas: &Deltas) {
        if chunk.get("usage").is_some_and(Value::is_object) {
            self.usage = usage_of(chunk.get("usage"));
        }
        for choice in choices(chunk) {
            if let Some(reason) = str_of(choice.get("finish_reason")) {
                self.finish = Some(reason.to_owned());
            }
            let Some(delta) = choice.get("delta") else {
                continue;
            };
            let text = text_of(delta.get("content"));
            if !text.is_empty() {
                deltas.text(&text);
                self.text.push_str(&text);
            }
            self.refusal.push_str(&text_of(delta.get("refusal")));
            let calls = delta.get("tool_calls").and_then(Value::as_array);
            for (position, piece) in calls.into_iter().flatten().enumerate() {
                self.call_piece(index_of(piece, position), piece);
            }
        }
    }

    /// A stream may end without `[DONE]` once the provider said why it stopped.
    pub(crate) fn finished(&self) -> bool {
        self.finish.is_some()
    }

    fn call_piece(&mut self, index: u64, piece: &Value) {
        let at = match self.calls.iter().position(|(i, _)| *i == index) {
            Some(at) => at,
            None => {
                self.calls.push((index, DraftCall::default()));
                self.calls.len() - 1
            }
        };
        let call = &mut self.calls[at].1;
        if let Some(id) = str_of(piece.get("id")) {
            call.id = id.to_owned();
        }
        if let Some(name) = str_of(piece.pointer("/function/name")) {
            call.name = name.to_owned();
        }
        if let Some(arguments) = str_of(piece.pointer("/function/arguments")) {
            call.arguments.push_str(arguments);
        }
    }

    pub(crate) fn response(mut self) -> Response {
        self.calls.sort_by_key(|(index, _)| *index);
        let tool_calls = tool_calls(self.calls);
        let finish = match self.finish.as_deref() {
            Some("length") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            _ if !self.refusal.is_empty() => FinishReason::Refusal,
            Some("tool_calls" | "function_call") => FinishReason::ToolCalls,
            Some("stop") => FinishReason::Stop,
            _ if tool_calls.is_empty() => FinishReason::Stop,
            _ => FinishReason::ToolCalls,
        };
        Response {
            text: if self.text.is_empty() {
                self.refusal
            } else {
                self.text
            },
            tool_calls,
            finish,
            usage: self.usage,
            opaque: None,
            source: None,
        }
    }
}

impl DraftCall {
    fn whole(call: &Value) -> Self {
        let arguments = match call.pointer("/function/arguments") {
            Some(Value::String(raw)) => raw.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        Self {
            id: str_of(call.get("id")).unwrap_or_default().to_owned(),
            name: str_of(call.pointer("/function/name"))
                .unwrap_or_default()
                .to_owned(),
            arguments,
        }
    }
}

/// Drops calls without a name. Gives a call without an id, or with an id
/// already used in this reply, a fresh one, since fold refuses both.
fn tool_calls(calls: Vec<(u64, DraftCall)>) -> Vec<ToolCall> {
    let named: Vec<_> = calls
        .into_iter()
        .filter(|(_, c)| !c.name.is_empty())
        .collect();
    let given: HashSet<String> = named.iter().map(|(_, c)| c.id.clone()).collect();
    let mut used = HashSet::new();
    named
        .into_iter()
        .map(|(index, call)| {
            let mut id = call.id;
            if id.is_empty() || used.contains(&id) {
                id = (0..)
                    .map(|n| format!("call_{index}_{n}"))
                    .find(|fresh| !given.contains(fresh) && !used.contains(fresh))
                    .expect("an unused id");
            }
            used.insert(id.clone());
            let (arguments, invalid) = arguments(&call.arguments);
            ToolCall {
                id: CallId::new(id),
                name: call.name,
                arguments,
                invalid,
            }
        })
        .collect()
}

/// Empty arguments are an empty object. Arguments that do not parse are kept
/// as a raw string, with the reason the model reads.
fn arguments(raw: &str) -> (Value, Option<String>) {
    if raw.trim().is_empty() {
        return (json!({}), None);
    }
    match serde_json::from_str(raw) {
        Ok(value) => (value, None),
        Err(err) => (
            Value::String(raw.to_owned()),
            Some(format!("invalid JSON in tool arguments: {err}")),
        ),
    }
}

fn choices(body: &Value) -> &[Value] {
    body.get("choices")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn index_of(call: &Value, position: usize) -> u64 {
    call.get("index")
        .and_then(Value::as_u64)
        .unwrap_or(position as u64)
}

fn str_of(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str)
}

/// A string, or the text parts of a content array.
fn text_of(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| str_of(part.get("type")) == Some("text"))
            .filter_map(|part| str_of(part.get("text")))
            .collect(),
        _ => String::new(),
    }
}

fn usage_of(usage: Option<&Value>) -> Usage {
    let num = |path: &str| {
        usage
            .and_then(|u| u.pointer(path))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Usage {
        input: num("/prompt_tokens"),
        output: num("/completion_tokens"),
        cached: num("/prompt_tokens_details/cached_tokens"),
        cache_written: 0,
        reasoning: num("/completion_tokens_details/reasoning_tokens"),
    }
}

/// A reply that cannot be read: the connection broke or the bytes are not
/// what the API sends. Another attempt may succeed.
pub(crate) fn unreadable(message: impl Into<String>) -> ModelError {
    ModelError {
        class: ErrorClass::Transient,
        retry_after: None,
        usage: Usage::default(),
        message: message.into(),
    }
}

/// An `error` object some providers send with status 200 or inside a stream.
pub(crate) fn embedded_error(value: &Value, raw: &str) -> Option<ModelError> {
    let error = value.get("error").filter(|e| !e.is_null())?;
    let status = error
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..600).contains(code))
        .unwrap_or(500);
    Some(classify(status, None, raw))
}

const CONTEXT_LENGTH: &[&str] = &[
    "context_length_exceeded",
    "context length",
    "context_length",
    "context window",
    "context size",
    "context limit",
    "prompt is too long",
    "maximum prompt length",
    "reduce the length of the messages",
    "exceeds the maximum number of tokens",
];

const CONTENT_FILTER: &[&str] = &[
    "content_filter",
    "content_policy",
    "content management policy",
];

const QUOTA: &[&str] = &["insufficient_quota", "exceeded your current quota"];

const MESSAGE_CAP: usize = 1000;

/// Classifies a failed chat completions call from its status and body.
///
/// 401, 402 and 403 are `Auth`, and so is a 429 for a spent quota. Other 429s
/// are `RateLimit`. 408 and 409 are `Transient`, as the OpenAI SDKs retry
/// them. 413, and any status whose error names the context length, are
/// `ContextLength`. Other 5xx are `Transient`. A 4xx is `Content` when the
/// error names a content filter, else `Invalid`. Anything else is `Unknown`.
/// `retry_after` is kept for `RateLimit` and `Transient`.
pub fn classify(status: u16, retry_after: Option<Duration>, body: &str) -> ModelError {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let error = parsed.as_ref().map(|v| v.get("error").unwrap_or(v));
    let field = |key: &str| str_of(error.and_then(|e| e.get(key))).unwrap_or_default();
    let detail = match error {
        Some(Value::String(text)) => text.as_str(),
        Some(_) if !field("message").is_empty() => field("message"),
        _ => body.trim(),
    };
    let said = format!("{detail} {} {}", field("code"), field("type")).to_lowercase();
    let names = |needles: &[&str]| needles.iter().any(|needle| said.contains(needle));
    let class = match status {
        401..=403 => ErrorClass::Auth,
        429 if names(QUOTA) => ErrorClass::Auth,
        429 => ErrorClass::RateLimit,
        408 | 409 => ErrorClass::Transient,
        413 => ErrorClass::ContextLength,
        _ if names(CONTEXT_LENGTH) => ErrorClass::ContextLength,
        500..=599 => ErrorClass::Transient,
        400..=499 if names(CONTENT_FILTER) => ErrorClass::Content,
        400..=499 => ErrorClass::Invalid,
        _ => ErrorClass::Unknown,
    };
    let mut message = format!("status {status}");
    if !detail.is_empty() {
        message.push_str(": ");
        message.extend(detail.chars().take(MESSAGE_CAP));
    }
    ModelError {
        class,
        retry_after: retry_after
            .filter(|_| matches!(class, ErrorClass::RateLimit | ErrorClass::Transient)),
        usage: Usage::default(),
        message,
    }
}
