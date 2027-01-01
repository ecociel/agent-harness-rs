//! Assemble Messages replies, whole or streamed, and classify failures.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::request::{text_block, tool_use};
use super::thinking::{Piece, Prefix, store};
use ecociel_agent_core::{
    CallId, Deltas, ErrorClass, FinishReason, ModelError, Response, ToolCall, Usage,
};

/// A reply as far as it has arrived.
#[derive(Default)]
pub(crate) struct Draft {
    /// By the API's `index`.
    blocks: BTreeMap<u64, DraftBlock>,
    stop_reason: Option<String>,
    /// The API's `usage` object. Later counts replace earlier ones.
    usage: Map<String, Value>,
}

struct DraftBlock {
    /// The content block, in the API's shape.
    block: Value,
    /// The streamed `input` of a `tool_use` block.
    input: String,
}

impl Draft {
    /// Reads a whole response body.
    pub(crate) fn whole(mut body: Value) -> Self {
        let mut draft = Self::default();
        if let Some(Value::Array(content)) = body.get_mut("content").map(Value::take) {
            for (index, block) in (0..).zip(content) {
                draft.open(index, block);
            }
        }
        draft.end(&body);
        draft.count(&body);
        draft
    }

    /// Adds one stream event and pushes its reply text to `deltas`. True at
    /// `message_stop`.
    pub(crate) fn event(&mut self, mut event: Value, deltas: &Deltas) -> Result<bool, ModelError> {
        let index = event["index"].as_u64().unwrap_or(0);
        match event["type"].as_str() {
            Some("message_start") => self.count(&event["message"]),
            Some("content_block_start") => {
                let block = event["content_block"].take();
                if block["type"] == "text" {
                    push(deltas, block["text"].as_str());
                }
                self.open(index, block);
            }
            Some("content_block_delta") => {
                let Some(at) = self.blocks.get_mut(&index) else {
                    return Err(unreadable("a delta for a block that never started"));
                };
                at.delta(&event["delta"], deltas);
            }
            Some("message_delta") => {
                self.end(&event["delta"]);
                self.count(&event);
            }
            Some("message_stop") => return Ok(true),
            _ => {}
        }
        Ok(false)
    }

    fn open(&mut self, index: u64, block: Value) {
        let input = String::new();
        self.blocks.insert(index, DraftBlock { block, input });
    }

    fn end(&mut self, of: &Value) {
        if let Some(reason) = of["stop_reason"].as_str() {
            self.stop_reason = Some(reason.to_owned());
        }
    }

    fn count(&mut self, of: &Value) {
        let counts = of["usage"].as_object().into_iter().flatten();
        for (key, count) in counts.filter(|(_, count)| !count.is_null()) {
            self.usage.insert(key.clone(), count.clone());
        }
    }

    pub(crate) fn usage(&self) -> Usage {
        usage_of(&self.usage)
    }

    /// The reply to the request that ended at `prefix`.
    pub(crate) fn response(self, mut prefix: Prefix) -> Result<Response, ModelError> {
        let usage = self.usage();
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        let mut pieces = Vec::new();
        prefix.role("assistant");
        for DraftBlock { mut block, input } in self.blocks.into_values() {
            match block["type"].as_str() {
                Some("text") => {
                    let said = block["text"].as_str().unwrap_or_default();
                    text.push_str(said);
                    pieces.push(Piece::Text(said.len()));
                    block = text_block(said);
                }
                Some("tool_use") => {
                    let call = tool_call(&block, &input);
                    // An unreadable call goes back with an empty input. Its
                    // raw text here ends the match for any thinking after it.
                    block = if call.invalid.is_none() {
                        tool_use(&call)
                    } else {
                        call.arguments.clone()
                    };
                    tool_calls.push(call);
                    pieces.push(Piece::Call);
                }
                Some("thinking" | "redacted_thinking") if is_complete(&block) => {
                    if block["type"] == "thinking" {
                        block["thinking"] = json!("");
                    }
                    pieces.push(Piece::Thinking {
                        prefix: prefix.clone(),
                        block: block.clone(),
                    });
                }
                _ => {}
            }
            prefix.add(&block);
        }
        let finish = finish(self.stop_reason.as_deref(), !tool_calls.is_empty(), usage)?;
        Ok(Response {
            text,
            tool_calls,
            finish,
            usage,
            opaque: store(pieces),
            source: None,
        })
    }
}

impl DraftBlock {
    fn delta(&mut self, delta: &Value, deltas: &Deltas) {
        let block = &mut self.block;
        match (delta["type"].as_str(), block["type"].as_str()) {
            (Some("text_delta"), Some("text")) => {
                push(deltas, delta["text"].as_str());
                append(block, "text", delta);
            }
            (Some("thinking_delta"), Some("thinking")) => append(block, "thinking", delta),
            (Some("signature_delta"), Some("thinking")) => {
                block["signature"] = delta["signature"].clone();
            }
            (Some("input_json_delta"), _) => {
                self.input
                    .push_str(delta["partial_json"].as_str().unwrap_or_default());
            }
            _ => {}
        }
    }
}

fn push(deltas: &Deltas, text: Option<&str>) {
    if let Some(text) = text.filter(|text| !text.is_empty()) {
        deltas.text(text);
    }
}

fn append(block: &mut Value, key: &str, delta: &Value) {
    let more = delta[key].as_str().unwrap_or_default();
    match &mut block[key] {
        Value::String(text) => text.push_str(more),
        other => *other = json!(more),
    }
}

/// A block cut off before its signature cannot go back.
fn is_complete(block: &Value) -> bool {
    block["type"] == "redacted_thinking"
        || block["signature"]
            .as_str()
            .is_some_and(|signature| !signature.is_empty())
}

/// A streamed input replaces the empty one its block started with. An input
/// that is no JSON object is kept, with the reason the model reads.
fn tool_call(block: &Value, input: &str) -> ToolCall {
    let field = |key: &str| block[key].as_str().unwrap_or_default().to_owned();
    let parsed = if input.trim().is_empty() {
        Ok(block["input"].clone())
    } else {
        serde_json::from_str(input)
    };
    let (arguments, invalid) = match parsed {
        Ok(value) if value.is_object() => (value, None),
        Ok(value) => (
            Value::String(value.to_string()),
            Some("tool arguments are not a JSON object".to_owned()),
        ),
        Err(err) => (
            Value::String(input.to_owned()),
            Some(format!("invalid JSON in tool arguments: {err}")),
        ),
    };
    ToolCall {
        id: CallId::new(field("id")),
        name: field("name"),
        arguments,
        invalid,
    }
}

/// Only `tool_use` lets calls run. A reply the API says to discard, and one
/// with calls but another reason to stop, is an error that carries its usage.
fn finish(reason: Option<&str>, calls: bool, usage: Usage) -> Result<FinishReason, ModelError> {
    let error = |class, message: String| ModelError {
        class,
        retry_after: None,
        usage,
        message,
    };
    match reason {
        Some("tool_use") => Ok(FinishReason::ToolCalls),
        Some("max_tokens" | "model_context_window_exceeded") => Ok(FinishReason::Length),
        Some("refusal") => Ok(FinishReason::Refusal),
        // Sending the request again can succeed.
        Some("schema_enforcement_failed") => Err(error(
            ErrorClass::Transient,
            "the reply did not match its schema (schema_enforcement_failed)".into(),
        )),
        Some(reason) if calls => Err(error(
            ErrorClass::Unknown,
            format!("the reply has tool calls but stopped with {reason}"),
        )),
        Some(_) => Ok(FinishReason::Stop),
        None => Err(error(
            ErrorClass::Transient,
            "the reply has no stop_reason".into(),
        )),
    }
}

/// The API counts cached tokens apart from `input_tokens`. `Usage::input` is
/// all of them, `Usage::cached` the ones read from the cache, and
/// `Usage::cache_written` the ones written to it.
fn usage_of(usage: &Map<String, Value>) -> Usage {
    let count = |value: Option<&Value>| value.and_then(Value::as_u64).unwrap_or(0);
    let num = |key: &str| count(usage.get(key));
    let cached = num("cache_read_input_tokens");
    let cache_written = num("cache_creation_input_tokens");
    Usage {
        input: num("input_tokens")
            .saturating_add(cached)
            .saturating_add(cache_written),
        output: num("output_tokens"),
        cached,
        cache_written,
        reasoning: count(
            usage
                .get("output_tokens_details")
                .and_then(|details| details.get("thinking_tokens")),
        ),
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

/// An `error` event inside a stream, or an error body with status 200,
/// classified by the status its `error.type` stands for.
pub(crate) fn embedded_error(value: &Value, raw: &str) -> Option<ModelError> {
    if value["type"] != "error" {
        return None;
    }
    let status = match value["error"]["type"].as_str() {
        Some("invalid_request_error") => 400,
        Some("authentication_error") => 401,
        Some("billing_error") => 402,
        Some("permission_error") => 403,
        Some("not_found_error") => 404,
        Some("conflict_error") => 409,
        Some("request_too_large") => 413,
        Some("rate_limit_error") => 429,
        Some("timeout_error") => 504,
        Some("overloaded_error") => 529,
        _ => 500,
    };
    Some(classify(status, None, raw))
}

const CONTEXT_LENGTH: &[&str] = &[
    "prompt is too long",
    "context limit",
    "context length",
    "context_length",
    "context window",
];

const CONTENT_FILTER: &[&str] = &["content filter", "content_filter"];

const MESSAGE_CAP: usize = 1000;

/// Classifies a failed Messages call from its status and body.
///
/// 401, 402 and 403 are `Auth`, and so is a 429 for a spend limit, which
/// fails until access resumes. Other 429s are `RateLimit`. 408 and 409 are
/// `Transient`, as the Anthropic SDKs retry them. 413, and a 4xx whose error
/// names the context length, are `ContextLength`. 5xx are `Transient`. A 4xx
/// is `Content` when the error names a content filter, else `Invalid`.
/// Anything else is `Unknown`. `retry_after` is kept for `RateLimit` and
/// `Transient`.
pub fn classify(status: u16, retry_after: Option<Duration>, body: &str) -> ModelError {
    let parsed: Value = serde_json::from_str(body).unwrap_or_default();
    let error = &parsed["error"];
    let detail = error["message"].as_str().unwrap_or(body.trim());
    let said = detail.to_lowercase();
    let names = |needles: &[&str]| needles.iter().any(|needle| said.contains(needle));
    let class = match status {
        401..=403 => ErrorClass::Auth,
        429 if error["details"]["error_code"] == "enforced_spend_limit_reached" => ErrorClass::Auth,
        429 => ErrorClass::RateLimit,
        408 | 409 => ErrorClass::Transient,
        413 => ErrorClass::ContextLength,
        400..=499 if names(CONTEXT_LENGTH) => ErrorClass::ContextLength,
        400..=499 if names(CONTENT_FILTER) => ErrorClass::Content,
        400..=499 => ErrorClass::Invalid,
        500..=599 => ErrorClass::Transient,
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
