//! Parse Anthropic Messages responses and map HTTP failures.

use std::time::Duration;

use serde_json::Value;

use ecociel_agent_core::{CallId, ErrorClass, FinishReason, ModelError, Response, ToolCall, Usage};

/// Map a successful Anthropic JSON body to a harness reply.
pub fn parse_response(body: &Value) -> Result<Response, ModelError> {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    if let Some(blocks) = body.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(chunk) = block.get("text").and_then(Value::as_str) {
                        text.push_str(chunk);
                    }
                }
                Some("tool_use") => tool_calls.push(ToolCall {
                    id: CallId::new(block.get("id").and_then(Value::as_str).unwrap_or("")),
                    name: block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    arguments: block.get("input").cloned().unwrap_or(Value::Null),
                    invalid: None,
                }),
                _ => {}
            }
        }
    }
    let finish = match body.get("stop_reason").and_then(Value::as_str) {
        Some("tool_use") => FinishReason::ToolCalls,
        Some("max_tokens" | "model_context_window_exceeded") => FinishReason::Length,
        Some("refusal") => FinishReason::Refusal,
        _ if tool_calls.is_empty() => FinishReason::Stop,
        _ => FinishReason::ToolCalls,
    };
    Ok(Response {
        text,
        tool_calls,
        finish,
        usage: usage(body.get("usage")),
        opaque: body.get("id").cloned(),
        source: None,
    })
}

fn usage(value: Option<&Value>) -> Usage {
    let Some(value) = value else {
        return Usage::default();
    };
    let num = |key: &str| value.get(key).and_then(Value::as_u64).unwrap_or(0);
    Usage {
        input: num("input_tokens"),
        output: num("output_tokens"),
        cached: num("cache_read_input_tokens").saturating_add(num("cache_creation_input_tokens")),
        reasoning: 0,
    }
}

/// Classify a non-success Messages API reply.
pub fn classify(status: u16, retry_after: Option<Duration>, body: &Value) -> ModelError {
    let message = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| body.get("message").and_then(Value::as_str))
        .unwrap_or("anthropic request failed")
        .to_owned();
    let lower = message.to_ascii_lowercase();
    let class = if status == 429 {
        ErrorClass::RateLimit
    } else if status == 401 || status == 403 {
        ErrorClass::Auth
    } else if status == 529 || (500..600).contains(&status) {
        ErrorClass::Transient
    } else if lower.contains("too long")
        || lower.contains("context length")
        || lower.contains("context_length")
        || lower.contains("prompt is too long")
    {
        ErrorClass::ContextLength
    } else if status == 400 || status == 404 || status == 422 {
        ErrorClass::Invalid
    } else if lower.contains("content") && lower.contains("filter") {
        ErrorClass::Content
    } else {
        ErrorClass::Unknown
    };
    ModelError {
        class,
        retry_after: if class == ErrorClass::RateLimit {
            retry_after
        } else {
            None
        },
        usage: Usage::default(),
        message,
    }
}
