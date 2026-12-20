//! Build a chat completions request body from a harness [`Request`].

use base64::Engine as _;
use serde_json::{Value, json};

use ecociel_agent_core::{Message, Part, PartKind, Request, Role, ToolCall};

/// Chat completions JSON for one call. `stream` asks for server-sent events
/// that end with a usage chunk.
pub fn build_body(req: &Request, stream: bool) -> Value {
    let mut body = json!({
        "model": req.model,
        "messages": req.messages.iter().map(message).collect::<Vec<_>>(),
    });
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters.clone().unwrap_or_else(|| {
                            json!({"type": "object", "properties": {}})
                        }),
                    },
                })
            })
            .collect();
        body["tool_choice"] = json!("auto");
    }
    if stream {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
    }
    if let Some(max_tokens) = req.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(format) = &req.response_format {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {"name": format.name, "schema": format.schema},
        });
    }
    body
}

fn message(message: &Message) -> Value {
    match message.role {
        Role::System => json!({"role": "system", "content": message.content}),
        Role::User if message.parts.is_empty() => {
            json!({"role": "user", "content": message.content})
        }
        Role::User => json!({"role": "user", "content": user_content(message)}),
        Role::Assistant if message.tool_calls.is_empty() => {
            json!({"role": "assistant", "content": message.content})
        }
        Role::Assistant => json!({
            "role": "assistant",
            "content": message.content,
            "tool_calls": message.tool_calls.iter().map(tool_call).collect::<Vec<_>>(),
        }),
        Role::Tool => json!({
            "role": "tool",
            "content": message.content,
            "tool_call_id": message.tool_call_id.as_ref().map_or("", |id| id.as_str()),
        }),
    }
}

/// An unreadable call goes back with empty arguments: some servers parse the
/// arguments of earlier calls, and the tool reply already says what went wrong.
fn tool_call(call: &ToolCall) -> Value {
    let arguments = if call.invalid.is_some() {
        "{}".to_owned()
    } else {
        call.arguments.to_string()
    };
    json!({
        "id": call.id.as_str(),
        "type": "function",
        "function": {"name": call.name, "arguments": arguments},
    })
}

fn user_content(message: &Message) -> Value {
    let mut blocks = Vec::new();
    if !message.content.is_empty() {
        blocks.push(json!({"type": "text", "text": message.content}));
    }
    blocks.extend(message.parts.iter().map(part_block));
    Value::Array(blocks)
}

fn part_block(part: &Part) -> Value {
    let data = || base64::engine::general_purpose::STANDARD.encode(&part.bytes);
    let named = part.name.as_deref().or(part.reference.as_deref());
    let placeholder =
        |kind: &str| json!({"type": "text", "text": format!("[{kind} {}]", named.unwrap_or("-"))});
    match part.kind {
        PartKind::Image => {
            let url = if part.bytes.is_empty() {
                part.reference.clone().unwrap_or_default()
            } else {
                format!("data:{};base64,{}", part.media_type, data())
            };
            json!({"type": "image_url", "image_url": {"url": url}})
        }
        PartKind::Document if !part.bytes.is_empty() => json!({
            "type": "file",
            "file": {
                "filename": part.name.as_deref().unwrap_or("document"),
                "file_data": format!("data:{};base64,{}", part.media_type, data()),
            },
        }),
        PartKind::Audio if !part.bytes.is_empty() => match audio_format(&part.media_type) {
            Some(format) => json!({
                "type": "input_audio",
                "input_audio": {"data": data(), "format": format},
            }),
            None => placeholder("audio"),
        },
        PartKind::Document => placeholder("document"),
        PartKind::Audio => placeholder("audio"),
    }
}

fn audio_format(media_type: &str) -> Option<&'static str> {
    match media_type {
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        _ => None,
    }
}
