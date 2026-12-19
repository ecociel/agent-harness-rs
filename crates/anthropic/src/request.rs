//! Build an Anthropic Messages request body from a harness [`Request`].

use base64::Engine as _;
use serde_json::{Value, json};

use ecociel_agent_core::{Message, Part, PartKind, Request, Role};

/// Anthropic Messages API JSON for one completion.
pub fn build_body(req: &Request) -> Value {
    let mut system = String::new();
    let mut messages = Vec::new();
    for message in &req.messages {
        match message.role {
            Role::System => {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&message.content);
            }
            Role::User => messages.push(json!({"role": "user", "content": user_content(message)})),
            Role::Assistant => {
                messages.push(json!({"role": "assistant", "content": assistant_content(message)}))
            }
            Role::Tool => messages.push(json!({"role": "user", "content": [tool_result(message)]})),
        }
    }
    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "max_tokens": req.max_tokens.unwrap_or(4096),
    });
    if !system.is_empty() {
        body["system"] = json!(system);
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = json!(temperature);
    }
    if !req.tools.is_empty() {
        body["tools"] = Value::Array(
            req.tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.parameters.clone().unwrap_or_else(|| {
                            json!({"type": "object", "properties": {}})
                        }),
                    })
                })
                .collect(),
        );
    }
    if let Some(fmt) = &req.response_format {
        body["output_config"] = json!({
            "format": {
                "type": "json_schema",
                "schema": fmt.schema,
            }
        });
    }
    body
}

fn user_content(message: &Message) -> Value {
    let mut blocks = Vec::new();
    if !message.content.is_empty() {
        blocks.push(json!({"type": "text", "text": message.content}));
    }
    for part in &message.parts {
        blocks.push(part_block(part));
    }
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": ""}));
    }
    Value::Array(blocks)
}

fn assistant_content(message: &Message) -> Value {
    let mut blocks = Vec::new();
    if !message.content.is_empty() {
        blocks.push(json!({"type": "text", "text": message.content}));
    }
    for call in &message.tool_calls {
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id.as_str(),
            "name": call.name,
            "input": call.arguments,
        }));
    }
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": ""}));
    }
    Value::Array(blocks)
}

fn tool_result(message: &Message) -> Value {
    json!({
        "type": "tool_result",
        "tool_use_id": message.tool_call_id.as_ref().map(|id| id.as_str()).unwrap_or(""),
        "content": message.content,
    })
}

fn part_block(part: &Part) -> Value {
    let source = if part.bytes.is_empty() {
        json!({"type": "url", "url": part.reference.as_deref().unwrap_or("")})
    } else {
        json!({
            "type": "base64",
            "media_type": part.media_type,
            "data": base64::engine::general_purpose::STANDARD.encode(&part.bytes),
        })
    };
    match part.kind {
        PartKind::Image => json!({"type": "image", "source": source}),
        PartKind::Document => {
            let mut block = json!({"type": "document", "source": source});
            if let Some(name) = &part.name {
                block["title"] = json!(name);
            }
            block
        }
        PartKind::Audio => json!({
            "type": "text",
            "text": format!("[audio {}]", part.reference.as_deref().unwrap_or("-")),
        }),
    }
}
