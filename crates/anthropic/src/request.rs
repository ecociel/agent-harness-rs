//! Build a Messages request body from a harness [`Request`].

use base64::Engine as _;
use serde_json::{Value, json};

use super::settings::{Settings, Thinking};
use super::thinking::{Piece, Prefix, load};
use ecociel_agent_core::{Message, Part, PartKind, Request, Role, ToolCall};

/// `max_tokens` when the request sets none. Thinking counts against it.
const MAX_TOKENS: u32 = 16_000;

/// Messages API JSON for one call. `stream` asks for server-sent events.
pub fn build_body(req: &Request, settings: &Settings, stream: bool) -> Value {
    build(req, settings, stream).0
}

/// The body, and the prefix the reply to it follows.
pub(crate) fn build(req: &Request, settings: &Settings, stream: bool) -> (Value, Prefix) {
    let texts = system_texts(&req.messages, settings.cache.is_some());
    // The API's check of thinking ignores markers and takes a string for one
    // block. Text split in two is a change, so the fingerprint shows the split.
    let system = match texts.as_slice() {
        [] => json!(""),
        [text] => json!(text),
        texts => json!(texts),
    };
    let tools: Value = req
        .tools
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
        .collect();
    // The models that take a budget do not check prefixes, and need the
    // thinking of a tool loop back.
    let unchecked = matches!(settings.thinking, Some(Thinking::Budget { .. }));
    let (messages, prefix) = Wire::new(Prefix::new(&system, &tools), unchecked).read(&req.messages);

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "max_tokens": req.max_tokens.unwrap_or(match settings.thinking {
            Some(Thinking::Budget { tokens, .. }) => tokens.saturating_add(MAX_TOKENS),
            _ => MAX_TOKENS,
        }),
    });
    if !texts.is_empty() {
        body["system"] = match settings.cache {
            None => system,
            Some(cache) => {
                let mut blocks: Vec<Value> = texts.iter().map(|text| text_block(text)).collect();
                blocks[0]["cache_control"] = cache.prefix();
                json!(blocks)
            }
        };
    }
    if !req.tools.is_empty() {
        body["tools"] = tools;
    }
    if stream {
        body["stream"] = json!(true);
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(thinking) = settings.thinking {
        body["thinking"] = thinking.json();
    }
    if let Some(effort) = settings.effort {
        body["output_config"]["effort"] = json!(effort.as_str());
    }
    if let Some(format) = &req.response_format {
        body["output_config"]["format"] = json!({"type": "json_schema", "schema": format.schema});
    }
    if let Some(cache) = settings.cache {
        body["cache_control"] = cache.tail();
    }
    (body, prefix)
}

/// The system text as it is sent, in one piece or, with `split`, the first
/// system message and then the rest. A change to the rest then leaves the
/// first as it is. The pieces read as one text, and none is blank.
fn system_texts(messages: &[Message], split: bool) -> Vec<String> {
    let all: Vec<&str> = messages
        .iter()
        .filter(|message| message.role == Role::System)
        .map(|message| message.content.as_str())
        .collect();
    let (first, rest) = all.split_at(if split { all.len().min(1) } else { all.len() });
    let mut texts = vec![first.join("\n")];
    if !rest.is_empty() {
        texts.push(format!("\n{}", rest.join("\n")));
    }
    texts.retain(|text| !is_blank(text));
    texts
}

/// The `messages` array as far as it is built, and its fingerprint.
struct Wire {
    messages: Vec<(&'static str, Vec<Value>)>,
    prefix: Prefix,
    unchecked: bool,
}

impl Wire {
    fn new(prefix: Prefix, unchecked: bool) -> Self {
        Self {
            messages: Vec::new(),
            prefix,
            unchecked,
        }
    }

    fn read(mut self, messages: &[Message]) -> (Vec<Value>, Prefix) {
        let mut before = None;
        for message in messages.iter().filter(|m| m.role != Role::System) {
            // The results of one reply's calls share a user message.
            let joins = message.role == Role::Tool && before == Some(Role::Tool);
            before = Some(message.role);
            let (role, blocks) = match message.role {
                Role::Assistant => ("assistant", self.assistant(message)),
                Role::Tool => ("user", vec![tool_result(message)]),
                Role::User | Role::System => ("user", user_content(message)),
            };
            // The API takes neither an empty text block nor an empty message.
            if blocks.is_empty() {
                continue;
            }
            if message.role != Role::Assistant {
                if !joins {
                    self.prefix.role(role);
                }
                blocks.iter().for_each(|block| self.prefix.add(block));
            }
            match self.messages.last_mut() {
                Some((_, last)) if joins => last.extend(blocks),
                _ => self.messages.push((role, blocks)),
            }
        }
        let messages = self
            .messages
            .into_iter()
            .map(|(role, content)| json!({"role": role, "content": content}))
            .collect();
        (messages, self.prefix)
    }

    /// The blocks of an assistant message in the order the model wrote them,
    /// without the thinking that no longer follows what it was made after.
    fn assistant(&mut self, message: &Message) -> Vec<Value> {
        let mut prefix = self.prefix.clone();
        prefix.role("assistant");
        let mut text = message.content.as_str();
        let mut calls = message.tool_calls.iter();
        let mut blocks = Vec::new();
        for piece in load(
            message.opaque.as_ref(),
            &message.content,
            message.tool_calls.len(),
        ) {
            let block = match piece {
                Piece::Thinking { prefix: at, block } => {
                    (self.unchecked || at == prefix).then_some(block)
                }
                Piece::Text(len) => {
                    let (head, rest) = text.split_at(len);
                    text = rest;
                    (!is_blank(head)).then(|| text_block(head))
                }
                Piece::Call => calls.next().map(tool_use),
            };
            if let Some(block) = block {
                prefix.add(&block);
                blocks.push(block);
            }
        }
        if !blocks.is_empty() {
            self.prefix = prefix;
        }
        blocks
    }
}

/// The API rejects a text block of whitespace alone.
fn is_blank(text: &str) -> bool {
    text.trim().is_empty()
}

pub(crate) fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// The API takes only an object as `input`. An unreadable call goes back with
/// an empty one, and its tool result says what went wrong.
pub(crate) fn tool_use(call: &ToolCall) -> Value {
    let input = if call.invalid.is_none() && call.arguments.is_object() {
        call.arguments.clone()
    } else {
        json!({})
    };
    json!({"type": "tool_use", "id": call.id.as_str(), "name": call.name, "input": input})
}

fn tool_result(message: &Message) -> Value {
    let mut block = json!({
        "type": "tool_result",
        "tool_use_id": message.tool_call_id.as_ref().map_or("", |id| id.as_str()),
        "content": message.content,
    });
    if message.failed {
        block["is_error"] = json!(true);
        // The API rejects an error without content.
        if is_blank(&message.content) {
            block["content"] = json!("failed");
        }
    }
    block
}

fn user_content(message: &Message) -> Vec<Value> {
    let text = (!is_blank(&message.content)).then(|| text_block(&message.content));
    text.into_iter()
        .chain(message.parts.iter().map(part_block))
        .collect()
}

fn part_block(part: &Part) -> Value {
    let source = || {
        if part.bytes.is_empty() {
            json!({"type": "url", "url": part.reference.as_deref().unwrap_or_default()})
        } else {
            json!({
                "type": "base64",
                "media_type": part.media_type,
                "data": base64::engine::general_purpose::STANDARD.encode(&part.bytes),
            })
        }
    };
    match part.kind {
        PartKind::Image => json!({"type": "image", "source": source()}),
        PartKind::Document => {
            let mut block = json!({"type": "document", "source": source()});
            if let Some(name) = &part.name {
                block["title"] = json!(name);
            }
            block
        }
        PartKind::Audio => {
            let named = part.name.as_deref().or(part.reference.as_deref());
            let named = named.unwrap_or("-");
            match part.text.as_deref().filter(|text| !is_blank(text)) {
                Some(text) => text_block(&format!("[transcript of audio {named}]\n{text}")),
                None => text_block(&format!("[audio {named}]")),
            }
        }
    }
}
