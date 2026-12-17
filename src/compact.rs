//! Compaction planning. The runner journals one `HistoryEdit`; fold replays it.

use std::future::Future;

use crate::{ErrorClass, Message, ModelError, Part, PartKind, Request, Response, Role, Usage};

/// Rough token cost counted for each non-text attachment in [`estimate`].
pub const PART_TOKENS: u64 = 256;

/// Recent messages left verbatim. A tool result pulls the cut back so a call
/// stays with its results.
pub const KEEP: usize = 6;

pub trait Compactor: Send + Sync {
    fn summarize<'a>(
        &'a self,
        req: Request,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>>;
}

/// Used when the pin leaves compaction off.
pub struct NoCompact;

impl Compactor for NoCompact {
    fn summarize<'a>(
        &'a self,
        _: Request,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>> {
        Box::pin(std::future::ready(Err(ModelError {
            class: ErrorClass::Internal,
            retry_after: None,
            usage: Usage::default(),
            message: "no compactor".into(),
        })))
    }
}

/// Rough token count: four bytes per token, plus one per message, plus a
/// fixed cost and metadata length for each attachment part.
pub fn estimate(history: &[Message]) -> u64 {
    history.iter().fold(0u64, |n, message| {
        let text = u64::try_from(message.content.len()).unwrap_or(u64::MAX) / 4;
        let parts = message.parts.iter().fold(0u64, |n, part| {
            n.saturating_add(PART_TOKENS)
                .saturating_add(part_meta_tokens(part))
        });
        n.saturating_add(text)
            .saturating_add(parts)
            .saturating_add(1)
    })
}

fn part_meta_tokens(part: &Part) -> u64 {
    let len = part.media_type.len()
        + part.name.as_ref().map_or(0, String::len)
        + part.reference.as_ref().map_or(0, String::len)
        + part.text.as_ref().map_or(0, String::len);
    u64::try_from(len).unwrap_or(u64::MAX) / 4
}

/// Range to replace. Leading system messages stay. `None` when fewer than two
/// messages would be summarised.
pub fn cut(history: &[Message]) -> Option<(usize, usize)> {
    let from = history
        .iter()
        .take_while(|message| message.role == Role::System)
        .count();
    let mut to = history.len().saturating_sub(KEEP);
    while to > from
        && history
            .get(to)
            .is_some_and(|message| message.role == Role::Tool)
    {
        to -= 1;
    }
    (to.saturating_sub(from) >= 2).then_some((from, to))
}

pub fn transcript(history: &[Message]) -> String {
    history
        .iter()
        .map(|message| {
            let role = match message.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let mut line = format!("{role}: {}", message.content);
            for part in &message.parts {
                line.push(' ');
                line.push_str(&part_mark(part));
            }
            line.push('\n');
            line
        })
        .collect()
}

fn part_mark(part: &Part) -> String {
    let kind = match part.kind {
        PartKind::Image => "image",
        PartKind::Audio => "audio",
        PartKind::Document => "document",
    };
    let reference = part.reference.as_deref().unwrap_or("-");
    format!("[{kind} {} {reference}]", part.media_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PartKind;

    fn msg(role: Role, content: &str, parts: Vec<Part>) -> Message {
        Message {
            role,
            content: content.into(),
            parts,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
        }
    }

    fn image(reference: &str) -> Part {
        Part {
            kind: PartKind::Image,
            media_type: "image/png".into(),
            name: Some("cat.png".into()),
            reference: Some(reference.into()),
            text: None,
            bytes: b"png".to_vec(),
        }
    }

    #[test]
    fn estimate_and_transcript_handle_an_image_part() {
        let history = vec![
            msg(Role::System, "sys", Vec::new()),
            msg(Role::User, "look", vec![image("blob:cat")]),
            msg(Role::Assistant, "ok", Vec::new()),
        ];
        let text_only = estimate(&[msg(Role::User, "look", Vec::new())]);
        assert!(estimate(&history) > text_only + PART_TOKENS);
        let out = transcript(&history);
        assert!(out.contains("[image image/png blob:cat]"));
        assert!(out.contains("user: look"));
        assert!(!out.contains("png-bytes"));
    }
}
