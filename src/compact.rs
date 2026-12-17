//! Compaction planning. The runner journals one `HistoryEdit`; fold replays it.

use std::future::Future;

use crate::{ErrorClass, Message, ModelError, Request, Response, Role, Usage};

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

/// Rough token count: four bytes per token, plus one per message.
pub fn estimate(history: &[Message]) -> u64 {
    history.iter().fold(0u64, |n, message| {
        let bytes = u64::try_from(message.content.len()).unwrap_or(u64::MAX);
        n.saturating_add(bytes / 4).saturating_add(1)
    })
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
            format!("{role}: {}\n", message.content)
        })
        .collect()
}
