//! Compaction planning. The runner journals one `HistoryEdit`; fold replays it.

use std::future::Future;

use crate::{
    ErrorClass, Message, ModelContext, ModelError, Request, Response, Role, RunState, Usage,
};

/// Marks the runner's own compaction when it is both the hook name and the
/// edit source. [`crate::HookList::context`] strips it from a hook's edit.
pub(crate) const COMPACT: &str = "compact";

#[derive(Clone, Debug, PartialEq)]
pub struct CompactionPlan {
    pub from: u32,
    pub to: u32,
    pub request: Request,
}

pub trait Compactor: Send + Sync {
    fn plan(&self, _state: &RunState, _force: bool) -> Option<CompactionPlan> {
        None
    }

    fn summarize<'a>(
        &'a self,
        ctx: &'a ModelContext,
        req: Request,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>>;

    fn finish(&self, response: &Response) -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: response.text.clone(),
            parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: Some("compact".into()),
            opaque: None,
            failed: false,
        }]
    }
}

/// Used when compaction is disabled.
pub struct NoCompact;

impl Compactor for NoCompact {
    fn summarize<'a>(
        &'a self,
        _: &'a ModelContext,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pin, RunId};

    #[test]
    fn no_compact_plans_nothing() {
        let mut state = RunState::new(RunId::new("r1"));
        state.pin = Some(Pin {
            schema: 1,
            instructions: String::new(),
            model: "demo".into(),
            max_turns: 4,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            tools: Default::default(),
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: Some(1),
            meta: Default::default(),
            response_format: None,
            texts: Default::default(),
            stop_on_reject: false,
        });
        state.history = (0..10)
            .map(|i| Message {
                role: Role::User,
                content: format!("msg {i} {}", "x".repeat(20)),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
                failed: false,
            })
            .collect();
        assert!(NoCompact.plan(&state, false).is_none());
        assert!(NoCompact.plan(&state, true).is_none());
    }
}
