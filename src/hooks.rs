//! Pure hooks. A hook reads state and returns a decision. It does no IO.
//!
//! The runner journals that decision and does not call the hook again on
//! replay. Hooks run in registration order. The first `Some` wins, and that
//! hook's name is stored on the event (`hook`, or `by` for a tool gate).
//!
//! [`Phase3`] names the redaction ring, approval, and taint. This slice does
//! not run them. `WrapModel` and `WrapTool` are also Phase 3, and they are
//! not hooks.

use crate::{
    Decision, Event, HistoryEdit, Message, ModelError, Request, RunInput, RunState, StopReason,
    ToolCall, ToolOutcome, Verdict,
};

/// One pure decision point. Default methods do nothing.
pub trait Hooks: Send + Sync {
    fn before_run(&self, _state: &RunState, _input: &RunInput) -> Option<StopReason> {
        None
    }

    fn context(&self, _state: &RunState, _history: &[Message]) -> Option<HistoryEdit> {
        None
    }

    /// Mutates the request in place. The runner journals the final request
    /// on `ModelStarted`, not a separate hook event.
    fn before_model(&self, _state: &RunState, _request: &mut Request) {}

    /// Mutates the reply in place. The runner journals the final reply
    /// on `ModelDone`, not a separate hook event.
    fn after_model(&self, _state: &RunState, _reply: &mut Message) {}

    fn recover(&self, _state: &RunState, _err: &ModelError) -> Option<crate::Recovery> {
        None
    }

    fn before_tool(&self, _state: &RunState, _call: &ToolCall) -> Option<Decision> {
        None
    }

    /// Mutates the outcome in place. The runner journals the final outcome
    /// on `ToolDone`, not a separate hook event.
    fn after_tool(&self, _state: &RunState, _call: &ToolCall, _outcome: &mut ToolOutcome) {}

    fn check_output(&self, _state: &RunState, _output: &str) -> Option<Verdict> {
        None
    }
}

/// Hooks in registration order. Primary hooks run before fallback hooks.
#[derive(Default)]
pub struct HookList {
    hooks: Vec<(String, Box<dyn Hooks>)>,
    fallbacks: Vec<(String, Box<dyn Hooks>)>,
}

impl HookList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, name: impl Into<String>, hook: impl Hooks + 'static) {
        self.hooks.push((name.into(), Box::new(hook)));
    }

    pub fn push_fallback(&mut self, name: impl Into<String>, hook: impl Hooks + 'static) {
        self.fallbacks.push((name.into(), Box::new(hook)));
    }

    pub fn clear_fallbacks(&mut self) {
        self.fallbacks.clear();
    }

    fn first<T>(&self, pick: impl Fn(&dyn Hooks) -> Option<T>) -> Option<(&str, T)> {
        self.hooks
            .iter()
            .chain(self.fallbacks.iter())
            .find_map(|(name, hook)| pick(hook.as_ref()).map(|value| (name.as_str(), value)))
    }

    /// Returns `RunStopping`. The runner calls this after `RunStarted` is
    /// appended, in `Compose`, where that event is legal.
    pub fn before_run(&self, state: &RunState, input: &RunInput) -> Option<Event> {
        let (hook, reason) = self.first(|hook| hook.before_run(state, input))?;
        Some(Event::RunStopping {
            reason,
            hook: Some(hook.to_owned()),
        })
    }

    pub fn context(&self, state: &RunState, history: &[Message]) -> Option<Event> {
        let (hook, edit) = self.first(|hook| hook.context(state, history))?;
        Some(Event::HistoryEdited {
            hook: hook.to_owned(),
            edit,
        })
    }

    pub fn before_model(&self, state: &RunState, request: &mut Request) {
        for (_, hook) in self.hooks.iter().chain(self.fallbacks.iter()) {
            hook.before_model(state, request);
        }
    }

    pub fn after_model(&self, state: &RunState, reply: &mut Message) {
        for (_, hook) in self.hooks.iter().chain(self.fallbacks.iter()) {
            hook.after_model(state, reply);
        }
    }

    pub fn recover(&self, state: &RunState, err: &ModelError) -> Option<Event> {
        let (hook, recovery) = self.first(|hook| hook.recover(state, err))?;
        Some(Event::ModelFailed {
            turn: state.turn,
            class: err.class,
            recovery,
            hook: Some(hook.to_owned()),
        })
    }

    pub fn before_tool(&self, state: &RunState, call: &ToolCall) -> Option<Event> {
        let (hook, decision) = self.first(|hook| hook.before_tool(state, call))?;
        Some(Event::ToolGated {
            call: call.id.clone(),
            decision,
            by: Some(hook.to_owned()),
            tags: Vec::new(),
        })
    }

    pub fn after_tool(&self, state: &RunState, call: &ToolCall, outcome: &mut ToolOutcome) {
        for (_, hook) in self.hooks.iter().chain(self.fallbacks.iter()) {
            hook.after_tool(state, call, outcome);
        }
    }

    pub fn check_output(&self, state: &RunState, output: &str) -> Option<Event> {
        let (hook, verdict) = self.first(|hook| hook.check_output(state, output))?;
        Some(Event::OutputChecked {
            verdict,
            hook: Some(hook.to_owned()),
        })
    }
}

/// Phase 3 points. Redaction wraps record. Approval is re-checked in
/// `execute`. Taint is a folded fact the gate hook can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Phase3 {
    /// The redaction ring, wrapping record.
    Redaction,
    /// Approval re-checked at tool execution.
    Approval,
    /// Taint on untrusted tool output.
    Taint,
}

/// The Phase 3 points, in a fixed order, with no behavior behind them.
pub const PHASE3: &[Phase3] = &[Phase3::Redaction, Phase3::Approval, Phase3::Taint];

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{CallId, CallState, Recorded, SCHEMA_VERSION, Seq, State, Timestamp, fold_one};

    struct Named {
        name: &'static str,
        seen: Arc<Mutex<Vec<&'static str>>>,
        edit: bool,
        allow: bool,
    }

    impl Hooks for Named {
        fn context(&self, _: &RunState, _: &[Message]) -> Option<HistoryEdit> {
            self.seen.lock().unwrap().push(self.name);
            self.edit.then(|| HistoryEdit {
                from: 0,
                to: 0,
                insert: Vec::new(),
                source: None,
                usage: crate::Usage::default(),
            })
        }

        fn before_model(&self, _: &RunState, request: &mut Request) {
            request.model.push_str(self.name);
        }

        fn after_model(&self, _: &RunState, reply: &mut Message) {
            reply.content.push_str(self.name);
        }

        fn after_tool(&self, _: &RunState, _: &ToolCall, outcome: &mut ToolOutcome) {
            if let ToolOutcome::Ok { content } = outcome {
                content.push_str(self.name);
            }
        }

        fn before_tool(&self, _: &RunState, _: &ToolCall) -> Option<Decision> {
            self.seen.lock().unwrap().push(self.name);
            self.allow.then_some(Decision::Allow)
        }

        fn before_run(&self, _: &RunState, _: &RunInput) -> Option<crate::StopReason> {
            self.seen.lock().unwrap().push(self.name);
            self.allow.then_some(crate::StopReason::Policy)
        }

        fn recover(&self, _: &RunState, _: &ModelError) -> Option<crate::Recovery> {
            self.seen.lock().unwrap().push(self.name);
            self.allow.then_some(crate::Recovery::GiveUp)
        }

        fn check_output(&self, _: &RunState, _: &str) -> Option<Verdict> {
            self.seen.lock().unwrap().push(self.name);
            self.allow.then_some(Verdict::Accept)
        }
    }

    fn pair(seen: &Arc<Mutex<Vec<&'static str>>>, first_decides: bool) -> HookList {
        let mut list = HookList::new();
        list.push(
            "a",
            Named {
                name: "a",
                seen: seen.clone(),
                edit: first_decides,
                allow: first_decides,
            },
        );
        list.push(
            "b",
            Named {
                name: "b",
                seen: seen.clone(),
                edit: true,
                allow: true,
            },
        );
        list
    }

    #[test]
    fn the_first_decision_wins_and_names_the_event() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let list = pair(&seen, false);
        let state = RunState::new(crate::RunId::new("r"));
        let event = list.context(&state, &[]).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "b"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a", "b"]);

        seen.lock().unwrap().clear();
        let list = pair(&seen, true);
        let event = list.context(&state, &[]).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "a"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a"]);

        let call = ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
        };
        let event = list.before_tool(&state, &call).unwrap();
        assert!(matches!(
            event,
            Event::ToolGated { by: Some(hook), decision: Decision::Allow, .. } if hook == "a"
        ));

        seen.lock().unwrap().clear();
        let input = crate::RunInput { messages: vec![] };
        let event = list.before_run(&state, &input).unwrap();
        assert!(matches!(event, Event::RunStopping { hook: Some(h), .. } if h == "a"));
        let err = crate::ModelError {
            class: crate::ErrorClass::Transient,
            retry_after: None,
            usage: crate::Usage::default(),
            message: "down".into(),
        };
        let event = list.recover(&state, &err).unwrap();
        assert!(matches!(
            event,
            Event::ModelFailed { hook: Some(h), recovery: crate::Recovery::GiveUp, .. } if h == "a"
        ));
        let event = list.check_output(&state, "answer").unwrap();
        assert!(matches!(
            event,
            Event::OutputChecked { hook: Some(h), verdict: Verdict::Accept, .. } if h == "a"
        ));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a", "a", "a"]);
    }

    #[test]
    fn model_hooks_run_in_order_and_replay_does_not_call_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let list = pair(&seen, false);
        let mut request = Request {
            model: String::new(),
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            temperature: None,
        };
        let state = RunState::new(crate::RunId::new("r"));
        list.before_model(&state, &mut request);
        assert_eq!(request.model, "ab");

        let event = list.context(&state, &[]).unwrap();
        let calls = seen.lock().unwrap().len();
        let mut folded = state;
        folded.state = State::Compose;
        let recorded = Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(1),
            at: Timestamp::new(0),
            event,
        };
        fold_one(folded, &recorded).unwrap();
        assert_eq!(seen.lock().unwrap().len(), calls);
    }

    #[test]
    fn each_decision_folds_from_its_call_site() {
        let list = pair(&Arc::new(Mutex::new(Vec::new())), true);
        let call = ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
        };
        let err = crate::ModelError {
            class: crate::ErrorClass::Transient,
            retry_after: None,
            usage: crate::Usage::default(),
            message: "down".into(),
        };
        let input = crate::RunInput { messages: vec![] };
        let base = RunState::new(crate::RunId::new("r"));
        let fold = |from, event, calls| {
            let s = RunState {
                state: from,
                calls,
                ..base.clone()
            };
            fold_one(
                s,
                &Recorded {
                    schema: SCHEMA_VERSION,
                    seq: Seq::new(1),
                    at: Timestamp::new(0),
                    event,
                },
            )
            .unwrap()
            .state
        };
        let open = vec![CallState {
            call: call.clone(),
            decision: None,
            granted: None,
            started: None,
            outcome: None,
        }];
        assert_eq!(
            fold(
                State::Compose,
                list.before_run(&base, &input).unwrap(),
                vec![]
            ),
            State::Closing
        );
        assert_eq!(
            fold(State::Compose, list.context(&base, &[]).unwrap(), vec![]),
            State::Compose
        );
        let mut model = base.clone();
        model.state = State::Model;
        assert_eq!(
            fold(State::Model, list.recover(&model, &err).unwrap(), vec![]),
            State::Closing
        );
        let mut gate = base.clone();
        gate.state = State::Gate;
        assert_eq!(
            fold(State::Gate, list.before_tool(&gate, &call).unwrap(), open),
            State::Tools
        );
        assert_eq!(
            fold(
                State::Verify,
                list.check_output(&base, "answer").unwrap(),
                vec![]
            ),
            State::Closing
        );
    }

    #[test]
    fn primary_hooks_run_before_fallbacks_and_clear_fallbacks_drops_only_fallbacks() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut list = HookList::new();
        list.push_fallback(
            "fb",
            Named {
                name: "fb",
                seen: seen.clone(),
                edit: true,
                allow: true,
            },
        );
        list.push(
            "primary",
            Named {
                name: "primary",
                seen: seen.clone(),
                edit: false,
                allow: true,
            },
        );
        let state = RunState::new(crate::RunId::new("r"));
        let call = ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
        };

        let event = list.before_tool(&state, &call).unwrap();
        assert!(matches!(event, Event::ToolGated { by: Some(h), .. } if h == "primary"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["primary"]);

        seen.lock().unwrap().clear();
        let event = list.context(&state, &[]).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "fb"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["primary", "fb"]);

        let mut request = Request {
            model: String::new(),
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            temperature: None,
        };
        list.before_model(&state, &mut request);
        assert_eq!(request.model, "primaryfb");

        let mut reply = Message {
            role: crate::Role::Assistant,
            content: String::new(),
            parts: vec![],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
        };
        list.after_model(&state, &mut reply);
        assert_eq!(reply.content, "primaryfb");

        let mut outcome = ToolOutcome::Ok {
            content: String::new(),
        };
        list.after_tool(&state, &call, &mut outcome);
        assert_eq!(
            outcome,
            ToolOutcome::Ok {
                content: "primaryfb".into()
            }
        );

        list.clear_fallbacks();
        assert!(list.context(&state, &[]).is_none());
        assert!(list.before_tool(&state, &call).is_some());
    }
}
