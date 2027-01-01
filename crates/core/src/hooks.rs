//! Async decision hooks.
//!
//! The runner journals each decision and does not call the hook again on
//! replay. Hooks run in registration order. `before_tool` and `check_output`
//! collect every `Some` and pick by precedence; other decision hooks keep
//! first-`Some`. The winning hook's name is stored on the event (`hook`, or
//! `by` for a tool gate).

use std::future::Future;
use std::pin::Pin;

use crate::compact::COMPACT;
use crate::tool::ToolSpec;
use crate::{
    Decision, Event, HistoryEdit, Message, ModelError, Request, RunInput, RunState, StopReason,
    Tag, ToolCall, ToolOutcome, Verdict, Wait,
};

/// Cap on non-compact `Hooks::context` edits applied in one turn.
pub const MAX_CONTEXT_EDITS_PER_TURN: u32 = 8;

/// Boxed future returned by [`Hooks`] methods.
pub type HookFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Wraps an already-computed value in a [`HookFuture`].
pub fn hook_ready<'a, T: Send + 'a>(value: T) -> HookFuture<'a, T> {
    Box::pin(std::future::ready(value))
}

/// A tool gate ruling together with journaled audit tags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gate {
    pub decision: Decision,
    pub tags: Vec<Tag>,
    /// Arguments the tool runs with in place of the model's. `ToolGated`
    /// journals them through the guard, and the model's history keeps what
    /// it asked for. Only the winning ruling's arguments apply.
    pub arguments: Option<serde_json::Value>,
}

impl Gate {
    pub fn new(decision: Decision) -> Self {
        Self {
            decision,
            tags: Vec::new(),
            arguments: None,
        }
    }

    /// The call never runs and settles as proposed under `approval`.
    pub fn propose(approval: impl Into<String>) -> Self {
        Self::new(Decision::Propose {
            approval: approval.into(),
        })
    }

    /// Runs the call with `arguments` instead of the model's. Once a person
    /// has approved the call, or it has started, it keeps the arguments it
    /// had. A later ruling can refuse it but not rewrite it.
    pub fn with_arguments(mut self, arguments: serde_json::Value) -> Self {
        self.arguments = Some(arguments);
        self
    }

    pub fn allow() -> Self {
        Self::new(Decision::Allow)
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self::new(Decision::Deny {
            reason: reason.into(),
        })
    }

    pub fn await_wait(wait: Wait) -> Self {
        Self::new(Decision::Await { wait })
    }

    pub fn halt(reason: StopReason) -> Self {
        Self::new(Decision::Halt { reason })
    }

    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.push(Tag {
            key: key.into(),
            value: value.into(),
        });
        self
    }
}

impl From<Decision> for Gate {
    fn from(decision: Decision) -> Self {
        Self::new(decision)
    }
}

/// One async decision point. Default methods do nothing.
pub trait Hooks: Send + Sync {
    fn before_run<'a>(
        &'a self,
        _state: &'a RunState,
        _input: &'a RunInput,
    ) -> HookFuture<'a, Option<StopReason>> {
        hook_ready(None)
    }

    fn context<'a>(
        &'a self,
        _state: &'a RunState,
        _history: &'a [Message],
    ) -> HookFuture<'a, Option<HistoryEdit>> {
        hook_ready(None)
    }

    /// Mutates the request in place. `ModelStarted` journals the changes in
    /// its [`crate::RequestRecord`], not a separate hook event.
    ///
    /// Text added here is gone from the next request, and so is the prompt
    /// cache entry that ended after it. A hook that adds text on every call
    /// leaves at most the tools and the instructions cached. Text that should
    /// stay goes into the history as a user message, through
    /// [`Hooks::context`].
    fn before_model<'a>(
        &'a self,
        _state: &'a RunState,
        _request: &'a mut Request,
    ) -> HookFuture<'a, ()> {
        hook_ready(())
    }

    /// Mutates the reply in place. The runner journals the final reply
    /// on `ModelDone`, not a separate hook event. A final reply with an empty
    /// or a repeated tool call id is a failed model call instead: `recover`
    /// rules on it as [`crate::ErrorClass::Invalid`], and its usage counts.
    fn after_model<'a>(
        &'a self,
        _state: &'a RunState,
        _reply: &'a mut Message,
    ) -> HookFuture<'a, ()> {
        hook_ready(())
    }

    fn recover<'a>(
        &'a self,
        _state: &'a RunState,
        _err: &'a ModelError,
    ) -> HookFuture<'a, Option<crate::Recovery>> {
        hook_ready(None)
    }

    /// Rules on `call` as the model made it. The runner asks when it gates
    /// the call, again before an allowed call runs, and for each sibling a
    /// read batch considers. A call whose tool asked for a sign-in is gated
    /// again when the sign-in resolves. A call the gate settled, such as one
    /// it denied or proposed, is never ruled on again, and replay asks
    /// nothing.
    ///
    /// A worker that dies, or loses a write race, after the hook answers and
    /// before the ruling is journaled asks again on the next drive. A hook
    /// that creates something outside the run, such as an approval or a
    /// proposal, creates it once per `(state.id, state.turn, call.id)` and
    /// returns the same id when asked again. That key is the same for one
    /// tool call on every drive and every worker.
    fn before_tool<'a>(
        &'a self,
        _state: &'a RunState,
        _call: &'a ToolCall,
        _spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(None)
    }

    /// Mutates the outcome in place. The runner journals the final outcome
    /// on `ToolDone`, not a separate hook event.
    fn after_tool<'a>(
        &'a self,
        _state: &'a RunState,
        _call: &'a ToolCall,
        _outcome: &'a mut ToolOutcome,
    ) -> HookFuture<'a, ()> {
        hook_ready(())
    }

    fn check_output<'a>(
        &'a self,
        _state: &'a RunState,
        _output: &'a str,
    ) -> HookFuture<'a, Option<Verdict>> {
        hook_ready(None)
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

    fn iter(&self) -> impl Iterator<Item = (&str, &dyn Hooks)> {
        self.hooks
            .iter()
            .chain(self.fallbacks.iter())
            .map(|(name, hook)| (name.as_str(), hook.as_ref()))
    }

    /// Returns `RunStopping`. The runner calls this after `RunStarted` is
    /// appended, in `Compose`, where that event is legal.
    pub async fn before_run(&self, state: &RunState, input: &RunInput) -> Option<Event> {
        for (hook, entry) in self.iter() {
            if let Some(reason) = entry.before_run(state, input).await {
                return Some(Event::RunStopping {
                    reason,
                    hook: Some(hook.to_owned()),
                    detail: None,
                });
            }
        }
        None
    }

    pub async fn context(&self, state: &RunState, history: &[Message]) -> Option<Event> {
        for (hook, entry) in self.iter() {
            if let Some(mut edit) = entry.context(state, history).await {
                edit.source.take_if(|source| source == COMPACT);
                return Some(Event::HistoryEdited {
                    hook: hook.to_owned(),
                    edit,
                });
            }
        }
        None
    }

    pub async fn before_model(&self, state: &RunState, request: &mut Request) {
        for (_, entry) in self.iter() {
            entry.before_model(state, request).await;
        }
    }

    pub async fn after_model(&self, state: &RunState, reply: &mut Message) {
        for (_, entry) in self.iter() {
            entry.after_model(state, reply).await;
        }
    }

    pub async fn recover(&self, state: &RunState, err: &ModelError) -> Option<Event> {
        for (hook, entry) in self.iter() {
            if let Some(recovery) = entry.recover(state, err).await {
                return Some(Event::ModelFailed {
                    turn: state.turn,
                    class: err.class,
                    recovery,
                    hook: Some(hook.to_owned()),
                    usage: err.usage,
                    message: err.message.clone(),
                });
            }
        }
        None
    }

    pub async fn before_tool(
        &self,
        state: &RunState,
        call: &ToolCall,
        spec: Option<&ToolSpec>,
    ) -> Option<Event> {
        let mut winner: Option<(String, Gate)> = None;
        let mut best = u8::MAX;
        for (hook, entry) in self.iter() {
            let Some(gate) = entry.before_tool(state, call, spec).await else {
                continue;
            };
            let rank = gate_rank(state, call, &gate);
            if rank < best {
                best = rank;
                winner = Some((hook.to_owned(), gate));
            }
        }
        winner.map(|(by, gate)| Event::ToolGated {
            call: call.id.clone(),
            decision: gate.decision,
            by: Some(by),
            tags: gate.tags,
            arguments: gate.arguments,
        })
    }

    pub async fn after_tool(&self, state: &RunState, call: &ToolCall, outcome: &mut ToolOutcome) {
        for (_, entry) in self.iter() {
            entry.after_tool(state, call, outcome).await;
        }
    }

    pub async fn check_output(&self, state: &RunState, output: &str) -> Option<Event> {
        let mut winner: Option<(String, Verdict)> = None;
        let mut best = u8::MAX;
        for (hook, entry) in self.iter() {
            let Some(verdict) = entry.check_output(state, output).await else {
                continue;
            };
            let rank = verdict_rank(&verdict);
            if rank < best {
                best = rank;
                winner = Some((hook.to_owned(), verdict));
            }
        }
        winner.map(|(hook, verdict)| Event::OutputChecked {
            verdict,
            hook: Some(hook),
        })
    }
}

fn gate_rank(state: &RunState, call: &ToolCall, gate: &Gate) -> u8 {
    match &gate.decision {
        Decision::Halt { .. } => 0,
        Decision::Deny { .. } => 1,
        Decision::Propose { .. } => 2,
        Decision::Await { wait } => {
            let granted = state
                .calls
                .iter()
                .any(|c| c.call.id == call.id && c.granted(wait.id()));
            if granted { 3 } else { 2 }
        }
        Decision::Allow => 3,
    }
}

fn verdict_rank(verdict: &Verdict) -> u8 {
    match verdict {
        Verdict::Block { .. } => 0,
        Verdict::Revise { .. } => 1,
        Verdict::Accept => 2,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::{CallId, CallState, Recorded, SCHEMA_VERSION, Seq, State, Timestamp, fold_one};

    fn block<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..100 {
            if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
                return value;
            }
        }
        panic!("hook future stayed pending");
    }

    struct Named {
        name: &'static str,
        seen: Arc<Mutex<Vec<&'static str>>>,
        edit: bool,
        allow: bool,
        gate: Option<Gate>,
        verdict: Option<Verdict>,
    }

    impl Hooks for Named {
        fn context<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a [Message],
        ) -> HookFuture<'a, Option<HistoryEdit>> {
            self.seen.lock().unwrap().push(self.name);
            hook_ready(self.edit.then(|| HistoryEdit {
                from: 0,
                to: 0,
                insert: Vec::new(),
                source: None,
                usage: crate::Usage::default(),
            }))
        }

        fn before_model<'a>(
            &'a self,
            _: &'a RunState,
            request: &'a mut Request,
        ) -> HookFuture<'a, ()> {
            request.model.push_str(self.name);
            hook_ready(())
        }

        fn after_model<'a>(
            &'a self,
            _: &'a RunState,
            reply: &'a mut Message,
        ) -> HookFuture<'a, ()> {
            reply.content.push_str(self.name);
            hook_ready(())
        }

        fn after_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            outcome: &'a mut ToolOutcome,
        ) -> HookFuture<'a, ()> {
            if let ToolOutcome::Ok { content, .. } = outcome {
                content.push_str(self.name);
            }
            hook_ready(())
        }

        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            self.seen.lock().unwrap().push(self.name);
            if let Some(gate) = &self.gate {
                return hook_ready(Some(gate.clone().with_tag("hook", self.name)));
            }
            hook_ready(
                self.allow
                    .then(|| Gate::allow().with_tag("hook", self.name)),
            )
        }

        fn before_run<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a RunInput,
        ) -> HookFuture<'a, Option<crate::StopReason>> {
            self.seen.lock().unwrap().push(self.name);
            hook_ready(self.allow.then_some(crate::StopReason::Policy))
        }

        fn recover<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ModelError,
        ) -> HookFuture<'a, Option<crate::Recovery>> {
            self.seen.lock().unwrap().push(self.name);
            hook_ready(self.allow.then_some(crate::Recovery::GiveUp))
        }

        fn check_output<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a str,
        ) -> HookFuture<'a, Option<Verdict>> {
            self.seen.lock().unwrap().push(self.name);
            if let Some(verdict) = &self.verdict {
                return hook_ready(Some(verdict.clone()));
            }
            hook_ready(self.allow.then_some(Verdict::Accept))
        }
    }

    fn named(
        name: &'static str,
        seen: &Arc<Mutex<Vec<&'static str>>>,
        edit: bool,
        allow: bool,
    ) -> Named {
        Named {
            name,
            seen: seen.clone(),
            edit,
            allow,
            gate: None,
            verdict: None,
        }
    }

    fn pair(seen: &Arc<Mutex<Vec<&'static str>>>, first_decides: bool) -> HookList {
        let mut list = HookList::new();
        list.push("a", named("a", seen, first_decides, first_decides));
        list.push("b", named("b", seen, true, true));
        list
    }

    #[test]
    fn the_first_decision_wins_and_names_the_event() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let list = pair(&seen, false);
        let state = RunState::new(crate::RunId::new("r"));
        let event = block(list.context(&state, &[])).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "b"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a", "b"]);

        seen.lock().unwrap().clear();
        let list = pair(&seen, true);
        let event = block(list.context(&state, &[])).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "a"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a"]);

        let call = ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
            invalid: None,
        };
        let event = block(list.before_tool(&state, &call, None)).unwrap();
        assert!(matches!(
            event,
            Event::ToolGated {
                by: Some(hook),
                decision: Decision::Allow,
                tags,
                ..
            } if hook == "a" && tags == vec![Tag { key: "hook".into(), value: "a".into() }]
        ));

        seen.lock().unwrap().clear();
        let input = crate::RunInput { messages: vec![] };
        let event = block(list.before_run(&state, &input)).unwrap();
        assert!(matches!(event, Event::RunStopping { hook: Some(h), .. } if h == "a"));
        let err = crate::ModelError {
            class: crate::ErrorClass::Transient,
            retry_after: None,
            usage: crate::Usage::default(),
            message: "down".into(),
        };
        let event = block(list.recover(&state, &err)).unwrap();
        assert!(matches!(
            event,
            Event::ModelFailed { hook: Some(h), recovery: crate::Recovery::GiveUp, .. } if h == "a"
        ));
        let event = block(list.check_output(&state, "answer")).unwrap();
        assert!(matches!(
            event,
            Event::OutputChecked { hook: Some(h), verdict: Verdict::Accept, .. } if h == "a"
        ));
        assert_eq!(seen.lock().unwrap().as_slice(), ["a", "a", "a", "b"]);

        seen.lock().unwrap().clear();
        let mut ranked = HookList::new();
        ranked.push(
            "allow",
            Named {
                gate: Some(Gate::allow()),
                ..named("allow", &seen, false, false)
            },
        );
        ranked.push(
            "deny",
            Named {
                gate: Some(Gate::deny("no")),
                ..named("deny", &seen, false, false)
            },
        );
        let event = block(ranked.before_tool(&state, &call, None)).unwrap();
        assert!(matches!(
            event,
            Event::ToolGated {
                by: Some(hook),
                decision: Decision::Deny { .. },
                ..
            } if hook == "deny"
        ));
        assert_eq!(seen.lock().unwrap().as_slice(), ["allow", "deny"]);

        seen.lock().unwrap().clear();
        let mut out = HookList::new();
        out.push(
            "accept",
            Named {
                verdict: Some(Verdict::Accept),
                ..named("accept", &seen, false, false)
            },
        );
        out.push(
            "block",
            Named {
                verdict: Some(Verdict::Block {
                    reason: "bad".into(),
                }),
                ..named("block", &seen, false, false)
            },
        );
        let event = block(out.check_output(&state, "answer")).unwrap();
        assert!(matches!(
            event,
            Event::OutputChecked {
                hook: Some(h),
                verdict: Verdict::Block { .. },
                ..
            } if h == "block"
        ));
        assert_eq!(seen.lock().unwrap().as_slice(), ["accept", "block"]);
    }

    #[test]
    fn a_proposal_ranks_with_an_open_approval_and_the_winner_brings_its_arguments() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let state = RunState::new(crate::RunId::new("r"));
        let call = ToolCall {
            id: CallId::new("c1"),
            name: "mail".into(),
            arguments: serde_json::json!({"to": "crm"}),
            invalid: None,
        };
        let hook = |name, gate: &Gate| Named {
            gate: Some(gate.clone()),
            ..named(name, &seen, false, false)
        };
        let ask = Gate::await_wait(Wait::Approval {
            id: crate::WaitId::new("ap"),
            call: call.id.clone(),
        });
        let propose = Gate::propose("prop-1").with_arguments(serde_json::json!({"to": "crm@2"}));
        let allow = Gate::allow().with_arguments(serde_json::json!({"to": "crm@1"}));
        let deny = Gate::deny("closed");
        let halt = Gate::halt(StopReason::Policy);
        let cases = [
            (&allow, &propose, "second"),
            (&propose, &allow, "first"),
            (&propose, &deny, "second"),
            (&propose, &halt, "second"),
            (&ask, &propose, "first"),
            (&propose, &ask, "first"),
        ];
        for (first, second, want) in cases {
            let mut list = HookList::new();
            list.push("first", hook("first", first));
            list.push("second", hook("second", second));
            let Some(Event::ToolGated {
                by,
                decision,
                arguments,
                ..
            }) = block(list.before_tool(&state, &call, None))
            else {
                panic!("no ruling");
            };
            let won = if want == "first" { first } else { second };
            assert_eq!(
                (by.as_deref(), decision, arguments),
                (Some(want), won.decision.clone(), won.arguments.clone()),
                "{first:?} then {second:?}"
            );
        }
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
            response_format: None,
        };
        let state = RunState::new(crate::RunId::new("r"));
        block(list.before_model(&state, &mut request));
        assert_eq!(request.model, "ab");

        let event = block(list.context(&state, &[])).unwrap();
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
            invalid: None,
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
            arguments: None,
            call: call.clone(),
            decision: None,
            tags: Vec::new(),
            resolved: Vec::new(),
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        }];
        assert_eq!(
            fold(
                State::Compose,
                block(list.before_run(&base, &input)).unwrap(),
                vec![]
            ),
            State::Closing
        );
        assert_eq!(
            fold(
                State::Compose,
                block(list.context(&base, &[])).unwrap(),
                vec![]
            ),
            State::Compose
        );
        let mut model = base.clone();
        model.state = State::Model;
        assert_eq!(
            fold(
                State::Model,
                block(list.recover(&model, &err)).unwrap(),
                vec![]
            ),
            State::Closing
        );
        let mut gate = base.clone();
        gate.state = State::Gate;
        assert_eq!(
            fold(
                State::Gate,
                block(list.before_tool(&gate, &call, None)).unwrap(),
                open
            ),
            State::Tools
        );
        assert_eq!(
            fold(
                State::Verify,
                block(list.check_output(&base, "answer")).unwrap(),
                vec![]
            ),
            State::Closing
        );
    }

    #[test]
    fn primary_hooks_run_before_fallbacks_and_clear_fallbacks_drops_only_fallbacks() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut list = HookList::new();
        list.push_fallback("fb", named("fb", &seen, true, true));
        list.push("primary", named("primary", &seen, false, true));
        let state = RunState::new(crate::RunId::new("r"));
        let call = ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
            invalid: None,
        };

        let event = block(list.before_tool(&state, &call, None)).unwrap();
        assert!(matches!(event, Event::ToolGated { by: Some(h), .. } if h == "primary"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["primary", "fb"]);

        seen.lock().unwrap().clear();
        let event = block(list.context(&state, &[])).unwrap();
        assert!(matches!(event, Event::HistoryEdited { hook, .. } if hook == "fb"));
        assert_eq!(seen.lock().unwrap().as_slice(), ["primary", "fb"]);

        let mut request = Request {
            model: String::new(),
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            temperature: None,
            response_format: None,
        };
        block(list.before_model(&state, &mut request));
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
            failed: false,
        };
        block(list.after_model(&state, &mut reply));
        assert_eq!(reply.content, "primaryfb");

        let mut outcome = ToolOutcome::Ok {
            content: String::new(),
            meta: None,
        };
        block(list.after_tool(&state, &call, &mut outcome));
        assert_eq!(
            outcome,
            ToolOutcome::Ok {
                content: "primaryfb".into(),
                meta: None,
            }
        );

        list.clear_fallbacks();
        assert!(block(list.context(&state, &[])).is_none());
        assert!(block(list.before_tool(&state, &call, None)).is_some());

        seen.lock().unwrap().clear();
        let wait = Wait::Approval {
            id: crate::WaitId::new("approve-c1"),
            call: call.id.clone(),
        };
        let mut granted_state = state.clone();
        granted_state.calls = vec![CallState {
            arguments: None,
            call: call.clone(),
            decision: Some(Decision::Allow),
            tags: Vec::new(),
            resolved: vec![crate::ResolvedWait {
                wait: wait.clone(),
                signal: crate::Signal::approved(None),
            }],
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        }];
        let mut granted = HookList::new();
        granted.push(
            "await",
            Named {
                gate: Some(Gate::await_wait(wait)),
                ..named("await", &seen, false, false)
            },
        );
        granted.push(
            "deny",
            Named {
                gate: Some(Gate::deny("schema")),
                ..named("deny", &seen, false, false)
            },
        );
        let event = block(granted.before_tool(&granted_state, &call, None)).unwrap();
        assert!(matches!(
            event,
            Event::ToolGated {
                by: Some(h),
                decision: Decision::Deny { .. },
                ..
            } if h == "deny"
        ));
    }
}
