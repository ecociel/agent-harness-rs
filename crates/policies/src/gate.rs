//! Opt-in tool gating hooks and default policy hook list.

use std::collections::BTreeSet;

use ecociel_agent_core::tool::ToolSpec;
use ecociel_agent_core::{Gate, HookFuture, HookList, Hooks, RunState, ToolCall, hook_ready};

use crate::DefaultRecover;

/// Allows every tool call that the runner knows about.
///
/// The runner still rejects unregistered tool names before applying `Allow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllowRegistered;

impl Hooks for AllowRegistered {
    fn before_tool<'a>(
        &'a self,
        _state: &'a RunState,
        _call: &'a ToolCall,
        _spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::allow()))
    }
}

/// Denies matching tool calls once `state.tainted` is set.
#[derive(Clone, Debug)]
pub struct DenyTainted {
    tools: Option<BTreeSet<String>>,
    reason: String,
}

impl DenyTainted {
    pub fn all() -> Self {
        Self {
            tools: None,
            reason: "tainted run".into(),
        }
    }

    pub fn tools<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tools: Some(names.into_iter().map(Into::into).collect()),
            reason: "tainted run".into(),
        }
    }

    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = reason.into();
        self
    }
}

impl Hooks for DenyTainted {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if !state.tainted {
            return hook_ready(None);
        }
        let matches = self
            .tools
            .as_ref()
            .is_none_or(|tools| tools.contains(&call.name));
        hook_ready(matches.then(|| Gate::deny(self.reason.clone())))
    }
}

/// Default policy hook set installed in the fallback tier so caller hooks pushed
/// with [`HookList::push`] always run first.
pub fn default_hooks() -> HookList {
    let mut hooks = HookList::new();
    hooks.push_fallback("default_recover", DefaultRecover::new());
    hooks.push_fallback("allow_registered", AllowRegistered);
    hooks
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use ecociel_agent_core::{
        CallId, Decision, ErrorClass, Event, ModelError, Recovery, RunId, Usage,
    };

    use super::*;

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("hook future stayed pending"),
        }
    }

    fn call(name: &str) -> ToolCall {
        ToolCall {
            id: CallId::new("c1"),
            name: name.into(),
            arguments: serde_json::json!({}),
        }
    }

    #[test]
    fn allow_registered_allows_any_call() {
        let state = RunState::new(RunId::new("r1"));
        assert_eq!(
            ready(AllowRegistered.before_tool(&state, &call("grep"), None)),
            Some(Gate::allow())
        );
    }

    #[test]
    fn deny_tainted_denies_only_when_tainted_and_matching() {
        let mut state = RunState::new(RunId::new("r1"));
        let all = DenyTainted::all();
        let shell = DenyTainted::tools(["shell"]).with_reason("blocked after taint");

        assert_eq!(ready(all.before_tool(&state, &call("shell"), None)), None);
        assert_eq!(ready(shell.before_tool(&state, &call("shell"), None)), None);

        state.tainted = true;
        assert_eq!(
            ready(all.before_tool(&state, &call("read"), None)),
            Some(Gate::deny("tainted run"))
        );
        assert_eq!(
            ready(shell.before_tool(&state, &call("shell"), None)),
            Some(Gate::deny("blocked after taint"))
        );
        assert_eq!(ready(shell.before_tool(&state, &call("read"), None)), None);
    }

    #[test]
    fn default_hooks_installs_fallbacks_behind_user_hooks() {
        let mut hooks = default_hooks();
        let mut state = RunState::new(RunId::new("r1"));
        state.tainted = true;
        hooks.push("deny_tainted", DenyTainted::tools(["shell"]));

        let shell = ready(hooks.before_tool(&state, &call("shell"), None)).unwrap();
        assert!(matches!(
            shell,
            Event::ToolGated {
                decision: Decision::Deny { .. },
                by: Some(ref name),
                ..
            } if name == "deny_tainted"
        ));

        let read = ready(hooks.before_tool(&state, &call("read"), None)).unwrap();
        assert!(matches!(
            read,
            Event::ToolGated {
                decision: Decision::Allow,
                by: Some(ref name),
                ..
            } if name == "allow_registered"
        ));

        let err = ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage::default(),
            message: "down".into(),
        };
        let recover = ready(hooks.recover(&state, &err)).unwrap();
        assert!(matches!(
            recover,
            Event::ModelFailed {
                recovery: Recovery::Retry { .. },
                hook: Some(ref name),
                ..
            } if name == "default_recover"
        ));
    }
}
