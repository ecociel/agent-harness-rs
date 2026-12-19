//! Opt-in policy hooks and default presets.

use std::collections::BTreeSet;

use crate::{
    Agent, Decision, DefaultRecover, HookList, Hooks, NoopWaker, Rules, RunState, ToolCall,
};

/// Allows every tool call that the runner knows about.
///
/// The runner still rejects unregistered tool names before applying `Allow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllowRegistered;

impl Hooks for AllowRegistered {
    fn before_tool(&self, _state: &RunState, _call: &ToolCall) -> Option<Decision> {
        Some(Decision::Allow)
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
    fn before_tool(&self, state: &RunState, call: &ToolCall) -> Option<Decision> {
        if !state.tainted {
            return None;
        }
        let matches = self
            .tools
            .as_ref()
            .is_none_or(|tools| tools.contains(&call.name));
        matches.then(|| Decision::Deny {
            reason: self.reason.clone(),
        })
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

/// Builds an [`Agent`] with [`default_hooks`] and universal [`Rules`] redaction.
pub fn default_agent<J, M, C>(journal: J, model: M, clock: C) -> Agent<J, M, C, NoopWaker, Rules> {
    Agent::new(journal, model, clock)
        .with_hooks(default_hooks())
        .with_guard(Rules::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CallId, ErrorClass, Event, ModelError, Recovery, RunId, Usage};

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
            AllowRegistered.before_tool(&state, &call("grep")),
            Some(Decision::Allow)
        );
    }

    #[test]
    fn deny_tainted_denies_only_when_tainted_and_matching() {
        let mut state = RunState::new(RunId::new("r1"));
        let all = DenyTainted::all();
        let shell = DenyTainted::tools(["shell"]).with_reason("blocked after taint");

        assert_eq!(all.before_tool(&state, &call("shell")), None);
        assert_eq!(shell.before_tool(&state, &call("shell")), None);

        state.tainted = true;
        assert_eq!(
            all.before_tool(&state, &call("read")),
            Some(Decision::Deny {
                reason: "tainted run".into()
            })
        );
        assert_eq!(
            shell.before_tool(&state, &call("shell")),
            Some(Decision::Deny {
                reason: "blocked after taint".into()
            })
        );
        assert_eq!(shell.before_tool(&state, &call("read")), None);
    }

    #[test]
    fn default_hooks_installs_fallbacks_behind_user_hooks() {
        let mut hooks = default_hooks();
        let mut state = RunState::new(RunId::new("r1"));
        state.tainted = true;
        hooks.push("deny_tainted", DenyTainted::tools(["shell"]));

        let shell = hooks.before_tool(&state, &call("shell")).unwrap();
        assert!(matches!(
            shell,
            Event::ToolGated {
                decision: Decision::Deny { .. },
                by: Some(ref name),
                ..
            } if name == "deny_tainted"
        ));

        let read = hooks.before_tool(&state, &call("read")).unwrap();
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
        let recover = hooks.recover(&state, &err).unwrap();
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
