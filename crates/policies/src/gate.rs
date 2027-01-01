//! Opt-in tool gating hooks and default policy hook list.

use std::collections::BTreeSet;

use ecociel_agent_core::tool::ToolSpec;
use ecociel_agent_core::{
    Gate, HookFuture, HookList, Hooks, Risk, RunState, ToolCall, Wait, WaitId, hook_ready,
};

use crate::{DefaultRecover, ValidateOutputSchema, ValidateToolArgs};

#[derive(Clone, Debug)]
enum ToolMatcher {
    All,
    Tools(BTreeSet<String>),
    RiskAtLeast(Risk),
}

impl ToolMatcher {
    fn tools<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Tools(names.into_iter().map(Into::into).collect())
    }

    fn matches(&self, call: &ToolCall, spec: Option<&ToolSpec>) -> bool {
        match self {
            Self::All => true,
            Self::Tools(names) => names.contains(&call.name),
            Self::RiskAtLeast(min) => spec.is_some_and(|s| s.risk >= *min),
        }
    }
}

/// Allows every tool call that the runner knows about.
///
/// The runner still denies a name its tool source does not resolve, before
/// applying `Allow`.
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
///
/// An untrusted tool's text taints the run, also when a person enters it with
/// `Signal::value` for a call lost in a crash. Other text a person enters
/// counts as trusted.
#[derive(Clone, Debug)]
pub struct DenyTainted {
    matcher: ToolMatcher,
    reason: String,
}

impl DenyTainted {
    pub fn all() -> Self {
        Self {
            matcher: ToolMatcher::All,
            reason: "tainted run".into(),
        }
    }

    pub fn tools<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            matcher: ToolMatcher::tools(names),
            reason: "tainted run".into(),
        }
    }

    pub fn risk_at_least(min_risk: Risk) -> Self {
        Self {
            matcher: ToolMatcher::RiskAtLeast(min_risk),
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
        spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if !state.tainted || !self.matcher.matches(call, spec) {
            return hook_ready(None);
        }
        hook_ready(Some(
            Gate::deny(self.reason.clone()).with_tag("policy", "deny_tainted"),
        ))
    }
}

/// Parks matching tool calls on an explicit approval wait before execution.
///
/// The wait id is `approve-{turn}-{call id}`. A provider may reuse a call id
/// in a later turn, and the turn keeps a late signal for the earlier call from
/// approving the later one.
#[derive(Clone, Debug)]
pub struct RequireApproval {
    matcher: ToolMatcher,
}

impl RequireApproval {
    pub fn all() -> Self {
        Self {
            matcher: ToolMatcher::All,
        }
    }

    pub fn tools<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            matcher: ToolMatcher::tools(names),
        }
    }

    pub fn risk_at_least(min_risk: Risk) -> Self {
        Self {
            matcher: ToolMatcher::RiskAtLeast(min_risk),
        }
    }
}

impl Hooks for RequireApproval {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(self.matcher.matches(call, spec).then(|| {
            Gate::await_wait(Wait::Approval {
                id: WaitId::new(format!("approve-{}-{}", state.turn, call.id)),
                call: call.id.clone(),
            })
            .with_tag("policy", "require_approval")
        }))
    }
}

/// Default policy hook set installed in the fallback tier so caller hooks pushed
/// with [`HookList::push`] always run first.
pub fn default_hooks() -> HookList {
    let mut hooks = HookList::new();
    hooks.push_fallback("default_recover", DefaultRecover::new());
    hooks.push_fallback("validate_tool_args", ValidateToolArgs);
    hooks.push_fallback("validate_output_schema", ValidateOutputSchema);
    hooks.push_fallback("allow_registered", AllowRegistered);
    hooks
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use ecociel_agent_core::{
        CallId, Decision, Effect, ErrorClass, Event, ModelError, Recovery, RevealPaths, RunId, Tag,
        Usage,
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
            invalid: None,
        }
    }

    fn spec(name: &str, risk: Risk) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: name.into(),
            parameters: None,
            risk,
            effect: Effect::Read,
            reveal: RevealPaths::default(),
            untrusted: false,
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
        let risky = DenyTainted::risk_at_least(Risk::Write);

        let read_spec = spec("read", Risk::Read);
        let write_spec = spec("write", Risk::Write);
        let danger_spec = spec("shell", Risk::Dangerous);

        assert_eq!(ready(all.before_tool(&state, &call("shell"), None)), None);
        assert_eq!(ready(shell.before_tool(&state, &call("shell"), None)), None);
        assert_eq!(
            ready(risky.before_tool(&state, &call("write"), Some(&write_spec))),
            None
        );

        state.tainted = true;
        assert_eq!(
            ready(all.before_tool(&state, &call("read"), None)),
            Some(Gate::deny("tainted run").with_tag("policy", "deny_tainted"))
        );
        assert_eq!(
            ready(shell.before_tool(&state, &call("shell"), None)),
            Some(Gate::deny("blocked after taint").with_tag("policy", "deny_tainted"))
        );
        assert_eq!(ready(shell.before_tool(&state, &call("read"), None)), None);
        assert_eq!(
            ready(risky.before_tool(&state, &call("read"), Some(&read_spec))),
            None
        );
        assert_eq!(ready(risky.before_tool(&state, &call("write"), None)), None);
        assert_eq!(
            ready(risky.before_tool(&state, &call("write"), Some(&write_spec))),
            Some(Gate::deny("tainted run").with_tag("policy", "deny_tainted"))
        );
        assert_eq!(
            ready(risky.before_tool(&state, &call("shell"), Some(&danger_spec))),
            Some(Gate::deny("tainted run").with_tag("policy", "deny_tainted"))
        );
    }

    #[test]
    fn require_approval_matches_by_all_tools_or_risk_and_tags_event() {
        let state = RunState::new(RunId::new("r1"));
        let read_spec = spec("read", Risk::Read);
        let write_spec = spec("write", Risk::Write);
        let danger_spec = spec("shell", Risk::Dangerous);

        let want_gate = Gate::await_wait(Wait::Approval {
            id: WaitId::new("approve-0-c1"),
            call: CallId::new("c1"),
        })
        .with_tag("policy", "require_approval");

        let by_risk = RequireApproval::risk_at_least(Risk::Write);
        assert_eq!(
            ready(by_risk.before_tool(&state, &call("read"), Some(&read_spec))),
            None
        );
        assert_eq!(
            ready(by_risk.before_tool(&state, &call("write"), None)),
            None
        );
        assert_eq!(
            ready(by_risk.before_tool(&state, &call("write"), Some(&write_spec))),
            Some(want_gate.clone())
        );
        assert_eq!(
            ready(by_risk.before_tool(&state, &call("shell"), Some(&danger_spec))),
            Some(want_gate.clone())
        );

        let by_name = RequireApproval::tools(["write"]);
        assert_eq!(
            ready(by_name.before_tool(&state, &call("read"), Some(&read_spec))),
            None
        );
        assert_eq!(
            ready(by_name.before_tool(&state, &call("write"), Some(&write_spec))),
            Some(want_gate.clone())
        );

        assert_eq!(
            ready(RequireApproval::all().before_tool(&state, &call("read"), None)),
            Some(want_gate)
        );

        let mut hooks = default_hooks();
        hooks.push(
            "require_approval",
            RequireApproval::risk_at_least(Risk::Write),
        );
        let event = ready(hooks.before_tool(&state, &call("write"), Some(&write_spec))).unwrap();
        assert!(matches!(
            event,
            Event::ToolGated {
                decision: Decision::Await {
                    wait: Wait::Approval { ref id, ref call }
                },
                by: Some(ref name),
                ref tags,
                ..
            } if id.as_str() == "approve-0-c1"
                && call.as_str() == "c1"
                && name == "require_approval"
                && tags == &[Tag {
                    key: "policy".into(),
                    value: "require_approval".into(),
                }]
        ));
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
                ref tags,
                ..
            } if name == "deny_tainted"
                && tags == &[Tag {
                    key: "policy".into(),
                    value: "deny_tainted".into(),
                }]
        ));

        let bad_spec = ToolSpec {
            parameters: Some(serde_json::json!({
                "type": "object",
                "required": ["q"],
                "properties": {"q": {"type": "string"}}
            })),
            ..spec("read", Risk::Read)
        };
        let invalid = ready(hooks.before_tool(&state, &call("read"), Some(&bad_spec))).unwrap();
        assert!(matches!(
            invalid,
            Event::ToolGated {
                decision: Decision::Deny { .. },
                by: Some(ref name),
                ref tags,
                ..
            } if name == "validate_tool_args"
                && tags == &[Tag {
                    key: "policy".into(),
                    value: "tool_schema".into(),
                }]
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

        let mut approval = default_hooks();
        approval.push(
            "require_approval",
            RequireApproval::risk_at_least(Risk::Write),
        );
        let write_spec = spec("write", Risk::Write);
        let write_bad = ToolSpec {
            parameters: Some(serde_json::json!({
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}}
            })),
            ..write_spec.clone()
        };
        let over_await =
            ready(approval.before_tool(&state, &call("write"), Some(&write_bad))).unwrap();
        assert!(matches!(
            over_await,
            Event::ToolGated {
                decision: Decision::Deny { .. },
                by: Some(ref name),
                ..
            } if name == "validate_tool_args"
        ));
        let await_ok =
            ready(approval.before_tool(&state, &call("write"), Some(&write_spec))).unwrap();
        assert!(matches!(
            await_ok,
            Event::ToolGated {
                decision: Decision::Await { .. },
                by: Some(ref name),
                ..
            } if name == "require_approval"
        ));
    }
}
