//! Primary hooks, schema validation, approval gates, and async output verification.
//!
//! `default_hooks` installs `DefaultRecover`, `ValidateToolArgs`, `ValidateOutputSchema`,
//! and `AllowRegistered` in the fallback tier.
//! Primary hooks added with `with_hook` run before fallbacks. `before_tool` and
//! `check_output` merge every `Some` by precedence (Halt > Deny > ungranted Await >
//! Allow or granted Await; Block > Revise > Accept), so a later validator can still
//! beat an earlier Allow. Other decision hooks keep first-`Some`.
//! `Gate::with_tag` attaches audit tags persisted on `Event::ToolGated`.
//! `RequireApproval::risk_at_least` and `DenyTainted::risk_at_least` match tools by `spec.risk`.
//! `ValidateToolArgs` rejects malformed arguments with a `policy=tool_schema` tag so the model retries.
//! `ValidateOutputSchema` repairs invalid JSON against `Pin.response_format`, and an async verifier
//! yields `Poll::Pending` on a parking executor before accepting the final answer.
//!
//! Run `cargo run --no-default-features --features policies --example hooks`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CallId, CancelToken, Decision, DenyTainted, Effect, Event, Gate, HookFuture, Hooks,
    IdemKey, Journal, MemJournal, Outcome, Request, RequireApproval, ResponseFormat, RevealPaths,
    Risk, Role, RunState, Seq, Signal, State, Tag, Tool, ToolCall, ToolError, ToolRegistry,
    Verdict, Wait, default_hooks, hook_ready, tool::ToolSpec,
};
use serde_json::{Value, json};

fn main() {
    let shell_hits = Arc::new(AtomicUsize::new(0));
    let lookup_hits = Arc::new(AtomicUsize::new(0));
    let deploy_hits = Arc::new(AtomicUsize::new(0));
    let fetch_hits = Arc::new(AtomicUsize::new(0));
    let shadowed_called = Arc::new(AtomicBool::new(false));
    let async_checks = Arc::new(AtomicUsize::new(0));

    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(StubTool::new(
            "shell",
            Risk::Dangerous,
            Effect::Once,
            false,
            None,
            shell_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "lookup",
            Risk::Read,
            Effect::Read,
            false,
            Some(json!({
                "type": "object",
                "required": ["account"],
                "properties": { "account": { "type": "string" } },
                "additionalProperties": false
            })),
            lookup_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "deploy",
            Risk::Write,
            Effect::Once,
            false,
            Some(json!({
                "type": "object",
                "required": ["target"],
                "properties": { "target": { "type": "string" } },
                "additionalProperties": false
            })),
            deploy_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "fetch",
            Risk::Read,
            Effect::Read,
            true,
            Some(json!({"type": "object", "properties": {}})),
            fetch_hits.clone(),
        )))
        .unwrap();

    let model = support::Script::new(
        vec![
            support::tool_call("c1", "shell", json!({})),
            support::tool_call("c2", "lookup", json!({"account": 42})),
            support::tool_call("c3", "lookup", json!({"account": "acct-1"})),
            support::tool_call("c4", "deploy", json!({"target": "staging"})),
            support::tool_call("c5", "fetch", json!({})),
            support::tool_call("c6", "deploy", json!({"target": "prod"})),
            support::reply(r#"{"status":"ok","approved":"yes"}"#),
            support::reply(r#"{"status":"ok","approved":true}"#),
        ]
        .into_iter()
        .map(Ok)
        .collect(),
    );

    let mut agent = Agent::new(MemJournal::new(), model, support::Fixed)
        .with_tools(tools)
        .with_hooks(default_hooks())
        .with_hook("deny_shell", DenyShell)
        .with_hook("shadowed", Shadowed(shadowed_called.clone()))
        .with_hook(
            "deny_tainted",
            DenyTainted::risk_at_least(Risk::Write).with_reason("write blocked after taint"),
        )
        .with_hook(
            "require_approval",
            RequireApproval::risk_at_least(Risk::Write),
        )
        .with_fallback_hook("async_verifier", AsyncVerifier(async_checks.clone()));

    let mut input = support::input("hooks", "audit account and deploy");
    input.pin.max_turns = 10;
    input.pin.max_repairs = 2;
    input.pin.response_format = Some(ResponseFormat {
        name: "audit_report".into(),
        schema: json!({
            "type": "object",
            "required": ["status", "approved"],
            "properties": {
                "status": { "type": "string" },
                "approved": { "type": "boolean" }
            },
            "additionalProperties": false
        }),
    });

    let Outcome::Parked(parked) =
        support::block_on(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not park for deploy approval");
    };
    assert_eq!(parked.state, State::Suspended);
    assert!(matches!(
        &parked.waits[0],
        Wait::Approval { id, call } if id.as_str() == "approve-c4" && call.as_str() == "c4"
    ));

    let done = support::block_on(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::approved(Some("ops".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    for rec in &log {
        match &rec.event {
            Event::ModelStarted { turn, request, .. } => {
                println!("model turn={turn} {}", request.model);
            }
            Event::ToolGated {
                call,
                decision,
                by,
                tags,
            } => println!(
                "gate {call} {decision:?} by {} tags={tags:?}",
                by.as_deref().unwrap_or("-")
            ),
            Event::OutputChecked { verdict, hook } => {
                println!("output {verdict:?} by {}", hook.as_deref().unwrap_or("-"));
            }
            _ => {}
        }
    }

    let answer = done
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .unwrap();
    println!(
        "calls shell={} lookup={} deploy={} fetch={} async_checks={} tainted={} answer={}",
        shell_hits.load(Ordering::Relaxed),
        lookup_hits.load(Ordering::Relaxed),
        deploy_hits.load(Ordering::Relaxed),
        fetch_hits.load(Ordering::Relaxed),
        async_checks.load(Ordering::Relaxed),
        done.tainted,
        answer.content
    );

    assert_eq!(done.state, State::Done);
    assert_eq!(shell_hits.load(Ordering::Relaxed), 0);
    assert_eq!(lookup_hits.load(Ordering::Relaxed), 1);
    assert_eq!(deploy_hits.load(Ordering::Relaxed), 1);
    assert_eq!(fetch_hits.load(Ordering::Relaxed), 1);
    assert_eq!(async_checks.load(Ordering::Relaxed), 2);
    assert!(shadowed_called.load(Ordering::Relaxed));
    assert!(done.tainted);
    assert_eq!(done.repairs, 1);
    assert_eq!(answer.content, r#"{"status":"ok","approved":true}"#);

    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelStarted { request, .. } if request.model == "demo+hook"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Deny { reason },
            by: Some(name),
            tags,
        } if call.as_str() == "c1"
            && reason == "shell is closed"
            && name == "deny_shell"
            && tags == &[
                Tag { key: "policy".into(), value: "deny_shell".into() },
                Tag { key: "severity".into(), value: "high".into() },
            ]
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Deny { reason },
            by: Some(name),
            tags,
        } if call.as_str() == "c2"
            && reason == "invalid arguments for lookup: expected string at $.account, got integer"
            && name == "validate_tool_args"
            && tags == &[Tag { key: "policy".into(), value: "tool_schema".into() }]
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Allow,
            by: Some(name),
            ..
        } if call.as_str() == "c3" && name == "allow_registered"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Await { wait: Wait::Approval { .. } },
            by: Some(name),
            tags,
        } if call.as_str() == "c4"
            && name == "require_approval"
            && tags == &[Tag { key: "policy".into(), value: "require_approval".into() }]
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Allow,
            by: Some(name),
            ..
        } if call.as_str() == "c5" && name == "allow_registered"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Deny { reason },
            by: Some(name),
            tags,
        } if call.as_str() == "c6"
            && reason == "write blocked after taint"
            && name == "deny_tainted"
            && tags == &[Tag { key: "policy".into(), value: "deny_tainted".into() }]
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::OutputChecked {
            verdict: Verdict::Revise { output },
            hook: Some(name),
        } if name == "validate_output_schema"
            && output == "output must match schema 'audit_report': expected boolean at $.approved, got string"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::OutputChecked {
            verdict: Verdict::Accept,
            hook: Some(name),
        } if name == "async_verifier"
    )));

    let requests = agent.model().requests();
    assert!(requests[2].messages.iter().any(|message| {
        message.role == Role::Tool
            && message.name.as_deref() == Some("lookup")
            && message.content
                == "denied: invalid arguments for lookup: expected string at $.account, got integer"
    }));
    assert!(requests.last().unwrap().messages.iter().any(|message| {
        message.role == Role::User
            && message.content
                == "output must match schema 'audit_report': expected boolean at $.approved, got string"
    }));
}

struct DenyShell;

impl Hooks for DenyShell {
    fn before_model<'a>(&'a self, _: &'a RunState, request: &'a mut Request) -> HookFuture<'a, ()> {
        request.model.push_str("+hook");
        hook_ready(())
    }

    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "shell").then(|| {
            Gate::deny("shell is closed")
                .with_tag("policy", "deny_shell")
                .with_tag("severity", "high")
        }))
    }
}

struct Shadowed(Arc<AtomicBool>);

impl Hooks for Shadowed {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if call.name == "shell" {
            self.0.store(true, Ordering::Relaxed);
            return hook_ready(Some(Gate::allow()));
        }
        hook_ready(None)
    }
}

struct AsyncVerifier(Arc<AtomicUsize>);

impl Hooks for AsyncVerifier {
    fn check_output<'a>(
        &'a self,
        _: &'a RunState,
        output: &'a str,
    ) -> HookFuture<'a, Option<Verdict>> {
        Box::pin(async move {
            support::yield_once().await;
            self.0.fetch_add(1, Ordering::Relaxed);
            let parsed: Value = serde_json::from_str(output).expect("schema hook validated JSON");
            if parsed.get("status").and_then(Value::as_str) == Some("ok") {
                Some(Verdict::Accept)
            } else {
                Some(Verdict::Block {
                    reason: "unexpected status".into(),
                })
            }
        })
    }
}

struct StubTool {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl StubTool {
    fn new(
        name: &str,
        risk: Risk,
        effect: Effect,
        untrusted: bool,
        parameters: Option<Value>,
        hits: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            spec: ToolSpec {
                name: name.into(),
                description: format!("Run {name}."),
                parameters,
                risk,
                effect,
                reveal: RevealPaths::default(),
                untrusted,
            },
            hits,
        }
    }
}

impl Tool for StubTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _call: &'a CallId,
        _key: &'a IdemKey,
        _args: &'a Value,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, ToolError>> + Send + 'a>>
    {
        self.hits.fetch_add(1, Ordering::Relaxed);
        let name = self.spec.name.clone();
        Box::pin(std::future::ready(Ok(format!("{name} ok"))))
    }
}
