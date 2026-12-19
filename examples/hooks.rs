//! Primary hooks run ahead of `default_hooks` fallbacks.
//!
//! `default_hooks` installs `DefaultRecover` and `AllowRegistered` in the fallback tier.
//! Caller hooks pushed with `with_hook` always run first, and the first `Some` decision wins.
//! `before_model` rewrites the journaled request.
//! `DenyTainted` blocks tools after untrusted output, and `check_output` records the verdict.
//!
//! Run `cargo run --no-default-features --features policies --example hooks`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CallId, Decision, DenyTainted, Effect, Event, Gate, HookFuture, Hooks, IdemKey, Journal,
    MemJournal, Outcome, Request, RevealPaths, Risk, Role, RunState, Seq, Tool, ToolCall,
    ToolError, ToolRegistry, Verdict, default_hooks, hook_ready, tool::ToolSpec,
};

fn main() {
    let shell_hits = Arc::new(AtomicUsize::new(0));
    let fetch_hits = Arc::new(AtomicUsize::new(0));
    let write_hits = Arc::new(AtomicUsize::new(0));
    let read_hits = Arc::new(AtomicUsize::new(0));
    let shadowed_called = Arc::new(AtomicBool::new(false));

    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(StubTool::new(
            "shell",
            Risk::Dangerous,
            Effect::Once,
            false,
            shell_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "fetch",
            Risk::Read,
            Effect::Read,
            true,
            fetch_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "write",
            Risk::Write,
            Effect::Once,
            false,
            write_hits.clone(),
        )))
        .unwrap();
    tools
        .add(Box::new(StubTool::new(
            "read",
            Risk::Read,
            Effect::Read,
            false,
            read_hits.clone(),
        )))
        .unwrap();

    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![
            support::tool_call("c1", "shell", serde_json::json!({})),
            support::tool_call("c2", "fetch", serde_json::json!({})),
            support::tool_call("c3", "write", serde_json::json!({})),
            support::tool_call("c4", "read", serde_json::json!({})),
            support::reply("clear"),
        ]),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hooks(default_hooks())
    .with_hook("deny", Deny)
    .with_hook("shadowed", Shadowed(shadowed_called.clone()))
    .with_hook(
        "deny_tainted",
        DenyTainted::tools(["write"]).with_reason("write blocked after taint"),
    );

    let input = support::input("hooks", "hi");
    let Outcome::Done(done) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    for rec in &log {
        match &rec.event {
            Event::ModelStarted { request, .. } => println!("model {}", request.model),
            Event::ToolGated {
                call, decision, by, ..
            } => println!(
                "gate {call} {decision:?} by {}",
                by.as_deref().unwrap_or("-")
            ),
            Event::OutputChecked { verdict, hook } => {
                println!("output {verdict:?} by {}", hook.as_deref().unwrap_or("-"))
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
        "calls shell={} fetch={} write={} read={}",
        shell_hits.load(Ordering::Relaxed),
        fetch_hits.load(Ordering::Relaxed),
        write_hits.load(Ordering::Relaxed),
        read_hits.load(Ordering::Relaxed),
    );
    println!("tainted {} answer {}", done.tainted, answer.content);

    assert_eq!(shell_hits.load(Ordering::Relaxed), 0);
    assert_eq!(fetch_hits.load(Ordering::Relaxed), 1);
    assert_eq!(write_hits.load(Ordering::Relaxed), 0);
    assert_eq!(read_hits.load(Ordering::Relaxed), 1);
    assert!(!shadowed_called.load(Ordering::Relaxed));
    assert!(done.tainted);
    assert_eq!(answer.content, "clear");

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
            ..
        } if call.as_str() == "c1" && reason == "shell is closed" && name == "deny"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Allow,
            by: Some(name),
            ..
        } if call.as_str() == "c2" && name == "allow_registered"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Deny { reason },
            by: Some(name),
            ..
        } if call.as_str() == "c3" && reason == "write blocked after taint" && name == "deny_tainted"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Allow,
            by: Some(name),
            ..
        } if call.as_str() == "c4" && name == "allow_registered"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::OutputChecked {
            verdict: Verdict::Accept,
            hook: Some(name),
        } if name == "deny"
    )));
}

struct Deny;

impl Hooks for Deny {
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
        hook_ready((call.name == "shell").then(|| Gate::deny("shell is closed")))
    }

    fn check_output<'a>(&'a self, _: &'a RunState, _: &'a str) -> HookFuture<'a, Option<Verdict>> {
        hook_ready(Some(Verdict::Accept))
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
        hits: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            spec: ToolSpec {
                name: name.into(),
                description: format!("Run {name}."),
                parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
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
        _args: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, ToolError>> + Send + 'a>>
    {
        self.hits.fetch_add(1, Ordering::Relaxed);
        let name = self.spec.name.clone();
        Box::pin(std::future::ready(Ok(format!("{name} ok"))))
    }
}
