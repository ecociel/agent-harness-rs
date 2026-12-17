//! Hooks decide. The runner records the decision.
//!
//! The first hook that returns `Some` wins, and replay does not call the hook again. A deny leaves the tool unrun. `before_model` changes the request that gets journaled.
//!
//! Run `cargo run --example hooks`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ecociel_agent_harness::{
    CallId, Decision, Effect, Event, HookList, Hooks, IdemKey, Journal, Outcome, Request, Risk,
    Role, RunState, Seq, Tool, ToolCall, ToolError, ToolRegistry, Verdict, tool::ToolSpec,
};

fn main() {
    let hits = Arc::new(AtomicUsize::new(0));
    let later = Arc::new(AtomicBool::new(false));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Shell::new(hits.clone()))).unwrap();
    let mut hooks = HookList::new();
    hooks.push("deny", Deny);
    hooks.push("allow", Allow(later.clone()));
    let mut agent = support::agent(
        support::Queue::new(vec![
            support::tool_call("c1", "shell", serde_json::json!({})),
            support::reply("clear"),
        ]),
        tools,
        hooks,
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
                decision: Decision::Deny { reason },
                by,
                ..
            } => println!("gate deny {reason} by {}", by.as_deref().unwrap_or("-")),
            _ => {}
        }
    }
    let answer = done
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .unwrap();
    println!("calls {}", hits.load(Ordering::Relaxed));
    println!("second hook {}", later.load(Ordering::Relaxed));
    println!("answer {}", answer.content);
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(!later.load(Ordering::Relaxed));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { reason },
            by: Some(name),
            ..
        } if reason == "shell is closed" && name == "deny"
    )));
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
}

struct Deny;

impl Hooks for Deny {
    fn before_model(&self, _: &RunState, request: &mut Request) {
        request.model.push_str("+hook");
    }

    fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
        (call.name == "shell").then(|| Decision::Deny {
            reason: "shell is closed".into(),
        })
    }

    fn check_output(&self, _: &RunState, _: &str) -> Option<Verdict> {
        Some(Verdict::Accept)
    }
}

struct Allow(Arc<AtomicBool>);

impl Hooks for Allow {
    fn before_tool(&self, _: &RunState, _: &ToolCall) -> Option<Decision> {
        self.0.store(true, Ordering::Relaxed);
        Some(Decision::Allow)
    }
}

struct Shell {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl Shell {
    fn new(hits: Arc<AtomicUsize>) -> Self {
        Self {
            spec: ToolSpec {
                name: "shell".into(),
                description: "Run a shell command.".into(),
                parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
                risk: Risk::Dangerous,
                effect: Effect::Once,
                reveal: ecociel_agent_harness::RevealPaths::default(),
                untrusted: false,
            },
            hits,
        }
    }
}

impl Tool for Shell {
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
        Box::pin(std::future::ready(Ok("ran".into())))
    }
}
