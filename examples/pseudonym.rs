//! Stable PII tokens, vault reveal, and per-tool `RevealPaths`.
//!
//! `Pseudonymizer` stores matched PII in a `Vault` and emits deterministic `⟦class:hmac⟧` tokens per `TenantKey`.
//! Credentials stay redacted and cannot be revealed.
//! Declaring `RevealPaths` on a tool reveals only those JSON pointers to the tool while the journal keeps only tokens.
//!
//! Run `cargo run --no-default-features --features redact --example pseudonym`.

#[path = "support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use ecociel_agent_harness::{
    Agent, CallId, CancelToken, Effect, Event, Gate, HookFuture, Hooks, IdemKey, Journal,
    MemJournal, MemVault, Outcome, Pseudonymizer, Recorded, RevealPaths, Risk, RunState, Seq,
    TenantKey, Token, Tool, ToolCall, ToolError, ToolRegistry, Vault, hook_ready, reveal_text,
    tool::ToolSpec,
};
use serde_json::Value;

fn main() {
    let guard = Pseudonymizer::new(MemVault::new(), TenantKey::new([7; 32]));
    let mail = support::poll(guard.pseudonymize("ada@b.ch")).unwrap().text;
    let variant = support::poll(guard.pseudonymize("Ada@B.ch")).unwrap().text;
    assert_eq!(mail, variant);
    let stored = support::poll(guard.vault().get(&Token::new(&mail)))
        .unwrap()
        .unwrap();
    assert_eq!(stored, "Ada@B.ch");

    let mixed = support::poll(guard.pseudonymize("ada@b.ch and sk-1234567890abcdef"))
        .unwrap()
        .text;
    println!("token {mixed}");
    let restored = support::poll(reveal_text(&mixed, guard.vault())).unwrap();
    println!("revealed {restored}");
    assert_eq!(restored, "ada@b.ch and [redacted:api_key]");
    assert!(!mixed.contains("ada@"));
    assert!(!mixed.contains("sk-"));

    let seen_args = Arc::new(Mutex::new(Value::Null));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(SendMail::new(seen_args.clone())))
        .unwrap();

    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![
            support::tool_call(
                "c1",
                "send_mail",
                serde_json::json!({"email": "ada@b.ch", "note": "cc ada@b.ch"}),
            ),
            support::reply("done"),
        ]),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("allow_mail", AllowMail)
    .with_guard(Pseudonymizer::new(MemVault::new(), TenantKey::new([7; 32])));

    let input = support::input("pseudo", "mail ada@b.ch");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };

    let received = seen_args.lock().unwrap().clone();
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let journal_json: String = log
        .iter()
        .map(|rec| serde_json::to_string(&rec.event).unwrap())
        .collect();
    let started_text = started(&log).to_owned();
    let clear = support::poll(reveal_text(&started_text, agent.guard().vault())).unwrap();

    println!("tool_args {received}");
    println!("journal {started_text}");
    println!("journal_revealed {clear}");

    assert_eq!(received["email"], "ada@b.ch");
    assert!(received["note"].as_str().unwrap().starts_with("cc ⟦email:"));
    assert!(journal_json.contains("⟦email:"));
    assert!(!journal_json.contains("ada@b.ch"));
    assert_eq!(clear, "mail ada@b.ch");
}

fn started(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}

struct AllowMail;

impl Hooks for AllowMail {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "send_mail").then(Gate::allow))
    }
}

struct SendMail {
    spec: ToolSpec,
    seen: Arc<Mutex<Value>>,
}

impl SendMail {
    fn new(seen: Arc<Mutex<Value>>) -> Self {
        Self {
            spec: ToolSpec {
                name: "send_mail".into(),
                description: "Send mail to a revealed recipient.".into(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "email": { "type": "string" },
                        "note": { "type": "string" }
                    }
                })),
                risk: Risk::Write,
                effect: Effect::Once,
                reveal: RevealPaths::new(["/email"]),
                untrusted: false,
            },
            seen,
        }
    }
}

impl Tool for SendMail {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _call: &'a CallId,
        _key: &'a IdemKey,
        args: &'a Value,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, ToolError>> + Send + 'a>>
    {
        *self.seen.lock().unwrap() = args.clone();
        let recipient = args["email"].as_str().unwrap_or("").to_owned();
        Box::pin(std::future::ready(Ok(format!("sent to {recipient}"))))
    }
}
