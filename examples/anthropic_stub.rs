//! The `ecociel-agent-anthropic` provider over a stub transport.
//!
//! `Anthropic` implements `ModelProvider` and delegates HTTP calls to a host-supplied `Transport`.
//! This program opens no socket, classifies an HTTP 401 into `ErrorClass::Auth`, and runs a turn through the bare core runner.
//! The API key never enters the journal.
//!
//! Run `cargo run --no-default-features --features anthropic --example anthropic_stub`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::anthropic::{Anthropic, RawReply, Transport, classify};
use ecociel_agent_harness::{CancelToken, ErrorClass, HookList, ModelError, Outcome, ToolRegistry};

fn main() {
    let denied = classify(
        401,
        None,
        &serde_json::json!({"error": {"message": "bad key"}}),
    );
    println!("status 401 {}", denied.class);
    assert_eq!(denied.class, ErrorClass::Auth);

    let mut input = support::input("anthropic", "hi");
    input.pin.model = "claude-sonnet-4-5".into();
    let mut agent = support::bare_agent(
        Anthropic::new("sk-test", Stub),
        ToolRegistry::new(),
        HookList::new(),
    );
    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let reply = done.history.last().unwrap();
    println!("reply {}", reply.content);
    println!("usage {}", done.usage.total());
    println!("state {}", done.state.as_str());
    assert_eq!(reply.content, "hello");
    assert_eq!(done.usage.total(), 4);
}

struct Stub;

impl Transport for Stub {
    fn post_messages(
        &self,
        api_key: &str,
        body: serde_json::Value,
    ) -> impl std::future::Future<Output = Result<RawReply, ModelError>> + Send {
        assert_eq!(api_key, "sk-test");
        assert_eq!(body["model"], "claude-sonnet-4-5");
        std::future::ready(Ok(RawReply {
            status: 200,
            retry_after: None,
            body: serde_json::json!({
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 1}
            }),
        }))
    }
}
