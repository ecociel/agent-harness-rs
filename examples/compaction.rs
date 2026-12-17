//! A long history is replaced by one journaled summary.
//!
//! The pin's `compact_tokens` turns compaction on. The runner asks a `Compactor` and records a `HistoryEdit`. Recent messages stay. An attachment is not stored as bytes. The summary request names its media type and reference.
//!
//! Run `cargo run --example compaction`.

#[path = "support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use ecociel_agent_harness::{
    Compactor, HookList, Input, ModelError, Outcome, Part, PartKind, Request, Response, Role,
    RunId, RunInput, ToolRegistry,
};

fn main() {
    let saw = Arc::new(Mutex::new(String::new()));
    let mut pin = support::pin();
    pin.compact_tokens = Some(1);
    let input = Input {
        run: RunId::new("compact"),
        input: RunInput {
            messages: history(),
        },
        pin,
    };
    let mut agent = support::agent(
        support::Queue::new(vec![support::reply("done")]),
        ToolRegistry::new(),
        HookList::new(),
    );
    agent.compactor = Box::new(Summarize(saw.clone()));
    let Outcome::Done(done) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };
    let transcript = saw.lock().unwrap().clone();
    let summary = done.history[0].content.as_str();
    println!(
        "attachment {}",
        transcript.contains("[document application/pdf doc:1]")
    );
    println!("history {}", done.history.len());
    println!("{summary}");
    let body = done
        .history
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(transcript.contains("[document application/pdf doc:1]"));
    assert!(summary.starts_with("[Summary of the earlier conversation]\n"));
    assert!(!body.contains("note 0"));
    assert!(body.contains("note 9"));
    assert_eq!(
        done.stop,
        Some(ecociel_agent_harness::StopReason::Completed)
    );
}

fn history() -> Vec<ecociel_agent_harness::Message> {
    let mut messages: Vec<_> = (0..10)
        .map(|i| support::message(Role::User, &format!("note {i} {}", "x".repeat(24))))
        .collect();
    messages[0].parts.push(Part {
        kind: PartKind::Document,
        media_type: "application/pdf".into(),
        name: Some("note.pdf".into()),
        reference: Some("doc:1".into()),
        text: None,
        bytes: Vec::new(),
    });
    messages
}

struct Summarize(Arc<Mutex<String>>);

impl Compactor for Summarize {
    fn summarize<'a>(
        &'a self,
        req: Request,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Response, ModelError>> + Send + 'a>,
    > {
        *self.0.lock().unwrap() = req
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Box::pin(std::future::ready(Ok(Response {
            text: "pdf note and later questions".into(),
            tool_calls: Vec::new(),
            finish: ecociel_agent_harness::FinishReason::Stop,
            usage: support::tokens(4, 1),
            opaque: None,
            source: None,
        })))
    }
}
