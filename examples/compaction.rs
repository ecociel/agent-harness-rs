//! Proactive and reactive history compaction with `SlidingCompactor`.
//!
//! `SlidingCompactor` summarizes older messages into one journaled `HistoryEdit` and keeps the recent tail verbatim.
//! Attachments enter the summary transcript as media type and reference markers rather than raw bytes.
//! Pairing `SlidingCompactor` with `DefaultRecover` also compacts once when the model returns `ErrorClass::ContextLength`.
//!
//! Run `cargo run --no-default-features --features policies --example compaction`.

#[path = "support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use ecociel_agent_harness::{
    Agent, CancelToken, ErrorClass, Event, FinishReason, Input, Journal, MemJournal, Message,
    ModelContext, ModelError, ModelProvider, Outcome, Part, PartKind, Recovery, Request, Response,
    Role, RunId, RunInput, Seq, SlidingCompactor, StopReason, default_hooks,
};

fn main() {
    proactive_threshold_compaction();
    reactive_context_length_compaction();
}

fn proactive_threshold_compaction() {
    let saw = Arc::new(Mutex::new(String::new()));
    let mut pin = support::pin();
    pin.compact_tokens = Some(1);
    let input = Input {
        run: RunId::new("compact-proactive"),
        input: RunInput {
            messages: history_with_attachment(8),
        },
        pin,
    };
    let compactor = SlidingCompactor::new(Summarize(saw.clone()))
        .with_keep(3)
        .with_system_prompt("Summarize key facts briefly.")
        .with_summary_prefix("[Earlier summary]\n");

    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![support::reply("done")]),
        support::Fixed,
    )
    .with_hooks(default_hooks())
    .with_compactor(compactor);

    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("proactive run did not finish");
    };
    let transcript = saw.lock().unwrap().clone();
    let summary = done.history[0].content.as_str();
    println!(
        "proactive attachment={} history={}",
        transcript.contains("[document application/pdf doc:1]"),
        done.history.len()
    );
    println!("{summary}");

    let body = done
        .history
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(transcript.contains("Summarize key facts briefly."));
    assert!(transcript.contains("[document application/pdf doc:1]"));
    assert_eq!(summary, "[Earlier summary]\npdf note and later questions");
    assert!(!body.contains("note 0"));
    assert!(!body.contains("note 4"));
    assert!(body.contains("note 5"));
    assert!(body.contains("note 7"));
    assert_eq!(done.stop, Some(StopReason::Completed));
}

fn reactive_context_length_compaction() {
    let saw = Arc::new(Mutex::new(String::new()));
    let mut pin = support::pin();
    pin.compact_tokens = Some(u64::MAX);
    let input = Input {
        run: RunId::new("compact-reactive"),
        input: RunInput {
            messages: history_with_attachment(10),
        },
        pin,
    };
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::ContextLength,
                None,
                "prompt too long",
            )),
            Ok(support::reply("fits after compact")),
        ]),
        support::Fixed,
    )
    .with_hooks(default_hooks())
    .with_compactor(SlidingCompactor::new(Summarize(saw.clone())));

    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("reactive run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let requests = agent.model().requests();
    println!(
        "reactive requests={} first_len={} second_len={}",
        requests.len(),
        requests[0].messages.len(),
        requests[1].messages.len()
    );
    assert_eq!(done.stop, Some(StopReason::Completed));
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].messages.len(), 10);
    assert!(requests[1].messages.len() < requests[0].messages.len());
    assert!(
        requests[1].messages[0]
            .content
            .starts_with("[Summary of the earlier conversation]\n")
    );
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            class: ErrorClass::ContextLength,
            recovery: Recovery::Retry { .. },
            hook: Some(name),
            ..
        } if name == "default_recover"
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::HistoryEdited { hook, .. } if hook == "compact"
    )));
}

fn history_with_attachment(count: usize) -> Vec<Message> {
    let mut messages: Vec<_> = (0..count)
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

impl ModelProvider for Summarize {
    async fn complete(&self, _ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        *self.0.lock().unwrap() = req
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Response {
            text: "pdf note and later questions".into(),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: support::tokens(4, 1),
            opaque: None,
            source: None,
        })
    }
}
