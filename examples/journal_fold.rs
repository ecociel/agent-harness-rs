//! A journal written by hand and folded with no IO.
//!
//! `fold`, `fold_one`, `legal`, and `next` are pure functions in `ecociel-agent-core`.
//! The same log rebuilds the same state, and the same state picks the same next step.
//! A replay in `model` picks `lose_model` because no model result is recorded yet.
//! `ModelStarted` records only what the log before it does not hold, and
//! `requests` rebuilds the whole request from the log.
//!
//! Run `cargo run --no-default-features --example journal_fold`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    Epoch, Event, IdemKey, Journal, MemJournal, Recorded, Request, RequestRecord, Role, RunId,
    RunInput, SCHEMA_VERSION, Seq, Step, StopReason, Timestamp, Verdict, fold, fold_one, legal,
    next, requests,
};

fn main() {
    let journal = MemJournal::new();
    let run = RunId::new("fold");
    let events = log_events();
    let idem = IdemKey::new("fold-batch");
    let at = Timestamp::new(0);
    let seq = support::poll(journal.append(&run, Seq::new(0), Epoch::new(1), &idem, at, &events))
        .unwrap();
    let again = support::poll(journal.append(&run, Seq::new(0), Epoch::new(1), &idem, at, &events))
        .unwrap();
    assert_eq!(seq, again);
    println!("appended {seq} replayed {again}");

    let log = support::poll(journal.read(&run, Seq::new(0))).unwrap();
    assert_eq!(log.len(), events.len());
    let mut state = fold(&run, &[]).unwrap();
    let mut names = vec![state.state.as_str()];
    println!(
        "0 (none) {} {}",
        state.state.as_str(),
        step_label(&next(&state, at))
    );
    for rec in &log {
        assert!(legal(state.state, &rec.event));
        state = fold_one(state, rec).unwrap();
        names.push(state.state.as_str());
        println!(
            "{} {} {} {}",
            rec.seq,
            rec.event.kind().as_str(),
            state.state.as_str(),
            step_label(&next(&state, at))
        );
    }
    assert_eq!(
        names,
        ["start", "compose", "model", "verify", "closing", "done"]
    );
    assert_eq!(fold(&run, &log).unwrap(), state);
    assert!(matches!(next(&state, at), Step::End));

    let (seq, request) = &requests(&run, &log).unwrap()[0];
    assert_eq!(request.messages, [support::message(Role::User, "hi")]);
    println!(
        "{seq} rebuilt {} with {} message",
        request.model,
        request.messages.len()
    );
}

fn log_events() -> Vec<Event> {
    let pin = support::pin();
    let started = Event::RunStarted {
        input: RunInput {
            messages: vec![support::message(Role::User, "hi")],
        },
        pin: pin.clone(),
        parent: None,
        tainted: false,
        stored: None,
    };
    let first = Recorded {
        schema: SCHEMA_VERSION,
        seq: Seq::new(1),
        at: Timestamp::new(0),
        event: started.clone(),
    };
    let request = Request {
        model: pin.model.clone(),
        messages: vec![support::message(Role::User, "hi")],
        tools: Vec::new(),
        max_tokens: None,
        temperature: None,
        response_format: None,
    };
    let sent_from = fold(&RunId::new("fold"), &[first]).unwrap();
    vec![
        started,
        Event::ModelStarted {
            turn: 1,
            attempt: 0,
            request: RequestRecord::new(&sent_from, &request),
        },
        Event::ModelDone {
            turn: 1,
            reply: support::message(Role::Assistant, "done"),
            usage: support::tokens(2, 1),
            finish: ecociel_agent_harness::FinishReason::Stop,
        },
        Event::OutputChecked {
            verdict: Verdict::Accept,
            hook: None,
        },
        Event::RunEnded {
            reason: StopReason::Completed,
            output: Some("done".into()),
            detail: None,
        },
    ]
}

fn step_label(step: &Step) -> String {
    match step {
        Step::Start => "start".into(),
        Step::Compose { model } => format!("compose {model}"),
        Step::LoseModel => "lose_model".into(),
        Step::Gate { .. } => "gate".into(),
        Step::Execute { .. } => "execute".into(),
        Step::LoseTools { .. } => "lose_tools".into(),
        Step::Verify { .. } => "verify".into(),
        Step::Close => "close".into(),
        Step::Sleep { .. } => "sleep".into(),
        Step::Park => "park".into(),
        Step::End => "end".into(),
        Step::Limit { .. } => "limit".into(),
    }
}
