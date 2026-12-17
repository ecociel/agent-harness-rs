//! Built-in rules replace credentials and PII before they are stored.
//!
//! `redact` is the pure function. `Rules` is the guard the runner applies to every event and every model request. A finder adds caller-supplied terms such as a person's name. A redaction failure stops the run.
//!
//! Run `cargo run --example redaction`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    Event, Finders, HookList, Journal, Outcome, Rules, Seq, Term, ToolRegistry, redact,
};

fn main() {
    let redacted = redact("ada@b.ch and sk-1234567890abcdef").unwrap();
    println!("{}", redacted.text);
    println!("{}", redacted.rules.join(" "));
    assert_eq!(redacted.text, "[redacted:email] and [redacted:api_key]");

    let finders = Finders::new(&[Term::new("Ada Lovelace", "person")]).unwrap();
    let mut agent = support::agent(
        support::Queue::new(vec![support::reply("done")]),
        ToolRegistry::new(),
        HookList::new(),
    );
    agent.guard = Rules::with_finders(finders);
    let input = support::input("redact", "Ada Lovelace wrote ada@b.ch");
    let Outcome::Done(_) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let text = started(&log);
    println!("journal: {text}");
    assert_eq!(text, "[redacted:person] wrote [redacted:email]");
    assert!(!text.contains("Ada"));
    assert!(!text.contains("ada@"));
}

fn started(log: &[ecociel_agent_harness::Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}
