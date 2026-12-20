//! Universal rules, opt-in Swiss rules, fuzzy finders, runner guard, and streamed deltas.
//!
//! `Rules::new` redacts universal credentials and PII while leaving regional formats untouched.
//! `with_swiss` enables Swiss AHV numbers, Swiss phone numbers, and German `passwort`.
//! `Finders` matches caller terms with typo tolerance.
//! Wiring `Rules` into `Agent::with_guard` keeps raw secrets out of the journal.
//! The same guard redacts the reply text a `DeltaSink` receives while the model streams,
//! with a `Ring` that holds back a secret split across chunks.
//!
//! Run `cargo run --no-default-features --features redact --example redaction`.

#[path = "support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use ecociel_agent_harness::{
    Agent, CancelToken, Delta, DeltaKind, Event, Finders, Journal, MemJournal, Outcome, Recorded,
    Rules, Seq, Term,
};

fn main() {
    let universal = Rules::new();
    let global = universal
        .redact("ada@b.ch and sk-1234567890abcdef")
        .unwrap();
    println!("universal {}", global.text);
    assert_eq!(global.text, "[redacted:email] and [redacted:api_key]");
    assert_eq!(global.rules, ["email", "api_key"]);

    let regional_sample = "ahv 756.1234.5678.97 phone +41 79 123 45 67 mein passwort: hunter2";
    let ignored = universal.redact(regional_sample).unwrap();
    println!("universal_regional {}", ignored.text);
    assert_eq!(ignored.text, regional_sample);
    assert!(ignored.rules.is_empty());

    let swiss = Rules::new().with_swiss();
    let redacted_swiss = swiss.redact(regional_sample).unwrap();
    println!("swiss {}", redacted_swiss.text);
    assert_eq!(
        redacted_swiss.text,
        "ahv [redacted:ahv] phone [redacted:phone] mein [redacted:password]"
    );
    assert_eq!(redacted_swiss.rules, ["ahv", "phone", "password"]);

    let finders = Finders::new(&[Term::new("Ada Lovelace", "person")]).unwrap();
    let fuzzy = finders.redact("Ada Lovlace signed").unwrap();
    println!("fuzzy {}", fuzzy.text);
    assert_eq!(fuzzy.text, "[redacted:person] signed");

    let streamed = Arc::new(Mutex::new(String::new()));
    let shown = streamed.clone();
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Streamed(vec!["ahv 756.12", "34.5678.97 and ad", "a@b.ch"]),
        support::Fixed,
    )
    .with_guard(Rules::with_finders(finders).with_swiss())
    .with_delta_sink(move |delta: Delta| {
        if let DeltaKind::Text(text) = delta.kind {
            assert!(!text.contains("756.1234") && !text.contains("ada@"));
            shown.lock().unwrap().push_str(&text);
        }
    });

    let input = support::input("redact", "Ada Lovlace wrote ada@b.ch, ahv 756.1234.5678.97");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let text = started(&log);
    println!("journal {text}");
    assert_eq!(
        text,
        "[redacted:person] wrote [redacted:email], ahv [redacted:ahv]"
    );
    assert!(!text.contains("Ada"));
    assert!(!text.contains("ada@"));
    assert!(!text.contains("756.1234"));

    let streamed = streamed.lock().unwrap();
    println!("streamed {streamed}");
    assert_eq!(*streamed, "ahv [redacted:ahv] and [redacted:email]");
}

fn started(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}
