//! Universal rules, opt-in Swiss rules, fuzzy finders, streaming ring, and runner guard.
//!
//! `Rules::new` redacts universal credentials and PII while leaving regional formats untouched.
//! `with_swiss` enables Swiss AHV numbers, Swiss phone numbers, and German `passwort`.
//! `Finders` matches caller terms with typo tolerance, and `Ring` redacts across streaming chunk boundaries.
//! Wiring `Rules` into `Agent::with_guard` keeps raw secrets out of the journal.
//!
//! Run `cargo run --no-default-features --features redact --example redaction`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    Agent, Event, Finders, Journal, MemJournal, Outcome, Piece, Recorded, Ring, Rules, Seq, Term,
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

    let mut ring = Ring::new().with_swiss();
    let chunks = ["ahv 756.12", "34.5678.97 and ad", "a@b.ch"];
    let mut streamed = String::new();
    for chunk in chunks {
        let part = render(&ring.push(chunk).unwrap());
        assert!(!part.contains("756.1234"));
        assert!(!part.contains("ada@"));
        streamed.push_str(&part);
    }
    streamed.push_str(&render(&ring.finish().unwrap()));
    println!("streamed {streamed}");
    assert_eq!(streamed, "ahv [redacted:ahv] and [redacted:email]");

    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![support::reply("done")]),
        support::Fixed,
    )
    .with_guard(Rules::with_finders(finders).with_swiss());

    let input = support::input("redact", "Ada Lovlace wrote ada@b.ch, ahv 756.1234.5678.97");
    let Outcome::Done(_) = support::poll(agent.run(&input)).unwrap() else {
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
}

fn render(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|piece| match piece {
            Piece::Text(text) => text.clone(),
            Piece::Match { class, .. } => format!("[redacted:{class}]"),
        })
        .collect()
}

fn started(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}
