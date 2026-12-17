//! PII becomes a stable token. Credentials stay redacted.
//!
//! `Pseudonymizer` stores the matched text in a `Vault` and writes `⟦class:hmac⟧`. The same tenant key and the same value always produce the same token. `reveal_text` puts the vault value back. An API key is not stored, so reveal cannot restore it.
//!
//! Run `cargo run --example pseudonym`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    Agent, Event, HookList, Journal, MemJournal, MemVault, NoCompact, NoopWaker, Outcome,
    Pseudonymizer, Recorded, Seq, TenantKey, Token, ToolRegistry, Vault, reveal_text,
};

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
    println!("token: {mixed}");
    let restored = support::poll(reveal_text(&mixed, guard.vault())).unwrap();
    println!("revealed: {restored}");
    assert_eq!(restored, "ada@b.ch and [redacted:api_key]");
    assert!(!mixed.contains("ada@"));
    assert!(!mixed.contains("sk-"));

    let mut agent = Agent {
        journal: MemJournal::new(),
        model: support::Queue::new(vec![support::reply("done")]),
        tools: ToolRegistry::new(),
        hooks: HookList::new(),
        clock: support::Fixed,
        waker: NoopWaker,
        sinks: Vec::new(),
        guard: Pseudonymizer::new(MemVault::new(), TenantKey::new([7; 32])),
        compactor: Box::new(NoCompact),
    };
    let input = support::input("pseudo", "mail ada@b.ch");
    let Outcome::Done(_) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let text = started(&log).to_owned();
    println!("journal: {text}");
    let clear = support::poll(reveal_text(&text, agent.guard.vault())).unwrap();
    println!("journal revealed: {clear}");
    assert!(!text.contains("ada@"));
    assert!(text.contains("⟦email:"));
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
