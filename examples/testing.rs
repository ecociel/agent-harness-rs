//! `ScriptedProvider` replay and journal `conformance` from the `testing` feature.
//!
//! Enabling `testing` exposes `ScriptedProvider` from `ecociel-agent-core` for deterministic tests outside the workspace.
//! `conformance` checks any `Journal` implementation against the contract, verified here on `MemJournal`.
//!
//! Run `cargo run --no-default-features --features testing --example testing`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    CancelToken, HookList, Journal, MemJournal, Outcome, ScriptedProvider, Seq, ToolRegistry,
    conformance,
};

fn main() {
    let mut agent = support::bare_agent(
        ScriptedProvider::new(vec![Ok(support::reply("done"))]),
        ToolRegistry::new(),
        HookList::new(),
    );
    let input = support::input("scripted", "hi");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let requests = agent.model().requests();
    println!("requests {}", requests.len());
    println!("remaining {}", agent.model().remaining());
    println!(
        "user {}",
        requests.last().unwrap().messages.last().unwrap().content
    );
    assert_eq!(requests.len(), 1);
    assert_eq!(agent.model().remaining(), 0);
    assert_eq!(requests[0].messages.last().unwrap().content, "hi");

    support::poll(conformance(MemJournal::new));
    let sample = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    println!("conformance ok events {}", sample.len());
    assert!(!sample.is_empty());
}
