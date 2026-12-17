//! A parent finishes while its child is still open.
//!
//! `start_background` is a runner builtin. The pin must list it. The child id is `child:{parent}:{call}` and does not use a clock. The host runs the child later. When the child ends, its usage is added to the parent.
//!
//! Run `cargo run --example background`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    CallId, HookList, Journal, Outcome, Role, START_BACKGROUND, Seq, ToolRegistry, child_id, fold,
    undelivered_parents, unfinished_children,
};

fn main() {
    let mut spawn = support::tool_call(
        "c1",
        START_BACKGROUND,
        serde_json::json!({"prompt": "note this"}),
    );
    spawn.usage = support::tokens(4, 1);
    let mut parent_done = support::reply("queued");
    parent_done.usage = support::tokens(2, 1);
    let mut child_done = support::reply("noted");
    child_done.usage = support::tokens(8, 2);

    let mut input = support::input("parent", "hi");
    input
        .pin
        .tools
        .insert(START_BACKGROUND.into(), "builtin".into());
    let mut agent = support::agent(
        support::Queue::new(vec![spawn, parent_done, child_done]),
        ToolRegistry::new(),
        HookList::new(),
    );
    let Outcome::Done(parent) = support::poll(agent.run(&input)).unwrap() else {
        panic!("parent did not finish");
    };
    let child = child_id(&input.run, &CallId::new("c1"));
    let open = support::poll(unfinished_children(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    println!("child {child}");
    println!("open {}", open.len());
    println!("parent usage {}", parent.usage.total());
    assert_eq!(open, vec![child.clone()]);
    assert_eq!(child.as_str(), "child:parent:c1");
    assert_eq!(parent.usage.total(), 8);

    let Outcome::Done(child_state) = support::poll(agent.run_child(&child)).unwrap() else {
        panic!("child did not finish");
    };
    let noted = child_state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant)
        .unwrap();
    println!("child {}", noted.content);
    let parent_log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let rolled = fold(&input.run, &parent_log).unwrap();
    let pending = support::poll(undelivered_parents(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    let still_open = support::poll(unfinished_children(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    println!("rolled {}", rolled.usage.total());
    println!("undelivered {}", pending[0]);
    println!("open {}", still_open.len());
    assert_eq!(noted.content, "noted");
    assert_eq!(
        rolled.usage.total(),
        parent.usage.total() + child_state.usage.total()
    );
    assert_eq!(rolled.usage.total(), 18);
    assert_eq!(pending, vec![input.run]);
    assert!(still_open.is_empty());
}
