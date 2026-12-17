# ecociel-agent-harness

`ecociel-agent-harness` runs an agent from a journal.

The journal is the record of the run. `fold` rebuilds `RunState` from that record. `next` chooses the next `Step` from the folded state and a `Timestamp`. `fold` and `next` do no IO. A hook reads `RunState` and returns a decision. The runner writes that decision. Replay reads the journal and does not call hooks, the model, or tools.

`MemJournal` keeps the record in memory. Implement `Journal` when the record must outlive the process. This crate does not include a database.

## Examples

Runnable programs are indexed in [examples/README.md](examples/README.md). `cargo run --example demo` runs the full path with no API key.

## Run one turn

`Agent::run` reads the journal, folds it, asks `next`, does that step, and appends the result. The same path resumes a run. The full program is [`examples/one_turn.rs`](https://github.com/ecociel/agent-harness-rs/blob/main/examples/one_turn.rs). It supplies a one-reply model, a clock, the pin, and a poll helper. `MemJournal` and that model are ready immediately, so one poll finishes the run. A host runtime can await `Agent::run` instead.

```rust,ignore
let mut agent = Agent {
    journal: MemJournal::new(),
    model: Reply,
    tools: ToolRegistry::new(),
    hooks: HookList::new(),
    clock: Now,
    waker: NoopWaker,
    sinks: Vec::new(),
    guard: Rules::new(),
    compactor: Box::new(NoCompact),
};
let run = RunId::new("demo");
let outcome = poll(agent.run(&input(&run))).unwrap();
let Outcome::Done(done) = outcome else {
    panic!("run did not finish");
};
let log = poll(agent.journal.read(&run, Seq::new(0))).unwrap();
let folded = fold(&run, &log).unwrap();
assert_eq!(folded, done);
assert!(matches!(next(&folded, Timestamp::new(0)), Step::End));
```

## Features

The default feature set is empty.

The `testing` feature exports `ScriptedProvider`. It returns a fixed list of model replies.

The `anthropic` feature exports `Anthropic`, a `ModelProvider` for the Anthropic Messages API. The host supplies HTTP through `Transport`. The feature is off by default. It depends on `base64` 0.22. The crate tests do not call the network.

## Redaction

The runner scrubs every event before append and every model request before the call. The default guard is `Rules`, which applies the built-in rules. A redaction failure stops the run.

## Crate

Minimum supported Rust is 1.88.

The license is MIT.

Design notes are in [docs/design.md](https://github.com/ecociel/agent-harness-rs/blob/main/docs/design.md).
