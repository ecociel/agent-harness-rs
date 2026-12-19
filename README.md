# ecociel-agent-harness

`ecociel-agent-harness` runs an agent from a durable journal.

The journal is the record of the run.
`fold` rebuilds `RunState` from that record.
`next` chooses the next `Step` from the folded state and a `Timestamp`.
`fold` and `next` perform no IO.
A hook reads `RunState` and returns a decision that the runner appends to the journal.
Replay reads the journal and calls no hooks, no model, and no tools.

`MemJournal` keeps the record in memory.
Implement `Journal` when the record must outlive the process.
This workspace includes no database driver, no HTTP client, and no async runtime.

## Workspace crates

| Crate | Purpose | Dependencies beyond workspace crates |
|---|---|---|
| `ecociel-agent-core` | Pure state machine, `Agent`, IO traits, `MemJournal`, `NoopEngine`, `NoCompact`, and `conformance` | `serde`, `serde_json`, `thiserror` |
| `ecociel-agent-policies` | `DefaultRecover`, `SlidingCompactor`, `AllowRegistered`, `DenyTainted`, and `default_hooks` | None |
| `ecociel-agent-redact` | Universal and Swiss `Rules`, fuzzy `Finders`, `Pseudonymizer`, streaming `Ring`, `Vault`, and `reveal_text` | `aho-corasick`, `hmac`, `regex`, `serde_json`, `sha2`, `thiserror` |
| `ecociel-agent-anthropic` | `Anthropic` Messages API provider over a host `Transport` | `base64`, `serde_json` |
| `ecociel-agent-eval` | Intent-based `Scenario`, `Check`, `grade`, `Target`, and `Local` runner | `serde`, `serde_json`, `thiserror` |
| `ecociel-agent-harness` | Root facade re-exporting `ecociel-agent-core`, optional crates behind Cargo features, and `default_agent` | Workspace crates only |

Depend directly on `ecociel-agent-core` when you want only the three-dependency state machine and runner with no feature unification from sibling crates.
Depend on `ecociel-agent-harness` when you want the facade crate and feature selection.

## Features

All Cargo features on `ecociel-agent-harness` are strictly additive.
Enabling a feature adds re-exports and helpers and never changes the behavior of `Agent::new`.

| Feature | Default | Adds |
|---|---|---|
| `policies` | Yes | `ecociel-agent-policies` (`DefaultRecover`, `SlidingCompactor`, `AllowRegistered`, `DenyTainted`, `default_hooks`) |
| `redact` | Yes | `ecociel-agent-redact` (`Rules`, `RuleSet`, `Finders`, `Pseudonymizer`, `Ring`, `Vault`, `MemVault`, `reveal_text`) |
| `anthropic` | No | `ecociel-agent-anthropic` (`anthropic::Anthropic`, `anthropic::Transport`, `anthropic::classify`) |
| `eval` | No | `ecociel-agent-eval` (`eval::Scenario`, `eval::Check`, `eval::grade`, `eval::Local`, `eval::evaluate`) |
| `testing` | No | `ecociel-agent-core/testing` (`ScriptedProvider`) |

With both default features enabled (`policies` and `redact`), `default_agent` wires `default_hooks` in the fallback tier and universal `Rules` redaction in one call.
User hooks added with `HookList::push` always run ahead of those fallbacks.

## Bare core vs default facade

`Agent::new` starts with `NoopEngine`, `NoCompact`, and an empty `HookList`.
With no hooks installed, `Agent::new` fails closed on every tool call and records `Recovery::GiveUp` on model errors.

`default_agent` builds an `Agent` with universal `Rules` redaction and `default_hooks` (`DefaultRecover` and `AllowRegistered` in the fallback tier).
Enable Swiss and DACH rules (`AHV`, Swiss phone numbers, German `passwort`) explicitly with `Rules::new().with_swiss()`.
A redaction failure stops the run closed.

## Run one turn

`Agent::run` reads the journal, folds it, asks `next`, executes that step, and appends the result.
The full program is in [examples/one_turn.rs](https://github.com/ecociel/agent-harness-rs/blob/main/examples/one_turn.rs).

```rust,ignore
let mut agent = default_agent(MemJournal::new(), Reply, Now);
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

## Examples

All 15 runnable programs are indexed in [examples/README.md](https://github.com/ecociel/agent-harness-rs/blob/main/examples/README.md).
Every example runs with no API key.

- Run `cargo run --example demo` to run the default facade end to end.
- Run `cargo run --no-default-features --example bare_core` to run the core crate with zero optional features.

## Crate

Minimum supported Rust is 1.88.
The license is MIT.
State transitions are documented in [docs/state-machine.md](https://github.com/ecociel/agent-harness-rs/blob/main/docs/state-machine.md).
