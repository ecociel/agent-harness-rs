# Examples

Each program compiles against this crate and runs with no API key. `examples/support` is shared setup. It is not a program.

## Concepts

- [`journal_fold`](journal_fold.rs) writes a journal, folds it, and prints each `next` step. `cargo run --example journal_fold`
- [`one_turn`](one_turn.rs) runs one model reply and folds the journal back to the same state. `cargo run --example one_turn`
- [`hooks`](hooks.rs) shows the first hook decision winning, a denied tool, and the journaled model request. `cargo run --example hooks`
- [`observe`](observe.rs) exports journaled events through an async sink and times model calls with an async `WrapModel` observer. `cargo run --example observe`
- [`tool_approval`](tool_approval.rs) parks a tool call until `signal` grants it. `cargo run --example tool_approval`
- [`redaction`](redaction.rs) replaces an email, an API key, and a finder term before they are stored. `cargo run --example redaction`
- [`pseudonym`](pseudonym.rs) stores PII in a vault token and reveals it back. `cargo run --example pseudonym`
- [`background`](background.rs) finishes the parent, runs the child later, and rolls the child's usage up. `cargo run --example background`
- [`compaction`](compaction.rs) summarises old history, keeps the tail, and shows an attachment in the summary request. `cargo run --example compaction`
- [`testing`](testing.rs) replays `ScriptedProvider` and runs journal `conformance`. `cargo run --example testing --features testing`
- [`anthropic_stub`](anthropic_stub.rs) calls `Anthropic` through a stub transport and classifies a 401. `cargo run --example anthropic_stub --features anthropic`

## Application

- [`demo`](demo.rs) starts a child, parks on a gate, redacts an email, then rolls the child's usage up. `cargo run --example demo`
