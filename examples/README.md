# Examples

Every example compiles against the root facade crate and runs with no API key.
`examples/support` holds shared clocks, poll helpers, and scripted models.

## Core with no default features

- [`bare_core`](bare_core.rs) runs bare `Agent::new`, shows fail-closed tool gating, adds a custom hook, and plugs a custom `Engine`. `cargo run --no-default-features --example bare_core`
- [`journal_fold`](journal_fold.rs) appends a journal by hand, folds it with no IO, and prints each `next` step. `cargo run --no-default-features --example journal_fold`
- [`tool_approval`](tool_approval.rs) parks a tool call on `Wait::Approval` and shows both a granted signal and an expired rejection. `cargo run --no-default-features --example tool_approval`
- [`observe`](observe.rs) runs an async `EventSink`, async `WrapModel`, and async `WrapTool` on a parking executor. `cargo run --no-default-features --example observe`

## Policies with the `policies` feature

- [`hooks`](hooks.rs) layers primary `Deny` and `DenyTainted` hooks ahead of the `AllowRegistered` fallback in `default_hooks`. `cargo run --no-default-features --features policies --example hooks`
- [`recovery`](recovery.rs) runs `DefaultRecover` backoff retries, parks past `max_inline_sleep`, switches to fallback models, and overrides one error class with a primary hook. `cargo run --no-default-features --features policies --example recovery`
- [`compaction`](compaction.rs) configures `SlidingCompactor` with custom keep, prompt, prefix, attachment markers, and reactive `ContextLength` compaction. `cargo run --no-default-features --features policies --example compaction`
- [`background`](background.rs) spawns a background child with pin narrowing, steers it on `Wait::User`, and rolls child usage into the parent. `cargo run --no-default-features --features policies --example background`

## Redaction with the `redact` feature

- [`redaction`](redaction.rs) runs universal `Rules`, opt-in Swiss rules, fuzzy `Finders`, streaming `Ring`, and `Agent::with_guard`. `cargo run --no-default-features --features redact --example redaction`
- [`pseudonym`](pseudonym.rs) mints stable PII tokens with `Pseudonymizer` and `MemVault`, reveals text, and reveals declared `RevealPaths` to a tool. `cargo run --no-default-features --features redact --example pseudonym`

## Integrations, testing, and eval

- [`anthropic_stub`](anthropic_stub.rs) calls `Anthropic` over a stub `Transport` and classifies HTTP 401. `cargo run --no-default-features --features anthropic --example anthropic_stub`
- [`testing`](testing.rs) replays `ScriptedProvider` and runs journal `conformance` on `MemJournal`. `cargo run --no-default-features --features testing --example testing`
- [`eval`](eval.rs) grades passing and failing `Scenario` runs through `evaluate(&Local, ...)` and prints structured `Report` results. `cargo run --no-default-features --features eval --example eval`

## Default facade with `policies` and `redact`

- [`one_turn`](one_turn.rs) runs one turn through `default_agent` and folds the journal back to the same `RunState`. `cargo run --example one_turn`
- [`demo`](demo.rs) runs `default_agent` end-to-end with redaction, transient retry, approval gate, background child rollup, and replay traces. `cargo run --example demo`
