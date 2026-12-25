# Examples

All 17 examples compile against the root facade crate and run with no API key.
`examples/support` holds shared clocks, poll helpers, a parking executor, and scripted models, one of which streams its reply.

## Core with no default features

Run these examples with `--no-default-features`.

- [`bare_core`](bare_core.rs) runs bare `Agent::new`, shows fail-closed tool gating, adds a custom hook, and plugs a custom `Engine`. `cargo run --no-default-features --example bare_core`
- [`journal_fold`](journal_fold.rs) appends a journal by hand, folds it with no IO, and prints each `next` step. `cargo run --no-default-features --example journal_fold`
- [`tool_approval`](tool_approval.rs) parks a tool call on `Wait::Approval`, handles `Signal::approved`, `Signal::rejected`, and `Signal::expired`, ends a run `Denied` on a rejection with `Pin::stop_on_reject` and host `Pin::texts`, settles a call as proposed with `Gate::propose` and runs the accepted proposal alone with `Agent::run_call`, runs a call with the arguments its gate resolved through `Gate::with_arguments`, resolves a wait from the journal alone with `resolve` and reads `ResolveError`, then resumes with `Agent::run`, stops a tool that never returns with a `CancelToken`, and has a connector tool ask for a sign-in with `ToolError::Await`, then run again after `Signal::rerun` or read the dismissed text. `cargo run --no-default-features --example tool_approval`
- [`observe`](observe.rs) sends `RunMeta` to `ModelObserve`, sends the `ToolCtx` to `ToolObserve`, interleaves `EventSink` with wrappers, and runs two `Effect::Read` tools concurrently. `cargo run --no-default-features --example observe`

## Policies with the `policies` feature

Run these examples with `--no-default-features --features policies`.

- [`hooks`](hooks.rs) layers `DenyTainted`, `RequireApproval`, `Gate::with_tag`, `ValidateToolArgs`, `ValidateOutputSchema` against `Pin.response_format`, and an async `check_output` verifier over `default_hooks`. `cargo run --no-default-features --features policies --example hooks`
- [`recovery`](recovery.rs) runs `DefaultRecover` backoff retries, parks past `max_inline_sleep`, switches to fallback models, and overrides one error class with a primary hook. `cargo run --no-default-features --features policies --example recovery`
- [`compaction`](compaction.rs) configures `SlidingCompactor` with custom keep, prompt, prefix, attachment markers, and reactive `ContextLength` compaction. `cargo run --no-default-features --features policies --example compaction`
- [`background`](background.rs) narrows a child pin with `RunMeta`, steers `Wait::User`, rolls up usage, and delivers `Event::CompletionDelivered` on `Wait::Child` resume. `cargo run --no-default-features --features policies --example background`

## Redaction with the `redact` feature

Run these examples with `--no-default-features --features redact`.

- [`redaction`](redaction.rs) runs universal `Rules`, opt-in Swiss rules, fuzzy `Finders`, and `Agent::with_guard`, and streams redacted reply text to `Agent::with_delta_sink`. `cargo run --no-default-features --features redact --example redaction`
- [`pseudonym`](pseudonym.rs) mints stable PII tokens with `Pseudonymizer` and `MemVault`, reveals text, and reveals declared `RevealPaths` to a tool. `cargo run --no-default-features --features redact --example pseudonym`

## Integrations, testing, and eval

Run each example with its matching Cargo feature.

- [`anthropic_stub`](anthropic_stub.rs) runs `Agent::run` through `Anthropic` against a Messages API stub on 127.0.0.1, streams reply text to a delta sink, sends a thinking block back, fails a tool call whose input is not JSON without running it, and keeps the thinking text out of the journal. `cargo run --no-default-features --features anthropic --example anthropic_stub`
- [`openai_stub`](openai_stub.rs) runs `Agent::run` through `OpenAi` against a chat completions stub on 127.0.0.1, streams reply text to a delta sink, fails a tool call whose arguments are not JSON without running it, and logs the wire with a `TcpStream` `Transport` and `WrapModel`. `cargo run --no-default-features --features openai --example openai_stub`
- [`testing`](testing.rs) replays `ScriptedProvider` and runs journal `conformance` on `MemJournal`. `cargo run --no-default-features --features testing --example testing`
- [`eval`](eval.rs) runs `evaluate` on `Local`, adds `JsonFieldGrader` and `FnGrader` via `evaluate_with`, and checks `SuiteReport::regressions` with `evaluate_suite`. `cargo run --no-default-features --features eval --example eval`

## Default facade with `policies` and `redact`

Run these examples with the default Cargo features.

- [`one_turn`](one_turn.rs) runs one turn through `default_agent` and folds the journal back to the same `RunState`. `cargo run --example one_turn`
- [`demo`](demo.rs) runs `default_agent` end-to-end with redaction, transient retry, approval gate, background child rollup, and replay traces. `cargo run --example demo`
- [`chat`](chat.rs) runs an interactive and scripted terminal chat with conversation output on STDOUT and single-line state and callback traces on STDERR. `cargo run --example chat` or `cargo run --example chat 2> chat.log`
