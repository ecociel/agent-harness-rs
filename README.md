# ecociel-agent-harness

`ecociel-agent-harness` runs an agent from a durable journal.

The journal is the record of the run.
`fold` and `fold_one` rebuild `RunState` from that record.
`next` chooses the next `Step` from the folded state and a `Timestamp`.
`fold` and `next` perform no IO.
Async `Hooks` inspect `RunState` and return decisions that the runner appends to the journal.
Replay reads the journal and calls no hooks, no model, no tools, and no tool source.

`MemJournal` keeps the record in memory.
Implement `Journal` when the record must outlive the process.
This workspace includes no database driver, no HTTP client, and no async runtime.

## Core capabilities

`ecociel-agent-core` defines the pure state machine and runner behavior.

- Async `Hooks` let `before_tool`, `check_output`, and other decision points await external checks. `before_tool` and `check_output` compose by severity across primary and fallback hooks.
- Typed `Resolution` and `Signal` constructors (`Signal::approved`, `Signal::rejected`, `Signal::expired`, `Signal::rerun`, and `Signal::value`) resolve waits with audit reasons.
- `resolve(journal, guard, clock, run, wait, signal)` records a wait resolution with no `Agent`, model or tools, so a request handler can answer a paused run. `Agent::resolve_wait` does the same and hands the record to its sinks, and a later `Agent::run` drives the next turn. Repeating a resolution writes nothing. `ResolveError::NoSuchWait` says the run has no such open wait and never resolved it, and `ResolveError::AlreadyResolved` names the other signal that resolved it. A wait id may open again after it resolved, and its next resolution writes.
- `Agent::run_call(input, call, granted, cancel)` runs a call a person already approved, such as an accepted proposal, as a run of its own. It calls no model and asks no gate hook. `RunStarted` journals the call, `ToolGated` allows it with the approval's tags, which the tool reads in `ToolCtx::tags`, and `RunEnded` is `Completed` with the call's content as its output, or `Failed` with the call's reply as its detail. A crash recovers as in any run: a lost `Once` call parks on its unknown outcome and any other call runs again.
- A `before_tool` hook rules on each call as the model made it. `Gate::propose(approval)` settles the call as `ToolOutcome::Proposed` without running it, and the run goes on. `Gate::with_arguments` runs the call with arguments the gate resolved: `ToolGated` journals them through the guard, the tool and its `ToolCtx` get them, and the model's history keeps what it asked for. Once a person has approved the call, or it has started, its arguments are fixed. A later ruling can refuse the call but not rewrite it. A proposal ranks with an open approval when hooks disagree. A hook that creates an approval or a proposal outside the run creates it once per run, turn and call: the runner asks again only when a worker dies or loses a write race before the ruling is journaled.
- `Pin::stop_on_reject` makes a person's rejection of an approval end the run `Denied`, with the rejection's reason as `RunEnded.detail` and no further model call. Calls of the batch that have not run read as skipped. A dismissed sign-in or an expired approval goes on as before.
- `Pin::texts` sets what the model reads for a call that was denied, rejected, dismissed, proposed, cancelled, skipped, or left with an unknown outcome, with `{reason}` and `{approval}` filled in. `ToolTexts::lost` is added to a refusal when a crash lost an earlier run of the call, which may have taken effect. The pin carries them, so replay and `requests` rebuild the same history.
- `Agent::run`, `signal`, `steer` and `run_child` take a `CancelToken`. Firing it from any thread drops the model or tool call in flight and journals `RunStopping` and `RunEnded` with reason `Cancelled` and the token's detail, after `ToolDone` `Cancelled` for a running tool. A running `Effect::Once` tool gets `ToolLost` instead, which keeps the cancel. The run parks on its unknown outcome, and once the host answers it the next drive ends the run `Cancelled`, whichever worker drives. A token fired on a run already parked on an unknown outcome writes nothing, and `stop` ends such a run. A `start_background` call that has started its child in this drive is recorded first, and so is a child an earlier worker started and died before recording, so the parent names the child. Nothing else is appended after the token fires, and the stop is written at the drive's epoch, so a takeover worker's claim fences it.
- One worker drives a run at a time. A drive claims the run before its first step. A drive that finds another worker's claim stops with `HarnessError::Fenced`, and that worker goes on with the run. `signal` records its answer before it drives, so the answer is on record when it returns `Fenced`.
- `Pin::max_model_losses` caps how many model calls one turn sends again after a worker died during them. The default is 3, and one more loss ends the run `Failed`.
- `Agent::stop(run, reason, detail)` ends a run no one is driving, such as one abandoned after repeated takeovers. A call that started and has no result gets `ToolDone` `Unknown`, a child it started is recorded on the run, open waits close, and `RunStopping` and `RunEnded` carry the reason and the detail. `Agent::refuse(input, reason, detail)` journals a run that ends before any model call: `RunStarted`, then the same stop. Both write what the folded state calls for, so a rerun after a crash ends the run the same way and a rerun after the end writes nothing.
- `RunEnded.detail` says why a run ended, in text a client can show: the stopper's detail, the provider's message when a model call gives up, the guardrail's block reason, or what failed in compaction or redaction. `ModelFailed.message` keeps each failed call's provider text. Both are redacted by the guard, then capped at 1000 characters. `StopReason::Denied` names a run that ended because a person rejected an approval.
- `RunMeta` pins `owner`, `tenant`, and `tags` on `Pin`, passes them to `ModelContext`, and inherits them into child runs.
- `ResponseFormat` pins a JSON Schema on `Pin` and forwards it on every `Request`.
- `Event::ModelStarted` journals a `RequestRecord`: the model, the settings and tools when they change, the `before_model` edits, what `ModelProvider::settings` returns, and a `RequestHash` of the whole request. The hash is taken over canonical JSON, so a log stored in Postgres `jsonb` still rebuilds. Its size does not grow with the history. `RequestRecord::rebuild` and `requests` rebuild the exact request from the folded journal and check it against the hash.
- `Event::ModelDone` journals the provider's `FinishReason`. A `Length` reply ends the run `Truncated` and runs none of its tool calls. A `Refusal` or `ContentFilter` reply ends it `Refused`.
- A streaming provider pushes reply text with `ctx.deltas.text` while `complete` runs. `Agent::with_delta_sink` hands each piece to the host as a `Delta` with run, turn, and attempt, before `ModelDone` is written. Deltas are not journaled.
- The guard's `Engine::stream` redacts deltas. `NoopEngine` passes them through, `Rules` holds back a secret split across pieces, and an `Engine` without a stream withholds them.
- A provider that cannot read a tool call's arguments sets `ToolCall::invalid` and keeps the raw text in `arguments`. The run never gates or runs that call. It settles as `Failed`, and the model reads the error in the next request.
- `Event::CompletionDelivered` appends finished child output into a resumed parent's history.
- Consecutive `Effect::Read` tool calls run concurrently and record `ToolStarted` and `ToolDone` or `ToolAwaited` in batch order.
- `Agent::with_tools` takes a `ToolSource`. The runner asks it for the tools to advertise before every model call, and resolves each call by name when it gates the call and again when it runs it, so tools may appear or vanish mid-run. `resolve` may answer a name that step did not advertise. A name it does not resolve is denied with `unknown tool: <name>` and never runs. A source error ends the run `Failed`, with the error as the detail. `ToolRegistry` is a fixed source. Each `ModelStarted` records the advertised tools when they change, so a tool that appears mid-run is on the record of the call that first offered it.
- `Tool::call` gets a `ToolCtx`: the run, the call it runs with the gate's arguments as journaled, the idempotency key, which a call keeps when it runs again after a crash, the tags of the gate ruling, and the waits that held the call with the signals that resolved them, such as the approval that let it run. It returns a `ToolOutput`. Its `meta` is host data, such as where a large result was stored. It is journaled on `ToolOutcome::Ok` through the guard and never reaches the model.
- A tool that finds out mid-call that it needs a person, such as a connector whose account is signed out, returns `ToolError::Await { wait, tags }`. The run journals `ToolAwaited` with the wait and its tags through the guard, so a client can draw the sign-in card from the journal, and parks. The wait resolves as a gate's wait does. A `Wait::Connector` resolved `Approved` or `Rerun` gates the call again and runs it under a new idempotency key, or the same one if a crash lost an earlier run, and the tool finds the sign-in in `ToolCtx::resolved`, next to any approval it had. `Rejected` settles the call with the `dismissed` text and `Expired` with the `denied` one, and the run goes on. Allowed calls of the same batch run once the wait resolves, as after an approval. A worker that dies after `ToolAwaited` resumes into the same wait. A rerun may ask again: the tool decides from `ToolCtx::resolved`.

## Workspace crates

| Crate | Purpose | Dependencies beyond workspace crates |
|---|---|---|
| `ecociel-agent-core` | Pure state machine, `Agent`, `ToolSource`, `resolve`, `run_call`, `stop`, `refuse`, `CancelToken`, streamed `Delta`s, async `Hooks`, typed `Resolution` and `Signal`, `RunMeta`, `ResponseFormat`, `CompletionDelivered`, parallel `Effect::Read` batches, IO traits, `MemJournal`, `NoopEngine`, `NoCompact`, and `conformance` | `serde`, `serde_json`, `thiserror` |
| `ecociel-agent-policies` | `DefaultRecover`, `SlidingCompactor`, `AllowRegistered`, `DenyTainted`, `RequireApproval`, `ValidateToolArgs`, `ValidateOutputSchema`, `validate_json`, and `default_hooks` | `serde_json` |
| `ecociel-agent-redact` | Universal and Swiss `Rules`, fuzzy `Finders`, `Pseudonymizer`, streaming `Ring`, `Vault`, and `reveal_text` | `aho-corasick`, `hmac`, `regex`, `serde_json`, `sha2`, `thiserror` |
| `ecociel-agent-anthropic` | `Anthropic` Messages API provider with streaming, thinking and prompt caching over a host `Transport` and `Body` | `base64`, `serde`, `serde_json` |
| `ecociel-agent-openai` | `OpenAi` chat completions provider with streaming over a host `Transport` and `Body` | `base64`, `serde_json` |
| `ecociel-agent-eval` | Intent-based `Scenario`, `Check`, `grade`, `Grader`, `FnGrader`, `JsonFieldGrader`, `Target`, `Local`, `evaluate_with`, `evaluate_suite`, and `SuiteReport` | `serde`, `serde_json`, `thiserror` |
| `ecociel-agent-harness` | Root facade that re-exports `ecociel-agent-core`, optional crates behind Cargo features, and `default_agent` | Workspace crates only |

Depend directly on `ecociel-agent-core` when you want only the three-dependency state machine and runner with no feature unification from sibling crates.
Depend on `ecociel-agent-harness` when you want the facade crate and feature selection.

## Features

All Cargo features on `ecociel-agent-harness` are strictly additive.
Enabling a feature adds re-exports and helpers and never changes the behavior of `Agent::new`.

| Feature | Default | Adds |
|---|---|---|
| `policies` | Yes | `ecociel-agent-policies` (`DefaultRecover`, `SlidingCompactor`, `AllowRegistered`, `DenyTainted`, `RequireApproval`, `ValidateToolArgs`, `ValidateOutputSchema`, `validate_json`, `default_hooks`) |
| `redact` | Yes | `ecociel-agent-redact` (`Rules`, `RuleSet`, `Finders`, `Pseudonymizer`, `Ring`, `Vault`, `MemVault`, `reveal_text`) |
| `anthropic` | No | `ecociel-agent-anthropic` (`anthropic::Anthropic`, `anthropic::Transport`, `anthropic::Body`, `anthropic::RawReply`, `anthropic::Settings`, `anthropic::Thinking`, `anthropic::classify`, `anthropic::build_body`) |
| `openai` | No | `ecociel-agent-openai` (`openai::OpenAi`, `openai::Transport`, `openai::Body`, `openai::RawReply`, `openai::classify`, `openai::build_body`) |
| `eval` | No | `ecociel-agent-eval` (`eval::Scenario`, `eval::Check`, `eval::grade`, `eval::Grader`, `eval::FnGrader`, `eval::JsonFieldGrader`, `eval::Local`, `eval::evaluate`, `eval::evaluate_with`, `eval::evaluate_suite`, `eval::SuiteReport`, `eval::Regression`) |
| `testing` | No | `ecociel-agent-core/testing` (`ScriptedProvider`) |

With both default features enabled (`policies` and `redact`), `default_agent` wires `default_hooks` in the fallback tier and universal `Rules` redaction in one call.
User hooks added with `HookList::push` run in the primary tier; fallback validators still participate through severity merge.

## Bare core and default facade

`Agent::new` starts with `NoopEngine`, `NoCompact`, and an empty `HookList`.
With no hooks installed, `Agent::new` fails closed on every tool call and records `Recovery::GiveUp` on model errors.

`default_agent` builds an `Agent` with universal `Rules` redaction and `default_hooks`.
`default_hooks` installs `DefaultRecover`, `ValidateToolArgs`, `ValidateOutputSchema`, and `AllowRegistered` in the fallback tier.
Add `RequireApproval` or `DenyTainted` with `Agent::with_hook` to gate tools by name or by `Risk`.
Enable Swiss and DACH rules (`AHV`, Swiss phone numbers, German `passwort`) explicitly with `Rules::new().with_swiss()`.
A redaction failure stops the run closed.

## Run one turn

`Agent::run` reads the journal, folds it, asks `next`, executes that step, and appends the result.
`Agent::run` is async, and so are the `Journal`, `ModelProvider`, and `Tool` calls it makes.
The host awaits them on its own runtime.

```rust,ignore
let mut agent = default_agent(MemJournal::new(), Reply, Now);
let run = RunId::new("demo");
let outcome = agent.run(&input(&run), &CancelToken::new()).await.unwrap();
let Outcome::Done(done) = outcome else {
	panic!("run did not finish");
};
let log = agent.journal().read(&run, Seq::new(0)).await.unwrap();
let folded = fold(&run, &log).unwrap();
assert_eq!(folded, done);
assert!(matches!(next(&folded, Timestamp::new(0)), Step::End));
```

The full program is in [examples/one_turn.rs](https://github.com/ecociel/agent-harness-rs/blob/main/examples/one_turn.rs).
It runs with no runtime.
Its model, clock, and journal never wait, so a `poll` helper polls each future once in place of `.await`.

## Anthropic Messages API

The `anthropic` feature adds a provider for `POST /v1/messages`.
The host implements `Transport` and `Body` with its HTTP client and sets the URL, the key and the headers.
The provider streams when the agent has a delta sink and asks for one JSON reply otherwise.

```rust,ignore
let model = Anthropic::new(transport)
    .with_thinking(Thinking::Adaptive(Display::Omitted))
    .with_effort(Effort::High)
    .with_cache(Cache::FiveMinutes);
```

- **API version.** The crate targets `anthropic-version: 2026-10-21`. Its requests are also valid on `2023-06-01`.
- **Temperature.** `Pin::temperature` is sent as given. `2026-10-21` rejects it on every model, so leave it unset there. The call fails with class `Invalid` otherwise.
- **Thinking.** Thinking blocks are kept in the reply's `opaque` field and go back in their place on the next request. The API accepts a block only after the conversation it was made in. A block is left out once a compaction, a tool change or a history edit has changed what came before it. In a run with more than one system message, so does turning caching on or off. Models that take `Thinking::Budget` have no such check, so with it every block goes back.
- **Thinking text.** It never reaches the journal or the delta sink. The guard does not scrub `opaque`, so the provider blanks the text and keeps the signature, which is what the API reads. A host that wants summaries asks for `Display::Summarized` and reads them from the bytes its `Body` returns.
- **Audio.** The Messages API has no audio input. Set `Part::text` to a transcript and the model reads that. A part without `text` is sent as a placeholder that names it.
- **Failed calls.** The result of a call that settled as `ToolOutcome::Failed` is sent with `is_error: true`.
- **Caching.** `with_cache` sends two markers. One is after the first system message, which is `Pin::instructions`, and one is on the last block. A new run with the same tools and instructions reads both from the cache, and the next request of a run reads the whole request before it. Set the instructions for this. Without them, the first marker comes after whatever system message the host sent first, or is left out if there is none. `Cache::FiveMinutes` is for turns less than 5 minutes apart, and `Cache::OneHour` for turns 5 to 60 minutes apart. `Cache::OneHourPrefix` keeps the first marker for an hour and the last for five minutes.
- **What loses the cache.** A change of tools during a run loses all of it. After a system message added during the run, the next request reads only the tools and the first system message, because this crate sends all system text at the front. The same happens on every call if `Hooks::before_model` adds text on every call. That text is gone from the next request, and so is the cache entry that ended after it. Text that should stay is appended as a user message through `Hooks::context`.
- **Usage.** `Usage::input` counts every input token, cache reads and writes included. `Usage::cached` counts the reads and `Usage::cache_written` the writes.
- **Settings.** Each `ModelStarted` records the thinking, effort and cache settings in `RequestRecord::settings`.
- **Not covered.** Server tools, the MCP connector, batches, the Files API, citations and server-side compaction.

## Examples

All 17 runnable programs are indexed in [examples/README.md](https://github.com/ecociel/agent-harness-rs/blob/main/examples/README.md).
Every example runs with no API key.

Run either command to get started.

- Run `cargo run --example demo` to run the default facade end-to-end.
- Run `cargo run --no-default-features --example bare_core` to run the core crate with zero optional features.

## Crate

Current release is `0.7.0`.
See [CHANGELOG.md](CHANGELOG.md) for breaking API notes per release.

Minimum supported Rust is 1.88.
The license is MIT.
