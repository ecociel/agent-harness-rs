# Changelog

## 0.5.0

Features a host needs to run every agent turn through `Agent::run` (longshift#1053): streaming, cancellation, host stops, per-step tools, proposals, tool-opened waits, and an OpenAI-compatible provider.

### Added

- `ecociel-agent-openai` behind the `openai` feature: an OpenAI-compatible chat-completions provider with SSE streaming, error classification, and a host-supplied `Transport` (#92, closes #78).
- Model text deltas reach the host during a model call through `Agent::with_delta_sink` and `ModelContext.deltas`. With a guard `Engine`, deltas are redacted like the journal (#89, closes #77).
- `CancelToken` cancels a run while a model or tool call is in flight. After `cancel` returns, no delta reaches the sink (#97, closes #79).
- `Agent::stop` and `Agent::refuse` stop or refuse a run with a reason and a `detail`. `ModelFailed.message` keeps the scrubbed provider error, and `StopReason::Denied` is new (#98, closes #86).
- `ToolSource` is asked for specs before each model call and for each call's tool. `ToolCtx` gives a tool its run, call, key, gate tags and resolved waits. `ToolOutput.meta` journals host data the model never sees (#99, closes #82).
- `Gate::propose` settles a call as proposed without running it, and `Gate::with_arguments` rewrites the arguments that run. `Pin::stop_on_reject` ends the run when a person rejects an approval, and `Pin::texts` sets the texts the model reads for settled calls (#100, closes #81).
- `ToolError::Await` lets a tool open a wait, such as a connector sign-in, and the call runs again once the wait resolves. It is journaled as `ToolAwaited` with tags (#101, closes #80).
- `Agent::run_call` runs a stored call without a model. The free function `resolve` resolves a wait from the journal alone (#102, closes #87).
- `ModelStarted` stores a `RequestRecord` instead of the whole request. `RequestRecord::rebuild` and `requests` rebuild the exact request, checked by a canonical hash (#94, closes #83).
- A reply cut off at the token limit or refused answers its tool calls as skipped. Anthropic `model_context_window_exceeded` maps to `Length` (#85).

### Fixed

- A reply whose every tool call has unreadable arguments goes back to the model with each call's error. It failed the run with `IllegalTransition { from: Model, event: "model_done" }` (#105).

### Breaking

- `Agent::run`, `signal`, `steer` and `run_child` take a `&CancelToken`. `Agent::cancel` is removed; use `stop(run, StopReason::Cancelled, None)`.
- `Tool::call(ctx: ToolCtx, args)` returns `ToolOutput`. `Tool::execute`, `ToolCallMeta`, `ToolRegistry::call`/`execute` and `ToolError::Unknown` are removed. `Agent::with_tools` takes any `ToolSource`.
- `ToolOutcome::Ok` has a `meta` field. `ToolCall` has an `invalid` field for unreadable argument JSON.
- `HarnessError::StaleSignal` is replaced by `ResolveError::{NoSuchWait, AlreadyResolved, Harness}`.
- `RunStopping` and `RunEnded` carry `detail`. `ModelStarted` carries a `RequestRecord`.
- `SCHEMA_VERSION` is `10`. Journals written by earlier versions do not fold.

## 0.4.0

Workspace version bump for the state-machine and callback audit in [#69](https://github.com/ecociel/agent-harness-rs/issues/69).
`0.3.0` on crates.io already shipped without these fixes, so this release carries the audit work.

### Breaking

- `EventSink::emit` takes `&self` and `&RunId` (was `&mut self` only). Child start, parent completion, and catch-up now emit the same records as other journal writes.
- `start_child` always journals at `Epoch(0)` (no parent claim epoch parameter).
- `HookList::before_tool` / `check_output` compose by severity across primary and fallback hooks instead of first-`Some`-wins.
- `SCHEMA_VERSION` is `2` (`BeforeRunPassed`, `ModelDone.finish`, and related fields).

### Fixed

- Epoch fencing on journal idempotency, claim recompute after conflict, and child journals that no longer fence permanently after parent resume.
- `before_run` runs once before turn 1 against journaled scrubbed history.
- Wait and call transitions: claim leaves waits/calls alone, scoped idempotency keys, granted gates, child wait clearance, deferred user messages past tool replies, unique `CallId`s.
- Compaction keys use `target_turn`; fail when `compact_now` has no plan; deduped fallbacks with index-based progression.
- Journal pre-fold validation and conflict when taint or usage drifts before model/tool start.
- Run and child outputs only on `StopReason::Completed`; child usage credited as deltas; redaction and fenced parent completion paths notify the parent.
- Noted cleanups: `RunEnded.reason`, timer waits with `CallId`, `WrapTool` observe path, `EDGES`, schema checks, `NoSuchRun`, per-turn context edit cap.
- Consider follow-ups: execute refusal journaling, `Response.finish` stop reasons, sliding compact tool accounting, scrub-once requests, sleep remaining duration, background retry and steer targeting.
