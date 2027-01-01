# Changelog

## 0.8.0

Fixes for parent and child runs and for lost calls, and prompt caching that works across runs. `SCHEMA_VERSION` stays `10`, and journals written by 0.7.0 fold to the same history.

### Added

- `Pin::max_model_losses` caps how many lost model calls one turn sends again. `None` allows 3.
- `ToolTexts::lost` sets the note the model reads after the refusal of a call whose earlier run was lost.
- `WaitId::lost` names the wait a `ToolLost` opens.
- `Anthropic::with_cache` also marks the end of the first system message. A new run with the same instructions and tools reads them from the cache, whatever its other system messages and its history are. Before, it read them only if it also repeated the history of an earlier run. In a cached run with two or more system messages, the thinking that 0.7.0 stored is left out after the upgrade.
- `Cache::OneHourPrefix` keeps the instructions and tools for an hour and the rest of the request for five minutes.
- `Anthropic::with_settings` sets thinking, effort and caching from one `Settings` value.
- `Usage::cache_written` counts the input tokens that a call wrote to the prompt cache, so a host can price them. Anthropic reports it. Journals without it read as 0.
- `RequestRecord::settings` records what the provider sent beyond the request, from the new `ModelProvider::settings`, which gets the arguments of `complete`. `Anthropic` returns its thinking, effort and cache settings, and `WrapModel` those of its inner provider. A host provider that wraps another one has to forward the method. The journal stores the value without the guard, so it must hold no secret.

### Fixed

- A model call that keeps killing its worker no longer repeats without a limit. After the allowed losses the run ends `Failed`, with the number of lost calls as the detail. (#120)
- A call that is denied, rejected, dismissed or proposed after a crash lost an earlier run of it tells the model that the earlier run may have taken effect. Losses recorded by 0.7.0 keep their text, so stored requests still rebuild. (#121)
- A `Signal::value` for a lost call of an untrusted tool taints the run, as the tool's own result does, also when the host sends it and not a person. The eval checks count it too. Calls started by 0.7.0 do not record whether their tool is untrusted, so an answer to one still does not taint. (#122)
- A cancel or a stop records the child of a `start_background` call whose worker died before recording it, so `LineageReader::children` returns the child. (#110)
- A stop or a cancel that loses a write race works out its writes again. It repeated the old ones, so a parent whose child started and reported in between ended without naming that child.
- A child started after its parent was stopped no longer runs. The worker that started it, or the next `run_child`, ends it `Cancelled` and records it on the parent. A parent's `stop` that lands while a `run_child` of a child it does not name yet is starting can still miss that child. (#110)
- An ended child is reported to its parent once, at the seq of its `RunEnded`, so a running parent's model no longer reads the answer twice. Tokens a grandchild reports after that no longer reach the parent, and do not count toward its `budget_tokens`. (#111)
- Workers forked from one process no longer share a claim key, which let both drive a run and run an `Effect::Once` tool twice. (#112)

### Breaking

- `Pin` has `max_model_losses`, `ToolTexts` has `lost`, `Event::ToolStarted` has `untrusted`, and `Event::ToolLost` has `noted`.
- `CallState` has `noted` and `untrusted`, and `RunState` has `model_losses`.
- With `with_cache`, `system` in the body that `Transport::post` gets is an array of text blocks and no longer a string.
- `anthropic::Cache` has the variant `OneHourPrefix`, `Usage` has `cache_written`, and `RequestRecord` has `settings`.
- `EDGES` allows `ChildSpawned` in `Gate`, `Suspended`, `Closing`, `Stopped` and `Failed`. 0.7.0 cannot fold a journal that has one there.

## 0.7.0

Full Messages API support in `ecociel-agent-anthropic` (#114). `SCHEMA_VERSION` stays `10`, and journals written by 0.6.0 fold.

### Added

- `Anthropic` streams. It asks for server-sent events when the agent has a delta sink, and for one JSON reply otherwise.
- Thinking works across tool calls. `with_thinking` sets it, and each thinking block goes back in its place while the conversation before it is unchanged. The journal keeps the signature and never the text.
- A stream that breaks or ends with an error keeps the usage it reported before that.
- `with_effort` and `with_cache` set the effort and prompt caching. `response_format` and `max_tokens` work as before.
- An audio part with `text` is sent as a transcript.
- `Message::failed` marks the answer to a call that settled as `ToolOutcome::Failed`. Anthropic gets it as `is_error: true`. Other providers send what they sent before.
- `RequestHash::of_json` hashes any JSON value.

### Fixed

- Redaction leaves no tail. A password, an `sk-` key, or an email local part of any length is replaced whole. The password and key rules no longer have a length cap, and the streaming `Ring` treats both as open tokens. (#61)
- Secrets after a literal `\n`, `\r` or `\t`, as in JSON text, are redacted. A JWT directly after a word character is too. (#61)
- `Message::name` goes through the guard. A call name does not, because it is a dispatch key. (#61)
- `Usage::input` of an Anthropic reply counts the tokens read from and written to the cache, and `Usage::cached` only the ones read. `Usage::reasoning` counts its thinking tokens.
- The results of parallel calls go to Anthropic in one user message.
- A tool input that is not a JSON object is an invalid call. The run fails it without running it, and the model reads why.
- A reply with tool calls and a stop reason other than `tool_use` no longer runs them. One cut off by the token limit still ends as `Length`, and a refusal as `Refusal`.
- A reply that stopped with `schema_enforcement_failed` is a failed call of class `Transient` that keeps its usage.
- A 429 for a spend limit is `Auth`, not `RateLimit`, so the run does not retry it.
- Blank text blocks are left out of Anthropic requests, and so is a message with nothing else in it.
- `max_tokens` defaults to 16000 for Anthropic when the pin sets none. It was 4096, which thinking alone can use up.

### Breaking

- `anthropic::Transport` has an associated `Body` type and one method, `post(&ctx, body)`. `RawReply` is generic over that body. The host sets the API key in its transport, and `Anthropic::new` takes the transport alone.
- `anthropic::classify` takes the body as `&str`, and `anthropic::build_body` takes `Settings` and whether to stream. `anthropic::parse_response` is gone.
- `Message` has a `failed` field.
- An Anthropic reply's `opaque` holds its thinking blocks, not the message id. The ids in older journals are ignored.

### Known issues

- The known issues of 0.6.0 are still open (#110, #111, #112).

## 0.6.0

Fixes from an audit of the agent loop and its callbacks (#106, #107, #108, #109). `SCHEMA_VERSION` stays `10`, and journals written by 0.5.0 fold.

### Fixed

- Two workers that read the same journal no longer both claim the run and run an `Effect::Once` tool twice. A drive claims at most once, and a drive that finds another worker's claim returns `HarnessError::Fenced`. A worker that wakes from a retry sleep no longer claims the run back.
- A run can be resolved, stopped and cancelled after a due timer expired beside an open approval, and after its worker died between `RunStarted` and its claim. Both writes now go in at the journal's epoch.
- `RequireApproval` names its wait `approve-{turn}-{call id}`, so a redelivered approval cannot approve a later call that reuses the id.
- A call keeps its arguments once a person has approved it or it has started. A hook that rewrote them on a rerun, after a crash or a sign-in, made the call run with arguments nobody approved, pay twice, or fail every drive of a `start_background` call with `Idempotency`.
- A parent recovers a child that ran before the parent recorded it. `unfinished_children` also returns an ended child whose parent never recorded the end, and `run_child` on it delivers the report. A child that reports before its `ChildSpawned` is billed once.
- A token that fires during `start_background` leaves no child the parent does not name.
- A cancel that waits for an unknown outcome is journaled on `ToolLost`. The run ends `Cancelled` once the host answers, whichever worker drives it.
- A reply with an empty or a repeated tool call id is a failed model call of class `Invalid`. Its usage counts, and the run ends unless a `recover` hook retries. It returned `IllegalTransition` on every drive and billed each one.
- A tool may wait on a child that has already finished. It failed with `IllegalTransition`.
- A `Read`, `Idempotent` or `Atomic` call that runs again after a crash keeps its idempotency key, as `Effect` documents. It keeps the key when that rerun has to wait for a sign-in first.
- A compaction whose `recover` hook always answers `Fallback` ends after the pinned model's attempts plus one call for each fallback model.
- The error text of an untrusted tool taints the run, as its content does. It reached the model without a taint, so `DenyTainted` let the next call through.
- `DefaultRecover` asks the compactor whether a long history can shrink, so a `SlidingCompactor` with its own `keep` compacts.
- `Pin::max_repeat_calls` counts calls with unreadable arguments. A context hook named `compact` has the edit cap of any other hook.
- A call that may have run reads as an unknown outcome, not as skipped, when the run stops before its result is recorded.
- A call that keeps asking for a timer that is already due reruns once per drive, then the run parks. A retry runs after its sleep even when the host's clock stands still.
- Each steer of a reopened wait is recorded on the parent. Repeating a steer of a wait that a tool opened is `Ok`. A repeated steer no longer drives the child, so it leaves the child to its worker.
- A token that fires in a drive that has not claimed the run ends it for the worker that drives it, which got `HarnessError::Idempotency`. A replaced worker's panic in `run_child` no longer ends the child its takeover drives.
- The eval checks tell two calls of one run apart when a later reply reuses a call id. `NoWriteWithoutHuman` passed when only the first of the two calls was approved.

### Breaking

- `Event::ToolLost` has a `cancelled` field, `CallState` has `key`, `lost` and `fixed`, and `RunState` has `cancelled`.
- `run`, `signal`, `steer` and `run_child` return `HarnessError::Fenced` when another worker claims the run. They claimed it back before.
- `Outcome::Parked` can hold a timer wait that is already due. Drive the run again to expire it.
- A host that builds the wait id `approve-{call id}` itself must add the turn, or read the id from the wait. A run that parked on an old id asks for its approval once more.
- A failed call of an untrusted tool, a timeout included, taints the run. `DenyTainted` then blocks later calls it did not block before.

### Repair

0.5.0 could leave a parked run that nobody can resolve or stop: `resolve` returns `Unavailable` and `stop` returns `Fenced(n)`. Append `RunClaimed { epoch: n }` to its journal at epoch `n`, and the run goes on.

### Known issues

- A cancel or stop after a worker died while starting a child can leave a child the parent does not name (#110).
- An ended child can be reported to its parent twice (#111).
- Workers forked from one process can share a claim key (#112).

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
