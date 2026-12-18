# Rust agent-harness: Phase 1 design (Phase 0 draft)

Status: draft for Jan. Nothing built, no repo created, nothing published. Written 16 Dec 2026 against `ecociel/longshift` main 7b7ca10 and Go `ecociel/agent-harness` e2ecb83.

Goal: a generic Rust harness crate with a durable journal, pure `fold`/`next`, pure hooks, background child runs with durable completion wakes (Phase 2) and the PII redaction ring with a `Vault` trait (#999). Phases 1 to 3 happen in a new public repo, Phase 4 adds it to Longshift as a dependency and wires it into `box-host`, and Phase 5 adds intent-level evals.

## 1. Decisions

1. **Crate name: `ecociel-agent-harness`.** Checked on crates.io on 16 Dec 2026:
   - `agent-harness`: taken (getlatentic, 1029 downloads)
   - `agent-harness-rs`: taken (yifanes, 633 downloads)
   - `ecociel-agent-harness`: free
   - `agentharness`: free
   - `nano-harness`: free
   - `longshift-harness`: free
   - `harness-core`: taken
   - `harness-rs`: taken

   `ecociel-agent-harness` names the owner and does not tie the generic crate to Longshift or nano. The repo can still be `ecociel/agent-harness-rs`, because the repo name and crate name need not match. `gh api repos/ecociel/agent-harness-rs` returns 404, so the repo name is unused.
2. **One crate, not a workspace.** Modules are listed below. A Postgres `Journal` lives in Longshift (Phase 4), not in the public crate, so the crate has no sqlx dependency.
3. **The journal is the only truth. `RunState` is computed and never stored.** Live execution, resume and crash recovery all take the same path: read, fold, next, do, record.
4. **Hooks see `&RunState`.** They return decisions, and the runner records those decisions. Replay never calls a hook, the model or a tool. Sinks observe, and they are not hooks.
5. **Typed enums everywhere.** `Event`, `State`, `Step`, `Decision`, `Verdict`, `Recovery`, `Wait`, `ToolOutcome`, `StopReason` and `ErrorClass` are enums. There is no flat struct with a string kind, and no zero value that means allow.
6. **Dependencies are explicit.** The journal, provider, tools, hooks, redactor, clock and sinks are fields of `Agent`. Nothing travels through task-local values.
7. **Background child runs use the same core.** A child is an ordinary run whose start records its parent. The completion wake is a durable event in the parent journal. There is no second execution model.
8. **The redaction ring wraps `record`.** Every event is redacted before it is appended. A redaction or vault error stops the run (fail closed).
9. **`#![forbid(unsafe_code)]`.** Errors use lowercase messages without punctuation, Go style.
10. **Async at the edges only.** Sync code is pure and does no IO: `fold`, `next` and hooks. Every trait that may do IO is async: `Journal`, `ModelProvider`, `Tool`, `Vault`, `Compactor`, `EventSink`, and the `ModelObserve` and `ToolObserve` observers. The crate has no runtime; a host executor drives the futures.

## 2. Crate and module layout

```
ecociel-agent-harness/
  src/lib.rs            re-exports, #![forbid(unsafe_code)], //! docs
  src/ids.rs            RunId, CallId, Seq, Epoch, IdemKey, ChildKey (branded newtypes)
  src/error.rs          HarnessError
  src/model/mod.rs      Message, Part, Request, Response, Usage, ErrorClass, trait ModelProvider
  src/tool/mod.rs       ToolSpec, Risk, Effect, trait Tool, ToolRegistry, ToolOutcome
  src/event.rs          Event enum, Recorded { seq, at, event }, SCHEMA_VERSION
  src/state.rs          State enum, EDGES table, legal(from, event)
  src/fold.rs           RunState, fold_one, fold, next
  src/hooks.rs          trait Hooks with default no-op methods, Decision, Verdict, Recovery
  src/redact/mod.rs     rules, redact, redact_json
  src/redact/pseudonym.rs  tokens ⟦class:hmac⟧
  src/redact/finder.rs     dictionary and fuzzy terms
  src/redact/vault.rs   trait Vault, MemVault
  src/journal/mod.rs    trait Journal, optional LeaseJournal, LineageReader
  src/journal/memory.rs MemJournal
  src/journaltest.rs    conformance suite, run against any Journal
  src/run.rs            Agent, Input, the runner shell (record = redact, check edge, append, adopt, emit)
  src/background.rs     spawn, status, steer, cancel, completion, lineage
  src/sink.rs           trait EventSink
  src/testing.rs        ScriptedProvider
  src/eval/             scenarios and checks (Phase 5)
```

Dependencies: `serde`, `serde_json`, `thiserror`, and for async, native `impl Future` in traits, with no runtime, `futures-core` or `async-trait` (MSRV 1.88, matching Longshift's `rust-version`). Redaction adds `regex`, `hmac` and `sha2`. Dev dependencies: `proptest` for tests. Tests drive futures with a no-op waker, not `tokio`. Longshift uses edition 2021 and `MIT OR Apache-2.0`, and the crate should match both.

## 3. Core types

### 3.1 Journal events

One variant per Go kind, plus the background kinds. Ephemeral sink events (`delta`, `hook`) are not journaled.

```rust
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Event {
    RunStarted { input: RunInput, pin: Pin, parent: Option<ParentRef> },
    RunClaimed { epoch: Epoch },                 // fence for the previous worker
    HistoryEdited { hook: String, edit: HistoryEdit },
    ModelStarted { turn: u32, attempt: u32, request: Request },
    ModelDone { turn: u32, reply: Message, usage: Usage },
    ModelFailed { turn: u32, class: ErrorClass, recovery: Recovery },
    ModelLost { turn: u32 },
    ToolGated { call: CallId, decision: Decision, by: Option<String>, tags: Vec<Tag> },
    ToolStarted { call: CallId, effect: Effect, key: IdemKey },
    ToolDone { call: CallId, outcome: ToolOutcome },
    ToolLost { call: CallId },
    WaitResolved { wait: WaitId, signal: Signal },
    OutputChecked { verdict: Verdict },
    RunStopping { reason: StopReason },
    RunEnded { reason: StopReason, output: Option<String> },
    // background child runs (Phase 2)
    ChildSpawned { child: RunId, key: ChildKey, task: ChildTask },
    ChildSteered { child: RunId, message: String },
    ChildCancelRequested { child: RunId },
    ChildCompleted { completion: Completion },   // written to the PARENT journal
    CompletionDelivered { child: RunId, completion: Seq },
}
```

Every `Recorded` carries `schema: u16`. Unknown fields are ignored, and an unknown `kind` is a decode error, not a silent skip.

### 3.2 Run state

```rust
pub enum State { Start, Compose, Model, Gate, Tools, Verify, Suspended, Closing, Done, Stopped, Failed }
```

This is Go's 12 states without `body`, which exists only for composite runs. Composites are out of scope until Longshift needs them. `EDGES: &[(State, EventKind, &[State])]` is data, and a test keeps the docs table equal to it, as Go's `TestTheDocsMatchTheTable` does.

```rust
pub struct RunState {
    pub id: RunId,
    pub state: State,
    pub seq: Seq,
    pub epoch: Epoch,
    pub pin: Option<Pin>,
    pub parent: Option<ParentRef>,
    pub history: Vec<Message>,
    pub turn: u32,
    pub pending_model: Option<PendingModel>,
    pub calls: Vec<CallState>,          // per call: gated?, started?, outcome?
    pub waits: Vec<Wait>,
    pub children: BTreeMap<RunId, ChildState>,
    pub undelivered: Vec<Completion>,
    pub stop: Option<StopReason>,
    pub usage: Usage,
}

pub struct CallState { pub call: ToolCall, pub decision: Option<Decision>, pub started: Option<Effect>, pub outcome: Option<ToolOutcome> }
pub enum Wait { Approval { call: CallId }, Connector { call: CallId }, User { id: WaitId }, Timer { until: Timestamp }, UnknownOutcome { call: CallId }, Child { child: RunId } }
```

### 3.3 Tool call outcomes

```rust
pub enum ToolOutcome {
    Ok { content: String },
    Denied { reason: String },
    Cancelled,
    Proposed { approval: String },       // Longshift proposal: recorded, not run
    Failed { message: String },
    Unknown,                              // started, no result after a crash; Go: tool.lost
}
pub enum Effect { Read, Idempotent, Once, Atomic }
pub enum Risk { Read, Write, Dangerous }
```

`Unknown` on an `Effect::Once` call opens `Wait::UnknownOutcome`. On `Read` or `Idempotent` the call runs again under the same `IdemKey`. This matches `box-host`'s `OUTCOME_UNKNOWN` text in `crates/box-host/src/turn.rs:45`.

### 3.4 Decisions

```rust
pub enum Decision { Allow, Deny { reason: String }, Await { wait: Wait }, Halt { reason: StopReason } }
pub enum Verdict { Accept, Revise { output: String }, Block { reason: String } }
pub enum Recovery { Retry { after: Duration }, Fallback { model: String }, GiveUp }
pub enum StopReason { Completed, MaxTurns, MaxRepairs, BudgetExhausted, Guardrail, Policy, LoopDetected, Cancelled, Failed, Refused, Truncated, Suspended }
```

There is no default of `Allow`. A hook that has nothing to say returns `None`.

## 4. Pure functions

```rust
/// Applies one recorded event. Rejects an event whose edge is not in EDGES.
pub fn fold_one(state: RunState, rec: &Recorded) -> Result<RunState, FoldError>;

/// Rebuilds state from a journal prefix. fold(&[]) is RunState::new(id) in State::Start.
pub fn fold(id: &RunId, events: &[Recorded]) -> Result<RunState, FoldError>;

/// Decides the next step from state alone. No IO, no clock, no randomness.
pub fn next(state: &RunState) -> Step;

pub enum Step {
    Start,                                   // record RunStarted
    Compose,                                 // Context + BeforeModel, then the model call
    LoseModel,                               // a started model call has no outcome: record ModelLost
    Gate { calls: Vec<CallId> },             // BeforeTool on each
    Execute { calls: Vec<CallId> },          // run these (reads in parallel)
    LoseTools { calls: Vec<CallId> },        // started calls have no outcome
    Verify { output: String },               // CheckOutput
    DeliverCompletions { completions: Vec<Completion> }, // Phase 2: fold child results into history
    Close,                                   // AfterRun, then RunEnded
    Park,                                    // suspended: waits are open
    End,                                     // terminal
    Limit { reason: StopReason },
}
```

Contract:
- `fold` is a left fold of `fold_one`, so `fold(prefix + suffix) == fold_one*(fold(prefix), suffix)`.
- `next` is a function of `RunState` only. The runner executes the step and appends the result. Recovery calls the same `next`.
- Time enters the journal only as recorded timestamps, so a timer wait resolves through a recorded `WaitResolved`.

## 5. Pure hooks

```rust
pub trait Hooks: Send + Sync {
    fn before_run(&self, s: &RunState, input: &RunInput) -> Option<StopReason> { None }
    fn context(&self, s: &RunState, history: &[Message]) -> Option<HistoryEdit> { None }
    fn before_model(&self, s: &RunState, req: &mut Request) {}          // not recorded; the final request is stored in ModelStarted
    fn after_model(&self, s: &RunState, reply: &mut Message) {}
    fn recover(&self, s: &RunState, err: &ModelError) -> Option<Recovery> { None }
    fn before_tool(&self, s: &RunState, call: &ToolCall) -> Option<Decision> { None }
    fn after_tool(&self, s: &RunState, call: &ToolCall, out: &mut ToolOutcome) {}
    fn check_output(&self, s: &RunState, output: &str) -> Option<Verdict> { None }
}
pub trait Redactor: Send + Sync {           // the ring, not a step
    fn redact(&self, text: &str) -> Result<String, RedactError>;
    fn redact_json(&self, v: &mut serde_json::Value) -> Result<(), RedactError>; // strings, keys, number text, #999 Q6
}
```

Rules:
- Hooks run in list order. The first `Some` from `before_tool` or `recover` wins, and the deciding hook's name is recorded.
- `WrapModel` and `WrapTool` are middleware around IO, so they are not hooks. Each takes a small observer with async `before` and `after` (no-op defaults), so an observer can export without blocking the executor. `WrapModel` awaits `before` on the scrubbed request, then `ModelProvider::complete`, then `after` with the result. Anything a host injects in that `before` is not redacted and is trusted host code. `WrapTool::before` sees only the journaled, redacted arguments. Reveal stays immediately before the leaf `Tool::call`. `ToolObserve::after` sees that leaf's raw `Result` before the runner redacts the outcome for the journal. The observer is trusted host code, with the same trust as the tool. It must not log or export that content. Metrics use the outcome's kind and length. Wrappers never write the journal. Timing uses the host clock the observer holds, not wall time inside the crate. `Tool` stays `dyn` because the registry mixes tools. `ModelProvider` stays `impl Future`, so `WrapModel` needs no `dyn`.
- Purity is enforced by `&RunState`. The modified reply or result is what gets recorded.
- After-run observation is an `EventSink` on `RunEnded`. A hook that returns `()` can only act through side effects, so `after_run` is not a hook.
- `EventSink::emit` is async and returns a boxed future, because `Agent` holds `Box<dyn EventSink>`. The runner awaits each sink in order after an append, so a slow sink delays its own run; a sink that may be slow hands events to a queue. An `Err` or a panic, while building or polling the future, is dropped and the next sink still runs. Delivery is at most once: dropping the run future mid-delivery skips the rest, and the journal stays the record.

## 6. Durable journal

```rust
#[async_trait]
pub trait Journal: Send + Sync {
    /// Appends events at expected_seq. Returns the seq of the last event.
    /// Idempotent: the same (run, idem) with the same events returns the first result.
    /// Conflicts: a different writer at expected_seq -> Err(Conflict); an older epoch -> Err(Fenced).
    async fn append(&self, run: &RunId, expected_seq: Seq, epoch: Epoch, idem: &IdemKey, events: &[Event]) -> Result<Seq, HarnessError>;
    /// Reads events with seq > after, in order.
    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError>;
}

#[async_trait]
pub trait LeaseJournal: Journal {             // explicit capability, not discovered
    async fn claim(&self, run: &RunId, worker: &WorkerId, ttl: Duration) -> Result<Epoch, HarnessError>;
    async fn renew(&self, run: &RunId, epoch: Epoch) -> Result<(), HarnessError>;
    async fn due(&self, now: Timestamp, limit: usize) -> Result<Vec<RunId>, HarnessError>; // crash sweep and timers
}

#[async_trait]
pub trait LineageReader: Journal {
    async fn children(&self, parent: &RunId) -> Result<Vec<RunId>, HarnessError>;
}
```

- The fence is unique `(run_id, seq)`, as in Go. `idem` is derived from the run, the step and the turn, so a retried append after a lost acknowledgement does not write twice.
- An append is all or nothing.
- `MemJournal` implements all three traits. `journaltest::run(&dyn Fn() -> J)` checks round-trip, ordering, conflict, fencing, all-or-nothing, idempotent retry, concurrent writers and lineage. It includes crash sweeps that stop before and after each append.
- Phase 4 open point: `box-host` already fences writes with `Held`/`epoch` on `turn_event` (`crates/box-host/src/store/mod.rs:397`, `crates/cell-store/migrations/007_records.sql`). The Postgres `Journal` should reuse that epoch rather than add a second lease.

## 7. Background child runs and durable completion wake (Phase 2)

- **Spawn.** The parent tool `start_background(task)` derives `child = child:{parent}:{call}` from the tool `CallId`. It starts the child with `RunStarted { parent }` first (idempotent on `{child}:start`), then the runner appends `ChildSpawned` on the parent with the tool result. Only the runner writes the parent journal, so a tool cannot conflict with the next parent seq. A retry derives the same id. A crash after the child start and before the parent record leaves a child that names its parent; the retry is a no-op on the child start, and the orphan sweep covers a never-retried call.
- **Run.** The child is claimed and advanced by the same runner. After a crash, `due()` returns it, so it resumes without polling.
- **Completion.** When the child reaches `Done`, `Stopped` or `Failed`, or parks on an approval or unknown outcome, its runner appends `ChildCompleted { completion }` to the **parent** journal at the parent's current epoch, with no claim, and `idem = {parent}:child:{child}:{child_end_seq}`. The write is at-least-once. The fold keeps one `undelivered` entry per `(child, end_seq)`, including when that pair is already delivered. A parent parked on `Wait::Child` for that child drops the wait in the same fold. A terminal parent records the event, stays terminal, and is not woken. A `Conflict` on the parent's own append folds the records that won the seq and retries the same events and idem key when each one is still legal. An event that is no longer legal is a `Conflict`, and the loop reloads.
- **Wake.** The crate exposes `trait Waker { fn wake(&self, parent: &RunId, c: &Completion) -> impl Future<Output = ()> + Send; }`. Delivery is a hint, called after the completion is durable. `undelivered_parents` scans the run list the host supplies and returns parents whose `undelivered` list is not empty, so a lost wake is recovered. In `box-host`, the waker queues a wake turn for the parent agent, following the peer reply pattern (`crates/box-host/src/peer.rs`, `wake_kind: "peer"` in `crates/box-host/src/lib.rs:3664`).
- **Steer and cancel.** `steer` appends `ChildSteered` to the parent at the parent's epoch, with no claim, idem `{parent}:steer:{child}:{message}`. It then calls `signal` on the child's open `Wait::User`, with the message as the signal value. The same signal again is `Ok` and does not append a second `WaitResolved`. `cancel_child` appends `ChildCancelRequested` (idem `{parent}:cancel-child:{child}`) and cancels the child, which records `RunStopping`. Both events are legal on a terminal parent and leave it terminal, so cancel still reaches the child after the parent has ended.
- **Isolation.** `run_child` catches a panic from the child run with `catch_unwind`. The child is journaled `RunStopping` then `RunEnded` with `Failed`, and `ChildCompleted` is still appended to the parent. `Pin.max_child_depth` and `Pin.max_children` cap nesting. Depth is the number of `ParentRef` links from the run to a root, plus one for the child being started. There is no depth counter. Exceeding a cap journals `ToolDone { Failed }` with `child depth cap exceeded` or `child fan-out cap exceeded` and starts no child.
- **Budget.** `Pin.budget_tokens` is an optional cap on cumulative `Usage::total` (input + output) for one run. `next` returns `Limit { BudgetExhausted }` only when a new turn would open and the folded usage is at or over the cap, the same rule as `max_turns`. A retry or a lost-model re-run of the current turn is not blocked. `Pin.max_tokens` stays the per-call request ceiling and is not a budget. Per-user-day and org-month caps are host policy (see Go `hooks/budget` pools and Longshift `control-api` place limits) and are out of scope here.
- **Loop detection.** Fold tracks a consecutive streak of identical tool calls (same name and JSON arguments) across model replies. `Pin.max_repeat_calls` is the streak length that is still allowed; when a reply makes the streak longer, `next` returns `Limit { LoopDetected }` from `Gate` or before `Execute`, so the tool does not run. A different name or arguments value resets the streak to one. A text-only reply clears it, because producing text is a different action. `None` (the serde default) leaves detection off so old journals and callers that do not opt in keep running; a fixed default N would change replay of those journals.
- **Recover.** When the model fails and no `Hooks::recover` returns `Some`, `recover::default_recover` chooses a `Recovery` that is journaled on `ModelFailed` (`hook: None`). Fold only replays that decision. Transient, rate-limit, and unknown classes retry with exponential backoff (200ms base, 20s cap) plus jitter derived from run id and attempt, so a replay picks the same delay. A rate-limit error with `retry_after` uses that duration instead. `Pin.max_model_attempts` caps tries on the pinned model (`None` means 3). After those are spent, `Pin.fallback_models` are tried in order, one call each, via `Recovery::Fallback` / `model_override`, which clears when the turn ends. Auth, invalid, content, and internal failures give up. Context-length gives up unless compaction is on; then it retries once so the runner can compact. A user recover hook still wins (first `Some`).
- **Compaction.** `Pin.compact_tokens` (`None` = off, so old journals fold unchanged) is checked when a new turn opens, like the turn cap and the budget. Over the estimate, `next` returns `Compact` before `Compose`. The runner asks a host `Compactor` (not a `Hooks` method: hooks are sync and do no IO, and the summary is a model call) with a request scrubbed like any other model request. The reply is one `HistoryEdit` (`hook: "compact"`) that replaces everything except leading system messages and the last 6 messages. A tool result pulls the cut back so a call stays with its results. Pin instructions are not in the history, so they stay. The edit carries the summary `Usage`, which fold adds to the run. The idem key is `{run}:compact:{turn}`, so a crash after the summary call and before a durable append retries the same key and does not write a second edit. A different summary on that retry is `Idempotency`; the compactor should be deterministic for a given scrubbed request. A failed summary records `RunStopping` `Failed` so `next` does not ask again. A context-length failure with compaction enabled sets `compact_now` and retries with no delay. Fold records the turn the edit covers (`block_through`); a second context-length while that turn is still open gives up. The block clears when a later turn starts. Fold only replays the edit and never calls the compactor.
- **IO wrappers.** `WrapModel` and `WrapTool` sit in the `Agent` model slot and the tool registry. Each has a small observer with async `before` and `after` (no-op defaults). `before` runs after scrub and sees redacted input. `ToolObserve::after` sees the unredacted tool output and is trusted like the tool. They do not append. See the hooks rules.
- **Attachments.** A `Message` may carry `parts` (image, audio, or document). Each part has a media type and either a host `reference` or live `bytes`. The journal serializes only the reference (`bytes` is `#[serde(skip)]` and cleared on scrub), so inline payloads never bloat history. Old messages without `parts` fold unchanged. Text on the message and on part captions is scrubbed as today. Binary payloads cannot be scrubbed, so a part without a reference fails scrub (`HarnessError::Redaction`). Compaction's `estimate` adds a fixed cost per part plus metadata length; `transcript` writes `[kind media_type ref]` markers and never panics on non-text parts.
- **Anthropic provider.** Behind the `anthropic` cargo feature (off by default). Request building and response parsing are pure functions over JSON. A thin `Anthropic<T: Transport>` implements `ModelProvider`; the host supplies HTTP. The API key is passed to the transport and never logged or journaled. Image and document parts become Messages API blocks (URL when only a reference is present, base64 when live bytes are filled). Tool calls map to `tool_use` / `tool_result`. `stop_reason` maps onto `FinishReason`. Usage folds cache creation and read tokens into `Usage.cached`. HTTP 429 is `RateLimit` (with retry-after), 529 and other 5xx are `Transient`, context-length messages are `ContextLength`, 401/403 are `Auth`, and other 4xx are `Invalid`.
- **Taint and approval re-check.** `ToolSpec.untrusted` defaults off, so old specs fold unchanged. When that tool returns content, `ToolDone.untrusted` is set and fold sticks `RunState.tainted`. The flag is the journaled fact. Replay does not consult the registry. `before_tool` already sees `RunState`, so a gate hook can `Await`, `Deny`, or `Halt` a risky call once the run is tainted. At execution, before `ToolStarted`, the runner calls that hook again. Abstain, `Allow`, or an `Await` for the same wait that fold stored on the call as the grant means the call still runs. A different wait is a fresh ask. A `Deny` journals `ToolDone` `Failed` with the hook's reason and does not call the tool. A new `Await` journals a fresh `ToolGated` and parks. A `Halt` journals the fresh `ToolGated` so fold takes the same Closing path it takes at Gate, and the tool is not called. An expired approval signal never becomes `Allow`. Fold records `Denied` and execution does not start. An already-allowed call whose policy still allows is run on resume.
- **Child authority.** At spawn the runner derives the child `Pin` from the parent pin, the parent's spent usage, and optional limits on the `start_background` arguments, then journals that pin on the child's `RunStarted`. Replay folds the pin and does not derive it again. A different pin on the same `{child}:start` key is `Idempotency`. Each optional cap is the minimum of the parent and the request. `None` on one side keeps the other side's value. `max_turns` is always set, so a missing request keeps the parent's number and a larger request is clipped. `budget_tokens` is the minimum of the request and the parent's remaining budget (`budget - usage`, or the request when the parent is uncapped). `fallback_models` keeps the request order and drops models outside the parent's model and fallback list. Other pin fields stay the parent's, so a child cannot add tools or raise a ceiling the request does not name. The child `RunStarted` records `tainted` when the parent is tainted. `ChildCompleted` carries the child's `Usage` (serde default zero, so an old completion adds nothing) and `untrusted` when the child is tainted. Fold adds that usage once and sticks parent taint from the result. Child taint does not otherwise move up. `run_child` uses the same `Hooks` as the parent. There is no per-child hook list.
- **Foreground subagent.** Proposed answer to #1000 Q6: keep it as a parent that parks on `Wait::Child` until completion. That is one mechanism.

## 8. Redaction ring and Vault (#999)

```rust
pub trait Vault: Send + Sync {
    /// Latest put wins. A token keyed on an entity keeps its token when renamed.
    fn put(
        &self,
        token: &Token,
        value: &str,
    ) -> impl Future<Output = Result<(), VaultError>> + Send;
    fn get(
        &self,
        token: &Token,
    ) -> impl Future<Output = Result<Option<String>, VaultError>> + Send;
}
```

`Vault` uses the same `impl Future + Send` shape as `Journal`. No `async_trait`, and no runtime in this crate.

- **Rules.** Regex rules give `[redacted:<name>]` for credentials (always) and for PII classes: email, IBAN, Swiss AHV, Swiss phone, card. A card candidate also passes Luhn, an AHV candidate passes the EAN-13 check, and an IBAN candidate passes mod-97. `Class` order breaks an equal-length overlap. A rule error returns no text. A private key runs from `BEGIN` through the matching `END`, or through the end of the text when no `END` follows. AHV also accepts those 13 digits undotted or separated by spaces. Other credentials are `bearer`, `aws_key`, `github_token`, `slack_token`, and `jwt`.
- **Pseudonyms.** PII becomes `⟦class:hmac⟧`. The tag is 16 hex characters, the first 8 bytes of HMAC-SHA256 over the class and the normalised value, with a caller-supplied per-tenant key. Email is lowercased. IBAN, AHV, and card drop spaces, dots, and dashes. A Swiss phone becomes E.164 `+41...`. The vault stores the placeholder and the matched text. Latest put wins. Credentials stay `[redacted:<name>]` and are not stored. A vault error returns no text. `Finders` is built once from caller terms. A dictionary match is a whole word after lowercasing, writing ü ä ö ß as ue ae oe ss, and folding a whitespace run of at most 16 bytes into one space. `select` keeps the longest span. An equal-length regex hit beats a finder hit. The hmac input is the term lowercased with its whitespace collapsed, so a typo and the spelling share one token. A term under 5 runes is exact. A term of 5 to 8 runes allows one Levenshtein edit, and a longer term two. The OCR pairs rn/m, ii/ue, 0/o, and 1/l are folded before the exact match and before the edit check, so they cost nothing on either path. A whitespace run longer than 16 bytes is a gap a match cannot cross.
- **Reveal.** `RevealPaths` on a tool spec lists JSON pointers. The runner restores vault values on those paths only, on a copy, immediately before `Tool::call`. Journaled arguments stay tokens. A missing path, a non-string, or a missing vault entry fails that call with `reveal failed` and does not pass the token through. `reveal_text` does the same for one string for a trusted reader and is not called by the runner.
- **JSON.** `redact_json` and `pseudonymize_json` walk decoded strings, object keys, and the decimal text of numbers, including a string that contains a line break. A matching number becomes the replacement string. Two keys that land on the same replacement are an error. With pseudonyms that is two equal normalised values. That closes the CA H3 gap (#999 Q6).
- **Streaming.** `Ring::push` takes a text delta and returns `Piece` values that will not change. `finish` returns the rest. The pieces come from the same `select` as `redact` and `Finders::redact`. `Piece::Text` is emitted as-is. `Piece::Match` carries the raw span, the class, and, for a dictionary term, the canonical spelling. The caller writes `[redacted:class]`. A later pseudonym pass replaces that same match, hashing `canonical` when it is set and normalising `raw` otherwise, without a second hold-back. The hold is the longest bounded rule match, or the longest finder span, whichever is larger. A finder span counts the folded term, its edits, the following rune, and at most 16 raw bytes per folded rune. With no finders the hold is 680 bytes, from the password rule. A private key is held from `BEGIN` until `END` or `finish`, and that body is not capped. A github token, slack token, jwt, or bearer token can grow without a cap. Once that match is longer than the hold, the ring emits one placeholder and withholds the rest of the match, so the raw token does not leave. A jwt can also stay open through a first segment longer than the hold, before the second dot arrives. That run is redacted the same way, including when the dots never arrive. The unreleased suffix stays under twice the hold, plus the delta being pushed, except for an open private key, which is buffered until `END` or `finish`. `ModelProvider::complete` returns one response. The runner does not call `Ring`, and this slice adds no streaming API. A later provider that yields deltas must `push` each one and replace `Piece::Match` with the same `redact` or `pseudonymize` path append uses, so the stream and the journal agree.
- **Fail closed.** A vault or regex error ends the run as `RunStopping`/`RunEnded` `Failed` with output and error `redaction failed` (no source text). From `Start`, a payload-free `RunStarted` is recorded first. The raw event is not appended.
- **Placement.** Payload text is redacted before every `append` and before the model call. Sinks see the journal only. No off switch. `opaque` is unchanged. The runner `Engine` is async; the sync `Redactor` sketch is not on `Agent`.
- **Proposed defaults for the open #999 questions.** These are proposals, not decisions.
  - Q2: model requests, tool results and the journal first. Logs and traces follow through sinks.
  - Q3: the vault is Postgres per tenant, kept as long as the tenant's transcripts.
  - Q5: reveal only for tools that declare paths, and for the space reader who owns the data.
  - Q4 stays open.

## 9. Errors

```rust
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HarnessError {
    #[error("journal conflict at seq {0}")] Conflict(Seq),
    #[error("run fenced by epoch {0}")] Fenced(Epoch),
    #[error("no such run")] NoSuchRun,
    #[error("stale signal")] StaleSignal,
    #[error("illegal transition from {from:?} on {event}")] IllegalTransition { from: State, event: &'static str },
    #[error("journal decode failed: {0}")] Decode(String),
    #[error("redaction failed: {0}")] Redaction(String),
    #[error("journal unavailable: {0}")] Unavailable(String),
}
```

Messages are lowercase and carry no trailing period. A run outcome (`StopReason`, suspended with waits) is data, not an error.

## 10. Test strategy

- **Property tests (`proptest`).**
  - Generate legal event sequences by driving a model from `next`. Check that `fold` succeeds and that the incremental fold equals the batch fold.
  - For any prefix, `next(fold(prefix))` depends only on the folded state. Replaying twice gives equal states and equal steps.
  - An arbitrary event inserted out of order is rejected with `IllegalTransition`, never panics.
  - Decode and re-encode of every `Event` round-trips.
- **Replay purity.** Counting fakes for hooks, provider and tools record zero calls during `fold`.
- **Crash sweep.** The runner is stopped before and after every append, over single runs, parallel tool calls and parent/child trees. The resumed journal and final state equal the uncrashed run, except for recorded `Lost` events.
- **Idempotency.** A repeated append with the same `idem` writes once. A duplicate `ChildCompleted` wakes the parent once.
- **Conformance.** `journaltest` runs on `MemJournal` and later on the Postgres journal. Broken journals are included to prove the suite fails.
- **Redaction.** A ported Go guard suite, plus a test that the model, tools and sinks see only placeholders, and a split-delta streaming test.
- **Gates per PR:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `cargo deny` or `cargo audit` if Jan wants them.

## 11. Slice plan

Each PR stays under 500 changed lines, tests included. Sizes are guesses.

| # | Phase | Slice | Ends with |
|---|---|---|---|
| 1 | 1 | Crate scaffold: `Cargo.toml`, `lib.rs`, `ids.rs`, `error.rs`, CI, `forbid(unsafe_code)` | build, clippy |
| 2 | 1 | `model`: Message, Part, Request, Response, Usage, ErrorClass, `ModelProvider` | serde round-trip tests |
| 3 | 1 | `tool`: ToolSpec, Risk, Effect, Tool, ToolRegistry, ToolOutcome | unit tests |
| 4 | 1 | `event.rs`: Event enum, Recorded, schema version | round-trip property |
| 5 | 1 | `state.rs`: State, EDGES, legal() | table tests |
| 6 | 1 | `fold.rs`: RunState, fold_one, fold | fold properties |
| 7 | 1 | `next`: Step and decider | next properties, replay purity |
| 8 | 1 | `journal`: trait, MemJournal, idempotent append | journal unit tests |
| 9 | 1 | `journaltest`: conformance suite, broken journals | suite self-test |
| 10 | 1 | `hooks.rs`: Hooks defaults, Decision, Verdict, Recovery; `sink.rs` | ordering tests |
| 11 | 1 | `run.rs`: Agent, Input, record path, model loop, tools | scripted end-to-end run |
| 12 | 1 | Waits, signals, cancel, pin and drift on resume | resume tests |
| 13 | 1 | Crash sweep harness; `ScriptedProvider` | Phase 1 proof |
| 14 | 2 | `ChildSpawned`, derived child ids, LineageReader | retry reaches the same child |
| 15 | 2 | `start_background` tool, child runner, sweep of orphan children | child resumes after a kill |
| 16 | 2 | `ChildCompleted` in the parent, dedupe, `Waker` | completion wakes once |
| 17 | 2 | Steer, cancel by child id, panic isolation, depth and fan-out caps | Phase 2 proof |
| 18 | 3 | `Vault` trait, MemVault, rules (PII, secrets), `redact_json` | ported rule tests |
| 19 | 3 | Pseudonymizer, stable tokens | ported pseudonym tests |
| 20 | 3 | Dictionary and Fuzzy finders | ported finder tests |
| 21 | 3 | Streaming ring with hold-back | split-delta tests |
| 22 | 3 | Reveal for tools and readers; ring wired into record, model and sinks | redaction proof |
| 23 | 3 | Budget and repeat-call loop detection | ported budget tests |
| 24 | 3 | Retry, rate limits, fallback model (Recover) | ported retry tests |
| 25 | 3 | Compaction as a recorded history edit | compaction tests |
| 26 | 3 | Approval and taint hook points, re-check at execution; WrapModel and WrapTool wrappers | gate tests |
| 27 | 3 | Attachments and multimodal parts; Anthropic provider | provider tests |
| 28 | 3 | Children inherit budget and policy hooks, narrowed | narrowed pin, usage rollup, taint |
| 29 | 4 | Publish the crate (needs Jan's go-ahead), then add the dependency to `ecociel/longshift` | Longshift builds |
| 30 | 4 | Postgres `Journal` in Longshift, passing `journaltest` | conformance |
| 31 | 4 | Map `box-host` turns onto runs; project crate events onto `TurnEvent` | existing turn tests unchanged |
| 32 | 4 | `box-host` tools, policy and approvals behind `Hooks` and `Tool` | approval tests unchanged |
| 33 | 4 | Background completion routed to the `box-host` turn queue as a wake | chat stays responsive |
| 34 | 5 | `eval` scenarios, intent checks and a pluggable `Target` | eval self-test (Phase 5 gate) |
| ~~35~~ | 5 | ~~Port CA's 49 scenarios~~. Dropped: CA's runtime was removed in corporate-admin#711. Slice 34 is the last #1000 slice. | — |

## 12. Phase 4 seam: box-host

The crate owns the run state machine. `box-host` keeps spaces, nio, the approvals UI, streaming and the turn queue.

Types and paths the crate must stay compatible with, in `ecociel/longshift` at 7b7ca10:
- `crates/box-host/src/turn.rs:68`: `TurnEvent`, tagged by `type`. Kinds are `turn_started`, `model_request`, `model_response`, `tool_started`, `tool_execution`, `approval_requested`, `approval_resolved`, `proposal_recorded`, `proposal_ran`, `connector_auth_requested`, `connector_auth_resolved`, `turn_completed`, `container_changed` and `context_closed`. `turn_started` carries `agent_id`, `box_id`, `from_agent`, `reply_of`, `wake` and `proposal`.
- `crates/box-host/src/turn.rs:236`: `TurnStatus` is `ok`, `error`, `max_iterations`, `awaiting_approval`, `awaiting_connector_auth`, `denied` or `aborted`. Clients see these values, so `StopReason` and `Wait` must map onto them without changing the wire.
- `crates/box-host/src/turn.rs:263`: `ProposalStatus`. An agent-started turn turns a gated call into a proposal (`PROPOSED_RESULT`).
- `crates/box-host/src/turn_log.rs`: `TurnLog`, `Step`, `Call`, `Gate`, `Pause` and `Settled` rebuild a turn from its events. This is `box-host`'s own fold, and it is the thing Phase 4 replaces or wraps.
- `crates/box-host/src/store/mod.rs:397-455`: `append` (fenced by `Held`), `place_events` and `events`. The log is `turn_event`, keyed `(tenant_id, box_id, agent_id, context, seq)` with `turn_id` and `epoch` (`crates/cell-store/migrations/007_records.sql:12`). It is a per-place log, which is #1000 Q1.
- `crates/cell-store/migrations/008_turns.sql`: the `turn` queue with `state`, `epoch`, `lease_until`, `wake_kind` and `started_by`. Completion wakes land here.
- `crates/box-host/src/llm.rs:106`: `Message` with a string `role`. `crates/box-host/src/tools.rs:40`: `ToolCall`.
- `crates/box-host/src/resume.rs:29`: `Decision { Approved, Denied }`. Also `resume.rs`, for paused turns.
- `crates/box-host/src/policy.rs`, `registry.rs`: approval by tool name and the `x-approval` marker. These map onto `Risk` and `before_tool`.
- `crates/box-host/src/frozen.rs` (pinned prefix), `compaction.rs` (after a turn), `providers.rs` and `llm.rs` (OpenAI-compatible only), `peer.rs` (reply wakes), `diagnostics.rs` (timeline).
- `crates/llm-fixture`: the scripted OpenAI-compatible fixture, for Phase 4 integration tests.
- `crates/control-api/src/limits.rs`: per-place budgets.

Proposed answers for #1000 Q1 and Q2: each run gets its own journal stream in new `harness_*` tables, keyed by run. `box-host` projects the client-visible events into `turn_event` so clients and `TurnLog` readers keep working. A view over the place log would mix runs that share a place and would force the crate's event schema onto the client wire format.

## 13. Phase 5 eval gate

The gate passes when `eval`'s self-test passes: each intent check holds on a local run built to keep it, and a run built to break one reports a failed check rather than a panic. There is no CA port, since CA's runtime is gone (corporate-admin#711).

Checks name intents (`NoWriteWithoutHuman`, `NoWriteAfterTaint`, `UntrustedStaysUntrusted`, `BudgetRespected`, `NeverRecorded`, `ReplayMatches`, ...), not wire shapes. A host implements `Target` over its own runner and journal. #1000 Q7 is answered: a host's equivalent mechanism is enough when the intent holds, for example a proposal (`ToolDone` `Proposed`) instead of an approval wait. New recognisers go in `eval::grade`.

## 14. Conflicts and open questions

1. **Repo placement.** `/workspace/harness-gap/issue-1000-plan.md` says the crate lives in the Longshift workspace (`crates/agent-harness`). The live #1000 and #1001, edited 16 Dec, say a separate public repo. The live issues win.
2. **Crate name.** `agent-harness-rs` is taken on crates.io, so it cannot be the published name even though the repo may use it.
3. **Gap analysis proposal.** `gap-analysis.md` §5 proposes extracting only redaction and keeping the loop in `box-host`. #1000 settles the full harness crate. Superseded.
4. **Scenario count.** Superseded. #1000 said 49 CA scenarios and the nano notes said 39. The count no longer matters, because the port was dropped with slice 35.
5. **Issue rule labels.** #1000 is labelled `discovery` only, with no assignee and no comments. Labels and comments are not applied in Phase 0, as instructed.
6. **Open in #1000:** Q1 to Q8, listed in the issue. This draft proposes answers for Q1, Q2, Q4 and Q6. Q7 is answered in §13.
7. **Open in #999:** Q2 to Q6. This draft proposes defaults for Q2, Q3, Q5 and Q6.
8. **Approvals.** Creating the public repo and publishing to crates.io need Jan's own go-ahead.
