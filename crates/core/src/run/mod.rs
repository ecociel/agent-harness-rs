//! The runner reads the journal, folds it, and performs what `next` decides.
//! `Sleep` awaits [`Clock`], and the drive then takes that time as passed
//! whatever the clock reads. `Park` returns [`Outcome::Parked`] unless a
//! timer wait is due, in which case the runner records `WaitResolved`. A
//! drive does that once for each call, so a call that keeps asking for a due
//! timer parks and reruns at the host's pace. `signal` appends with a stable
//! key. `ToolStarted` is journaled before the tool runs.
//!
//! The epoch the journal stores is always the one `fold` gives, and only
//! `RunClaimed` raises it. A drive claims at most once, before its first
//! step, and appends each step at the epoch it claimed, under a key of run,
//! epoch, expected seq, and event kind. It needs no claim for `RunStarted`
//! or for a due timer's `WaitResolved`, which every worker would write the
//! same at that seq. A drive that folds another worker's claim returns
//! [`crate::HarnessError::Fenced`], or `Done` or `Parked` when the run has
//! already ended or parked.
//!
//! The runner asks its [`ToolSource`] for the tools to advertise before each
//! model call, and resolves a call's tool by name when it gates the call and
//! again when it runs it. A name the source does not resolve is denied and
//! never runs. A source error stops the run `Failed`, with the error as the
//! detail.
//!
//! `run_call` starts a run with one call a person approved. The runner
//! allows it with the approval's tags and asks no hook, runs it as any
//! call, and ends the run once it settles. `resolve` writes a wait's
//! resolution with only a journal, a guard and a clock.
//!
//! The host ends a run no one drives with `stop`, and journals a run it
//! will not start with `refuse`. Both write what `stop_batch` derives from
//! the folded state, so a rerun after a crash writes the same and a rerun
//! after the end writes nothing.
//!
//! Every driven run takes a [`CancelToken`]. The runner checks it before each
//! step and races the model call, tool calls, compaction and retry sleeps
//! against it. Once it fires, step writes are refused, and the runner
//! appends only the stop that `cancel_batch` derives from the folded state,
//! at the drive's epoch, so a takeover worker's claim fences it. A spawn
//! that started its child in this drive is recorded before that stop.
//!
//! A stop or a cancel also records a child that a lost spawn left unnamed. A
//! stop that lands before the child's journal exists cannot, so the worker
//! that then starts the child, or the next `run_child`, ends the child
//! `Cancelled` and records it on the stopped parent.
//!
//! `start_background` is a runner builtin. When the pin lists it, the model
//! sees its spec. The runner starts the child, then appends `ChildSpawned`
//! with `ToolDone` in one parent write. The child inherits a narrowed pin.
//! `max_child_depth` and `max_children` reject a spawn as `ToolDone`
//! `Failed` and start no child. `steer` resolves a user wait first, then
//! records `ChildSteered` and signals that wait. `cancel_child` records
//! `ChildCancelRequested` only when `RunStopping` is legal on the child,
//! including after the parent has ended. A panic inside `run_child` ends
//! the child `Failed` and still completes the parent.
//!
//! A `Conflict` folds the records that won the seq, then retries the same
//! events and idem key when each one is still legal. An event that is no
//! longer legal is returned as `Conflict`, and the loop goes on from the
//! folded state. A claim is no longer legal once another worker has claimed
//! that epoch. A child that ends, or parks on an approval or unknown outcome,
//! appends `ChildCompleted` to its parent at the parent's epoch, with no
//! claim.
//!
//! With a delta sink set, text a provider streams passes through the guard's
//! [`crate::TextStream`] to the sink while the call runs.

use std::borrow::Cow;
use std::future::Future;
use std::pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;

use crate::compact::COMPACT;
use crate::fold::unusable_ids;
use crate::lineage::{ChildLimits, ChildPin, narrow_pin};
use crate::scrub::{self, Engine, NoopEngine};
use crate::tool::{Effect, Risk, ToolSpec};
use crate::wake::{NoopWaker, Waker};
use crate::{
    CallId, CancelToken, ChildKey, ChildTask, CompactionPlan, Completion, Decision, DeltaSink,
    Deltas, Epoch, ErrorClass, Event, EventKind, EventSink, HookList, Hooks, IdemKey, Journal,
    ModelContext, ModelProvider, NoCompact, Pin, Recorded, Recovery, Request, Role, RunId,
    RunInput, RunMeta, RunState, Seq, Signal, Started, Step, StopReason, StoredCall, Tag,
    Timestamp, ToolCall, ToolOutcome, ToolRegistry, ToolSource, Usage, Verdict, Wait, WaitId,
    child_id, fold, fold_one, legal, next, observe, start_child,
};

/// Builtin that starts a durable child. Enabled when `Pin.tools` has this key.
pub const START_BACKGROUND: &str = "start_background";

/// Time for `Sleep`. The future is ready immediately for a test clock. Once
/// it is ready, the drive goes on as if `now` were at least `until`. `Park`
/// does not call this.
pub trait Clock: Send + Sync {
    fn now(&self) -> Timestamp;
    fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send;
}

/// What a runner needs to start or resume a run.
#[derive(Clone)]
pub struct Input {
    pub run: RunId,
    pub input: RunInput,
    pub pin: Pin,
}

/// The run finished, `next` returned `Park`, or the step budget ran out.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Done(RunState),
    /// The run waits. A timer wait may be due already, when its call has used
    /// up an earlier timer in the same drive. Drive the run again to expire it.
    Parked(RunState),
    Budget(RunState),
}

pub struct Agent<J, M, C, W = NoopWaker, G = NoopEngine> {
    journal: J,
    model: M,
    tools: Box<dyn ToolSource>,
    hooks: HookList,
    clock: C,
    waker: W,
    sinks: Vec<Box<dyn EventSink>>,
    delta_sink: Option<Arc<dyn DeltaSink>>,
    guard: G,
    compactor: Box<dyn crate::Compactor>,
    max_inline_sleep: Duration,
}

impl<J, M, C> Agent<J, M, C, NoopWaker, NoopEngine> {
    pub fn new(journal: J, model: M, clock: C) -> Self {
        Self {
            journal,
            model,
            tools: Box::new(ToolRegistry::new()),
            hooks: HookList::new(),
            clock,
            waker: NoopWaker,
            sinks: Vec::new(),
            delta_sink: None,
            guard: NoopEngine,
            compactor: Box::new(NoCompact),
            max_inline_sleep: Duration::from_secs(30),
        }
    }
}

impl<J, M, C, W, G> Agent<J, M, C, W, G> {
    pub fn journal(&self) -> &J {
        &self.journal
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn clock(&self) -> &C {
        &self.clock
    }

    pub fn guard(&self) -> &G {
        &self.guard
    }

    /// The source the run asks for tools on each step. A [`ToolRegistry`]
    /// is a fixed one.
    pub fn with_tools(mut self, tools: impl ToolSource + 'static) -> Self {
        self.tools = Box::new(tools);
        self
    }

    pub fn with_hooks(mut self, hooks: HookList) -> Self {
        self.hooks = hooks;
        self
    }

    pub fn with_hook(mut self, name: impl Into<String>, hook: impl Hooks + 'static) -> Self {
        self.hooks.push(name, hook);
        self
    }

    pub fn with_fallback_hook(
        mut self,
        name: impl Into<String>,
        hook: impl Hooks + 'static,
    ) -> Self {
        self.hooks.push_fallback(name, hook);
        self
    }

    pub fn with_waker<W2>(self, waker: W2) -> Agent<J, M, C, W2, G> {
        Agent {
            journal: self.journal,
            model: self.model,
            tools: self.tools,
            hooks: self.hooks,
            clock: self.clock,
            waker,
            sinks: self.sinks,
            delta_sink: self.delta_sink,
            guard: self.guard,
            compactor: self.compactor,
            max_inline_sleep: self.max_inline_sleep,
        }
    }

    pub fn with_guard<G2>(self, guard: G2) -> Agent<J, M, C, W, G2> {
        Agent {
            journal: self.journal,
            model: self.model,
            tools: self.tools,
            hooks: self.hooks,
            clock: self.clock,
            waker: self.waker,
            sinks: self.sinks,
            delta_sink: self.delta_sink,
            guard,
            compactor: self.compactor,
            max_inline_sleep: self.max_inline_sleep,
        }
    }

    pub fn with_compactor(mut self, compactor: impl crate::Compactor + 'static) -> Self {
        self.compactor = Box::new(compactor);
        self
    }

    pub fn with_sink(mut self, sink: impl EventSink + 'static) -> Self {
        self.sinks.push(Box::new(sink));
        self
    }

    /// Streams reply text to `sink` while each model call runs. See [`crate::Delta`].
    pub fn with_delta_sink(mut self, sink: impl DeltaSink + 'static) -> Self {
        self.delta_sink = Some(Arc::new(sink));
        self
    }

    pub fn with_max_inline_sleep(mut self, max_inline_sleep: Duration) -> Self {
        self.max_inline_sleep = max_inline_sleep;
        self
    }
}

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Runs until the run ends or parks, or until `cancel` fires. Returns
    /// [`crate::HarnessError::Fenced`] when another worker claims the run
    /// during this call, unless the run has already ended or parked.
    pub async fn run(
        &mut self,
        input: &Input,
        cancel: &CancelToken,
    ) -> Result<Outcome, crate::HarnessError> {
        self.drive(&input.run, &started(input, None), u32::MAX, cancel)
            .await
    }

    /// Runs `call`, which a person has already approved, as a run of its
    /// own, such as an accepted proposal. The run asks no model and no gate
    /// hook. Its `ToolGated` allows the call with `granted`, the approval's
    /// tags, and the tool reads them in [`crate::ToolCtx::tags`].
    /// `after_tool` and the tool's observers run as for any call.
    ///
    /// The journal reads `RunStarted` with the call, `ToolGated`,
    /// `ToolStarted`, `ToolDone`, then `RunEnded`: `Completed` with the
    /// call's content as the output, or `Failed` with the call's reply as
    /// the detail. A worker lost while the call ran is recovered as in any
    /// run: a `Once` call parks on its unknown outcome, and any other call
    /// runs again. A run that has already started goes on from its journal,
    /// so a second call after the end writes nothing.
    pub async fn run_call(
        &mut self,
        input: &Input,
        call: ToolCall,
        granted: Vec<Tag>,
        cancel: &CancelToken,
    ) -> Result<Outcome, crate::HarnessError> {
        let stored = StoredCall {
            call,
            tags: granted,
        };
        let start = started(input, Some(stored));
        self.drive(&input.run, &start, u32::MAX, cancel).await
    }

    /// Drives `run` from its journal. `start` is the `RunStarted` an empty
    /// journal gets.
    async fn drive(
        &mut self,
        run: &RunId,
        start: &Event,
        max_steps: u32,
        cancel: &CancelToken,
    ) -> Result<Outcome, crate::HarnessError> {
        let mut state = self.load(run).await?;
        // The epoch this drive writes at. Only its own claim raises it, so a
        // different epoch in `state` is another worker's claim.
        let mut epoch = state.epoch;
        let mut claimed = false;
        let mut slept = Timestamp::new(0);
        let mut expired = Vec::new();
        for _ in 0..max_steps {
            if cancel.is_cancelled() {
                return self
                    .stop_cancelled(state, epoch, start, cancel.detail())
                    .await;
            }
            let now = self.clock.now().max(slept);
            let step = next(&state, now);
            if state.epoch != epoch && !matches!(step, Step::End | Step::Park) {
                return Err(crate::HarnessError::Fenced(state.epoch));
            }
            let next_epoch = Epoch::new(epoch.as_u64().saturating_add(1));
            let claim = Event::RunClaimed { epoch: next_epoch };
            if !claimed
                && legal(state.state, &claim)
                && !matches!(step, Step::Park | Step::Sleep { .. })
            {
                let fence = Fence::step(next_epoch, cancel);
                let key = claim_key(&state.id, next_epoch, state.seq);
                match self.write_step(state, fence, key, claim).await {
                    Ok(next_state) => {
                        state = next_state;
                        epoch = next_epoch;
                        claimed = true;
                    }
                    Err(WriteError::Conflict(s, _) | WriteError::Cancelled(s)) => state = *s,
                    Err(err) => return Err(err.into_harness()),
                }
                continue;
            }
            let fence = Fence::step(epoch, cancel);
            match step {
                Step::End => {
                    self.complete_parent(&state, false).await?;
                    return Ok(Outcome::Done(state));
                }
                Step::Park => {
                    if let Some((wait, call)) = due_timer(&state, now, &expired) {
                        let key = wait_key(&state.id, state.seq, &wait);
                        let event = Event::WaitResolved {
                            wait,
                            signal: Signal::expired(),
                        };
                        match self.write_step(state, fence, key, event).await {
                            Ok(next_state) => {
                                state = next_state;
                                expired.push(call);
                                continue;
                            }
                            Err(WriteError::Conflict(s, _) | WriteError::Cancelled(s)) => {
                                state = *s;
                                continue;
                            }
                            Err(WriteError::Idempotency(s)) => {
                                let recovered = *s;
                                let after = recovered.seq;
                                state = self.catch_up(recovered, after).await?;
                                continue;
                            }
                            Err(WriteError::Other(err)) => return Err(err),
                        }
                    }
                    self.complete_parent(&state, true).await?;
                    return Ok(Outcome::Parked(state));
                }
                Step::Sleep { until } => {
                    let remaining =
                        Duration::from_millis(until.as_millis().saturating_sub(now.as_millis()));
                    if remaining > self.max_inline_sleep {
                        return Ok(Outcome::Parked(state));
                    }
                    if fence
                        .unless_cancelled(self.clock.sleep_until(until))
                        .await
                        .is_some()
                    {
                        slept = until;
                        let after = state.seq;
                        state = self.catch_up(state, after).await?;
                    }
                }
                step => match self.act(state, step, fence, start).await {
                    Ok(next_state) => state = next_state,
                    Err(WriteError::Conflict(s, _) | WriteError::Cancelled(s)) => state = *s,
                    Err(err) => return Err(err.into_harness()),
                },
            }
        }
        Ok(Outcome::Budget(state))
    }

    async fn load(&self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        fold(run, &self.journal.read(run, Seq::new(0)).await?)
    }

    async fn continue_run(
        &mut self,
        run: &RunId,
        state: &RunState,
        cancel: &CancelToken,
    ) -> Result<RunState, crate::HarnessError> {
        let pin = state
            .pin
            .clone()
            .ok_or_else(|| crate::HarnessError::Unavailable("run has no pin".into()))?;
        let input = Input {
            run: run.clone(),
            input: RunInput::default(),
            pin,
        };
        match self.run(&input, cancel).await? {
            Outcome::Done(state) | Outcome::Parked(state) | Outcome::Budget(state) => Ok(state),
        }
    }

    async fn act(
        &mut self,
        state: RunState,
        step: Step,
        fence: Fence<'_>,
        start: &Event,
    ) -> Result<RunState, WriteError> {
        match step {
            Step::Start => self.record_step(state, fence, start.clone()).await,
            Step::Compose { model } => self.compose(state, fence, &model).await,
            Step::LoseModel => {
                let turn = state.turn;
                self.record_step(state, fence, Event::ModelLost { turn })
                    .await
            }
            Step::Gate { calls } => self.gate(state, fence, &calls).await,
            Step::Execute { calls } => self.execute(state, fence, &calls).await,
            Step::LoseTools { calls } => {
                let call = required(&calls).map_err(WriteError::Other)?;
                let lost = Event::ToolLost {
                    call,
                    cancelled: None,
                    noted: true,
                };
                self.record_step(state, fence, lost).await
            }
            Step::Verify { output } => {
                let event = self.hooks.check_output(&state, &output).await.unwrap_or(
                    Event::OutputChecked {
                        verdict: Verdict::Accept,
                        hook: None,
                    },
                );
                self.record_step(state, fence, event).await
            }
            Step::Close => {
                let event = ended(&state);
                self.record_step(state, fence, event).await
            }
            Step::Limit { reason } => {
                let detail = match reason {
                    // `next` stops a run as failed only for lost model calls.
                    StopReason::Failed => Some(format!(
                        "model calls lost in one turn: {}",
                        state.model_losses
                    )),
                    _ => state.cancelled.as_ref().and_then(|c| c.detail.clone()),
                };
                let event = Event::RunStopping {
                    reason,
                    hook: None,
                    detail,
                };
                self.record_step(state, fence, event).await
            }
            Step::Sleep { .. } | Step::Park | Step::End => Ok(state),
        }
    }

    async fn compose(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        model: &str,
    ) -> Result<RunState, WriteError> {
        if !state.before_run_done && state.turn == 0 {
            let run_input = RunInput {
                messages: state.history.clone(),
            };
            if let Some(event) = self.hooks.before_run(&state, &run_input).await {
                return self.record_step(state, fence, event).await;
            }
            return self.record_step(state, fence, Event::BeforeRunPassed).await;
        }
        if let Some(pending) = state.undelivered.first().cloned() {
            let key = IdemKey::new(format!(
                "{}:deliver:{}:{}",
                state.id,
                pending.child,
                pending.end_seq.as_u64()
            ));
            let event = Event::CompletionDelivered {
                child: pending.child,
                completion: pending.end_seq,
            };
            return self.write_step(state, fence, key, event).await;
        }
        let opens_turn = state.retry.is_none() && state.pending_model.is_none();
        let target_turn = if state.compact_now {
            state.turn
        } else {
            state.turn.saturating_add(1)
        };
        let blocked = state.block_through.is_some_and(|b| b >= target_turn);
        if !blocked && (state.compact_now || opens_turn) {
            match self.compactor.plan(&state, state.compact_now) {
                Some(plan) => return self.compact(state, fence, plan, target_turn).await,
                None if state.compact_now => {
                    return self
                        .record_step(
                            state,
                            fence,
                            Event::RunStopping {
                                reason: StopReason::Failed,
                                hook: None,
                                detail: Some("context too long: nothing to compact".into()),
                            },
                        )
                        .await;
                }
                None => {}
            }
        }
        if state.context_edits < crate::hooks::MAX_CONTEXT_EDITS_PER_TURN
            && let Some(event) = self.hooks.context(&state, &state.history).await
        {
            return self.record_step(state, fence, event).await;
        }
        let Some(specs) = fence.unless_cancelled(self.tools.specs(&state)).await else {
            return Ok(state);
        };
        let specs = match specs {
            Ok(specs) => specs,
            Err(err) => return self.source_failed(state, fence, &err).await,
        };
        let mut request = self.request(&state, model, &specs);
        self.hooks.before_model(&state, &mut request).await;
        let Ok(mut record) = scrub::record(&self.guard, &state, &mut request).await else {
            return Err(WriteError::Other(
                self.fail_redaction(state, fence.epoch).await,
            ));
        };
        let (turn, attempt) = turn_attempt(&state);
        let mut ctx = model_context(&state, turn, attempt);
        record.settings = self.model.settings(&ctx, &request);
        let started = Event::ModelStarted {
            turn,
            attempt,
            request: record,
        };
        let key = step_key(&state.id, fence.epoch, state.seq, EventKind::ModelStarted);
        let state = self
            .append_plain_step(state, fence, key, &[started])
            .await?;
        ctx.deltas = self.deltas(&state, turn, attempt, fence.token());
        let _shut = ctx.deltas.shut_on_drop();
        let Some(result) = fence
            .unless_cancelled(self.model.complete(&ctx, request))
            .await
        else {
            return Ok(state);
        };
        ctx.deltas.close();
        let result = match result {
            Ok(response) => {
                let mut reply = response.message();
                self.hooks.after_model(&state, &mut reply).await;
                match unusable_ids(&reply.tool_calls) {
                    None => Ok(Event::ModelDone {
                        turn,
                        reply,
                        usage: response.usage,
                        finish: response.finish,
                    }),
                    Some(message) => Err(crate::ModelError {
                        class: ErrorClass::Invalid,
                        retry_after: None,
                        usage: response.usage,
                        message,
                    }),
                }
            }
            Err(err) => Err(err),
        };
        let event = match result {
            Ok(done) => done,
            Err(err) => self
                .hooks
                .recover(&state, &err)
                .await
                .unwrap_or(Event::ModelFailed {
                    turn,
                    class: err.class,
                    recovery: crate::Recovery::GiveUp,
                    hook: None,
                    usage: err.usage,
                    message: err.message,
                }),
        };
        self.record_step(state, fence, event).await
    }

    async fn compact(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        mut plan: CompactionPlan,
        target_turn: u32,
    ) -> Result<RunState, WriteError> {
        if scrub::scrub_request(&self.guard, &mut plan.request)
            .await
            .is_err()
        {
            return Err(WriteError::Other(
                self.fail_redaction(state, fence.epoch).await,
            ));
        }
        let max_attempts = state
            .pin
            .as_ref()
            .and_then(|pin| pin.max_model_attempts)
            .unwrap_or(3);
        let fallbacks = state.pin.as_ref().map_or(0, |p| p.fallback_models.len());
        let max_calls = max_attempts.saturating_add(u32::try_from(fallbacks).unwrap_or(u32::MAX));
        let mut billed = Usage::default();
        let mut attempts = 0u32;
        let mut model_override = state.model_override.clone();
        let mut fallback_index = state.fallback_index;
        let response = loop {
            let ctx = model_context(&state, target_turn, attempts);
            let Some(summary) = fence
                .unless_cancelled(self.compactor.summarize(&ctx, plan.request.clone()))
                .await
            else {
                return Ok(state);
            };
            match summary {
                Ok(mut response) => {
                    response.usage = billed.add(&response.usage);
                    break response;
                }
                Err(err) => {
                    billed = billed.add(&err.usage);
                    attempts = attempts.saturating_add(1);
                    let recovery = compact_recovery(
                        &self.hooks,
                        &state,
                        &err,
                        attempts,
                        max_attempts,
                        model_override.clone(),
                        fallback_index,
                    )
                    .await;
                    match recovery {
                        Recovery::Retry { after } if attempts < max_attempts => {
                            if !after.is_zero() {
                                let now = self.clock.now();
                                let ms = u64::try_from(after.as_millis()).unwrap_or(u64::MAX);
                                let until = Timestamp::new(now.as_millis().saturating_add(ms));
                                let slept =
                                    fence.unless_cancelled(self.clock.sleep_until(until)).await;
                                if slept.is_none() {
                                    return Ok(state);
                                }
                            }
                        }
                        Recovery::Fallback { model, at } if attempts < max_calls => {
                            plan.request.model = model.clone();
                            model_override = Some(model);
                            fallback_index = at;
                        }
                        Recovery::Retry { .. } | Recovery::Fallback { .. } | Recovery::GiveUp => {
                            let detail = format!("compaction failed: {err}");
                            return self.fail_compact(state, fence, billed, detail).await;
                        }
                    }
                }
            }
        };
        let insert = self.compactor.finish(&response);
        let edit = crate::HistoryEdit {
            from: plan.from,
            to: plan.to,
            insert,
            source: Some(COMPACT.into()),
            usage: response.usage,
        };
        let key = compact_key(&state.id, target_turn);
        self.write_step(
            state,
            fence,
            key,
            Event::HistoryEdited {
                hook: COMPACT.into(),
                edit,
            },
        )
        .await
    }

    fn deltas(
        &self,
        state: &RunState,
        turn: u32,
        attempt: u32,
        cancel: Option<&CancelToken>,
    ) -> Deltas {
        let Some(sink) = &self.delta_sink else {
            return Deltas::default();
        };
        let Some(stream) = self.guard.stream() else {
            return Deltas::default();
        };
        Deltas::open(
            sink.clone(),
            stream,
            state.id.clone(),
            turn,
            attempt,
            cancel.cloned(),
        )
    }

    async fn fail_compact(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        usage: Usage,
        detail: String,
    ) -> Result<RunState, WriteError> {
        let stopping = Event::RunStopping {
            reason: StopReason::Failed,
            hook: None,
            detail: Some(detail),
        };
        let key = step_key(&state.id, fence.epoch, state.seq, EventKind::RunStopping);
        if usage == Usage::default() {
            return self.write_step(state, fence, key, stopping).await;
        }
        let credit = Event::HistoryEdited {
            hook: "compact_usage".into(),
            edit: crate::HistoryEdit {
                from: 0,
                to: 0,
                insert: Vec::new(),
                source: Some(COMPACT.into()),
                usage,
            },
        };
        self.write_batch_step(state, fence, key, &[credit, stopping])
            .await
    }

    fn request(&self, state: &RunState, model: &str, specs: &[ToolSpec]) -> Request {
        let messages = crate::request::base(state).map(Cow::into_owned).collect();
        let mut tools: Vec<_> = specs.iter().map(ToolSpec::model_spec).collect();
        if background_enabled(state) {
            tools.push(background_spec().model_spec());
        }
        Request {
            model: model.to_owned(),
            messages,
            tools,
            max_tokens: state.pin.as_ref().and_then(|pin| pin.max_tokens),
            temperature: state.pin.as_ref().and_then(|pin| pin.temperature),
            response_format: state
                .pin
                .as_ref()
                .and_then(|pin| pin.response_format.clone()),
        }
    }
}

fn model_context(state: &RunState, turn: u32, attempt: u32) -> ModelContext {
    ModelContext {
        run: Some(state.id.clone()),
        turn,
        attempt,
        meta: state
            .pin
            .as_ref()
            .map(|pin| pin.meta.clone())
            .unwrap_or_default(),
        deltas: Deltas::default(),
    }
}

async fn compact_recovery(
    hooks: &HookList,
    state: &RunState,
    err: &crate::ModelError,
    attempts: u32,
    max_attempts: u32,
    model_override: Option<String>,
    fallback_index: Option<u32>,
) -> Recovery {
    let mut probe = state.clone();
    probe.model_attempts = attempts;
    probe.model_override = model_override;
    probe.fallback_index = fallback_index;
    probe.compact_now = false;
    probe.block_through = Some(u32::MAX);
    match hooks.recover(&probe, err).await {
        Some(Event::ModelFailed { recovery, .. }) => recovery,
        _ if compact_retryable(err.class) && attempts < max_attempts => Recovery::Retry {
            after: err.retry_after.unwrap_or(Duration::ZERO),
        },
        _ => Recovery::GiveUp,
    }
}

fn compact_retryable(class: ErrorClass) -> bool {
    matches!(
        class,
        ErrorClass::Transient | ErrorClass::RateLimit | ErrorClass::Unknown
    )
}

/// A call and its turn. A provider may use an id again in a later turn.
type TurnCall = (u32, CallId);

/// A due timer of a call not in `expired`, and that call.
fn due_timer(state: &RunState, now: Timestamp, expired: &[TurnCall]) -> Option<(WaitId, TurnCall)> {
    state.waits.iter().find_map(|wait| match wait {
        Wait::Timer { id, until, call } if *until <= now => {
            let call = (state.turn, call.clone());
            (!expired.contains(&call)).then(|| (id.clone(), call))
        }
        _ => None,
    })
}

fn turn_attempt(state: &RunState) -> (u32, u32) {
    if let Some(pending) = &state.pending_model {
        (pending.turn, pending.attempt.saturating_add(1))
    } else if state.retry.is_some() {
        (state.turn, state.model_attempts)
    } else {
        (state.turn.saturating_add(1), 0)
    }
}

fn started(input: &Input, stored: Option<StoredCall>) -> Event {
    Event::RunStarted {
        input: input.input.clone(),
        pin: input.pin.clone(),
        parent: None,
        tainted: false,
        stored: stored.map(Box::new),
    }
}

fn ended(state: &RunState) -> Event {
    Event::RunEnded {
        reason: state.stop.unwrap_or(StopReason::Completed),
        output: answer(state),
        detail: state.stop_detail.clone(),
    }
}

/// The output of a completed run: the model's last reply, or the stored
/// call's content.
fn answer(state: &RunState) -> Option<String> {
    if state.stop != Some(StopReason::Completed) {
        return None;
    }
    let role = match state.stored {
        Some(_) => Role::Tool,
        None => Role::Assistant,
    };
    state
        .history
        .iter()
        .rev()
        .find(|message| message.role == role && message.tool_calls.is_empty())
        .map(|message| message.content.clone())
}

mod children;
mod control;
mod tools;
mod write;

use children::{background_enabled, background_spec};
pub use control::resolve;
use tools::{required, tool_key};
use write::{
    Fence, WriteError, claim_key, compact_key, emit, fold_events, step_key, stop_key, wait_key,
};

#[cfg(test)]
mod tests;
