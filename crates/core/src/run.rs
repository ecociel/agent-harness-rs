//! The runner reads the journal, folds it, and performs what `next` decides.
//! It claims a higher epoch, and every append uses that epoch and a key of
//! run, expected seq, and event kind. `Sleep` awaits [`Clock`]. `Park`
//! returns [`Outcome::Parked`] unless a timer wait is due, in which case the
//! runner records `WaitResolved`. `signal` and `cancel` append with stable
//! keys. `ToolStarted` is journaled before the tool runs.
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
//! longer legal is returned as `Conflict`, and the loop reloads. A claim
//! conflict reloads. A child that ends, or parks on an approval or unknown
//! outcome, appends `ChildCompleted` to its parent at the parent's epoch,
//! with no claim.
//!
//! [`crate::Engine`] redacts payloads before append and before the model call.

use std::borrow::Cow;
use std::future::Future;
use std::pin;
use std::time::Duration;

use serde_json::json;

use crate::lineage::{ChildLimits, ChildPin, narrow_pin};
use crate::scrub::{self, Engine, NoopEngine};
use crate::tool::{Effect, Risk, ToolSpec};
use crate::wake::{NoopWaker, Waker};
use crate::{
    CallId, ChildTask, CompactionPlan, Completion, Decision, Epoch, Event, EventKind, EventSink,
    HookList, Hooks, IdemKey, Journal, Message, ModelContext, ModelProvider, NoCompact, Pin,
    Recorded, Request, Role, RunId, RunInput, RunMeta, RunState, Seq, Signal, Started, Step,
    StopReason, Timestamp, ToolCall, ToolOutcome, ToolRegistry, Verdict, Wait, WaitId, fold,
    fold_one, legal, next, observe, start_child,
};

/// Builtin that starts a durable child. Enabled when `Pin.tools` has this key.
pub const START_BACKGROUND: &str = "start_background";

/// Time for `Sleep`. The future is ready immediately for a test clock.
/// `Park` does not call this.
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
    Parked(RunState),
    Budget(RunState),
}

pub struct Agent<J, M, C, W = NoopWaker, G = NoopEngine> {
    pub journal: J,
    pub model: M,
    pub tools: ToolRegistry,
    pub hooks: HookList,
    pub clock: C,
    pub waker: W,
    pub sinks: Vec<Box<dyn EventSink>>,
    pub guard: G,
    pub compactor: Box<dyn crate::Compactor>,
    pub max_inline_sleep: Duration,
}

impl<J, M, C> Agent<J, M, C, NoopWaker, NoopEngine> {
    pub fn new(journal: J, model: M, clock: C) -> Self {
        Self {
            journal,
            model,
            tools: ToolRegistry::new(),
            hooks: HookList::new(),
            clock,
            waker: NoopWaker,
            sinks: Vec::new(),
            guard: NoopEngine,
            compactor: Box::new(NoCompact),
            max_inline_sleep: Duration::from_secs(30),
        }
    }
}

impl<J, M, C, W, G> Agent<J, M, C, W, G> {
    pub fn with_tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = tools;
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

    pub fn with_max_inline_sleep(mut self, max_inline_sleep: Duration) -> Self {
        self.max_inline_sleep = max_inline_sleep;
        self
    }
}

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Runs until the run ends or parks.
    pub async fn run(&mut self, input: &Input) -> Result<Outcome, crate::HarnessError> {
        self.drive(input, u32::MAX).await
    }

    /// Advances a child by id. The host schedules; this reuses [`Self::run`].
    ///
    /// The child uses this agent's hooks. There is no per-child hook list,
    /// so a child cannot drop the parent's gate, recover, or other hooks.
    ///
    /// A panic inside the child run is caught here. The child ends `Failed`
    /// and still appends `ChildCompleted` to its parent.
    pub async fn run_child(&mut self, child: &RunId) -> Result<Outcome, crate::HarnessError> {
        let state = self.load(child).await?;
        let pin = state
            .pin
            .clone()
            .ok_or_else(|| crate::HarnessError::Unavailable("child has no pin".into()))?;
        let input = Input {
            run: child.clone(),
            input: RunInput::default(),
            pin,
        };
        let outcome = {
            let mut driven = std::pin::pin!(self.drive(&input, u32::MAX));
            std::future::poll_fn(|cx| {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    driven.as_mut().poll(cx)
                })) {
                    Ok(poll) => poll.map(Ok),
                    Err(payload) => std::task::Poll::Ready(Err(payload)),
                }
            })
            .await
        };
        match outcome {
            Ok(result) => result,
            // Payload text is dropped: sinks only observe journaled Recorded
            // events, and neither RunStopping nor RunEnded has a free-text
            // field without schema churn. RunEnded.output stays None.
            Err(_) => self.fail_panicked(child).await,
        }
    }

    async fn fail_panicked(&mut self, child: &RunId) -> Result<Outcome, crate::HarnessError> {
        let mut state = self.load(child).await?;
        let stopping = Event::RunStopping {
            reason: StopReason::Failed,
            hook: None,
        };
        if legal(state.state, &stopping) {
            let epoch = state.epoch;
            state = self
                .write(
                    state,
                    epoch,
                    IdemKey::new(format!("{child}:panic-stop")),
                    stopping,
                )
                .await?;
        }
        let ended = Event::RunEnded {
            reason: state.stop.unwrap_or(StopReason::Failed),
            output: None,
        };
        if legal(state.state, &ended) {
            let epoch = state.epoch;
            state = self
                .write(
                    state,
                    epoch,
                    IdemKey::new(format!("{child}:panic-end")),
                    ended,
                )
                .await?;
        }
        self.complete_parent(&state, false).await?;
        Ok(Outcome::Done(state))
    }

    /// Resolves an open wait without resuming the run.
    pub async fn resolve_wait(
        &mut self,
        run: &RunId,
        wait: &WaitId,
        signal: Signal,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(run).await?;
        let signal = scrub::scrub_signal(&self.guard, signal).await?;
        let event = Event::WaitResolved {
            wait: wait.clone(),
            signal: signal.clone(),
        };
        if let Some(open) = state.waits.iter().find(|w| w.id() == wait)
            && legal(state.state, &event)
        {
            if !crate::fold::accepts_resolution(open, &signal.resolution) {
                return Err(crate::HarnessError::StaleSignal);
            }
            let (epoch, key) = (state.epoch, wait_key(run, wait));
            return match self.write(state, epoch, key, event).await {
                Ok(state) => Ok(state),
                Err(crate::HarnessError::Idempotency) => Err(crate::HarnessError::StaleSignal),
                Err(err) => Err(err),
            };
        }
        let same = self
            .journal
            .read(run, Seq::new(0))
            .await?
            .iter()
            .any(|rec| {
                matches!(
                    &rec.event,
                    Event::WaitResolved {
                        wait: id,
                        signal: prev,
                    } if id == wait && prev == &signal
                )
            });
        if same {
            Ok(state)
        } else {
            Err(crate::HarnessError::StaleSignal)
        }
    }

    /// Resolves an open wait and continues the run to its next stop.
    pub async fn signal(
        &mut self,
        run: &RunId,
        wait: &WaitId,
        signal: Signal,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.resolve_wait(run, wait, signal).await?;
        self.continue_run(run, &state).await
    }

    /// Requests a cancel. The next [`Self::run`] records `RunEnded`.
    pub async fn cancel(&mut self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        let state = self.load(run).await?;
        let event = Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
        };
        if !legal(state.state, &event) {
            return if matches!(
                state.state,
                crate::State::Done
                    | crate::State::Stopped
                    | crate::State::Failed
                    | crate::State::Closing
            ) {
                Ok(state)
            } else {
                Err(crate::HarnessError::IllegalTransition {
                    from: state.state,
                    event: event.kind().as_str(),
                })
            };
        }
        let (epoch, key) = (state.epoch, cancel_key(run));
        match self.write(state, epoch, key.clone(), event.clone()).await {
            Ok(state) => Ok(state),
            Err(crate::HarnessError::Idempotency) => self.load(run).await,
            // An unclaimed child's journal epoch is the parent's claim; fold
            // keeps state.epoch at 0 until RunClaimed. One retry at the fenced
            // epoch is enough: the only writer that bumps past that is a claim.
            Err(crate::HarnessError::Fenced(epoch)) => {
                let state = self.load(run).await?;
                self.write(state, epoch, key, event).await
            }
            Err(err) => Err(err),
        }
    }

    /// Resolves a user wait on `child`, records `ChildSteered`, then signals.
    ///
    /// Writes nothing when `child` is not this parent's child or has no matching
    /// wait. Re-delivering the same signal is `Ok` and appends no second resolution.
    pub async fn steer(
        &mut self,
        parent: &RunId,
        child: &RunId,
        message: &str,
    ) -> Result<RunState, crate::HarnessError> {
        self.require_child(parent, child).await?;
        let wait = self.steer_target(child, message).await?;
        let state = self
            .record_child_fact(
                parent,
                IdemKey::new(format!("{parent}:steer:{child}:{}", wait.as_str())),
                Event::ChildSteered {
                    child: child.clone(),
                    message: message.to_owned(),
                },
            )
            .await?;
        self.signal(child, &wait, Signal::value(message, None))
            .await?;
        Ok(state)
    }

    /// Records `ChildCancelRequested` then `RunStopping` on a live child of `parent`.
    ///
    /// A terminal child returns the parent unchanged and writes nothing.
    pub async fn cancel_child(
        &mut self,
        parent: &RunId,
        child: &RunId,
    ) -> Result<RunState, crate::HarnessError> {
        let child_state = self.require_child(parent, child).await?;
        let stopping = Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
        };
        if !legal(child_state.state, &stopping) {
            return if matches!(
                child_state.state,
                crate::State::Done
                    | crate::State::Stopped
                    | crate::State::Failed
                    | crate::State::Closing
            ) {
                self.load(parent).await
            } else {
                Err(crate::HarnessError::IllegalTransition {
                    from: child_state.state,
                    event: stopping.kind().as_str(),
                })
            };
        }
        let state = self
            .record_child_fact(
                parent,
                IdemKey::new(format!("{parent}:cancel-child:{child}")),
                Event::ChildCancelRequested {
                    child: child.clone(),
                },
            )
            .await?;
        self.cancel(child).await?;
        Ok(state)
    }

    async fn require_child(
        &self,
        parent: &RunId,
        child: &RunId,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(child).await?;
        if state
            .parent
            .as_ref()
            .is_some_and(|link| &link.run == parent)
        {
            Ok(state)
        } else {
            Err(crate::HarnessError::NotAChild)
        }
    }

    async fn record_child_fact(
        &mut self,
        parent: &RunId,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(parent).await?;
        if !legal(state.state, &event) {
            return Err(crate::HarnessError::IllegalTransition {
                from: state.state,
                event: event.kind().as_str(),
            });
        }
        let epoch = state.epoch;
        match self.write(state, epoch, key, event).await {
            Ok(state) => Ok(state),
            Err(crate::HarnessError::Idempotency) => self.load(parent).await,
            Err(err) => Err(err),
        }
    }

    async fn steer_target(
        &self,
        child: &RunId,
        message: &str,
    ) -> Result<WaitId, crate::HarnessError> {
        let signal = scrub::scrub_signal(&self.guard, Signal::value(message, None)).await?;
        let state = self.load(child).await?;
        if let Some(id) = state.waits.iter().find_map(|wait| match wait {
            Wait::User { id } => Some(id.clone()),
            _ => None,
        }) {
            return Ok(id);
        }
        let logged = self.journal.read(child, Seq::new(0)).await?;
        logged
            .iter()
            .find_map(|rec| match &rec.event {
                Event::WaitResolved { wait, signal: prev } if prev == &signal => Some(wait.clone()),
                _ => None,
            })
            .ok_or(crate::HarnessError::StaleSignal)
    }

    async fn drive(
        &mut self,
        input: &Input,
        max_steps: u32,
    ) -> Result<Outcome, crate::HarnessError> {
        let mut state = self.load(&input.run).await?;
        let epoch = Epoch::new(state.epoch.as_u64().saturating_add(1));
        for _ in 0..max_steps {
            let claim = Event::RunClaimed { epoch };
            if state.epoch < epoch && legal(state.state, &claim) {
                match self.record_step(state, epoch, claim).await {
                    Ok(next_state) => {
                        state = next_state;
                        continue;
                    }
                    Err(WriteError::Conflict(s, _)) => {
                        state = self.sync(*s).await?;
                        continue;
                    }
                    Err(err) => return Err(err.into_harness()),
                }
            }
            match next(&state, self.clock.now()) {
                Step::End => {
                    self.complete_parent(&state, false).await?;
                    return Ok(Outcome::Done(state));
                }
                Step::Park => {
                    if let Some(wait) = due_timer(&state, self.clock.now()) {
                        let key = wait_key(&state.id, &wait);
                        let event = Event::WaitResolved {
                            wait,
                            signal: Signal::expired(),
                        };
                        match self.write_step(state, epoch, key, event).await {
                            Ok(next_state) => {
                                state = next_state;
                                continue;
                            }
                            Err(WriteError::Idempotency(s)) | Err(WriteError::Conflict(s, _)) => {
                                state = self.sync(*s).await?;
                                continue;
                            }
                            Err(WriteError::Other(err)) => return Err(err),
                        }
                    }
                    self.complete_parent(&state, true).await?;
                    return Ok(Outcome::Parked(state));
                }
                Step::Sleep { until } => {
                    if state
                        .retry
                        .as_ref()
                        .is_some_and(|retry| retry.after > self.max_inline_sleep)
                    {
                        return Ok(Outcome::Parked(state));
                    }
                    self.clock.sleep_until(until).await;
                    state = self.sync(state).await?;
                }
                step => match self.act(state, step, epoch, input).await {
                    Ok(next_state) => state = next_state,
                    Err(WriteError::Conflict(s, _)) => state = self.sync(*s).await?,
                    Err(err) => return Err(err.into_harness()),
                },
            }
        }
        Ok(Outcome::Budget(state))
    }

    async fn load(&self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        fold(run, &self.journal.read(run, Seq::new(0)).await?)
    }

    async fn sync(&self, mut state: RunState) -> Result<RunState, crate::HarnessError> {
        let fresh = self.journal.read(&state.id, state.seq).await?;
        for rec in fresh {
            state = fold_one(state, &rec)?;
        }
        Ok(state)
    }

    async fn continue_run(
        &mut self,
        run: &RunId,
        state: &RunState,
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
        match self.run(&input).await? {
            Outcome::Done(state) | Outcome::Parked(state) | Outcome::Budget(state) => Ok(state),
        }
    }

    /// Appends `ChildCompleted` to the parent at the parent's epoch. No claim.
    /// A seq race retries the same idem key. A terminal parent is not woken.
    async fn complete_parent(
        &mut self,
        state: &RunState,
        parked: bool,
    ) -> Result<(), crate::HarnessError> {
        let Some(parent) = state.parent.as_ref().map(|parent| parent.run.clone()) else {
            return Ok(());
        };
        let report = if parked {
            state
                .waits
                .iter()
                .any(|wait| matches!(wait, Wait::Approval { .. } | Wait::UnknownOutcome { .. }))
        } else {
            matches!(
                state.state,
                crate::State::Done | crate::State::Stopped | crate::State::Failed
            )
        };
        if !report {
            return Ok(());
        }
        let completion = Completion {
            child: state.id.clone(),
            end_seq: state.seq,
            reason: state.stop.unwrap_or(StopReason::Suspended),
            output: answer(state),
            usage: state.usage,
            untrusted: state.tainted,
        };
        let event = Event::ChildCompleted {
            completion: completion.clone(),
        };
        let event = scrub::scrub_event(&self.guard, &event).await?;
        let key = IdemKey::new(format!(
            "{parent}:child:{}:{}",
            state.id,
            completion.end_seq.as_u64()
        ));
        for _ in 0..32 {
            let parent_state = self.load(&parent).await?;
            if !legal(parent_state.state, &event) {
                return Err(crate::HarnessError::IllegalTransition {
                    from: parent_state.state,
                    event: "child_completed",
                });
            }
            let terminal = matches!(
                parent_state.state,
                crate::State::Done | crate::State::Stopped | crate::State::Failed
            );
            let batch = [event.clone()];
            match self
                .journal
                .append(
                    &parent,
                    parent_state.seq,
                    parent_state.epoch,
                    &key,
                    self.clock.now(),
                    &batch,
                )
                .await
            {
                Ok(_) => {
                    if !terminal {
                        self.waker.wake(&parent, &completion).await;
                    }
                    return Ok(());
                }
                Err(crate::HarnessError::Conflict(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        Err(crate::HarnessError::Unavailable(
            "parent completion conflict".into(),
        ))
    }

    async fn write(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        self.write_step(state, epoch, key, event)
            .await
            .map_err(WriteError::into_harness)
    }

    async fn write_step(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, WriteError> {
        self.write_batch_step(state, epoch, key, &[event]).await
    }

    async fn write_batch_step(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, WriteError> {
        let clean = match scrub::scrub_events(&self.guard, events).await {
            Ok(clean) => clean,
            Err(crate::HarnessError::Redaction) => {
                return Err(WriteError::Other(
                    self.stop_for_redaction(state, epoch, key, events).await,
                ));
            }
            Err(err) => return Err(WriteError::Other(err)),
        };
        self.append_plain_step(state, epoch, key, &clean).await
    }

    async fn stop_for_redaction(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        failed: &[Event],
    ) -> crate::HarnessError {
        let batch = failure_batch(&state, failed);
        if !batch.is_empty()
            && let Err(err) = self
                .append_plain_step(state, epoch, key, &batch)
                .await
                .map_err(WriteError::into_harness)
        {
            return err;
        }
        crate::HarnessError::Redaction
    }

    async fn fail_redaction(&mut self, state: RunState, epoch: Epoch) -> crate::HarnessError {
        let key = step_key(&state.id, state.seq, EventKind::RunStopping);
        self.stop_for_redaction(state, epoch, key, &[]).await
    }

    async fn append_plain_step(
        &mut self,
        mut state: RunState,
        epoch: Epoch,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, WriteError> {
        for _ in 0..32 {
            let expected = state.seq;
            let at = self.clock.now();
            match self
                .journal
                .append(&state.id, expected, epoch, &key, at, events)
                .await
            {
                Ok(end) => {
                    if expected.as_u64().checked_add(events.len() as u64) == Some(end.as_u64()) {
                        let mut fresh = Vec::with_capacity(events.len());
                        for (i, event) in events.iter().enumerate() {
                            fresh.push(Recorded {
                                schema: crate::SCHEMA_VERSION,
                                seq: Seq::new(expected.as_u64() + i as u64 + 1),
                                at,
                                event: event.clone(),
                            });
                        }
                        emit(&mut self.sinks, &fresh).await;
                        for rec in fresh {
                            state = fold_one(state, &rec).map_err(WriteError::Other)?;
                        }
                        return Ok(state);
                    }
                    return self
                        .catch_up(state, expected)
                        .await
                        .map_err(WriteError::Other);
                }
                Err(crate::HarnessError::Conflict(seq)) => {
                    state = self
                        .catch_up(state, expected)
                        .await
                        .map_err(WriteError::Other)?;
                    if !still_legal(&state, events, at) {
                        return Err(WriteError::Conflict(Box::new(state), seq));
                    }
                }
                Err(crate::HarnessError::Idempotency) => {
                    return Err(WriteError::Idempotency(Box::new(state)));
                }
                Err(err) => return Err(WriteError::Other(err)),
            }
        }
        let seq = state.seq;
        Err(WriteError::Conflict(Box::new(state), seq))
    }

    async fn catch_up(
        &mut self,
        mut state: RunState,
        after: Seq,
    ) -> Result<RunState, crate::HarnessError> {
        let fresh = self.journal.read(&state.id, after).await?;
        emit(&mut self.sinks, &fresh).await;
        for rec in fresh {
            state = fold_one(state, &rec)?;
        }
        Ok(state)
    }

    async fn record_step(
        &mut self,
        state: RunState,
        epoch: Epoch,
        event: Event,
    ) -> Result<RunState, WriteError> {
        let key = step_key(&state.id, state.seq, event.kind());
        self.write_step(state, epoch, key, event).await
    }

    async fn act(
        &mut self,
        state: RunState,
        step: Step,
        epoch: Epoch,
        input: &Input,
    ) -> Result<RunState, WriteError> {
        match step {
            Step::Start => {
                let event = Event::RunStarted {
                    input: input.input.clone(),
                    pin: input.pin.clone(),
                    parent: None,
                    tainted: false,
                };
                self.record_step(state, epoch, event).await
            }
            Step::Compose { model } => self.compose(state, epoch, input, &model).await,
            Step::LoseModel => {
                let turn = state.turn;
                self.record_step(state, epoch, Event::ModelLost { turn })
                    .await
            }
            Step::Gate { calls } => self.gate(state, epoch, &calls).await,
            Step::Execute { calls } => self.execute(state, epoch, &calls).await,
            Step::LoseTools { calls } => {
                let call = required(&calls).map_err(WriteError::Other)?;
                self.record_step(state, epoch, Event::ToolLost { call })
                    .await
            }
            Step::Verify { output } => {
                let event = self.hooks.check_output(&state, &output).await.unwrap_or(
                    Event::OutputChecked {
                        verdict: Verdict::Accept,
                        hook: None,
                    },
                );
                self.record_step(state, epoch, event).await
            }
            Step::Close => {
                let event = Event::RunEnded {
                    reason: state.stop.unwrap_or(StopReason::Completed),
                    output: answer(&state),
                };
                self.record_step(state, epoch, event).await
            }
            Step::Limit { reason } => {
                self.record_step(state, epoch, Event::RunStopping { reason, hook: None })
                    .await
            }
            Step::Sleep { .. } | Step::Park | Step::End => Ok(state),
        }
    }

    async fn compose(
        &mut self,
        state: RunState,
        epoch: Epoch,
        input: &Input,
        model: &str,
    ) -> Result<RunState, WriteError> {
        if let Some(event) = self.hooks.before_run(&state, &input.input).await {
            return self.record_step(state, epoch, event).await;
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
            return self.write_step(state, epoch, key, event).await;
        }
        let opens_turn = state.retry.is_none() && state.pending_model.is_none();
        let target_turn = if state.compact_now {
            state.turn
        } else {
            state.turn.saturating_add(1)
        };
        let blocked = state.block_through.is_some_and(|b| b >= target_turn);
        if !blocked
            && (state.compact_now || opens_turn)
            && let Some(plan) = self.compactor.plan(&state, state.compact_now)
        {
            return self.compact(state, epoch, plan).await;
        }
        if let Some(event) = self.hooks.context(&state, &state.history).await {
            return self.record_step(state, epoch, event).await;
        }
        let mut request = self.request(&state, model);
        self.hooks.before_model(&state, &mut request).await;
        if scrub::scrub_request(&self.guard, &mut request)
            .await
            .is_err()
        {
            return Err(WriteError::Other(self.fail_redaction(state, epoch).await));
        }
        let (turn, attempt) = turn_attempt(&state);
        let started = Event::ModelStarted {
            turn,
            attempt,
            request: request.clone(),
        };
        let state = self.record_step(state, epoch, started).await?;
        let ctx = model_context(&state, turn, attempt);
        let event = match self.model.complete(&ctx, request).await {
            Ok(response) => {
                let mut reply = response.message();
                self.hooks.after_model(&state, &mut reply).await;
                Event::ModelDone {
                    turn,
                    reply,
                    usage: response.usage,
                }
            }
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
                }),
        };
        self.record_step(state, epoch, event).await
    }

    async fn compact(
        &mut self,
        state: RunState,
        epoch: Epoch,
        mut plan: CompactionPlan,
    ) -> Result<RunState, WriteError> {
        if scrub::scrub_request(&self.guard, &mut plan.request)
            .await
            .is_err()
        {
            return Err(WriteError::Other(self.fail_redaction(state, epoch).await));
        }
        let ctx = model_context(&state, state.turn, 0);
        let response = match self.compactor.summarize(&ctx, plan.request).await {
            Ok(response) => response,
            Err(_) => {
                return self
                    .record_step(
                        state,
                        epoch,
                        Event::RunStopping {
                            reason: StopReason::Failed,
                            hook: None,
                        },
                    )
                    .await;
            }
        };
        let insert = self.compactor.finish(&response);
        let edit = crate::HistoryEdit {
            from: plan.from,
            to: plan.to,
            insert,
            source: Some("compact".into()),
            usage: response.usage,
        };
        let key = compact_key(&state.id, state.turn);
        self.write_step(
            state,
            epoch,
            key,
            Event::HistoryEdited {
                hook: "compact".into(),
                edit,
            },
        )
        .await
    }

    async fn gate(
        &mut self,
        state: RunState,
        epoch: Epoch,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let call = find_call(&state, &id).map_err(WriteError::Other)?;
        let spec = self.tool_spec(&state, &call.name);
        let hook = self.hooks.before_tool(&state, &call, spec.as_deref()).await;
        let event = if spec.is_none() {
            match hook {
                Some(
                    event @ Event::ToolGated {
                        decision: Decision::Deny { .. } | Decision::Halt { .. },
                        ..
                    },
                ) => event,
                _ => Event::ToolGated {
                    call: id,
                    decision: Decision::Deny {
                        reason: format!("unknown tool: {}", call.name),
                    },
                    by: None,
                    tags: Vec::new(),
                },
            }
        } else {
            hook.unwrap_or_else(|| Event::ToolGated {
                call: id,
                decision: Decision::Deny {
                    reason: format!("tool not allowed: {}", call.name),
                },
                by: None,
                tags: Vec::new(),
            })
        };
        self.record_step(state, epoch, event).await
    }

    async fn execute(
        &mut self,
        state: RunState,
        epoch: Epoch,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let call = find_call(&state, &id).map_err(WriteError::Other)?;
        let spec = self.tool_spec(&state, &call.name);
        let fresh = self.hooks.before_tool(&state, &call, spec.as_deref()).await;
        match gate_now(&state, &id, fresh.as_ref()) {
            GateNow::Run => {}
            GateNow::Refuse(reason) => {
                return self.reject_tool(state, epoch, &call, &id, &reason).await;
            }
            GateNow::Ask | GateNow::Halt => {
                let Some(event) = fresh else {
                    return Ok(state);
                };
                return self.record_step(state, epoch, event).await;
            }
        }
        if call.name == START_BACKGROUND {
            return self.execute_background(state, epoch, &id, &call).await;
        }
        let effect = self
            .tools
            .get(&call.name)
            .map(|tool| tool.spec().effect)
            .ok_or_else(|| {
                WriteError::Other(crate::HarnessError::Unavailable(format!(
                    "unknown tool: {}",
                    call.name
                )))
            })?;
        if effect == Effect::Read {
            return self.execute_reads(state, epoch, call, &calls[1..]).await;
        }
        self.execute_one(state, epoch, id, call, effect).await
    }

    async fn execute_reads(
        &mut self,
        state: RunState,
        epoch: Epoch,
        first: ToolCall,
        rest: &[CallId],
    ) -> Result<RunState, WriteError> {
        let mut batch = vec![first];
        // An untrusted read can set `state.tainted` on completion, so later calls
        // must re-check `before_tool` against the tainted state on the next step.
        let mut stop_for_taint = !state.tainted
            && self
                .tools
                .get(&batch[0].name)
                .is_some_and(|tool| tool.spec().untrusted);
        for next_id in rest {
            if stop_for_taint {
                break;
            }
            let next_call = find_call(&state, next_id).map_err(WriteError::Other)?;
            if next_call.name == START_BACKGROUND {
                break;
            }
            let Some(tool) = self.tools.get(&next_call.name) else {
                break;
            };
            let spec = tool.spec();
            if spec.effect != Effect::Read {
                break;
            }
            let fresh = self.hooks.before_tool(&state, &next_call, Some(spec)).await;
            if !matches!(gate_now(&state, next_id, fresh.as_ref()), GateNow::Run) {
                break;
            }
            if !state.tainted && spec.untrusted {
                stop_for_taint = true;
            }
            batch.push(next_call);
        }

        let keys: Vec<IdemKey> = batch
            .iter()
            .map(|call| tool_key(&state.id, &call.id))
            .collect();
        let started: Vec<Event> = batch
            .iter()
            .zip(&keys)
            .map(|(call, key)| Event::ToolStarted {
                call: call.id.clone(),
                effect: Effect::Read,
                key: key.clone(),
            })
            .collect();
        let start_key = step_key(&state.id, state.seq, EventKind::ToolStarted);
        let state = self
            .write_batch_step(state, epoch, start_key, &started)
            .await?;

        let mut revealed = Vec::with_capacity(batch.len());
        for call in &batch {
            let paths = self
                .tools
                .get(&call.name)
                .map(|tool| tool.spec().reveal.clone())
                .unwrap_or_default();
            revealed.push(self.guard.reveal(&paths, &call.arguments).await.ok());
        }

        let mut futures = Vec::new();
        let mut indices = Vec::new();
        for (i, ((call, key), args)) in batch.iter().zip(&keys).zip(&revealed).enumerate() {
            if let Some(args) = args {
                let tool = self.tools.get(&call.name).ok_or_else(|| {
                    WriteError::Other(crate::HarnessError::Unavailable(format!(
                        "unknown tool: {}",
                        call.name
                    )))
                })?;
                futures.push(tool.execute(&call.id, key, &call.arguments, args));
                indices.push(i);
            }
        }
        let results = join_all(futures).await;

        let mut outcomes: Vec<ToolOutcome> = (0..batch.len())
            .map(|_| ToolOutcome::Failed {
                message: "reveal failed".into(),
            })
            .collect();
        for (idx, result) in indices.into_iter().zip(results) {
            outcomes[idx] = match result {
                Ok(content) => ToolOutcome::Ok { content },
                Err(err) => ToolOutcome::Failed {
                    message: err.to_string(),
                },
            };
        }

        let mut done = Vec::with_capacity(batch.len());
        for (call, mut outcome) in batch.into_iter().zip(outcomes) {
            self.hooks.after_tool(&state, &call, &mut outcome).await;
            let untrusted = matches!(outcome, ToolOutcome::Ok { .. })
                && self
                    .tools
                    .get(&call.name)
                    .is_some_and(|tool| tool.spec().untrusted);
            done.push(Event::ToolDone {
                call: call.id,
                outcome,
                untrusted,
            });
        }
        let done_key = step_key(&state.id, state.seq, EventKind::ToolDone);
        self.write_batch_step(state, epoch, done_key, &done).await
    }

    async fn execute_one(
        &mut self,
        state: RunState,
        epoch: Epoch,
        id: CallId,
        call: ToolCall,
        effect: Effect,
    ) -> Result<RunState, WriteError> {
        let key = tool_key(&state.id, &id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect,
            key: key.clone(),
        };
        let state = self.record_step(state, epoch, started).await?;
        let paths = self
            .tools
            .get(&call.name)
            .map(|tool| tool.spec().reveal.clone())
            .unwrap_or_default();
        let args = match self.guard.reveal(&paths, &call.arguments).await {
            Ok(args) => args,
            Err(_) => {
                let mut outcome = ToolOutcome::Failed {
                    message: "reveal failed".into(),
                };
                self.hooks.after_tool(&state, &call, &mut outcome).await;
                return self
                    .record_step(
                        state,
                        epoch,
                        Event::ToolDone {
                            call: id,
                            outcome,
                            untrusted: false,
                        },
                    )
                    .await;
            }
        };
        let mut outcome = match self
            .tools
            .execute(&call.name, &id, &key, &call.arguments, &args)
            .await
        {
            Ok(content) => ToolOutcome::Ok { content },
            Err(err) => ToolOutcome::Failed {
                message: err.to_string(),
            },
        };
        self.hooks.after_tool(&state, &call, &mut outcome).await;
        let untrusted = matches!(outcome, ToolOutcome::Ok { .. })
            && self
                .tools
                .get(&call.name)
                .is_some_and(|tool| tool.spec().untrusted);
        self.record_step(
            state,
            epoch,
            Event::ToolDone {
                call: id,
                outcome,
                untrusted,
            },
        )
        .await
    }

    async fn execute_background(
        &mut self,
        state: RunState,
        epoch: Epoch,
        id: &CallId,
        call: &ToolCall,
    ) -> Result<RunState, WriteError> {
        let pin = state.pin.clone().ok_or_else(|| {
            WriteError::Other(crate::HarnessError::Unavailable("run has no pin".into()))
        })?;
        if !pin.tools.contains_key(START_BACKGROUND) {
            return Err(WriteError::Other(crate::HarnessError::Unavailable(
                "start_background is not pinned".into(),
            )));
        }
        let Some(mut task) = child_task(&call.arguments) else {
            return self
                .reject_tool(state, epoch, call, id, "start_background requires prompt")
                .await;
        };
        if let Some(message) = self
            .child_cap(&state, &pin)
            .await
            .map_err(WriteError::Other)?
        {
            return self.reject_tool(state, epoch, call, id, message).await;
        }
        task.prompt = match self.guard.text(&task.prompt).await {
            Ok(prompt) => prompt,
            Err(_) => return Err(WriteError::Other(self.fail_redaction(state, epoch).await)),
        };
        let key = tool_key(&state.id, id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect: Effect::Idempotent,
            key: key.clone(),
        };
        let child_pin = ChildPin {
            pin: narrow_pin(&pin, state.usage.total(), &child_limits(&call.arguments)),
            tainted: state.tainted,
        };
        let state = self.record_step(state, epoch, started).await?;
        let Started { child, spawned } = start_child(
            &self.journal,
            &state.id,
            epoch,
            id,
            &task,
            &child_pin,
            self.clock.now(),
        )
        .await
        .map_err(WriteError::Other)?;
        let mut outcome = ToolOutcome::Ok {
            content: child.as_str().to_owned(),
        };
        self.hooks.after_tool(&state, call, &mut outcome).await;
        let done = Event::ToolDone {
            call: id.clone(),
            outcome,
            untrusted: child_pin.tainted,
        };
        self.write_batch_step(state, epoch, key, &[spawned, done])
            .await
    }

    async fn reject_tool(
        &mut self,
        state: RunState,
        epoch: Epoch,
        call: &ToolCall,
        id: &CallId,
        message: &str,
    ) -> Result<RunState, WriteError> {
        let mut outcome = ToolOutcome::Failed {
            message: message.into(),
        };
        self.hooks.after_tool(&state, call, &mut outcome).await;
        self.record_step(
            state,
            epoch,
            Event::ToolDone {
                call: id.clone(),
                outcome,
                untrusted: false,
            },
        )
        .await
    }

    async fn child_cap(
        &self,
        state: &RunState,
        pin: &Pin,
    ) -> Result<Option<&'static str>, crate::HarnessError> {
        if let Some(max) = pin.max_children {
            let max = usize::try_from(max).unwrap_or(usize::MAX);
            if state.children.len() >= max {
                return Ok(Some("child fan-out cap exceeded"));
            }
        }
        if let Some(max) = pin.max_child_depth {
            let depth = ancestry(&self.journal, state).await?.saturating_add(1);
            // A ParentRef walk past 64 is treated as over any depth cap so a
            // cyclic or hostile chain cannot understate depth and slip through.
            if depth > max || depth > 64 {
                return Ok(Some("child depth cap exceeded"));
            }
        }
        Ok(None)
    }

    fn tool_spec<'a>(&'a self, state: &RunState, name: &str) -> Option<Cow<'a, ToolSpec>> {
        if name == START_BACKGROUND {
            return background_enabled(state).then(|| Cow::Owned(background_spec()));
        }
        self.tools.get(name).map(|tool| Cow::Borrowed(tool.spec()))
    }

    fn request(&self, state: &RunState, model: &str) -> Request {
        let mut messages = Vec::new();
        if let Some(pin) = state
            .pin
            .as_ref()
            .filter(|pin| !pin.instructions.is_empty())
        {
            messages.push(message(Role::System, pin.instructions.clone()));
        }
        messages.extend(state.history.iter().cloned());
        let mut tools: Vec<_> = self.tools.specs().map(|spec| spec.model_spec()).collect();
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

enum WriteError {
    Conflict(Box<RunState>, Seq),
    Idempotency(Box<RunState>),
    Other(crate::HarnessError),
}

impl WriteError {
    fn into_harness(self) -> crate::HarnessError {
        match self {
            WriteError::Conflict(_, seq) => crate::HarnessError::Conflict(seq),
            WriteError::Idempotency(_) => crate::HarnessError::Idempotency,
            WriteError::Other(err) => err,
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
    }
}

async fn join_all<T: Send>(
    futures: Vec<pin::Pin<Box<dyn Future<Output = T> + Send + '_>>>,
) -> Vec<T> {
    let len = futures.len();
    let mut pending: Vec<Option<_>> = futures.into_iter().map(Some).collect();
    let mut results: Vec<Option<T>> = (0..len).map(|_| None).collect();
    let mut remaining = len;

    std::future::poll_fn(|cx| {
        loop {
            let mut progressed = false;
            for (slot, result) in pending.iter_mut().zip(results.iter_mut()) {
                if let Some(fut) = slot.as_mut()
                    && let std::task::Poll::Ready(value) = fut.as_mut().poll(cx)
                {
                    *result = Some(value);
                    *slot = None;
                    remaining -= 1;
                    progressed = true;
                }
            }
            if remaining == 0 {
                let done = results
                    .iter_mut()
                    .map(|r| r.take().expect("all joined futures completed"))
                    .collect();
                return std::task::Poll::Ready(done);
            }
            if !progressed {
                return std::task::Poll::Pending;
            }
        }
    })
    .await
}

/// How many `ParentRef` links sit between `state` and a root.
///
/// Stops after 65 so a cyclic chain cannot loop forever. Callers that enforce
/// a depth cap treat a value over 64 as exceeded.
async fn ancestry<J: Journal>(journal: &J, state: &RunState) -> Result<u32, crate::HarnessError> {
    let mut depth = 0u32;
    let mut parent = state.parent.clone();
    while let Some(link) = parent {
        depth = depth.saturating_add(1);
        if depth > 64 {
            break;
        }
        parent = fold(&link.run, &journal.read(&link.run, Seq::new(0)).await?)?.parent;
    }
    Ok(depth)
}

fn background_enabled(state: &RunState) -> bool {
    state
        .pin
        .as_ref()
        .is_some_and(|pin| pin.tools.contains_key(START_BACKGROUND))
}

fn background_spec() -> ToolSpec {
    ToolSpec {
        name: START_BACKGROUND.into(),
        description: "Start a background child run.".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string" },
                "max_turns": { "type": "integer" },
                "budget_tokens": { "type": "integer" },
                "max_repeat_calls": { "type": "integer" },
                "max_model_attempts": { "type": "integer" },
                "max_child_depth": { "type": "integer" },
                "max_children": { "type": "integer" },
                "fallback_models": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["prompt"]
        })),
        risk: Risk::Write,
        effect: Effect::Idempotent,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    }
}

fn child_task(args: &serde_json::Value) -> Option<ChildTask> {
    let prompt = args.get("prompt").and_then(|value| value.as_str())?;
    Some(ChildTask {
        prompt: prompt.to_owned(),
    })
}

fn child_limits(args: &serde_json::Value) -> ChildLimits {
    ChildLimits {
        max_turns: u32_arg(args, "max_turns"),
        max_repeat_calls: u32_arg(args, "max_repeat_calls"),
        max_model_attempts: u32_arg(args, "max_model_attempts"),
        max_child_depth: u32_arg(args, "max_child_depth"),
        max_children: u32_arg(args, "max_children"),
        budget_tokens: args.get("budget_tokens").and_then(|value| value.as_u64()),
        fallback_models: args
            .get("fallback_models")
            .and_then(|value| value.as_array())
            .map(|list| {
                list.iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn u32_arg(args: &serde_json::Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(|value| value.as_u64())
        .and_then(|n| u32::try_from(n).ok())
}

/// True when `events` can still be recorded, in order, from `state`.
fn still_legal(state: &RunState, events: &[Event], at: Timestamp) -> bool {
    let mut cursor = state.clone();
    for event in events {
        if !legal(cursor.state, event) {
            return false;
        }
        let Some(seq) = cursor.seq.as_u64().checked_add(1) else {
            return false;
        };
        let recorded = Recorded {
            schema: crate::SCHEMA_VERSION,
            seq: Seq::new(seq),
            at,
            event: event.clone(),
        };
        cursor = match fold_one(cursor, &recorded) {
            Ok(next) => next,
            Err(_) => return false,
        };
    }
    true
}

fn failure_batch(state: &RunState, failed: &[Event]) -> Vec<Event> {
    let mut batch = Vec::new();
    if state.state == crate::State::Start {
        let Some(Event::RunStarted {
            pin,
            parent,
            tainted,
            ..
        }) = failed.first()
        else {
            return batch;
        };
        let mut pin = pin.clone();
        pin.instructions.clear();
        pin.meta = RunMeta::default();
        pin.response_format = None;
        batch.push(Event::RunStarted {
            input: RunInput::default(),
            pin,
            parent: parent.clone(),
            tainted: *tainted,
        });
    }
    let stopping = Event::RunStopping {
        reason: StopReason::Failed,
        hook: None,
    };
    let ended = Event::RunEnded {
        reason: StopReason::Failed,
        output: Some("redaction failed".into()),
    };
    let cursor = if batch.is_empty() {
        state.state
    } else {
        crate::State::Compose
    };
    if legal(cursor, &stopping) {
        batch.push(stopping);
        batch.push(ended);
    } else if legal(cursor, &ended) {
        batch.push(ended);
    }
    batch
}

async fn emit(sinks: &mut [Box<dyn EventSink>], recorded: &[Recorded]) {
    let mut refs: Vec<&mut dyn EventSink> = Vec::with_capacity(sinks.len());
    for sink in sinks {
        refs.push(sink.as_mut());
    }
    for rec in recorded {
        observe(&mut refs, rec).await;
    }
}

fn compact_key(run: &RunId, turn: u32) -> IdemKey {
    IdemKey::new(format!("{run}:compact:{turn}"))
}

fn step_key(run: &RunId, seq: Seq, kind: EventKind) -> IdemKey {
    IdemKey::new(format!("{run}:{}:{}", seq.as_u64(), kind.as_str()))
}

fn tool_key(run: &RunId, call: &CallId) -> IdemKey {
    IdemKey::new(format!("{run}:{call}"))
}

fn wait_key(run: &RunId, wait: &WaitId) -> IdemKey {
    IdemKey::new(format!("{run}:wait:{}", wait.as_str()))
}

fn cancel_key(run: &RunId) -> IdemKey {
    IdemKey::new(format!("{run}:cancel"))
}

fn due_timer(state: &RunState, now: Timestamp) -> Option<WaitId> {
    state.waits.iter().find_map(|wait| match wait {
        Wait::Timer { id, until } if *until <= now => Some(id.clone()),
        _ => None,
    })
}

enum GateNow {
    Run,
    Refuse(String),
    Ask,
    Halt,
}

/// The journaled `Allow` still runs when the hook abstains, allows, or repeats
/// an approval wait that fold already resolved. Anything else is a new ruling.
fn gate_now(state: &RunState, call: &CallId, event: Option<&Event>) -> GateNow {
    let Some(Event::ToolGated { decision, .. }) = event else {
        return GateNow::Run;
    };
    match decision {
        Decision::Allow => GateNow::Run,
        Decision::Deny { reason } => GateNow::Refuse(reason.clone()),
        Decision::Halt { .. } => GateNow::Halt,
        Decision::Await { wait } => {
            let same = state
                .calls
                .iter()
                .any(|c| &c.call.id == call && c.granted.as_ref() == Some(wait.id()));
            if same { GateNow::Run } else { GateNow::Ask }
        }
    }
}

fn required(calls: &[CallId]) -> Result<CallId, crate::HarnessError> {
    calls
        .first()
        .cloned()
        .ok_or_else(|| crate::HarnessError::Unavailable("step had no call".into()))
}

fn find_call(state: &RunState, id: &CallId) -> Result<ToolCall, crate::HarnessError> {
    state
        .calls
        .iter()
        .find(|call| &call.call.id == id)
        .map(|call| call.call.clone())
        .ok_or_else(|| crate::HarnessError::Unavailable(format!("missing call {id}")))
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

fn answer(state: &RunState) -> Option<String> {
    state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .map(|message| message.content.clone())
}

fn message(role: Role, content: String) -> Message {
    Message {
        role,
        content,
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        source: None,
        opaque: None,
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::testing::ScriptedProvider;
    use crate::tool::ToolSpec;
    use crate::{
        Effect, ErrorClass, FinishReason, Gate, HarnessError, HookFuture, Hooks, Journal,
        MemJournal, ModelError, Part, PartKind, Recovery, Resolution, Response, ResponseFormat,
        Risk, State, Tool, ToolError, Usage, hook_ready,
    };

    type TestAgent<J = MemJournal> = Agent<J, ScriptedProvider, Manual, NoopWaker, NoopEngine>;

    struct AllowAll;

    impl Hooks for AllowAll {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready(Some(Gate::allow()))
        }
    }

    fn allow_hooks() -> HookList {
        let mut hooks = HookList::new();
        hooks.push_fallback("allow_all", AllowAll);
        hooks
    }

    fn test_agent<J, M>(
        journal: J,
        model: M,
        clock: Manual,
    ) -> Agent<J, M, Manual, NoopWaker, NoopEngine> {
        Agent::new(journal, model, clock).with_hooks(allow_hooks())
    }

    struct Manual(Mutex<Timestamp>);

    impl Clock for Manual {
        fn now(&self) -> Timestamp {
            *self.0.lock().unwrap()
        }

        fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send {
            let mut now = self.0.lock().unwrap();
            if *now < until {
                *now = until;
            }
            std::future::ready(())
        }
    }

    struct Once(Arc<AtomicUsize>);

    impl Tool for Once {
        fn spec(&self) -> &ToolSpec {
            &SPEC
        }

        fn call<'a>(
            &'a self,
            call: &'a CallId,
            _key: &'a IdemKey,
            _: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            assert_eq!(call.as_str(), "c1");
            self.0.fetch_add(1, Ordering::Relaxed);
            Box::pin(std::future::ready(Ok("42".into())))
        }
    }

    static SPEC: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
        name: "grep".into(),
        description: "find".into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Once,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    });

    struct Retry(Duration);

    impl Hooks for Retry {
        fn recover<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ModelError,
        ) -> HookFuture<'a, Option<Recovery>> {
            hook_ready(Some(Recovery::Retry { after: self.0 }))
        }
    }

    /// Awaits the named approval call. Other calls are allowed. A granted
    /// approval becomes `Decision::Allow` in fold, so this hook stays pure.
    struct AwaitApproval {
        wait: Wait,
    }

    impl Hooks for AwaitApproval {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready(Some(match &self.wait {
                Wait::Approval { call: id, .. } if id == &call.id => {
                    Gate::await_wait(self.wait.clone())
                }
                _ => Gate::allow(),
            }))
        }
    }

    struct Ping;

    impl Tool for Ping {
        fn spec(&self) -> &ToolSpec {
            &PING
        }

        fn call<'a>(
            &'a self,
            _: &'a CallId,
            _: &'a IdemKey,
            _: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            Box::pin(std::future::ready(Ok("pong".into())))
        }
    }

    static PING: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
        name: "ping".into(),
        description: "pong".into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Read,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    });

    /// Fails the (k+1)th append. `clear` lets a resume keep writing.
    struct CrashJournal {
        inner: MemJournal,
        left: Mutex<Option<usize>>,
    }

    impl CrashJournal {
        fn after(k: usize) -> Self {
            Self {
                inner: MemJournal::new(),
                left: Mutex::new(Some(k)),
            }
        }

        fn clear(&self) {
            *self.left.lock().unwrap() = None;
        }
    }

    impl Journal for CrashJournal {
        fn append(
            &self,
            run: &RunId,
            expected: Seq,
            epoch: Epoch,
            idem: &IdemKey,
            at: Timestamp,
            events: &[Event],
        ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
            let outcome = (|| {
                let mut left = self.left.lock().unwrap();
                if matches!(*left, Some(0)) {
                    return Err(HarnessError::Unavailable("crash".into()));
                }
                let seq = ready(self.inner.append(run, expected, epoch, idem, at, events))?;
                if let Some(n) = left.as_mut() {
                    *n -= 1;
                }
                Ok(seq)
            })();
            std::future::ready(outcome)
        }

        fn read(
            &self,
            run: &RunId,
            after: Seq,
        ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
            self.inner.read(run, after)
        }
    }

    struct AlwaysAwait(Wait);

    impl Hooks for AlwaysAwait {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready(Some(Gate::await_wait(self.0.clone())))
        }
    }

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("runner future stayed pending"),
        }
    }

    fn pin() -> Pin {
        Pin {
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: std::collections::BTreeMap::new(),
        }
    }

    fn input(run: &str) -> Input {
        Input {
            run: RunId::new(run),
            input: RunInput {
                messages: vec![message(Role::User, "hi".into())],
            },
            pin: pin(),
        }
    }

    fn text(body: &str) -> Response {
        Response {
            text: body.into(),
            tool_calls: vec![],
            finish: FinishReason::Stop,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }
    }

    fn call(id: &str, name: &str) -> Response {
        Response {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: CallId::new(id),
                name: name.into(),
                arguments: serde_json::json!({}),
            }],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }
    }

    fn boom() -> ModelError {
        ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage::default(),
            message: "down".into(),
        }
    }

    fn agent(
        replies: Vec<Result<Response, ModelError>>,
        tools: ToolRegistry,
        mut hooks: HookList,
    ) -> TestAgent {
        hooks.push_fallback("allow_all", AllowAll);
        Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(replies),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks)
    }

    fn grep(hits: &Arc<AtomicUsize>) -> ToolRegistry {
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Once(hits.clone()))).unwrap();
        tools
    }

    fn fail(class: ErrorClass, retry_after: Option<Duration>) -> ModelError {
        ModelError {
            class,
            retry_after,
            usage: Usage::default(),
            message: "down".into(),
        }
    }

    struct Kinds(Arc<Mutex<Vec<EventKind>>>);

    impl EventSink for Kinds {
        fn emit<'a>(&'a mut self, recorded: &'a Recorded) -> crate::SinkFuture<'a> {
            Box::pin(async move {
                self.0.lock().unwrap().push(recorded.event.kind());
                Ok(())
            })
        }
    }

    fn assert_send<T: Send>(value: T) -> T {
        value
    }

    #[test]
    fn sinks_see_the_journal_in_order_and_the_run_stays_send() {
        let input = input("sink");
        let kinds = Arc::new(Mutex::new(Vec::new()));
        let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), HookList::new());
        worker.sinks.push(Box::new(Kinds(kinds.clone())));
        let Outcome::Done(_) = ready(assert_send(worker.run(&input))).unwrap() else {
            panic!("sink run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let journaled: Vec<EventKind> = log.iter().map(|rec| rec.event.kind()).collect();
        assert_eq!(*kinds.lock().unwrap(), journaled);
    }

    struct NamedTool {
        spec: ToolSpec,
        hits: Arc<AtomicUsize>,
    }

    impl Tool for NamedTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call<'a>(
            &'a self,
            _: &'a CallId,
            _: &'a IdemKey,
            _: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            let name = self.spec.name.clone();
            Box::pin(std::future::ready(Ok(name)))
        }
    }

    fn named(name: &str, risk: Risk, untrusted: bool, hits: &Arc<AtomicUsize>) -> NamedTool {
        NamedTool {
            spec: ToolSpec {
                name: name.into(),
                description: name.into(),
                parameters: None,
                risk,
                effect: Effect::Read,
                reveal: crate::RevealPaths::default(),
                untrusted,
            },
            hits: hits.clone(),
        }
    }

    #[derive(Clone, Copy)]
    enum Mode {
        Allow,
        Deny,
        Ask,
        Again,
        Halt,
    }

    struct TaintPolicy {
        seen: Arc<AtomicUsize>,
        mode: Mode,
    }

    impl Hooks for TaintPolicy {
        fn before_tool<'a>(
            &'a self,
            state: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            self.seen.fetch_add(1, Ordering::Relaxed);
            if call.name != "shell" {
                return hook_ready(Some(Gate::allow()));
            }
            let ask = || Wait::Approval {
                id: WaitId::new("approve"),
                call: call.id.clone(),
            };
            hook_ready(Some(Gate::from(match (state.tainted, self.mode) {
                (true, Mode::Halt) => Decision::Halt {
                    reason: StopReason::Policy,
                },
                (true, Mode::Again) => Decision::Await {
                    wait: Wait::Approval {
                        id: WaitId::new("again"),
                        call: call.id.clone(),
                    },
                },
                (true, Mode::Deny | Mode::Ask) => Decision::Deny {
                    reason: "tainted run".into(),
                },
                (false, Mode::Ask | Mode::Again | Mode::Halt) => Decision::Await { wait: ask() },
                _ => Decision::Allow,
            })))
        }
    }

    type TaintRun = (
        TestAgent,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    );

    fn taint_agent(replies: Vec<Result<Response, ModelError>>, mode: Mode) -> TaintRun {
        let hits = || Arc::new(AtomicUsize::new(0));
        let (fetch_hits, shell_hits, seen) = (hits(), hits(), hits());
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(named("fetch", Risk::Read, true, &fetch_hits)))
            .unwrap();
        tools
            .add(Box::new(named(
                "shell",
                Risk::Dangerous,
                false,
                &shell_hits,
            )))
            .unwrap();
        let mut hooks = HookList::new();
        hooks.push(
            "policy",
            TaintPolicy {
                seen: seen.clone(),
                mode,
            },
        );
        (agent(replies, tools, hooks), fetch_hits, shell_hits, seen)
    }

    fn pair(fetch: &str, shell: &str) -> Response {
        Response {
            text: String::new(),
            tool_calls: vec![
                ToolCall {
                    id: CallId::new(fetch),
                    name: "fetch".into(),
                    arguments: serde_json::json!({}),
                },
                ToolCall {
                    id: CallId::new(shell),
                    name: "shell".into(),
                    arguments: serde_json::json!({}),
                },
            ],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }
    }

    fn park_then(worker: &mut TestAgent, input: &Input, signal: Signal) -> RunState {
        assert!(matches!(
            ready(worker.run(input)).unwrap(),
            Outcome::Parked(_)
        ));
        ready(worker.signal(&input.run, &WaitId::new("approve"), signal)).unwrap()
    }

    #[test]
    fn an_untrusted_result_taints_and_a_later_shell_is_denied() {
        let input = input("taint");
        let (mut worker, fetch_hits, shell_hits, seen) = taint_agent(
            vec![
                Ok(call("c1", "fetch")),
                Ok(call("c2", "shell")),
                Ok(text("done")),
            ],
            Mode::Deny,
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("taint run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let denied = log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolGated { decision: Decision::Deny { reason }, .. }
                    if reason == "tainted run"
            )
        });
        assert_eq!(
            (
                state.tainted,
                state.stop,
                fetch_hits.load(Ordering::Relaxed),
                shell_hits.load(Ordering::Relaxed),
                denied,
                log.iter().any(|rec| matches!(
                    rec.event,
                    Event::ToolDone {
                        untrusted: true,
                        ..
                    }
                )),
            ),
            (true, Some(StopReason::Completed), 1, 0, true, true)
        );
        let replay = fold(&input.run, &log).unwrap();
        assert_eq!(
            (replay.tainted, &replay.history),
            (state.tainted, &state.history)
        );
        let calls = seen.load(Ordering::Relaxed);
        ready(worker.run(&input)).unwrap();
        assert_eq!(seen.load(Ordering::Relaxed), calls);
    }

    #[test]
    fn an_approval_granted_before_taint_is_refused_at_execution() {
        let input = input("recheck");
        let (mut worker, fetch_hits, shell_hits, _) =
            taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Ask);
        let state = park_then(&mut worker, &input, Signal::approved(None));
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let refused = log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolDone {
                    call,
                    outcome: ToolOutcome::Failed { message },
                    ..
                } if call.as_str() == "c2" && message == "tainted run"
            )
        });
        let started = log.iter().any(
            |rec| matches!(&rec.event, Event::ToolStarted { call, .. } if call.as_str() == "c2"),
        );
        assert_eq!(
            (
                state.tainted,
                fetch_hits.load(Ordering::Relaxed),
                shell_hits.load(Ordering::Relaxed),
                refused,
                started,
            ),
            (true, 1, 0, true, false)
        );
    }

    #[test]
    fn an_expired_approval_does_not_run_the_tool() {
        let input = input("expired");
        let (mut worker, _, shell_hits, _) =
            taint_agent(vec![Ok(call("c1", "shell")), Ok(text("done"))], Mode::Ask);
        let state = park_then(&mut worker, &input, Signal::expired());
        assert_eq!(
            (
                shell_hits.load(Ordering::Relaxed),
                state.stop,
                state.history.iter().any(|m| m.content == "denied: expired"),
            ),
            (0, Some(StopReason::Completed), true)
        );
    }

    #[test]
    fn an_untainted_shell_still_runs() {
        let input = input("clean");
        let (mut worker, _, shell_hits, _) =
            taint_agent(vec![Ok(call("c1", "shell")), Ok(text("done"))], Mode::Allow);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("clean run did not finish");
        };
        assert_eq!(
            (
                state.tainted,
                shell_hits.load(Ordering::Relaxed),
                answer(&state).as_deref()
            ),
            (false, 1, Some("done"))
        );
    }

    #[test]
    fn a_tainted_recheck_can_ask_again_without_running() {
        let input = input("ask-again");
        let (mut worker, _, shell_hits, _) =
            taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Again);
        let state = park_then(&mut worker, &input, Signal::approved(None));
        assert_eq!(
            (
                state.state,
                state.tainted,
                shell_hits.load(Ordering::Relaxed),
                state.waits.first().map(|w| w.id().as_str()),
            ),
            (State::Suspended, true, 0, Some("again"))
        );
    }

    #[test]
    fn a_tainted_recheck_halt_stops_the_run_without_calling_the_tool() {
        let input = input("halt");
        let (mut worker, _, shell_hits, seen) =
            taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Halt);
        let state = park_then(&mut worker, &input, Signal::approved(None));
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let halted = log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolGated {
                    call,
                    decision: Decision::Halt { reason: StopReason::Policy },
                    ..
                } if call.as_str() == "c2"
            )
        });
        let started = log.iter().any(
            |rec| matches!(&rec.event, Event::ToolStarted { call, .. } if call.as_str() == "c2"),
        );
        assert_eq!(
            (
                state.state,
                state.stop,
                state.tainted,
                shell_hits.load(Ordering::Relaxed),
                halted,
                started,
            ),
            (
                State::Stopped,
                Some(StopReason::Policy),
                true,
                0,
                true,
                false
            )
        );
        let replay = fold(&input.run, &log).unwrap();
        assert_eq!((replay.state, replay.stop), (state.state, state.stop));
        let calls = seen.load(Ordering::Relaxed);
        ready(worker.run(&input)).unwrap();
        assert_eq!(seen.load(Ordering::Relaxed), calls);
    }

    #[test]
    fn a_repeat_cap_stops_before_the_n_plus_one_call() {
        struct Count(Arc<AtomicUsize>);
        impl Tool for Count {
            fn spec(&self) -> &ToolSpec {
                &SPEC
            }
            fn call<'a>(
                &'a self,
                _: &'a CallId,
                _: &'a IdemKey,
                _: &'a serde_json::Value,
            ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
            {
                self.0.fetch_add(1, Ordering::Relaxed);
                Box::pin(std::future::ready(Ok("42".into())))
            }
        }
        let mut input = input("loop");
        input.pin.max_repeat_calls = Some(2);
        let hits = Arc::new(AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Count(hits.clone()))).unwrap();
        let mut worker = agent(
            vec![
                Ok(call("c1", "grep")),
                Ok(call("c2", "grep")),
                Ok(call("c3", "grep")),
                Ok(text("never")),
            ],
            tools,
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("loop run did not finish");
        };
        assert_eq!(
            (
                state.state,
                state.stop,
                hits.load(Ordering::Relaxed),
                worker.model.remaining()
            ),
            (State::Stopped, Some(StopReason::LoopDetected), 2, 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let before_stop = log
            .iter()
            .position(|rec| matches!(rec.event, Event::RunStopping { .. }))
            .expect("run stopped");
        let at_gate = fold(&input.run, &log[..before_stop]).unwrap();
        assert_eq!(
            (
                at_gate.state,
                at_gate.repeat.as_ref().map(|r| r.count),
                next(&at_gate, Timestamp::new(0))
            ),
            (
                State::Gate,
                Some(3),
                Step::Limit {
                    reason: StopReason::LoopDetected,
                }
            )
        );
    }

    #[test]
    fn a_spent_budget_ends_before_the_next_turn() {
        let mut input = input("budget");
        input.pin.budget_tokens = Some(100);
        let mut spent = call("c1", "grep");
        spent.usage = Usage {
            input: 80,
            output: 30,
            ..Usage::default()
        };
        let hits = Arc::new(AtomicUsize::new(0));
        let mut worker = agent(
            vec![Ok(spent), Ok(text("never"))],
            grep(&hits),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("budget run did not finish");
        };
        assert_eq!(
            (
                state.state,
                state.stop,
                hits.load(Ordering::Relaxed),
                worker.model.remaining()
            ),
            (State::Stopped, Some(StopReason::BudgetExhausted), 1, 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let folded = fold(&input.run, &log).unwrap();
        assert_eq!(next(&folded, Timestamp::new(0)), Step::End);
        let before_stop = log
            .iter()
            .position(|rec| matches!(rec.event, Event::RunStopping { .. }))
            .expect("run stopped");
        let at_compose = fold(&input.run, &log[..before_stop]).unwrap();
        assert_eq!(
            (at_compose.state, next(&at_compose, Timestamp::new(0))),
            (
                State::Compose,
                Step::Limit {
                    reason: StopReason::BudgetExhausted,
                }
            )
        );
    }

    #[test]
    fn a_text_run_claims_and_finishes() {
        let input = input("run-1");
        let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), HookList::new());
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let claim = log
            .iter()
            .find_map(|rec| match &rec.event {
                Event::RunClaimed { epoch } => Some(*epoch),
                _ => None,
            })
            .expect("run was claimed");
        assert_eq!((claim, state.epoch), (Epoch::new(1), Epoch::new(1)));
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (State::Done, Some(StopReason::Completed), Some("done"))
        );
    }

    #[test]
    fn sleep_uses_the_clock_and_a_long_retry_parks() {
        let input = input("run-2");
        let mut hooks = HookList::new();
        hooks.push("retry", Retry(Duration::from_secs(1)));
        let mut worker = agent(
            vec![Err(boom()), Ok(text("later"))],
            ToolRegistry::new(),
            hooks,
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("short retry did not finish");
        };
        assert_eq!(
            (worker.clock.now(), answer(&state).as_deref()),
            (Timestamp::new(1_000), Some("later"))
        );

        let mut hooks = HookList::new();
        hooks.push("retry", Retry(Duration::from_secs(31)));
        let mut worker = agent(
            vec![Err(boom()), Ok(text("later"))],
            ToolRegistry::new(),
            hooks,
        );
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(
            (worker.clock.now(), worker.model.remaining()),
            (Timestamp::new(0), 1)
        );
    }

    #[test]
    fn a_scripted_run_calls_the_tool_once_and_finishes() {
        let input = input("run-3");
        let hits = Arc::new(AtomicUsize::new(0));
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&hits),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(hits.load(Ordering::Relaxed), 1);
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolStarted { key, .. } if key == &tool_key(&input.run, &CallId::new("c1"))
        )));
        assert!(state.history.iter().any(|message| message.content == "42"));
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (State::Done, Some(StopReason::Completed), Some("done"))
        );
    }

    #[test]
    fn an_unknown_tool_is_denied_and_the_model_sees_it() {
        let input = input("run-4");
        let mut worker = agent(
            vec![Ok(call("c9", "missing")), Ok(text("after"))],
            ToolRegistry::new(),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Deny { reason },
                by: None,
                ..
            } if reason == "unknown tool: missing"
        )));
        assert!(state.history.iter().any(|message| {
            message.role == Role::Tool && message.content == "denied: unknown tool: missing"
        }));
        assert!(
            worker
                .model
                .requests()
                .iter()
                .flat_map(|request| &request.messages)
                .any(|message| message.content == "denied: unknown tool: missing")
        );
        assert_eq!(answer(&state).as_deref(), Some("after"));
    }

    #[test]
    fn a_killed_run_resumes_to_the_same_history_without_calling_once_twice() {
        let input = input("run-5");
        let hits = Arc::new(AtomicUsize::new(0));
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&hits),
            HookList::new(),
        );
        assert!(matches!(
            ready(worker.drive(&input, 5)).unwrap(),
            Outcome::Budget(_)
        ));
        let journal = std::mem::replace(&mut worker.journal, MemJournal::new());
        let model = std::mem::replace(&mut worker.model, ScriptedProvider::new(vec![]));
        let mut resumed = test_agent(journal, model, Manual(Mutex::new(Timestamp::new(0))))
            .with_tools(grep(&hits));
        let Outcome::Done(state) = ready(resumed.run(&input)).unwrap() else {
            panic!("resume did not finish");
        };
        let mut clean = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            HookList::new(),
        );
        let Outcome::Done(fresh) = ready(clean.run(&input)).unwrap() else {
            panic!("clean run did not finish");
        };
        assert_eq!(hits.load(Ordering::Relaxed), 1);
        assert_eq!(
            (
                state.state,
                state.stop,
                answer(&state).as_deref(),
                &state.history
            ),
            (
                fresh.state,
                fresh.stop,
                answer(&fresh).as_deref(),
                &fresh.history
            )
        );
    }

    fn await_hooks(wait: Wait) -> HookList {
        let mut hooks = HookList::new();
        hooks.push("await", AwaitApproval { wait });
        hooks
    }

    fn sweep_tools(hits: &Arc<AtomicUsize>) -> ToolRegistry {
        let mut tools = grep(hits);
        tools.add(Box::new(Ping)).unwrap();
        tools
    }

    fn sweep_replies() -> Vec<Result<Response, ModelError>> {
        vec![
            Ok(call("c1", "grep")),
            Ok(call("c2", "ping")),
            Ok(text("done")),
        ]
    }

    fn wake_signal(wait: &Wait) -> Signal {
        match wait {
            Wait::Approval { .. } => Signal::approved(None),
            Wait::Connector { .. } => Signal::rerun(None),
            Wait::UnknownOutcome { .. } => Signal::value("42", None),
            Wait::User { .. } => Signal::value("ok", None),
            Wait::Timer { .. } | Wait::Child { .. } => Signal::expired(),
        }
    }

    fn run_until_stop<J: Journal>(
        agent: &mut TestAgent<J>,
        input: &Input,
    ) -> Result<RunState, HarnessError> {
        match ready(agent.run(input))? {
            Outcome::Done(state) => Ok(state),
            Outcome::Parked(mut state) => {
                while state.state == State::Suspended && !state.waits.is_empty() {
                    let wait = state.waits[0].clone();
                    let signal = wake_signal(&wait);
                    state = ready(agent.signal(&input.run, wait.id(), signal))?;
                }
                Ok(state)
            }
            Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
        }
    }

    fn model_skip(log: &[Recorded]) -> usize {
        log.iter()
            .filter(|rec| {
                matches!(
                    rec.event,
                    Event::ModelDone { .. } | Event::ModelFailed { .. }
                )
            })
            .count()
    }

    #[test]
    fn an_approval_signal_resumes_to_done() {
        let input = input("run-6");
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            await_hooks(wait),
        );
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        let state =
            ready(worker.signal(&input.run, &WaitId::new("approve"), Signal::approved(None)))
                .unwrap();
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let gates = log
            .iter()
            .filter(|rec| {
                matches!(
                    &rec.event,
                    Event::ToolGated { call, .. } if call.as_str() == "c1"
                )
            })
            .count();
        assert_eq!(gates, 1);
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (State::Done, Some(StopReason::Completed), Some("done"))
        );
    }

    #[test]
    fn a_duplicate_signal_is_a_noop_and_a_stale_signal_errors() {
        let input = input("run-7");
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            await_hooks(wait),
        );
        ready(worker.run(&input)).unwrap();
        let signal = Signal::approved(None);
        ready(worker.signal(&input.run, &WaitId::new("approve"), signal.clone())).unwrap();
        let before = ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .len();
        let again = ready(worker.signal(&input.run, &WaitId::new("approve"), signal)).unwrap();
        let after = ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .len();
        assert_eq!((again.state, before), (State::Done, after));
        let different = Signal::rejected("no", None);
        assert!(matches!(
            ready(worker.signal(&input.run, &WaitId::new("approve"), different)),
            Err(HarnessError::StaleSignal)
        ));
        assert!(matches!(
            ready(worker.signal(&input.run, &WaitId::new("missing"), Signal::approved(None))),
            Err(HarnessError::StaleSignal)
        ));
    }

    #[test]
    fn a_passed_deadline_expires_and_a_future_deadline_parks() {
        let expire = input("run-8");
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut hooks = HookList::new();
        hooks.push("await", AlwaysAwait(wait));
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("after"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            hooks,
        );
        assert!(matches!(
            ready(worker.run(&expire)).unwrap(),
            Outcome::Parked(_)
        ));
        let denied =
            ready(worker.signal(&expire.run, &WaitId::new("approve"), Signal::expired())).unwrap();
        assert!(
            denied
                .history
                .iter()
                .any(|message| message.role == Role::Tool && message.content == "denied: expired")
        );

        let timed = input("run-8b");
        let until = Timestamp::new(5_000);
        let timer = Wait::Timer {
            id: WaitId::new("timer"),
            until,
        };
        let mut hooks = HookList::new();
        hooks.push("timer", AlwaysAwait(timer));
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("ticked"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            hooks,
        );
        assert!(matches!(
            ready(worker.run(&timed)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(worker.clock.now(), Timestamp::new(0));
        *worker.clock.0.lock().unwrap() = until;
        let Outcome::Done(state) = ready(worker.run(&timed)).unwrap() else {
            panic!("due timer did not finish");
        };
        let log = ready(worker.journal.read(&timed.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::WaitResolved {
                wait,
                signal: Signal {
                    resolution: Resolution::Expired,
                    ..
                }
            } if wait.as_str() == "timer"
        )));
        assert_eq!(answer(&state).as_deref(), Some("ticked"));
    }

    #[test]
    fn cancel_while_parked_ends_cancelled() {
        let input = input("run-9");
        let wait = Wait::User {
            id: WaitId::new("user"),
        };
        let mut hooks = HookList::new();
        hooks.push("await", AlwaysAwait(wait));
        let mut worker = agent(
            vec![Ok(call("c1", "grep"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            hooks,
        );
        let missing = RunId::new("missing");
        let err = ready(worker.cancel(&missing)).unwrap_err();
        assert!(
            matches!(
                err,
                HarnessError::IllegalTransition {
                    from: State::Start,
                    event: "run_stopping",
                }
            ) && ready(worker.journal.read(&missing, Seq::new(0)))
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        let closing = ready(worker.cancel(&input.run)).unwrap();
        assert_eq!(
            (closing.state, closing.stop),
            (State::Closing, Some(StopReason::Cancelled))
        );
        let Outcome::Done(ended) = ready(worker.run(&input)).unwrap() else {
            panic!("cancel did not end");
        };
        assert_eq!(
            (ended.state, ended.stop),
            (State::Stopped, Some(StopReason::Cancelled))
        );
        let again = ready(worker.cancel(&input.run)).unwrap();
        assert_eq!(again.state, State::Stopped);
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let stops = log
            .iter()
            .filter(|rec| matches!(rec.event, Event::RunStopping { .. }))
            .count();
        assert_eq!(stops, 1);
    }

    #[test]
    fn resume_keeps_the_journaled_pin() {
        let mut first = input("run-10");
        first.pin.instructions = "pin-a".into();
        let wait = Wait::User {
            id: WaitId::new("user"),
        };
        let mut hooks = HookList::new();
        hooks.push("await", AlwaysAwait(wait));
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&Arc::new(AtomicUsize::new(0))),
            hooks,
        );
        assert!(matches!(
            ready(worker.run(&first)).unwrap(),
            Outcome::Parked(_)
        ));
        let mut drifted = first.clone();
        drifted.pin.instructions = "pin-b".into();
        drifted.pin.model = "other".into();
        assert!(matches!(
            ready(worker.run(&drifted)).unwrap(),
            Outcome::Parked(_)
        ));
        let state =
            ready(worker.signal(&first.run, &WaitId::new("user"), Signal::value("go", None)))
                .unwrap();
        let log = ready(worker.journal.read(&first.run, Seq::new(0))).unwrap();
        let started = log.iter().rev().find_map(|rec| match &rec.event {
            Event::ModelStarted { request, .. } => Some(request),
            _ => None,
        });
        let request = started.expect("model started after resume");
        assert_eq!(request.model, "m");
        assert!(
            request
                .messages
                .iter()
                .any(|message| message.role == Role::System && message.content == "pin-a")
        );
        assert_eq!(answer(&state).as_deref(), Some("done"));
    }

    #[test]
    fn a_crash_after_every_append_resumes_to_the_same_end() {
        let replies = sweep_replies();
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let hits = Arc::new(AtomicUsize::new(0));
        let mut clean = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(replies.clone()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(sweep_tools(&hits))
        .with_hooks(await_hooks(wait.clone()));
        let clean_in = input("sweep");
        let want = run_until_stop(&mut clean, &clean_in).unwrap();
        let want_log = ready(clean.journal.read(&clean_in.run, Seq::new(0))).unwrap();
        let n = want_log.len();
        let once_cut = want_log
            .iter()
            .find_map(|rec| match &rec.event {
                Event::ToolStarted { call, .. } if call.as_str() == "c1" => {
                    Some(rec.seq.as_u64() as usize)
                }
                _ => None,
            })
            .expect("once tool started");
        assert_eq!(
            (
                want.state,
                want.stop,
                answer(&want).as_deref(),
                hits.load(Ordering::Relaxed)
            ),
            (State::Done, Some(StopReason::Completed), Some("done"), 1)
        );

        for k in 0..n {
            let hits = Arc::new(AtomicUsize::new(0));
            let journal = CrashJournal::after(k);
            let mut worker = test_agent(
                journal,
                ScriptedProvider::new(replies.clone()),
                Manual(Mutex::new(Timestamp::new(0))),
            )
            .with_tools(sweep_tools(&hits))
            .with_hooks(await_hooks(wait.clone()));
            let case = input("sweep");
            let first = run_until_stop(&mut worker, &case);
            let state = match first {
                Ok(state) => state,
                Err(HarnessError::Unavailable(_)) => {
                    let log = ready(worker.journal.read(&case.run, Seq::new(0))).unwrap();
                    let crashed = fold(&case.run, &log).unwrap();
                    let epoch = crashed.epoch;
                    worker.journal.clear();
                    worker.model = ScriptedProvider::new(replies[model_skip(&log)..].to_vec());
                    worker.tools = sweep_tools(&hits);
                    worker.hooks = await_hooks(wait.clone());
                    let state = run_until_stop(&mut worker, &case).expect("resume");
                    assert!(
                        state.epoch > epoch,
                        "k={k}: epoch {:?} then {:?}",
                        epoch,
                        state.epoch
                    );
                    state
                }
                Err(err) => panic!("k={k}: {err}"),
            };
            let log = ready(worker.journal.read(&case.run, Seq::new(0))).unwrap();
            fold(&case.run, &log).expect("fold after resume");
            assert_eq!(hits.load(Ordering::Relaxed), 1, "k={k}");
            assert_eq!(
                (state.state, state.stop, answer(&state).as_deref()),
                (want.state, want.stop, answer(&want).as_deref()),
                "k={k}"
            );
            if k == once_cut {
                assert!(
                    log.iter()
                        .any(|rec| matches!(rec.event, Event::ToolLost { .. })),
                    "k={k}: ToolStarted without ToolDone must record ToolLost"
                );
            } else {
                assert_eq!(&state.history, &want.history, "k={k}");
            }
        }
    }

    fn pin_background() -> Pin {
        let mut pin = pin();
        pin.tools.insert(START_BACKGROUND.into(), "builtin".into());
        pin
    }

    fn input_background(run: &str) -> Input {
        Input {
            run: RunId::new(run),
            input: RunInput {
                messages: vec![message(Role::User, "hi".into())],
            },
            pin: pin_background(),
        }
    }

    fn spawn_call(id: &str, prompt: &str) -> Response {
        Response {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: CallId::new(id),
                name: START_BACKGROUND.into(),
                arguments: serde_json::json!({ "prompt": prompt }),
            }],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }
    }

    fn background_agent(
        journal: MemJournal,
        replies: Vec<Result<Response, ModelError>>,
    ) -> TestAgent {
        test_agent(
            journal,
            ScriptedProvider::new(replies),
            Manual(Mutex::new(Timestamp::new(0))),
        )
    }

    #[test]
    fn start_background_spawns_and_the_parent_finishes() {
        let mut worker = background_agent(
            MemJournal::new(),
            vec![Ok(spawn_call("c1", "look")), Ok(text("done"))],
        );
        let input = input_background("parent");
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert_eq!(state.state, State::Done);
        let child = RunId::new("child:parent:c1");
        assert!(state.children.contains_key(&child));
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let spawned = log
            .iter()
            .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
            .count();
        let done = log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolDone {
                    call,
                    outcome: ToolOutcome::Ok { content },
                    ..
                } if call.as_str() == "c1" && content == child.as_str()
            )
        });
        assert_eq!((spawned, done), (1, true));
        let batch = log.windows(2).any(|pair| {
            matches!(pair[0].event, Event::ChildSpawned { .. })
                && matches!(pair[1].event, Event::ToolDone { .. })
                && pair[0].seq.as_u64() + 1 == pair[1].seq.as_u64()
        });
        assert!(batch, "ChildSpawned and ToolDone must share one append");
        let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        assert_eq!(child_log.len(), 1);
        assert!(matches!(
            &child_log[0].event,
            Event::RunStarted { parent: Some(p), .. } if p.run == input.run
        ));
    }

    #[test]
    fn a_killed_child_resumes_to_the_same_end() {
        let mut clean = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("parent-done")),
                Ok(text("child-done")),
            ],
        );
        let parent = input_background("parent");
        ready(clean.run(&parent)).unwrap();
        let child = RunId::new("child:parent:c1");
        let Outcome::Done(want) = ready(clean.run_child(&child)).unwrap() else {
            panic!("clean child did not finish");
        };
        assert_eq!(answer(&want).as_deref(), Some("child-done"));

        struct CrashOn {
            inner: MemJournal,
            target: RunId,
            left: Mutex<Option<usize>>,
        }

        impl Journal for CrashOn {
            fn append(
                &self,
                run: &RunId,
                expected: Seq,
                epoch: Epoch,
                idem: &IdemKey,
                at: Timestamp,
                events: &[Event],
            ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
                let outcome = (|| {
                    if run == &self.target {
                        let started = !ready(self.inner.read(run, Seq::new(0)))?.is_empty();
                        if started {
                            let mut left = self.left.lock().unwrap();
                            if matches!(*left, Some(0)) {
                                return Err(HarnessError::Unavailable("crash".into()));
                            }
                            let seq =
                                ready(self.inner.append(run, expected, epoch, idem, at, events))?;
                            if let Some(n) = left.as_mut() {
                                *n -= 1;
                            }
                            return Ok(seq);
                        }
                    }
                    ready(self.inner.append(run, expected, epoch, idem, at, events))
                })();
                std::future::ready(outcome)
            }

            fn read(
                &self,
                run: &RunId,
                after: Seq,
            ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
                self.inner.read(run, after)
            }
        }

        let want_log = ready(clean.journal.read(&child, Seq::new(0))).unwrap();
        // Crash after the durable start, on each later child append.
        let n = want_log.len().saturating_sub(1);
        for k in 0..n {
            let journal = CrashOn {
                inner: MemJournal::new(),
                target: child.clone(),
                left: Mutex::new(Some(k)),
            };
            let mut child_replies = vec![Ok(spawn_call("c1", "look")), Ok(text("parent-done"))];
            child_replies.extend((0..8).map(|_| Ok(text("child-done"))));
            let mut worker = test_agent(
                journal,
                ScriptedProvider::new(child_replies),
                Manual(Mutex::new(Timestamp::new(0))),
            );
            ready(worker.run(&parent)).unwrap();
            let first = ready(worker.run_child(&child));
            assert!(first.is_err(), "k={k}");
            *worker.journal.left.lock().unwrap() = None;
            let Outcome::Done(state) = ready(worker.run_child(&child)).unwrap() else {
                panic!("k={k}: resume did not finish");
            };
            assert_eq!(
                (state.state, answer(&state).as_deref()),
                (want.state, answer(&want).as_deref()),
                "k={k}"
            );
        }
    }

    #[test]
    fn a_crash_before_the_parent_spawn_record_retries() {
        // Appends before the [ChildSpawned, ToolDone] batch: claim, start,
        // model start/done, gate, tool start, then the child RunStarted.
        let journal = CrashJournal::after(7);
        let mut worker = test_agent(
            journal,
            ScriptedProvider::new(vec![Ok(spawn_call("c1", "look")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        let input = input_background("parent");
        assert!(ready(worker.run(&input)).is_err());
        let child = RunId::new("child:parent:c1");
        assert_eq!(
            ready(worker.journal.read(&child, Seq::new(0)))
                .unwrap()
                .len(),
            1
        );
        assert!(
            ready(worker.journal.read(&input.run, Seq::new(0)))
                .unwrap()
                .iter()
                .all(|rec| !matches!(rec.event, Event::ChildSpawned { .. }))
        );
        worker.journal.clear();
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("resume did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let spawned = log
            .iter()
            .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
            .count();
        let child_starts = ready(worker.journal.read(&child, Seq::new(0)))
            .unwrap()
            .iter()
            .filter(|rec| matches!(rec.event, Event::RunStarted { .. }))
            .count();
        assert_eq!((spawned, child_starts, state.children.len()), (1, 1, 1));
    }

    #[test]
    fn a_call_without_a_prompt_fails_the_tool_and_starts_no_child() {
        let bad = Response {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: CallId::new("c1"),
                name: START_BACKGROUND.into(),
                arguments: serde_json::json!({}),
            }],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        };
        let mut worker = background_agent(MemJournal::new(), vec![Ok(bad), Ok(text("done"))]);
        let input = input_background("parent");
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert_eq!(state.state, State::Done);
        assert!(state.children.is_empty());
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(
            log.iter()
                .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
        );
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolDone {
                outcome: ToolOutcome::Failed { message },
                ..
            } if message == "start_background requires prompt"
        )));
        assert_eq!(worker.journal.run_ids(), vec![input.run]);
    }

    #[test]
    fn the_sweep_finds_an_unfinished_child() {
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("done")),
                Ok(text("child-done")),
            ],
        );
        let input = input_background("parent");
        ready(worker.run(&input)).unwrap();
        let child = RunId::new("child:parent:c1");
        let unfinished = ready(crate::unfinished_children(
            &worker.journal,
            &worker.journal.run_ids(),
        ))
        .unwrap();
        assert_eq!(unfinished, vec![child.clone()]);
        ready(worker.run_child(&child)).unwrap();
        let after = ready(crate::unfinished_children(
            &worker.journal,
            &worker.journal.run_ids(),
        ))
        .unwrap();
        assert!(after.is_empty());
    }

    struct AwaitChild(Wait);

    impl Hooks for AwaitChild {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready(Some(Gate::await_wait(self.0.clone())))
        }
    }

    struct CountWake(Arc<AtomicUsize>);

    impl Waker for CountWake {
        fn wake(&self, _: &RunId, _: &Completion) -> impl Future<Output = ()> + Send {
            self.0.fetch_add(1, Ordering::Relaxed);
            std::future::ready(())
        }
    }

    fn child_of(parent: &RunId) -> RunId {
        crate::child_id(parent, &CallId::new("c1"))
    }

    fn completions(log: &[Recorded]) -> usize {
        log.iter()
            .filter(|rec| matches!(rec.event, Event::ChildCompleted { .. }))
            .count()
    }

    #[test]
    fn a_finished_child_records_one_completion() {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(text("parent")), Ok(text("child"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_waker(CountWake(hits.clone()));
        let parent = input("parent");
        let Outcome::Done(done) = ready(worker.run(&parent)).unwrap() else {
            panic!("parent did not finish");
        };
        assert_eq!(done.state, State::Done);
        ready(start_child(
            &worker.journal,
            &parent.run,
            Epoch::new(1),
            &CallId::new("c1"),
            &crate::ChildTask {
                prompt: "look".into(),
            },
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(1),
        ))
        .unwrap();
        let child = child_of(&parent.run);
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let again = ready(worker.run_child(&child)).unwrap();
        assert!(matches!(again, Outcome::Done(_)));
        let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
        assert_eq!(completions(&log), 1);
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        let parent_state = crate::fold(&parent.run, &log).unwrap();
        assert_eq!(
            (parent_state.state, parent_state.undelivered.len()),
            (State::Done, 1)
        );
        let found = ready(crate::undelivered_parents(
            &worker.journal,
            &worker.journal.run_ids(),
        ))
        .unwrap();
        assert_eq!(found, vec![parent.run]);
    }

    #[test]
    fn a_parked_parent_resumes_when_the_child_completes() {
        let parent = input("parent");
        let child = child_of(&parent.run);
        let mut hooks = HookList::new();
        hooks.push(
            "child",
            AwaitChild(Wait::Child {
                id: WaitId::new("kid"),
                child: child.clone(),
            }),
        );
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Ping)).unwrap();
        let mut worker = agent(
            vec![
                Ok(call("c1", "ping")),
                Ok(text("child-done")),
                Ok(text("done")),
            ],
            tools,
            hooks,
        );
        ready(start_child(
            &worker.journal,
            &parent.run,
            Epoch::new(1),
            &CallId::new("c1"),
            &crate::ChildTask {
                prompt: "look".into(),
            },
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(1),
        ))
        .unwrap();
        let Outcome::Parked(parked) = ready(worker.run(&parent)).unwrap() else {
            panic!("parent did not park");
        };
        assert!(
            parked
                .waits
                .iter()
                .any(|wait| matches!(wait, Wait::Child { .. }))
        );
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
        assert_eq!(completions(&log), 1);
        let found = ready(crate::undelivered_parents(
            &worker.journal,
            &worker.journal.run_ids(),
        ))
        .unwrap();
        assert_eq!(found, vec![parent.run.clone()]);
        let Outcome::Done(done) = ready(worker.run(&parent)).unwrap() else {
            panic!("parent did not resume");
        };
        assert_eq!(done.state, State::Done);
        assert!(done.waits.is_empty());
    }

    /// Inserts one `ChildCompleted` before the first append that contains `kind`.
    struct BeforeKind {
        inner: MemJournal,
        kind: EventKind,
        armed: Mutex<bool>,
    }

    impl Journal for BeforeKind {
        fn append(
            &self,
            run: &RunId,
            expected: Seq,
            epoch: Epoch,
            idem: &IdemKey,
            at: Timestamp,
            events: &[Event],
        ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
            let outcome = (|| {
                let hit = events.iter().any(|event| event.kind() == self.kind);
                if hit && *self.armed.lock().unwrap() {
                    *self.armed.lock().unwrap() = false;
                    let last = ready(self.inner.read(run, Seq::new(0)))?
                        .last()
                        .map(|rec| rec.seq)
                        .unwrap_or(Seq::new(0));
                    let completion = Completion {
                        child: RunId::new(format!("child:{run}:c1")),
                        end_seq: Seq::new(1),
                        reason: StopReason::Completed,
                        output: Some("x".into()),
                        usage: Usage::default(),
                        untrusted: false,
                    };
                    ready(self.inner.append(
                        run,
                        last,
                        epoch,
                        &IdemKey::new(format!("{run}:race")),
                        at,
                        &[Event::ChildCompleted { completion }],
                    ))?;
                }
                ready(self.inner.append(run, expected, epoch, idem, at, events))
            })();
            std::future::ready(outcome)
        }

        fn read(
            &self,
            run: &RunId,
            after: Seq,
        ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
            self.inner.read(run, after)
        }
    }

    fn before(kind: EventKind) -> BeforeKind {
        BeforeKind {
            inner: MemJournal::new(),
            kind,
            armed: Mutex::new(true),
        }
    }

    #[test]
    fn a_completion_before_tool_done_keeps_the_once_outcome() {
        let hits = Arc::new(AtomicUsize::new(0));
        let input = input("parent");
        let mut worker = test_agent(
            before(EventKind::ToolDone),
            ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&hits));
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let outcome = log.iter().find_map(|rec| match &rec.event {
            Event::ToolDone { outcome, .. } => Some(outcome.clone()),
            _ => None,
        });
        assert_eq!(
            (
                hits.load(Ordering::Relaxed),
                outcome,
                log.iter()
                    .any(|rec| matches!(rec.event, Event::ToolLost { .. })),
                state.state,
                completions(&log),
                state.undelivered.len(),
                state.delivered.len(),
            ),
            (
                1,
                Some(ToolOutcome::Ok {
                    content: "42".into()
                }),
                false,
                State::Done,
                1,
                0,
                1
            )
        );
    }

    #[test]
    fn a_completion_before_model_done_calls_the_provider_once() {
        let input = input("parent");
        let mut worker = test_agent(
            before(EventKind::ModelDone),
            ScriptedProvider::new(vec![Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert_eq!(
            (worker.model.remaining(), worker.model.requests().len()),
            (0, 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(
            (state.state, completions(&log), answer(&state).as_deref()),
            (State::Done, 1, Some("done"))
        );
    }

    struct AwaitNamed(&'static str);

    impl Hooks for AwaitNamed {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready((call.name == self.0).then(|| {
                Gate::await_wait(Wait::User {
                    id: WaitId::new("user"),
                })
            }))
        }
    }

    struct AwaitSeq(&'static str);

    impl Hooks for AwaitSeq {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready((call.name == self.0).then(|| {
                Gate::await_wait(Wait::User {
                    id: WaitId::new(format!("user-{}", call.id)),
                })
            }))
        }
    }

    struct Boom;

    impl Tool for Boom {
        fn spec(&self) -> &ToolSpec {
            &BOOM
        }

        fn call<'a>(
            &'a self,
            _: &'a CallId,
            _: &'a IdemKey,
            _: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            Box::pin(async { panic!("tool blew up") })
        }
    }

    static BOOM: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
        name: "boom".into(),
        description: "panic".into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Once,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    });

    fn count_kind(log: &[Recorded], kind: EventKind) -> usize {
        log.iter().filter(|rec| rec.event.kind() == kind).count()
    }

    #[test]
    fn a_repeated_steer_resolves_the_user_wait_once() {
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(Once(Arc::new(AtomicUsize::new(0)))))
            .unwrap();
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("parent")),
                Ok(call("c1", "grep")),
                Ok(text("after")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hook("await-grep", AwaitNamed("grep"));
        let input = input_background("parent");
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        assert!(matches!(
            ready(worker.run_child(&child)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(
            ready(worker.steer(&input.run, &child, "faster"))
                .unwrap()
                .state,
            State::Done
        );
        assert_eq!(
            ready(worker.steer(&input.run, &child, "faster"))
                .unwrap()
                .state,
            State::Done
        );
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        let resolved = child_log
            .iter()
            .filter(|rec| {
                matches!(
                    &rec.event,
                    Event::WaitResolved {
                        signal: Signal {
                            resolution: Resolution::Value { content },
                            ..
                        },
                        ..
                    } if content == "faster"
                )
            })
            .count();
        let child_state = fold(&child, &child_log).unwrap();
        assert_eq!(
            (
                count_kind(&parent_log, EventKind::ChildSteered),
                resolved,
                child_state.state,
                answer(&child_state).as_deref(),
                worker.model.requests().len(),
            ),
            (1, 1, State::Done, Some("after"), 4)
        );
    }

    #[test]
    fn cancel_after_the_parent_ended_still_stops_the_child() {
        let mut worker = background_agent(
            MemJournal::new(),
            vec![Ok(spawn_call("c1", "look")), Ok(text("parent"))],
        );
        let input = input_background("parent");
        let Outcome::Done(parent) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert_eq!(parent.state, State::Done);
        let child = RunId::new("child:parent:c1");
        let parent = ready(worker.cancel_child(&input.run, &child)).unwrap();
        assert_eq!(parent.state, State::Done);
        let stopping = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        assert!(stopping.iter().any(|rec| matches!(
            &rec.event,
            Event::RunStopping {
                reason: StopReason::Cancelled,
                ..
            }
        )));
        let Outcome::Done(ended) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let parent_state = fold(&input.run, &parent_log).unwrap();
        assert_eq!(
            (
                ended.state,
                ended.stop,
                parent_state.state,
                count_kind(&parent_log, EventKind::ChildCancelRequested),
                completions(&parent_log),
            ),
            (
                State::Stopped,
                Some(StopReason::Cancelled),
                State::Done,
                1,
                1
            )
        );
    }

    #[test]
    fn steer_writes_nothing_for_a_foreign_or_unready_child() {
        let mut worker = background_agent(
            MemJournal::new(),
            vec![Ok(spawn_call("c1", "look")), Ok(text("parent"))],
        );
        let input = input_background("parent");
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        let foreign = ready(worker.steer(&input.run, &RunId::new("child:other:c1"), "x"));
        let unready = ready(worker.steer(&input.run, &child, "x"));
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(
            (
                foreign.unwrap_err().to_string(),
                matches!(unready, Err(HarnessError::StaleSignal)),
                count_kind(&parent_log, EventKind::ChildSteered),
            ),
            ("run is not a child of parent".into(), true, 0)
        );
    }

    #[test]
    fn two_steers_with_the_same_message_on_successive_waits() {
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(Once(Arc::new(AtomicUsize::new(0)))))
            .unwrap();
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("parent")),
                Ok(call("c1", "grep")),
                Ok(call("c2", "grep")),
                Ok(text("after")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hook("await-grep", AwaitSeq("grep"));
        let input = input_background("parent");
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        assert!(matches!(
            ready(worker.run_child(&child)).unwrap(),
            Outcome::Parked(_)
        ));
        ready(worker.steer(&input.run, &child, "continue")).unwrap();
        assert!(matches!(
            ready(worker.run_child(&child)).unwrap(),
            Outcome::Parked(_)
        ));
        ready(worker.steer(&input.run, &child, "continue")).unwrap();
        let Outcome::Done(ended) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let resolved = ready(worker.journal.read(&child, Seq::new(0)))
            .unwrap()
            .iter()
            .filter(|rec| {
                matches!(
                    &rec.event,
                    Event::WaitResolved {
                        signal: Signal {
                            resolution: Resolution::Value { content },
                            ..
                        },
                        ..
                    } if content == "continue"
                )
            })
            .count();
        assert_eq!(
            (
                count_kind(&parent_log, EventKind::ChildSteered),
                resolved,
                ended.state,
                answer(&ended).as_deref(),
            ),
            (2, 2, State::Done, Some("after"))
        );
    }

    #[test]
    fn cancel_of_a_finished_child_writes_nothing_on_the_parent() {
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("parent")),
                Ok(text("child")),
            ],
        );
        let input = input_background("parent");
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let parent = ready(worker.cancel_child(&input.run, &child)).unwrap();
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(
            (
                parent.state,
                count_kind(&parent_log, EventKind::ChildCancelRequested),
                completions(&parent_log),
            ),
            (State::Done, 0, 1)
        );
    }

    #[test]
    fn a_panicking_child_fails_and_completes_the_parent() {
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Boom)).unwrap();
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("parent")),
                Ok(call("c9", "boom")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools);
        let input = input_background("parent");
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        let Outcome::Done(ended) = ready(worker.run_child(&child)).unwrap() else {
            panic!("panic escaped the child run");
        };
        let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let reason = parent_log.iter().find_map(|rec| match &rec.event {
            Event::ChildCompleted { completion } => Some(completion.reason),
            _ => None,
        });
        let parent_state = fold(&input.run, &parent_log).unwrap();
        assert_eq!(
            (
                ended.state,
                ended.stop,
                reason,
                parent_state.state,
                completions(&parent_log),
            ),
            (
                State::Failed,
                Some(StopReason::Failed),
                Some(StopReason::Failed),
                State::Done,
                1
            )
        );
    }

    #[test]
    fn fan_out_cap_fails_the_extra_spawn() {
        let mut input = input_background("parent");
        input.pin.max_children = Some(1);
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "one")),
                Ok(spawn_call("c2", "two")),
                Ok(text("done")),
            ],
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let failed = log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolDone { outcome: ToolOutcome::Failed { message }, .. }
                    if message == "child fan-out cap exceeded"
            )
        });
        assert_eq!(
            (
                state.state,
                state.children.len(),
                count_kind(&log, EventKind::ChildSpawned),
                failed
            ),
            (State::Done, 1, 1, true)
        );
    }

    #[test]
    fn depth_cap_fails_a_grandchild() {
        let mut input = input_background("parent");
        input.pin.max_child_depth = Some(1);
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "one")),
                Ok(text("parent")),
                Ok(spawn_call("c2", "nest")),
                Ok(text("child")),
            ],
        );
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = RunId::new("child:parent:c1");
        let Outcome::Done(ended) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        let failed = child_log.iter().any(|rec| {
            matches!(
                &rec.event,
                Event::ToolDone { outcome: ToolOutcome::Failed { message }, .. }
                    if message == "child depth cap exceeded"
            )
        });
        let grandchild = RunId::new("child:child:parent:c1:c2");
        let empty = ready(worker.journal.read(&grandchild, Seq::new(0)))
            .unwrap()
            .is_empty();
        assert_eq!(
            (ended.state, ended.children.len(), failed, empty),
            (State::Done, 0, true, true)
        );
    }

    fn spawn_limits(extra: serde_json::Value, usage: Usage) -> Response {
        let mut arguments = extra;
        if arguments.get("prompt").is_none() {
            arguments["prompt"] = json!("look");
        }
        Response {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: CallId::new("c1"),
                name: START_BACKGROUND.into(),
                arguments,
            }],
            finish: FinishReason::ToolCalls,
            usage,
            opaque: None,
            source: None,
        }
    }

    struct Deny(&'static str);

    impl Hooks for Deny {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready((call.name == self.0).then(|| Gate::deny("no")))
        }
    }

    #[test]
    fn a_spawn_journals_the_narrowed_pin() {
        let mut input = input_background("clip");
        input.pin.budget_tokens = Some(30);
        input.pin.max_repeat_calls = Some(2);
        input.pin.model = "main".into();
        input.pin.fallback_models = vec!["a".into(), "b".into()];
        let spawn = spawn_limits(
            json!({
                "max_turns": 99,
                "budget_tokens": 1000,
                "max_repeat_calls": 9,
                "fallback_models": ["b", "nope", "a"]
            }),
            Usage {
                input: 20,
                output: 0,
                cached: 0,
                reasoning: 0,
            },
        );
        let mut worker = background_agent(MemJournal::new(), vec![Ok(spawn), Ok(text("done"))]);
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = child_of(&input.run);
        let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        let Event::RunStarted { pin, tainted, .. } = &log[0].event else {
            panic!("child start");
        };
        assert_eq!(
            (
                pin.max_turns,
                pin.budget_tokens,
                pin.max_repeat_calls,
                pin.fallback_models.clone(),
                *tainted,
            ),
            (4, Some(10), Some(2), vec!["b".into(), "a".into()], false)
        );
        let folded = fold(&child, &log).unwrap();
        assert_eq!(folded.pin.as_ref(), Some(pin));
        let mut loose = pin.clone();
        loose.max_turns = 99;
        let clash = ready(start_child(
            &worker.journal,
            &input.run,
            Epoch::new(1),
            &CallId::new("c1"),
            &crate::ChildTask {
                prompt: "look".into(),
            },
            &ChildPin {
                pin: loose,
                tainted: false,
            },
            Timestamp::new(1),
        ));
        assert!(matches!(clash, Err(HarnessError::Idempotency)));
        assert_eq!(
            ready(worker.journal.read(&child, Seq::new(0)))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn child_usage_is_added_to_the_parent() {
        let mut input = input_background("spend");
        input.pin.budget_tokens = Some(30);
        let spawn = spawn_limits(
            json!({}),
            Usage {
                input: 10,
                output: 0,
                cached: 0,
                reasoning: 0,
            },
        );
        let mut child_done = text("child");
        child_done.usage = Usage {
            input: 25,
            output: 0,
            cached: 0,
            reasoning: 0,
        };
        let mut worker = background_agent(
            MemJournal::new(),
            vec![Ok(spawn), Ok(text("done")), Ok(child_done)],
        );
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let child = child_of(&input.run);
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        let parent = fold(
            &input.run,
            &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
        )
        .unwrap();
        let completion = parent
            .undelivered
            .iter()
            .find(|item| item.child == child)
            .unwrap();
        assert_eq!(
            (
                completion.usage.total(),
                parent.usage.total(),
                parent.tainted
            ),
            (25, 35, false)
        );
    }

    #[test]
    fn a_tainted_parent_starts_a_tainted_child() {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(named("fetch", Risk::Read, true, &hits)))
            .unwrap();
        let mut input = input_background("tainted-parent");
        input.pin.tools.insert("fetch".into(), "fp".into());
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(call("c0", "fetch")),
                Ok(spawn_call("c1", "look")),
                Ok(text("done")),
            ],
        );
        worker.tools = tools;
        let Outcome::Done(parent) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert!(parent.tainted);
        let child = child_of(&input.run);
        let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        let Event::RunStarted { tainted: true, .. } = &log[0].event else {
            panic!("child start was clean");
        };
        assert!(fold(&child, &log).unwrap().tainted);
    }

    #[test]
    fn a_tainted_child_result_taints_the_parent() {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(named("fetch", Risk::Read, true, &hits)))
            .unwrap();
        let mut input = input_background("tainted-child");
        input.pin.tools.insert("fetch".into(), "fp".into());
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("done")),
                Ok(call("c1", "fetch")),
                Ok(text("child")),
            ],
        );
        worker.tools = tools;
        let Outcome::Done(parent) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        assert!(!parent.tainted);
        let child = child_of(&input.run);
        let Outcome::Done(done) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        assert!(done.tainted);
        let parent = fold(
            &input.run,
            &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
        )
        .unwrap();
        assert!(parent.tainted);
        assert!(parent.undelivered.iter().any(|item| item.untrusted));
    }

    #[test]
    fn a_child_keeps_the_parent_hooks() {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(named("ping", Risk::Read, false, &hits)))
            .unwrap();
        let mut hooks = allow_hooks();
        hooks.push("deny", Deny("ping"));
        let input = input_background("hooks");
        let mut worker = background_agent(
            MemJournal::new(),
            vec![
                Ok(spawn_call("c1", "look")),
                Ok(text("done")),
                Ok(call("c1", "ping")),
                Ok(text("child")),
            ],
        );
        worker.tools = tools;
        worker.hooks = hooks;
        ready(worker.run(&input)).unwrap();
        let child = child_of(&input.run);
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Deny { .. },
                ..
            }
        )));
    }

    #[test]
    fn bare_agent_fails_closed_on_registered_tools() {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&hits));
        let input = input("fail-closed");
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Deny { reason },
                by: None,
                ..
            } if reason == "tool not allowed: grep"
        )));
        assert_eq!(answer(&state).as_deref(), Some("done"));
    }

    #[test]
    fn unknown_tool_ignores_allow_fallback_but_honors_hook_deny_and_halt() {
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "ghost")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        let input_a = input("ghost-allow");
        ready(worker.run(&input_a)).unwrap();
        let log = ready(worker.journal.read(&input_a.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Deny { reason },
                by: None,
                ..
            } if reason == "unknown tool: ghost"
        )));

        struct HaltUnknown;
        impl Hooks for HaltUnknown {
            fn before_tool<'a>(
                &'a self,
                _: &'a RunState,
                _: &'a ToolCall,
                _: Option<&'a ToolSpec>,
            ) -> HookFuture<'a, Option<Gate>> {
                hook_ready(Some(Gate::halt(StopReason::Policy)))
            }
        }
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "ghost"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_hook("halt", HaltUnknown);
        let input_b = input("ghost-halt");
        let Outcome::Done(state) = ready(worker.run(&input_b)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(state.stop, Some(StopReason::Policy));
        let log = ready(worker.journal.read(&input_b.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Halt { reason: StopReason::Policy },
                by: Some(name),
                ..
            } if name == "halt"
        )));
    }

    #[test]
    fn bare_agent_gives_up_on_model_error_without_recover_hook() {
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Err(fail(ErrorClass::Transient, None)),
                Ok(text("never")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        let input = input("no-recover");
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(
            (state.state, state.stop, worker.model.remaining()),
            (State::Failed, Some(StopReason::Failed), 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ModelFailed {
                recovery: Recovery::GiveUp,
                hook: None,
                ..
            }
        )));
    }

    #[test]
    fn bare_agent_uses_noop_engine_and_clears_part_bytes() {
        let mut input = input("noop-guard");
        input.input.messages[0].content = "mail ada@b.ch".into();
        input.input.messages[0].parts.push(Part {
            kind: PartKind::Image,
            media_type: "image/png".into(),
            name: None,
            reference: None,
            text: Some("ada@b.ch".into()),
            bytes: b"secret-bytes".to_vec(),
        });
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(state.history[0].content, "mail ada@b.ch");
        assert!(state.history[0].parts[0].bytes.is_empty());
        assert_eq!(state.history[0].parts[0].text.as_deref(), Some("ada@b.ch"));
    }

    #[test]
    fn max_inline_sleep_controls_whether_retry_sleeps_or_parks() {
        let input = input("sleep-cap");
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Err(boom()), Ok(text("ok"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_hook("retry", Retry(Duration::from_secs(60)))
        .with_max_inline_sleep(Duration::from_secs(120));
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("expected inline sleep under custom cap");
        };
        assert_eq!(
            (worker.clock.now(), answer(&state).as_deref()),
            (Timestamp::new(60_000), Some("ok"))
        );

        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Err(boom()), Ok(text("later"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_hook("retry", Retry(Duration::from_secs(6)))
        .with_max_inline_sleep(Duration::from_secs(5));
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(
            (worker.clock.now(), worker.model.remaining()),
            (Timestamp::new(0), 1)
        );
    }

    #[test]
    fn rejected_approval_denies_tool_and_never_runs_it() {
        let hits = Arc::new(AtomicUsize::new(0));
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("after-reject"))],
            grep(&hits),
            await_hooks(wait),
        );
        let input = input("reject-approval");
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(hits.load(Ordering::Relaxed), 0);

        let done = ready(worker.signal(
            &input.run,
            &WaitId::new("approve"),
            Signal::rejected("denied by cfo", Some("cfo".into())),
        ))
        .unwrap();
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        assert!(
            log.iter()
                .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
        );
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::WaitResolved {
                wait,
                signal: Signal {
                    resolution: Resolution::Rejected { reason },
                    by: Some(by),
                }
            } if wait.as_str() == "approve" && reason == "denied by cfo" && by == "cfo"
        )));
        assert!(
            done.history
                .iter()
                .any(|m| m.role == Role::Tool && m.content == "denied: denied by cfo")
        );
        assert_eq!(
            (done.state, answer(&done).as_deref()),
            (State::Done, Some("after-reject"))
        );
    }

    #[test]
    fn value_signal_on_approval_returns_stale_signal_and_never_runs_tool() {
        let hits = Arc::new(AtomicUsize::new(0));
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&hits),
            await_hooks(wait),
        );
        let input = input("bad-approval-resolution");
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        let before = ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .len();

        let err = ready(worker.signal(
            &input.run,
            &WaitId::new("approve"),
            Signal::value("rejected", None),
        ))
        .unwrap_err();
        assert!(matches!(err, HarnessError::StaleSignal));
        assert_eq!(hits.load(Ordering::Relaxed), 0);

        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(log.len(), before);
        let state = fold(&input.run, &log).unwrap();
        assert_eq!(state.state, State::Suspended);
        assert_eq!(state.waits.len(), 1);
    }

    #[test]
    fn resolve_wait_records_without_resuming_and_run_continues() {
        let hits = Arc::new(AtomicUsize::new(0));
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = agent(
            vec![Ok(call("c1", "grep")), Ok(text("done"))],
            grep(&hits),
            await_hooks(wait),
        );
        let input = input("resolve-only");
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(
            (hits.load(Ordering::Relaxed), worker.model.remaining()),
            (0, 1)
        );

        let resolved = ready(worker.resolve_wait(
            &input.run,
            &WaitId::new("approve"),
            Signal::approved(Some("ops".into())),
        ))
        .unwrap();
        assert_eq!(resolved.state, State::Tools);
        assert!(resolved.waits.is_empty());
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        assert_eq!(worker.model.remaining(), 1);

        let again = ready(worker.resolve_wait(
            &input.run,
            &WaitId::new("approve"),
            Signal::approved(Some("ops".into())),
        ))
        .unwrap();
        assert_eq!(again, resolved);

        let Outcome::Done(done) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish after resolve_wait");
        };
        assert_eq!(
            (
                done.state,
                hits.load(Ordering::Relaxed),
                answer(&done).as_deref()
            ),
            (State::Done, 1, Some("done"))
        );
    }

    #[test]
    fn model_failed_usage_folds_into_state_and_counts_toward_budget() {
        let mut input = input("failed-usage-budget");
        input.pin.budget_tokens = Some(10);
        let billed_err = ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage {
                input: 4,
                output: 2,
                cached: 0,
                reasoning: 0,
            },
            message: "partial failure".into(),
        };
        let mut tool_reply = call("c1", "grep");
        tool_reply.usage = Usage {
            input: 4,
            output: 0,
            cached: 0,
            reasoning: 0,
        };
        let mut worker = test_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![Err(billed_err), Ok(tool_reply), Ok(text("too-late"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
        .with_hook("retry", Retry(Duration::ZERO));

        let Outcome::Done(done) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(
            (
                done.state,
                done.stop,
                done.usage.total(),
                worker.model.remaining()
            ),
            (State::Stopped, Some(StopReason::BudgetExhausted), 10, 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ModelFailed { usage, .. } if usage.total() == 6
        )));
    }

    #[test]
    fn run_meta_and_response_format_are_scrubbed_folded_and_inherited_by_children() {
        struct Mask;
        impl Engine for Mask {
            fn text<'a>(
                &'a self,
                input: &'a str,
            ) -> impl Future<Output = Result<String, HarnessError>> + Send {
                std::future::ready(Ok(input.replace("ada@b.ch", "[masked]")))
            }

            fn value<'a>(
                &'a self,
                value: &'a mut serde_json::Value,
            ) -> impl Future<Output = Result<(), HarnessError>> + Send {
                fn scrub(v: &mut serde_json::Value) {
                    match v {
                        serde_json::Value::String(s) => *s = s.replace("ada@b.ch", "[masked]"),
                        serde_json::Value::Array(items) => items.iter_mut().for_each(scrub),
                        serde_json::Value::Object(map) => map.values_mut().for_each(scrub),
                        _ => {}
                    }
                }
                scrub(value);
                std::future::ready(Ok(()))
            }

            fn reveal<'a>(
                &'a self,
                _: &'a crate::RevealPaths,
                args: &'a serde_json::Value,
            ) -> impl Future<Output = Result<serde_json::Value, crate::RevealError>> + Send
            {
                std::future::ready(Ok(args.clone()))
            }

            fn check_part(&self, _: &Part) -> Result<(), HarnessError> {
                Ok(())
            }
        }

        let mut input = input_background("meta-parent");
        input.pin.meta = RunMeta {
            owner: Some("ada@b.ch".into()),
            tenant: Some("acme-ada@b.ch".into()),
            tags: std::collections::BTreeMap::from([("owner_email".into(), "ada@b.ch".into())]),
        };
        input.pin.response_format = Some(ResponseFormat {
            name: "report_ada@b.ch".into(),
            schema: json!({"type": "object", "description": "for ada@b.ch"}),
        });

        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(spawn_call("c1", "child task")),
                Ok(text("parent-done")),
                Ok(text("child-done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_hooks(allow_hooks())
        .with_guard(Mask);

        let Outcome::Done(parent) = ready(worker.run(&input)).unwrap() else {
            panic!("parent did not finish");
        };
        let want_meta = RunMeta {
            owner: Some("[masked]".into()),
            tenant: Some("acme-[masked]".into()),
            tags: std::collections::BTreeMap::from([("owner_email".into(), "[masked]".into())]),
        };
        let want_fmt = Some(ResponseFormat {
            name: "report_[masked]".into(),
            schema: json!({"type": "object", "description": "for [masked]"}),
        });
        assert_eq!(parent.pin.as_ref().unwrap().meta, want_meta);
        assert_eq!(parent.pin.as_ref().unwrap().response_format, want_fmt);
        assert_eq!(worker.model.requests()[0].response_format, want_fmt);

        let child = child_of(&input.run);
        let Outcome::Done(child_state) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };
        assert_eq!(child_state.pin.as_ref().unwrap().meta, want_meta);
        assert_eq!(child_state.pin.as_ref().unwrap().response_format, want_fmt);
        assert_eq!(
            worker.model.requests().last().unwrap().response_format,
            want_fmt
        );
    }

    #[test]
    fn completion_delivered_injects_child_message_into_resumed_parent() {
        let parent = input("parent-deliver");
        let child = child_of(&parent.run);
        let mut hooks = HookList::new();
        hooks.push(
            "child",
            AwaitChild(Wait::Child {
                id: WaitId::new("kid"),
                child: child.clone(),
            }),
        );
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Ping)).unwrap();
        let mut worker = agent(
            vec![
                Ok(call("c1", "ping")),
                Ok(text("child-report")),
                Ok(text("parent-final")),
            ],
            tools,
            hooks,
        );
        ready(start_child(
            &worker.journal,
            &parent.run,
            Epoch::new(1),
            &CallId::new("c1"),
            &crate::ChildTask {
                prompt: "investigate".into(),
            },
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(1),
        ))
        .unwrap();

        assert!(matches!(
            ready(worker.run(&parent)).unwrap(),
            Outcome::Parked(_)
        ));
        let Outcome::Done(_) = ready(worker.run_child(&child)).unwrap() else {
            panic!("child did not finish");
        };

        let Outcome::Done(done) = ready(worker.run(&parent)).unwrap() else {
            panic!("parent did not resume");
        };
        assert!(done.undelivered.is_empty());
        assert_eq!(done.delivered.len(), 1);
        assert_eq!(done.delivered[0].child, child);
        let expected_source = format!("child:{child}");
        let delivered_msg = done
            .history
            .iter()
            .find(|m| m.source.as_deref() == Some(expected_source.as_str()))
            .expect("delivered child message in parent history");
        assert_eq!(delivered_msg.role, Role::User);
        assert_eq!(delivered_msg.content, "child-report");

        let final_req = worker.model.requests().last().unwrap().clone();
        assert!(final_req.messages.iter().any(|m| {
            m.role == Role::User
                && m.content == "child-report"
                && m.source.as_deref() == Some(expected_source.as_str())
        }));
        let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::CompletionDelivered { child: id, .. } if id == &child
        )));
        assert_eq!(fold(&parent.run, &log).unwrap(), done);
        assert!(
            ready(crate::undelivered_parents(
                &worker.journal,
                &worker.journal.run_ids(),
            ))
            .unwrap()
            .is_empty()
        );
    }

    fn block<F: Future>(fut: F) -> F::Output {
        use std::sync::atomic::AtomicBool;
        use std::task::{Context, Poll, Wake, Waker};

        struct Flag(AtomicBool);
        impl Wake for Flag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let flag = Arc::new(Flag(AtomicBool::new(true)));
        let waker = Waker::from(flag.clone());
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        for _ in 0..1_000 {
            if !flag.0.swap(false, Ordering::SeqCst) {
                panic!("future deadlocked: returned Pending without waking");
            }
            if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
                return value;
            }
        }
        panic!("future exceeded poll budget");
    }

    async fn yield_once() {
        let mut yielded = false;
        std::future::poll_fn(|cx| {
            if yielded {
                std::task::Poll::Ready(())
            } else {
                yielded = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        })
        .await;
    }

    #[test]
    fn async_hooks_yield_pending_and_persist_gate_tags_and_verdict() {
        struct AsyncPolicy;

        impl Hooks for AsyncPolicy {
            fn before_tool<'a>(
                &'a self,
                _: &'a RunState,
                call: &'a ToolCall,
                _: Option<&'a ToolSpec>,
            ) -> HookFuture<'a, Option<Gate>> {
                Box::pin(async move {
                    yield_once().await;
                    Some(
                        Gate::allow()
                            .with_tag("policy", "async-check")
                            .with_tag("tool", call.name.clone()),
                    )
                })
            }

            fn check_output<'a>(
                &'a self,
                _: &'a RunState,
                output: &'a str,
            ) -> HookFuture<'a, Option<Verdict>> {
                let ok = output == "final";
                Box::pin(async move {
                    yield_once().await;
                    Some(if ok {
                        Verdict::Accept
                    } else {
                        Verdict::Block {
                            reason: "unexpected".into(),
                        }
                    })
                })
            }
        }

        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Ping)).unwrap();
        let mut hooks = HookList::new();
        hooks.push("async_policy", AsyncPolicy);
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "ping")), Ok(text("final"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks);

        let input = input("async-hooks");
        let Outcome::Done(done) = block(worker.run(&input)).unwrap() else {
            panic!("async hook run did not finish");
        };
        assert_eq!(done.state, State::Done);
        assert_eq!(done.stop, Some(StopReason::Completed));
        assert_eq!(answer(&done).as_deref(), Some("final"));

        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                call,
                decision: Decision::Allow,
                by: Some(hook),
                tags,
            } if call.as_str() == "c1"
                && hook == "async_policy"
                && tags == &[
                    crate::Tag { key: "policy".into(), value: "async-check".into() },
                    crate::Tag { key: "tool".into(), value: "ping".into() },
                ]
        )));
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::OutputChecked {
                verdict: Verdict::Accept,
                hook: Some(hook),
            } if hook == "async_policy"
        )));
    }

    #[test]
    fn before_tool_receives_tool_spec_and_gates_by_risk() {
        struct RiskGate {
            seen_none: Arc<AtomicUsize>,
        }

        impl Hooks for RiskGate {
            fn before_tool<'a>(
                &'a self,
                _: &'a RunState,
                call: &'a ToolCall,
                spec: Option<&'a ToolSpec>,
            ) -> HookFuture<'a, Option<Gate>> {
                let Some(spec) = spec else {
                    self.seen_none.fetch_add(1, Ordering::Relaxed);
                    return hook_ready(None);
                };
                let gate = match spec.risk {
                    Risk::Read => Gate::allow().with_tag("risk", "read"),
                    Risk::Write | Risk::Dangerous => Gate::await_wait(Wait::Approval {
                        id: WaitId::new(format!("approve-{}", call.id)),
                        call: call.id.clone(),
                    })
                    .with_tag("risk", spec.risk.to_string()),
                };
                hook_ready(Some(gate))
            }
        }

        let (read_hits, write_hits, seen_none) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(named("reader", Risk::Read, false, &read_hits)))
            .unwrap();
        tools
            .add(Box::new(NamedTool {
                spec: ToolSpec {
                    name: "writer".into(),
                    description: "write".into(),
                    parameters: None,
                    risk: Risk::Write,
                    effect: Effect::Once,
                    reveal: crate::RevealPaths::default(),
                    untrusted: false,
                },
                hits: write_hits.clone(),
            }))
            .unwrap();

        let mut hooks = HookList::new();
        hooks.push(
            "risk_gate",
            RiskGate {
                seen_none: seen_none.clone(),
            },
        );
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(call("c1", "reader")),
                Ok(call("c2", "ghost")),
                Ok(call("c3", "writer")),
                Ok(text("done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks);

        let input = input("risk-spec");
        let Outcome::Parked(parked) = ready(worker.run(&input)).unwrap() else {
            panic!("write tool should require approval");
        };
        assert_eq!(
            (
                read_hits.load(Ordering::Relaxed),
                write_hits.load(Ordering::Relaxed),
                seen_none.load(Ordering::Relaxed),
                parked.waits[0].id().as_str(),
            ),
            (1, 0, 1, "approve-c3")
        );

        let done = ready(worker.signal(
            &input.run,
            &WaitId::new("approve-c3"),
            Signal::approved(Some("ops".into())),
        ))
        .unwrap();
        assert_eq!(
            (
                done.state,
                write_hits.load(Ordering::Relaxed),
                answer(&done).as_deref()
            ),
            (State::Done, 1, Some("done"))
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ToolGated {
                call,
                decision: Decision::Await { .. },
                tags,
                ..
            } if call.as_str() == "c3"
                && tags == &[crate::Tag { key: "risk".into(), value: "write".into() }]
        )));
    }

    #[test]
    fn model_and_tool_observers_receive_context_and_meta() {
        use crate::{ModelObserve, ToolCallMeta, ToolObserve, WrapModel, WrapTool};

        #[derive(Default)]
        struct RecordedModel {
            before: Mutex<Vec<(ModelContext, String)>>,
            after: Mutex<Vec<(ModelContext, bool)>>,
        }

        impl ModelObserve for Arc<RecordedModel> {
            async fn before(&self, ctx: &ModelContext, req: &Request) {
                self.before
                    .lock()
                    .unwrap()
                    .push((ctx.clone(), req.model.clone()));
            }

            async fn after(&self, ctx: &ModelContext, result: &Result<Response, ModelError>) {
                self.after
                    .lock()
                    .unwrap()
                    .push((ctx.clone(), result.is_ok()));
            }
        }

        #[derive(Default)]
        struct RecordedTool {
            before: Mutex<Vec<(String, CallId, IdemKey, serde_json::Value)>>,
            after: Mutex<Vec<(String, CallId, IdemKey, bool)>>,
        }

        impl ToolObserve for Arc<RecordedTool> {
            async fn before(&self, meta: ToolCallMeta<'_>, redacted: &serde_json::Value) {
                self.before.lock().unwrap().push((
                    meta.name.to_owned(),
                    meta.call.clone(),
                    meta.key.clone(),
                    redacted.clone(),
                ));
            }

            async fn after(&self, meta: ToolCallMeta<'_>, result: &Result<String, ToolError>) {
                self.after.lock().unwrap().push((
                    meta.name.to_owned(),
                    meta.call.clone(),
                    meta.key.clone(),
                    result.is_ok(),
                ));
            }
        }

        let model_obs = Arc::new(RecordedModel::default());
        let tool_obs = Arc::new(RecordedTool::default());
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(WrapTool::new(Ping, tool_obs.clone())))
            .unwrap();
        let model = WrapModel::new(
            ScriptedProvider::new(vec![
                Err(boom()),
                Ok(Response {
                    text: String::new(),
                    tool_calls: vec![ToolCall {
                        id: CallId::new("c1"),
                        name: "ping".into(),
                        arguments: json!({"q": "hi"}),
                    }],
                    finish: FinishReason::ToolCalls,
                    usage: Usage::default(),
                    opaque: None,
                    source: None,
                }),
                Ok(text("done")),
            ]),
            model_obs.clone(),
        );

        let mut input = input("obs-run");
        input.pin.meta = RunMeta {
            owner: Some("alice".into()),
            tenant: Some("acme".into()),
            tags: std::collections::BTreeMap::from([("env".into(), "prod".into())]),
        };

        let mut hooks = allow_hooks();
        hooks.push("retry", Retry(Duration::ZERO));
        let mut worker = Agent::new(
            MemJournal::new(),
            model,
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks);

        let Outcome::Done(done) = ready(worker.run(&input)).unwrap() else {
            panic!("observe run did not finish");
        };
        assert_eq!(done.state, State::Done);

        let before_model = model_obs.before.lock().unwrap().clone();
        let after_model = model_obs.after.lock().unwrap().clone();
        let want_meta = input.pin.meta.clone();
        let expected_contexts = vec![
            ModelContext {
                run: Some(RunId::new("obs-run")),
                turn: 1,
                attempt: 0,
                meta: want_meta.clone(),
            },
            ModelContext {
                run: Some(RunId::new("obs-run")),
                turn: 1,
                attempt: 1,
                meta: want_meta.clone(),
            },
            ModelContext {
                run: Some(RunId::new("obs-run")),
                turn: 2,
                attempt: 0,
                meta: want_meta,
            },
        ];
        assert_eq!(
            before_model
                .iter()
                .map(|(ctx, _)| ctx.clone())
                .collect::<Vec<_>>(),
            expected_contexts
        );
        assert_eq!(
            after_model,
            vec![
                (expected_contexts[0].clone(), false),
                (expected_contexts[1].clone(), true),
                (expected_contexts[2].clone(), true),
            ]
        );
        assert_eq!(worker.model.inner().contexts(), expected_contexts);

        let before_tool = tool_obs.before.lock().unwrap().clone();
        let after_tool = tool_obs.after.lock().unwrap().clone();
        let want_key = tool_key(&input.run, &CallId::new("c1"));
        assert_eq!(
            before_tool,
            vec![(
                "ping".into(),
                CallId::new("c1"),
                want_key.clone(),
                json!({"q": "hi"}),
            )]
        );
        assert_eq!(
            after_tool,
            vec![("ping".into(), CallId::new("c1"), want_key, true)]
        );
    }

    #[test]
    fn drive_reads_from_seq_zero_only_once_across_a_multi_turn_tool_run() {
        struct CountingJournal {
            inner: MemJournal,
            reads: Mutex<Vec<Seq>>,
        }

        impl Journal for CountingJournal {
            fn append(
                &self,
                run: &RunId,
                expected: Seq,
                epoch: Epoch,
                idem: &IdemKey,
                at: Timestamp,
                events: &[Event],
            ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
                self.inner.append(run, expected, epoch, idem, at, events)
            }

            fn read(
                &self,
                run: &RunId,
                after: Seq,
            ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
                self.reads.lock().unwrap().push(after);
                self.inner.read(run, after)
            }
        }

        let hits = Arc::new(AtomicUsize::new(0));
        let mut tools = grep(&hits);
        tools.add(Box::new(Ping)).unwrap();
        let mut hooks = allow_hooks();
        hooks.push("retry", Retry(Duration::from_secs(1)));

        let mut worker = Agent::new(
            CountingJournal {
                inner: MemJournal::new(),
                reads: Mutex::new(Vec::new()),
            },
            ScriptedProvider::new(vec![
                Err(boom()),
                Ok(call("c1", "grep")),
                Ok(call("c2", "ping")),
                Ok(text("done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks);

        let input = input("inc-fold");
        let Outcome::Done(done) = ready(worker.run(&input)).unwrap() else {
            panic!("incremental fold run did not finish");
        };
        assert_eq!(done.state, State::Done);
        assert_eq!(answer(&done).as_deref(), Some("done"));

        let reads = worker.journal.reads.lock().unwrap().clone();
        let zero_reads = reads.iter().filter(|&&seq| seq == Seq::new(0)).count();
        assert_eq!(zero_reads, 1, "expected exactly one Seq(0) read: {reads:?}");
        assert!(
            reads.iter().skip(1).all(|&seq| seq > Seq::new(0)),
            "subsequent reads must be incremental deltas: {reads:?}"
        );

        let full = ready(worker.journal.inner.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(fold(&input.run, &full).unwrap(), done);
    }

    #[test]
    fn contiguous_read_tools_run_concurrently_while_non_reads_stay_serial() {
        use std::sync::atomic::AtomicBool;
        use std::task::Poll;

        struct BarrierState {
            arrived: AtomicUsize,
            second_done: AtomicBool,
            order: Mutex<Vec<&'static str>>,
        }

        struct BarrierRead {
            spec: ToolSpec,
            is_first: bool,
            label: &'static str,
            barrier: Arc<BarrierState>,
        }

        impl Tool for BarrierRead {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }

            fn call<'a>(
                &'a self,
                _: &'a CallId,
                _: &'a IdemKey,
                _: &'a serde_json::Value,
            ) -> pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
            {
                let is_first = self.is_first;
                let label = self.label;
                let barrier = self.barrier.clone();
                let mut registered = false;
                let mut second_yielded = false;
                Box::pin(std::future::poll_fn(move |cx| {
                    if !registered {
                        registered = true;
                        barrier.arrived.fetch_add(1, Ordering::SeqCst);
                    }
                    if is_first {
                        if barrier.second_done.load(Ordering::SeqCst) {
                            barrier.order.lock().unwrap().push(label);
                            Poll::Ready(Ok(format!("res-{label}")))
                        } else {
                            // Deliberately does NOT wake itself: deadlocks if polled serially.
                            Poll::Pending
                        }
                    } else if !second_yielded {
                        second_yielded = true;
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else if barrier.arrived.load(Ordering::SeqCst) >= 2 {
                        barrier.order.lock().unwrap().push(label);
                        barrier.second_done.store(true, Ordering::SeqCst);
                        cx.waker().wake_by_ref();
                        Poll::Ready(Ok(format!("res-{label}")))
                    } else {
                        Poll::Pending
                    }
                }))
            }
        }

        let barrier = Arc::new(BarrierState {
            arrived: AtomicUsize::new(0),
            second_done: AtomicBool::new(false),
            order: Mutex::new(Vec::new()),
        });
        let read_spec = |name: &str| ToolSpec {
            name: name.into(),
            description: name.into(),
            parameters: None,
            risk: Risk::Read,
            effect: Effect::Read,
            reveal: crate::RevealPaths::default(),
            untrusted: false,
        };
        let once_hits = Arc::new(AtomicUsize::new(0));
        let idem_hits = Arc::new(AtomicUsize::new(0));
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(BarrierRead {
                spec: read_spec("read_a"),
                is_first: true,
                label: "a",
                barrier: barrier.clone(),
            }))
            .unwrap();
        tools
            .add(Box::new(BarrierRead {
                spec: read_spec("read_b"),
                is_first: false,
                label: "b",
                barrier: barrier.clone(),
            }))
            .unwrap();
        tools
            .add(Box::new(NamedTool {
                spec: ToolSpec {
                    name: "write_once".into(),
                    description: "once".into(),
                    parameters: None,
                    risk: Risk::Write,
                    effect: Effect::Once,
                    reveal: crate::RevealPaths::default(),
                    untrusted: false,
                },
                hits: once_hits.clone(),
            }))
            .unwrap();
        tools
            .add(Box::new(NamedTool {
                spec: ToolSpec {
                    name: "write_idem".into(),
                    description: "idem".into(),
                    parameters: None,
                    risk: Risk::Write,
                    effect: Effect::Idempotent,
                    reveal: crate::RevealPaths::default(),
                    untrusted: false,
                },
                hits: idem_hits.clone(),
            }))
            .unwrap();

        let multi = Response {
            text: String::new(),
            tool_calls: vec![
                ToolCall {
                    id: CallId::new("c1"),
                    name: "read_a".into(),
                    arguments: json!({}),
                },
                ToolCall {
                    id: CallId::new("c2"),
                    name: "read_b".into(),
                    arguments: json!({}),
                },
                ToolCall {
                    id: CallId::new("c3"),
                    name: "write_once".into(),
                    arguments: json!({}),
                },
                ToolCall {
                    id: CallId::new("c4"),
                    name: "write_idem".into(),
                    arguments: json!({}),
                },
            ],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        };

        let mut worker = agent(
            vec![Ok(multi), Ok(text("all done"))],
            tools,
            HookList::new(),
        );
        let input = input("parallel-reads");
        let Outcome::Done(done) = block(worker.run(&input)).unwrap() else {
            panic!("parallel read run did not finish");
        };
        assert_eq!(done.state, State::Done);
        assert_eq!(answer(&done).as_deref(), Some("all done"));
        assert_eq!(
            (
                once_hits.load(Ordering::Relaxed),
                idem_hits.load(Ordering::Relaxed)
            ),
            (1, 1)
        );
        assert_eq!(*barrier.order.lock().unwrap(), ["b", "a"]);

        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let timeline: Vec<(EventKind, String)> = log
            .iter()
            .filter_map(|rec| match &rec.event {
                Event::ToolStarted { call, .. } => Some((EventKind::ToolStarted, call.to_string())),
                Event::ToolDone { call, .. } => Some((EventKind::ToolDone, call.to_string())),
                _ => None,
            })
            .collect();
        assert_eq!(
            timeline,
            vec![
                (EventKind::ToolStarted, "c1".into()),
                (EventKind::ToolStarted, "c2".into()),
                (EventKind::ToolDone, "c1".into()),
                (EventKind::ToolDone, "c2".into()),
                (EventKind::ToolStarted, "c3".into()),
                (EventKind::ToolDone, "c3".into()),
                (EventKind::ToolStarted, "c4".into()),
                (EventKind::ToolDone, "c4".into()),
            ]
        );
        let tool_msgs: Vec<(&str, &str)> = done
            .history
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| (m.name.as_deref().unwrap(), m.content.as_str()))
            .collect();
        assert_eq!(
            tool_msgs,
            vec![
                ("read_a", "res-a"),
                ("read_b", "res-b"),
                ("write_once", "write_once"),
                ("write_idem", "write_idem"),
            ]
        );
    }
}
