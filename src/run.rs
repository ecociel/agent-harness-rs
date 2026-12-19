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

use std::future::Future;
use std::time::Duration;

use serde_json::json;

use crate::lineage::{ChildLimits, ChildPin, narrow_pin};
use crate::scrub::{self, Engine, NoopEngine};
use crate::tool::{Effect, Risk, ToolSpec};
use crate::wake::{NoopWaker, Waker};
use crate::{
    CallId, ChildTask, CompactionPlan, Completion, Decision, Epoch, Event, EventKind, EventSink,
    HookList, Hooks, IdemKey, Journal, Message, ModelProvider, NoCompact, Pin, Recorded, Request,
    Role, RunId, RunInput, RunState, Seq, Signal, Started, Step, StopReason, Timestamp, ToolCall,
    ToolOutcome, ToolRegistry, Verdict, Wait, WaitId, fold, fold_one, legal, next, observe,
    start_child,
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

/// Journal, model, tools, hooks, clock, sinks, guard, compactor, and retry sleep cap.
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

    /// Resolves an open wait and continues the run to its next stop.
    pub async fn signal(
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
        let open = state.waits.iter().any(|w| w.id() == wait);
        if open && legal(state.state, &event) {
            let (epoch, key) = (state.epoch, wait_key(run, wait));
            let state = match self.write(state, epoch, key, event).await {
                Ok(state) => state,
                Err(crate::HarnessError::Idempotency) => {
                    return Err(crate::HarnessError::StaleSignal);
                }
                Err(err) => return Err(err),
            };
            return self.continue_run(run, &state).await;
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
            self.continue_run(run, &state).await
        } else {
            Err(crate::HarnessError::StaleSignal)
        }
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
        let signal = Signal {
            value: Some(message.to_owned()),
            ..Signal::default()
        };
        self.signal(child, &wait, signal).await?;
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
        let signal = scrub::scrub_signal(
            &self.guard,
            Signal {
                value: Some(message.to_owned()),
                ..Signal::default()
            },
        )
        .await?;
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
        let higher = self.load(&input.run).await?.epoch.as_u64();
        let epoch = Epoch::new(higher.saturating_add(1));
        for _ in 0..max_steps {
            let state = self.load(&input.run).await?;
            let claim = Event::RunClaimed { epoch };
            if state.epoch < epoch && legal(state.state, &claim) {
                match self.record(state, epoch, claim).await {
                    Ok(_) | Err(crate::HarnessError::Conflict(_)) => continue,
                    Err(err) => return Err(err),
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
                            signal: Signal {
                                expired: true,
                                ..Signal::default()
                            },
                        };
                        match self.write(state, epoch, key, event).await {
                            Ok(_)
                            | Err(crate::HarnessError::Idempotency)
                            | Err(crate::HarnessError::Conflict(_)) => continue,
                            Err(err) => return Err(err),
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
                }
                step => match self.act(state, step, epoch, input).await {
                    Ok(()) => {}
                    Err(crate::HarnessError::Conflict(_)) => {}
                    Err(err) => return Err(err),
                },
            }
        }
        Ok(Outcome::Budget(self.load(&input.run).await?))
    }

    async fn load(&self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        fold(run, &self.journal.read(run, Seq::new(0)).await?)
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
        self.write_batch(state, epoch, key, &[event]).await
    }

    async fn write_batch(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, crate::HarnessError> {
        let clean = match scrub::scrub_events(&self.guard, events).await {
            Ok(clean) => clean,
            Err(crate::HarnessError::Redaction) => {
                return self.stop_for_redaction(state, epoch, key, events).await;
            }
            Err(err) => return Err(err),
        };
        self.append_plain(state, epoch, key, &clean).await
    }

    async fn stop_for_redaction(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        failed: &[Event],
    ) -> Result<RunState, crate::HarnessError> {
        let batch = failure_batch(&state, failed);
        if !batch.is_empty() {
            self.append_plain(state, epoch, key, &batch).await?;
        }
        Err(crate::HarnessError::Redaction)
    }

    async fn fail_redaction(&mut self, state: RunState, epoch: Epoch) -> crate::HarnessError {
        let key = step_key(&state.id, state.seq, EventKind::RunStopping);
        match self.stop_for_redaction(state, epoch, key, &[]).await {
            Ok(_) => crate::HarnessError::Redaction,
            Err(err) => err,
        }
    }

    async fn append_plain(
        &mut self,
        mut state: RunState,
        epoch: Epoch,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, crate::HarnessError> {
        for _ in 0..32 {
            let expected = state.seq;
            let at = self.clock.now();
            match self
                .journal
                .append(&state.id, expected, epoch, &key, at, events)
                .await
            {
                Ok(_) => return self.catch_up(state, expected).await,
                Err(crate::HarnessError::Conflict(seq)) => {
                    state = self.catch_up(state, expected).await?;
                    if !still_legal(&state, events, at) {
                        return Err(crate::HarnessError::Conflict(seq));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(crate::HarnessError::Conflict(state.seq))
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

    async fn record(
        &mut self,
        state: RunState,
        epoch: Epoch,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        let key = step_key(&state.id, state.seq, event.kind());
        self.write(state, epoch, key, event).await
    }

    async fn act(
        &mut self,
        state: RunState,
        step: Step,
        epoch: Epoch,
        input: &Input,
    ) -> Result<(), crate::HarnessError> {
        match step {
            Step::Start => {
                let event = Event::RunStarted {
                    input: input.input.clone(),
                    pin: input.pin.clone(),
                    parent: None,
                    tainted: false,
                };
                self.record(state, epoch, event).await?;
            }
            Step::Compose { model } => self.compose(state, epoch, input, &model).await?,
            Step::LoseModel => {
                let turn = state.turn;
                self.record(state, epoch, Event::ModelLost { turn }).await?;
            }
            Step::Gate { calls } => self.gate(state, epoch, &calls).await?,
            Step::Execute { calls } => self.execute(state, epoch, &calls).await?,
            Step::LoseTools { calls } => {
                let call = required(&calls)?;
                self.record(state, epoch, Event::ToolLost { call }).await?;
            }
            Step::Verify { output } => {
                let event =
                    self.hooks
                        .check_output(&state, &output)
                        .unwrap_or(Event::OutputChecked {
                            verdict: Verdict::Accept,
                            hook: None,
                        });
                self.record(state, epoch, event).await?;
            }
            Step::Close => {
                let event = Event::RunEnded {
                    reason: state.stop.unwrap_or(StopReason::Completed),
                    output: answer(&state),
                };
                self.record(state, epoch, event).await?;
            }
            Step::Limit { reason } => {
                self.record(state, epoch, Event::RunStopping { reason, hook: None })
                    .await?;
            }
            Step::Sleep { .. } | Step::Park | Step::End => {}
        }
        Ok(())
    }

    async fn compose(
        &mut self,
        state: RunState,
        epoch: Epoch,
        input: &Input,
        model: &str,
    ) -> Result<(), crate::HarnessError> {
        if let Some(event) = self.hooks.before_run(&state, &input.input) {
            self.record(state, epoch, event).await?;
            return Ok(());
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
            self.compact(state, epoch, plan).await?;
            return Ok(());
        }
        if let Some(event) = self.hooks.context(&state, &state.history) {
            self.record(state, epoch, event).await?;
            return Ok(());
        }
        let mut request = self.request(&state, model);
        self.hooks.before_model(&state, &mut request);
        if scrub::scrub_request(&self.guard, &mut request)
            .await
            .is_err()
        {
            return Err(self.fail_redaction(state, epoch).await);
        }
        let (turn, attempt) = turn_attempt(&state);
        let started = Event::ModelStarted {
            turn,
            attempt,
            request: request.clone(),
        };
        let state = self.record(state, epoch, started).await?;
        let event = match self.model.complete(request).await {
            Ok(response) => {
                let mut reply = response.message();
                self.hooks.after_model(&state, &mut reply);
                Event::ModelDone {
                    turn,
                    reply,
                    usage: response.usage,
                }
            }
            Err(err) => self
                .hooks
                .recover(&state, &err)
                .unwrap_or(Event::ModelFailed {
                    turn,
                    class: err.class,
                    recovery: crate::Recovery::GiveUp,
                    hook: None,
                }),
        };
        self.record(state, epoch, event).await?;
        Ok(())
    }

    async fn compact(
        &mut self,
        state: RunState,
        epoch: Epoch,
        mut plan: CompactionPlan,
    ) -> Result<(), crate::HarnessError> {
        if scrub::scrub_request(&self.guard, &mut plan.request)
            .await
            .is_err()
        {
            return Err(self.fail_redaction(state, epoch).await);
        }
        let response = match self.compactor.summarize(plan.request).await {
            Ok(response) => response,
            Err(_) => {
                self.record(
                    state,
                    epoch,
                    Event::RunStopping {
                        reason: StopReason::Failed,
                        hook: None,
                    },
                )
                .await?;
                return Ok(());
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
        self.write(
            state,
            epoch,
            key,
            Event::HistoryEdited {
                hook: "compact".into(),
                edit,
            },
        )
        .await?;
        Ok(())
    }

    async fn gate(
        &mut self,
        state: RunState,
        epoch: Epoch,
        calls: &[CallId],
    ) -> Result<(), crate::HarnessError> {
        let id = required(calls)?;
        let call = find_call(&state, &id)?;
        let hook = self.hooks.before_tool(&state, &call);
        let event = if !self.knows_tool(&state, &call.name) {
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
        self.record(state, epoch, event).await?;
        Ok(())
    }

    async fn execute(
        &mut self,
        state: RunState,
        epoch: Epoch,
        calls: &[CallId],
    ) -> Result<(), crate::HarnessError> {
        let id = required(calls)?;
        let call = find_call(&state, &id)?;
        let fresh = self.hooks.before_tool(&state, &call);
        match gate_now(&state, &id, fresh.as_ref()) {
            GateNow::Run => {}
            GateNow::Refuse(reason) => {
                return self.reject_tool(state, epoch, &call, &id, &reason).await;
            }
            GateNow::Ask | GateNow::Halt => {
                let Some(event) = fresh else {
                    return Ok(());
                };
                self.record(state, epoch, event).await?;
                return Ok(());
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
                crate::HarnessError::Unavailable(format!("unknown tool: {}", call.name))
            })?;
        let key = tool_key(&state.id, &id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect,
            key: key.clone(),
        };
        let state = self.record(state, epoch, started).await?;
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
                self.hooks.after_tool(&state, &call, &mut outcome);
                self.record(
                    state,
                    epoch,
                    Event::ToolDone {
                        call: id,
                        outcome,
                        untrusted: false,
                    },
                )
                .await?;
                return Ok(());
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
        self.hooks.after_tool(&state, &call, &mut outcome);
        let untrusted = matches!(outcome, ToolOutcome::Ok { .. })
            && self
                .tools
                .get(&call.name)
                .is_some_and(|tool| tool.spec().untrusted);
        self.record(
            state,
            epoch,
            Event::ToolDone {
                call: id,
                outcome,
                untrusted,
            },
        )
        .await?;
        Ok(())
    }

    async fn execute_background(
        &mut self,
        state: RunState,
        epoch: Epoch,
        id: &CallId,
        call: &ToolCall,
    ) -> Result<(), crate::HarnessError> {
        let pin = state
            .pin
            .clone()
            .ok_or_else(|| crate::HarnessError::Unavailable("run has no pin".into()))?;
        if !pin.tools.contains_key(START_BACKGROUND) {
            return Err(crate::HarnessError::Unavailable(
                "start_background is not pinned".into(),
            ));
        }
        let Some(mut task) = child_task(&call.arguments) else {
            return self
                .reject_tool(state, epoch, call, id, "start_background requires prompt")
                .await;
        };
        if let Some(message) = self.child_cap(&state, &pin).await? {
            return self.reject_tool(state, epoch, call, id, message).await;
        }
        task.prompt = match self.guard.text(&task.prompt).await {
            Ok(prompt) => prompt,
            Err(_) => return Err(self.fail_redaction(state, epoch).await),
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
        let state = self.record(state, epoch, started).await?;
        let Started { child, spawned } = start_child(
            &self.journal,
            &state.id,
            epoch,
            id,
            &task,
            &child_pin,
            self.clock.now(),
        )
        .await?;
        let mut outcome = ToolOutcome::Ok {
            content: child.as_str().to_owned(),
        };
        self.hooks.after_tool(&state, call, &mut outcome);
        let done = Event::ToolDone {
            call: id.clone(),
            outcome,
            untrusted: child_pin.tainted,
        };
        self.write_batch(state, epoch, key, &[spawned, done])
            .await?;
        Ok(())
    }

    async fn reject_tool(
        &mut self,
        state: RunState,
        epoch: Epoch,
        call: &ToolCall,
        id: &CallId,
        message: &str,
    ) -> Result<(), crate::HarnessError> {
        let mut outcome = ToolOutcome::Failed {
            message: message.into(),
        };
        self.hooks.after_tool(&state, call, &mut outcome);
        self.record(
            state,
            epoch,
            Event::ToolDone {
                call: id.clone(),
                outcome,
                untrusted: false,
            },
        )
        .await?;
        Ok(())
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

    fn knows_tool(&self, state: &RunState, name: &str) -> bool {
        if name == START_BACKGROUND {
            return background_enabled(state);
        }
        self.tools.get(name).is_some()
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
        }
    }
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
        AllowRegistered, DefaultRecover, DenyTainted, Effect, ErrorClass, FinishReason,
        HarnessError, Hooks, Journal, MemJournal, MemVault, ModelError, Part, PartKind,
        Pseudonymizer, Recovery, Response, Risk, Rules, SlidingCompactor, State, TenantKey, Token,
        Tool, ToolError, Usage, Vault, VaultError, default_agent, default_hooks,
    };

    type TestAgent<J = MemJournal> = Agent<J, ScriptedProvider, Manual, NoopWaker, Rules>;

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
        fn recover(&self, _: &RunState, _: &ModelError) -> Option<Recovery> {
            Some(Recovery::Retry { after: self.0 })
        }
    }

    /// Awaits the named approval call. Other calls are allowed. A granted
    /// approval becomes `Decision::Allow` in fold, so this hook stays pure.
    struct AwaitApproval {
        wait: Wait,
    }

    impl Hooks for AwaitApproval {
        fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
            match &self.wait {
                Wait::Approval { call: id, .. } if id == &call.id => Some(Decision::Await {
                    wait: self.wait.clone(),
                }),
                _ => Some(Decision::Allow),
            }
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
        fn before_tool(&self, _: &RunState, _: &ToolCall) -> Option<Decision> {
            Some(Decision::Await {
                wait: self.0.clone(),
            })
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
        hooks.push_fallback("default_recover", DefaultRecover::new());
        hooks.push_fallback("allow_registered", AllowRegistered);
        Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(replies),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(hooks)
        .with_guard(Rules::new())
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

    struct Memo {
        n: Arc<AtomicUsize>,
        seen: Arc<Mutex<String>>,
    }

    impl ModelProvider for Memo {
        async fn complete(&self, req: Request) -> Result<Response, ModelError> {
            self.n.fetch_add(1, Ordering::Relaxed);
            *self.seen.lock().unwrap() = req
                .messages
                .iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
                .join("\n");
            Ok(Response {
                text: "gist".into(),
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage: Usage {
                    input: 4,
                    output: 1,
                    ..Usage::default()
                },
                opaque: None,
                source: None,
            })
        }
    }

    type MemoRun = (TestAgent, Arc<AtomicUsize>, Arc<Mutex<String>>);

    fn with_memo(replies: Vec<Result<Response, ModelError>>) -> MemoRun {
        let (n, seen) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(Mutex::new(String::new())),
        );
        let worker = agent(replies, ToolRegistry::new(), HookList::new()).with_compactor(
            SlidingCompactor::new(Memo {
                n: n.clone(),
                seen: seen.clone(),
            }),
        );
        (worker, n, seen)
    }

    fn long_chat(run: &str, limit: u64) -> Input {
        let mut input = input(run);
        input.pin.compact_tokens = Some(limit);
        input.input.messages = (0..10)
            .map(|i| message(Role::User, format!("m{i} {}", "x".repeat(40))))
            .collect();
        input.input.messages[0].content = "m0 ada@b.ch".into();
        input
    }

    fn compact_edit(log: &[Recorded]) -> &crate::HistoryEdit {
        log.iter()
            .find_map(|rec| match &rec.event {
                Event::HistoryEdited { hook, edit } if hook == "compact" => Some(edit),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn a_long_history_compacts_once_at_the_turn_boundary() {
        let input = long_chat("compact", 8);
        let (mut worker, n, seen) = with_memo(vec![Ok(text("done"))]);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("compact run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let edit = compact_edit(&log);
        let edits = log
            .iter()
            .filter(|rec| matches!(rec.event, Event::HistoryEdited { .. }))
            .count();
        assert_eq!(
            (
                n.load(Ordering::Relaxed),
                state.stop,
                state.usage.total(),
                edit.from,
                edits
            ),
            (1, Some(StopReason::Completed), 5, 0, 1)
        );
        assert!(
            state.history[0]
                .content
                .starts_with("[Summary of the earlier conversation]")
        );
        assert!(
            state
                .history
                .iter()
                .all(|message| !message.content.contains("m0"))
        );
        assert!(!seen.lock().unwrap().contains("ada@b.ch"));
        assert!(
            worker.model.requests()[0]
                .messages
                .iter()
                .all(|message| !message.content.contains("m0"))
        );
        let rec = log
            .iter()
            .find(|rec| matches!(rec.event, Event::HistoryEdited { .. }))
            .unwrap();
        let again = ready(worker.journal.append(
            &input.run,
            Seq::new(99),
            Epoch::new(0),
            &compact_key(&input.run, 0),
            Timestamp::new(0),
            std::slice::from_ref(&rec.event),
        ))
        .unwrap();
        assert_eq!(
            (again, fold(&input.run, &log).unwrap().history),
            (rec.seq, state.history.clone())
        );
        ready(worker.run(&input)).unwrap();
        assert_eq!(n.load(Ordering::Relaxed), 1);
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

    #[test]
    fn below_the_threshold_nothing_compacts() {
        let input = long_chat("short", u64::MAX);
        let (mut worker, n, _) = with_memo(vec![Ok(text("done"))]);
        ready(worker.run(&input)).unwrap();
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(n.load(Ordering::Relaxed), 0);
        assert!(
            log.iter()
                .all(|rec| !matches!(rec.event, Event::HistoryEdited { .. }))
        );
    }

    #[test]
    fn context_length_compacts_once_and_a_second_gives_up() {
        let mut input = long_chat("ctx-ok", u64::MAX);
        let (mut worker, n, _) = with_memo(vec![
            Err(fail(ErrorClass::ContextLength, None)),
            Ok(text("fits")),
        ]);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("context-length run did not finish");
        };
        assert_eq!(
            (
                state.stop,
                answer(&state).as_deref(),
                n.load(Ordering::Relaxed)
            ),
            (Some(StopReason::Completed), Some("fits"), 1)
        );
        input.run = RunId::new("ctx-stop");
        let (mut worker, n, _) = with_memo(vec![
            Err(fail(ErrorClass::ContextLength, None)),
            Err(fail(ErrorClass::ContextLength, None)),
        ]);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("second context-length did not finish");
        };
        assert_eq!(
            (state.stop, n.load(Ordering::Relaxed)),
            (Some(StopReason::Failed), 1)
        );
    }

    #[test]
    fn compaction_keeps_a_tool_call_with_its_result() {
        let mut input = input("pairs");
        input.pin.compact_tokens = Some(1);
        let mut call = message(Role::Assistant, "look".into());
        call.tool_calls = vec![ToolCall {
            id: CallId::new("c1"),
            name: "grep".into(),
            arguments: serde_json::json!({}),
        }];
        let mut result = message(Role::Tool, "hit".into());
        result.tool_call_id = Some(CallId::new("c1"));
        result.name = Some("grep".into());
        input.input.messages = vec![
            message(Role::User, "old-a".into()),
            message(Role::User, "old-b".into()),
            message(Role::User, "old-c".into()),
            call,
            result,
            message(Role::User, "keep-a".into()),
            message(Role::User, "keep-b".into()),
            message(Role::User, "keep-c".into()),
            message(Role::User, "keep-d".into()),
            message(Role::User, "keep-e".into()),
        ];
        let (mut worker, _, _) = with_memo(vec![Ok(text("done"))]);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("pair run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert_eq!(compact_edit(&log).to, 3);
        assert_eq!(
            (
                state.history[1].role,
                state.history[1].tool_calls.is_empty(),
                state.history[2].role
            ),
            (Role::Assistant, false, Role::Tool)
        );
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
        fn before_tool(&self, state: &RunState, call: &ToolCall) -> Option<Decision> {
            self.seen.fetch_add(1, Ordering::Relaxed);
            if call.name != "shell" {
                return Some(Decision::Allow);
            }
            let ask = || Wait::Approval {
                id: WaitId::new("approve"),
                call: call.id.clone(),
            };
            Some(match (state.tainted, self.mode) {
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
            })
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
        let state = park_then(&mut worker, &input, Signal::default());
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
        let state = park_then(
            &mut worker,
            &input,
            Signal {
                expired: true,
                ..Signal::default()
            },
        );
        assert_eq!(
            (
                shell_hits.load(Ordering::Relaxed),
                state.stop,
                state.history.iter().any(|m| m.content == "denied"),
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
        let state = park_then(&mut worker, &input, Signal::default());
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
        let state = park_then(&mut worker, &input, Signal::default());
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
    fn default_recover_retries_then_succeeds() {
        let mut input = input("retry-ok");
        input.pin.max_model_attempts = Some(3);
        let mut worker = agent(
            vec![
                Err(fail(ErrorClass::Transient, None)),
                Err(fail(ErrorClass::Transient, None)),
                Ok(text("finally")),
            ],
            ToolRegistry::new(),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("retry run did not finish");
        };
        assert_eq!(
            (
                state.stop,
                answer(&state).as_deref(),
                worker.model.remaining()
            ),
            (Some(StopReason::Completed), Some("finally"), 0)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let retries = log
            .iter()
            .filter(|rec| {
                matches!(
                    rec.event,
                    Event::ModelFailed {
                        recovery: Recovery::Retry { .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(retries, 2);
        assert_eq!(fold(&input.run, &log).unwrap().state, State::Done);
    }

    #[test]
    fn a_rate_limit_honours_retry_after() {
        let mut input = input("retry-rl");
        input.pin.max_model_attempts = Some(2);
        let after = Duration::from_secs(2);
        let mut worker = agent(
            vec![
                Err(fail(ErrorClass::RateLimit, Some(after))),
                Ok(text("later")),
            ],
            ToolRegistry::new(),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("rate limit run did not finish");
        };
        assert_eq!(
            (worker.clock.now(), answer(&state).as_deref()),
            (Timestamp::new(2_000), Some("later"))
        );
    }

    #[test]
    fn exhausted_attempts_end_failed() {
        let mut input = input("retry-out");
        input.pin.max_model_attempts = Some(2);
        let mut worker = agent(
            vec![
                Err(fail(ErrorClass::Transient, None)),
                Err(fail(ErrorClass::Transient, None)),
                Ok(text("never")),
            ],
            ToolRegistry::new(),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("exhausted run did not finish");
        };
        assert_eq!(
            (state.state, state.stop, worker.model.remaining()),
            (State::Failed, Some(StopReason::Failed), 1)
        );
    }

    #[test]
    fn context_length_does_not_retry() {
        let input = input("retry-ctx");
        let mut worker = agent(
            vec![
                Err(fail(ErrorClass::ContextLength, None)),
                Ok(text("never")),
            ],
            ToolRegistry::new(),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("context run did not finish");
        };
        assert_eq!(
            (state.stop, worker.model.remaining()),
            (Some(StopReason::Failed), 1)
        );
    }

    #[test]
    fn fallback_switches_then_clears_on_the_next_turn() {
        let mut input = input("retry-fb");
        input.pin.model = "main".into();
        input.pin.max_model_attempts = Some(1);
        input.pin.fallback_models = vec!["backup".into()];
        input.pin.max_turns = 4;
        let mut worker = agent(
            vec![
                Err(fail(ErrorClass::Transient, None)),
                Ok(call("c1", "grep")),
                Ok(text("after")),
            ],
            grep(&Arc::new(AtomicUsize::new(0))),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("fallback run did not finish");
        };
        let reqs = worker.model.requests();
        assert_eq!(
            (
                reqs[0].model.as_str(),
                reqs[1].model.as_str(),
                reqs[2].model.as_str(),
                state.model_override.as_deref(),
                answer(&state).as_deref()
            ),
            ("main", "backup", "main", None, Some("after"))
        );
    }

    #[test]
    fn a_recover_hook_beats_the_default() {
        let mut input = input("retry-hook");
        input.pin.max_model_attempts = Some(5);
        let mut hooks = HookList::new();
        hooks.push("stop", GiveUpHook);
        let mut worker = agent(
            vec![Err(fail(ErrorClass::Transient, None)), Ok(text("never"))],
            ToolRegistry::new(),
            hooks,
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("hook run did not finish");
        };
        assert_eq!(
            (state.stop, worker.model.remaining()),
            (Some(StopReason::Failed), 1)
        );
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        assert!(log.iter().any(|rec| matches!(
            &rec.event,
            Event::ModelFailed {
                hook: Some(h),
                recovery: Recovery::GiveUp,
                ..
            } if h == "stop"
        )));
    }

    struct GiveUpHook;
    impl Hooks for GiveUpHook {
        fn recover(&self, _: &RunState, _: &ModelError) -> Option<Recovery> {
            Some(Recovery::GiveUp)
        }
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
        assert!(
            state
                .history
                .iter()
                .any(|message| message.role == Role::Tool && message.content == "denied")
        );
        assert!(
            worker
                .model
                .requests()
                .iter()
                .flat_map(|request| &request.messages)
                .any(|message| message.content == "denied")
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
        let mut resumed = default_agent(journal, model, Manual(Mutex::new(Timestamp::new(0))))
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
            Wait::UnknownOutcome { .. } => Signal {
                value: Some("42".into()),
                ..Signal::default()
            },
            _ => Signal::default(),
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
            ready(worker.signal(&input.run, &WaitId::new("approve"), Signal::default())).unwrap();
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
        let signal = Signal::default();
        ready(worker.signal(&input.run, &WaitId::new("approve"), signal.clone())).unwrap();
        let before = ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .len();
        let again = ready(worker.signal(&input.run, &WaitId::new("approve"), signal)).unwrap();
        let after = ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .len();
        assert_eq!((again.state, before), (State::Done, after));
        let different = Signal {
            value: Some("no".into()),
            ..Signal::default()
        };
        assert!(matches!(
            ready(worker.signal(&input.run, &WaitId::new("approve"), different)),
            Err(HarnessError::StaleSignal)
        ));
        assert!(matches!(
            ready(worker.signal(&input.run, &WaitId::new("missing"), Signal::default())),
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
        let denied = ready(worker.signal(
            &expire.run,
            &WaitId::new("approve"),
            Signal {
                expired: true,
                ..Signal::default()
            },
        ))
        .unwrap();
        assert!(
            denied
                .history
                .iter()
                .any(|message| message.role == Role::Tool && message.content == "denied")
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
                signal: Signal { expired: true, .. }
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
        let state = ready(worker.signal(
            &first.run,
            &WaitId::new("user"),
            Signal {
                value: Some("go".into()),
                ..Signal::default()
            },
        ))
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
        let mut clean = default_agent(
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
            let mut worker = default_agent(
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
        default_agent(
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
            let mut worker = default_agent(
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
        let mut worker = default_agent(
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
        fn before_tool(&self, _: &RunState, _: &ToolCall) -> Option<Decision> {
            Some(Decision::Await {
                wait: self.0.clone(),
            })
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
        let mut worker = default_agent(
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
        let mut worker = default_agent(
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
            ),
            (
                1,
                Some(ToolOutcome::Ok {
                    content: "42".into()
                }),
                false,
                State::Done,
                1,
                1
            )
        );
    }

    #[test]
    fn a_completion_before_model_done_calls_the_provider_once() {
        let input = input("parent");
        let mut worker = default_agent(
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
        fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
            (call.name == self.0).then(|| Decision::Await {
                wait: Wait::User {
                    id: WaitId::new("user"),
                },
            })
        }
    }

    struct AwaitSeq(&'static str);

    impl Hooks for AwaitSeq {
        fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
            (call.name == self.0).then(|| Decision::Await {
                wait: Wait::User {
                    id: WaitId::new(format!("user-{}", call.id)),
                },
            })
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
        let mut worker = default_agent(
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
                    Event::WaitResolved { signal, .. } if signal.value.as_deref() == Some("faster")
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
        let mut worker = default_agent(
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
                    Event::WaitResolved { signal, .. }
                        if signal.value.as_deref() == Some("continue")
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
        let mut worker = default_agent(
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

    const SECRET: &str = "mail ada@b.ch iban CH93 0076 2011 6238 5295 7 key sk-1234567890abcdef";

    fn leaked(text: &str) -> bool {
        text.contains("ada@b.ch") || text.contains("CH93") || text.contains("sk-1234567890abcdef")
    }

    fn dump(log: &[Recorded]) -> String {
        log.iter()
            .map(|rec| serde_json::to_string(&rec.event).unwrap())
            .collect()
    }

    fn key() -> TenantKey {
        TenantKey::new([7; 32])
    }

    mod redact_proof {
        use super::*;

        struct Down;
        impl Vault for Down {
            fn put(
                &self,
                _: &Token,
                _: &str,
            ) -> impl Future<Output = Result<(), VaultError>> + Send {
                std::future::ready(Err(VaultError::Unavailable("down".into())))
            }
            fn get(
                &self,
                _: &Token,
            ) -> impl Future<Output = Result<Option<String>, VaultError>> + Send {
                std::future::ready(Err(VaultError::Unavailable("down".into())))
            }
        }

        fn secret_worker<G: Engine>(
            run: &str,
            guard: G,
        ) -> (
            Input,
            Agent<MemJournal, ScriptedProvider, Manual, NoopWaker, G>,
        ) {
            let mut input = input(run);
            input.input.messages[0].content = SECRET.into();
            (
                input,
                Agent::new(
                    MemJournal::new(),
                    ScriptedProvider::new(vec![Ok(text("done"))]),
                    Manual(Mutex::new(Timestamp::new(0))),
                )
                .with_guard(guard),
            )
        }

        #[test]
        fn a_run_journals_tokens_and_a_replay_is_the_same_bytes() {
            let (input, mut worker) =
                secret_worker("redact-a", Pseudonymizer::new(MemVault::new(), key()));
            ready(worker.run(&input)).unwrap();
            let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
            let body = dump(&log);
            assert!(
                !leaked(&body) && body.contains("[redacted:api_key]") && body.contains("⟦email:")
            );
            assert!(
                worker.model.requests()[0]
                    .messages
                    .iter()
                    .all(|m| !leaked(&m.content) && m.content.contains("⟦email:"))
            );
            let n = log.len();
            let first = log[0].event.clone();
            let idem = step_key(&input.run, Seq::new(0), first.kind());
            ready(worker.journal.append(
                &input.run,
                Seq::new(0),
                Epoch::new(1),
                &idem,
                Timestamp::new(0),
                &[first],
            ))
            .unwrap();
            assert_eq!(
                ready(worker.journal.read(&input.run, Seq::new(0)))
                    .unwrap()
                    .len(),
                n
            );
            let (other, mut again) =
                secret_worker("redact-b", Pseudonymizer::new(MemVault::new(), key()));
            ready(again.run(&other)).unwrap();
            let second = ready(again.journal.read(&other.run, Seq::new(0))).unwrap();
            let start = |log: &[Recorded]| match &log[0].event {
                Event::RunStarted { input, .. } => input.messages[0].content.clone(),
                _ => panic!("want run_started"),
            };
            assert_eq!(start(&log), start(&second));
        }

        #[test]
        fn a_failing_vault_ends_failed_with_nothing_raw() {
            let (input, mut worker) = secret_worker("redact-fail", Pseudonymizer::new(Down, key()));
            let err = ready(worker.run(&input)).unwrap_err();
            assert_eq!(err.to_string(), "redaction failed");
            let body = dump(&ready(worker.journal.read(&input.run, Seq::new(0))).unwrap());
            assert!(!leaked(&body) && body.contains("\"output\":\"redaction failed\""));
            assert_eq!(worker.model.requests().len(), 0);
        }

        #[test]
        fn a_pii_signal_redelivers_as_a_noop() {
            let wait = Wait::Approval {
                id: WaitId::new("approve"),
                call: CallId::new("c1"),
            };
            let mut worker = Agent::new(
                MemJournal::new(),
                ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
                Manual(Mutex::new(Timestamp::new(0))),
            )
            .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
            .with_hooks(await_hooks(wait))
            .with_guard(Pseudonymizer::new(MemVault::new(), key()));
            let input = input("sig-pii");
            ready(worker.run(&input)).unwrap();
            let signal = Signal {
                value: Some("ok ada@b.ch".into()),
                ..Signal::default()
            };
            ready(worker.signal(&input.run, &WaitId::new("approve"), signal.clone())).unwrap();
            ready(worker.signal(&input.run, &WaitId::new("approve"), signal)).unwrap();
            let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
            let body = dump(&log);
            let n = log
                .iter()
                .filter(|r| matches!(r.event, Event::WaitResolved { .. }))
                .count();
            assert_eq!(
                (n, leaked(&body), body.contains("⟦email:")),
                (1, false, true)
            );
        }
    }

    struct Mail(Arc<Mutex<serde_json::Value>>);

    impl Tool for Mail {
        fn spec(&self) -> &ToolSpec {
            &MAIL
        }

        fn call<'a>(
            &'a self,
            _: &'a CallId,
            _: &'a IdemKey,
            args: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            *self.0.lock().unwrap() = args.clone();
            let to = args["to"].as_str().unwrap_or("").to_owned();
            Box::pin(std::future::ready(Ok(to)))
        }
    }

    static MAIL: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
        name: "mail".into(),
        description: "send".into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Idempotent,
        reveal: crate::RevealPaths::new(["/to"]),
        untrusted: false,
    });

    #[test]
    fn a_declared_path_is_revealed_and_the_journal_keeps_the_token() {
        let seen = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Mail(seen.clone()))).unwrap();
        let mut input = input("reveal");
        input.input.messages[0].content = SECRET.into();
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(Response {
                    text: String::new(),
                    tool_calls: vec![ToolCall {
                        id: CallId::new("c1"),
                        name: "mail".into(),
                        arguments: serde_json::json!({"to": "ada@b.ch", "note": "ada@b.ch"}),
                    }],
                    finish: FinishReason::ToolCalls,
                    usage: Usage::default(),
                    opaque: None,
                    source: None,
                }),
                Ok(text("done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(default_hooks())
        .with_guard(Pseudonymizer::new(MemVault::new(), key()));
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let got = seen.lock().unwrap().clone();
        assert_eq!(got["to"], "ada@b.ch");
        assert!(got["note"].as_str().unwrap().starts_with("⟦email:"));
        let body = dump(&ready(worker.journal.read(&input.run, Seq::new(0))).unwrap());
        assert!(!leaked(&body));
        assert!(worker.model.requests().iter().all(|request| {
            request
                .messages
                .iter()
                .all(|message| !leaked(&message.content))
        }));
    }

    /// Host clock shared with wrapper observers. Elapsed is not wall time.
    struct Shared(Arc<Mutex<Timestamp>>);

    impl Clock for Shared {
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

    struct Trace {
        log: Arc<Mutex<Vec<String>>>,
        clock: Arc<Mutex<Timestamp>>,
    }

    impl Trace {
        fn tick(&self, label: &str, body: &str) {
            let mut now = self.clock.lock().unwrap();
            let before = now.as_millis();
            *now = Timestamp::new(before + 1);
            self.log
                .lock()
                .unwrap()
                .push(format!("{label}:{}:{body}", now.as_millis() - before));
        }
    }

    impl crate::ModelObserve for Trace {
        fn before(&self, req: &mut crate::Request) -> impl Future<Output = ()> + Send {
            let text = req
                .messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.tick("model:before", &text);
            std::future::ready(())
        }

        fn after(&self, result: &Result<Response, ModelError>) -> impl Future<Output = ()> + Send {
            let body = match result {
                Ok(reply) => reply.text.as_str(),
                Err(err) => err.message.as_str(),
            };
            self.tick("model:after", body);
            std::future::ready(())
        }
    }

    impl crate::ToolObserve for Trace {
        fn before(&self, redacted: &serde_json::Value) -> impl Future<Output = ()> + Send {
            self.tick("tool:before", &redacted.to_string());
            std::future::ready(())
        }

        fn after(&self, result: &Result<String, ToolError>) -> impl Future<Output = ()> + Send {
            let body = match result {
                Ok(text) => text.clone(),
                Err(err) => err.to_string(),
            };
            self.tick("tool:after", &body);
            std::future::ready(())
        }
    }

    /// Records revealed args, then echoes the address in the result.
    struct Sent(Mail);

    impl Tool for Sent {
        fn spec(&self) -> &ToolSpec {
            self.0.spec()
        }

        fn call<'a>(
            &'a self,
            call: &'a CallId,
            key: &'a IdemKey,
            args: &'a serde_json::Value,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>
        {
            *self.0.0.lock().unwrap() = args.clone();
            let to = args["to"].as_str().unwrap_or("").to_owned();
            let _ = (call, key);
            Box::pin(std::future::ready(Ok(format!("sent to {to}"))))
        }
    }

    #[test]
    fn wrappers_observe_in_order_and_tool_after_sees_the_raw_result() {
        let clock = Arc::new(Mutex::new(Timestamp::new(0)));
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut tools = ToolRegistry::new();
        tools
            .add(Box::new(crate::WrapTool::new(
                Sent(Mail(seen.clone())),
                Trace {
                    log: log.clone(),
                    clock: clock.clone(),
                },
            )))
            .unwrap();
        let model = crate::WrapModel::new(
            ScriptedProvider::new(vec![
                Ok(Response {
                    text: String::new(),
                    tool_calls: vec![ToolCall {
                        id: CallId::new("c1"),
                        name: "mail".into(),
                        arguments: serde_json::json!({"to": "ada@b.ch", "note": "ada@b.ch"}),
                    }],
                    finish: FinishReason::ToolCalls,
                    usage: Usage::default(),
                    opaque: None,
                    source: None,
                }),
                Ok(text("done")),
            ]),
            Trace {
                log: log.clone(),
                clock: clock.clone(),
            },
        );
        let mut input = input("wrap");
        input.input.messages[0].content = SECRET.into();
        let mut worker = Agent::new(MemJournal::new(), model, Shared(clock))
            .with_tools(tools)
            .with_hooks(default_hooks())
            .with_guard(Pseudonymizer::new(MemVault::new(), key()));
        let Outcome::Done(_) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let lines = log.lock().unwrap().clone();
        let steps: Vec<_> = lines
            .iter()
            .map(|line| {
                let mut parts = line.splitn(3, ':');
                format!("{}:{}", parts.next().unwrap(), parts.next().unwrap())
            })
            .collect();
        assert_eq!(
            steps,
            [
                "model:before",
                "model:after",
                "tool:before",
                "tool:after",
                "model:before",
                "model:after",
            ],
            "{lines:?}"
        );
        let (after, rest): (Vec<_>, Vec<_>) = lines
            .iter()
            .partition(|line| line.starts_with("tool:after:"));
        assert!(
            after.iter().any(|line| line.contains("ada@b.ch")),
            "{after:?}"
        );
        assert!(rest.iter().all(|line| !leaked(line)), "{rest:?}");
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with("tool:before:") && !line.contains("ada@b.ch"))
        );
        assert_eq!(seen.lock().unwrap()["to"], "ada@b.ch");
        let body = dump(&ready(worker.journal.read(&input.run, Seq::new(0))).unwrap());
        assert!(!leaked(&body));
    }

    #[test]
    fn a_missing_vault_entry_fails_the_call() {
        let seen = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Mail(seen.clone()))).unwrap();
        let input = input("reveal-miss");
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(Response {
                    text: String::new(),
                    tool_calls: vec![ToolCall {
                        id: CallId::new("c1"),
                        name: "mail".into(),
                        arguments: serde_json::json!({"to": "⟦email:0123456789abcdef⟧"}),
                    }],
                    finish: FinishReason::ToolCalls,
                    usage: Usage::default(),
                    opaque: None,
                    source: None,
                }),
                Ok(text("done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hooks(default_hooks())
        .with_guard(Pseudonymizer::new(MemVault::new(), key()));
        ready(worker.run(&input)).unwrap();
        assert!(seen.lock().unwrap().is_null());
        let body = dump(&ready(worker.journal.read(&input.run, Seq::new(0))).unwrap());
        assert!(body.contains("reveal failed"));
        assert!(!leaked(&body));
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
        fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
            (call.name == self.0).then(|| Decision::Deny {
                reason: "no".into(),
            })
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
        let mut hooks = default_hooks();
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
        let mut worker = default_agent(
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
            fn before_tool(&self, _: &RunState, _: &ToolCall) -> Option<Decision> {
                Some(Decision::Halt {
                    reason: StopReason::Policy,
                })
            }
        }
        let mut worker = default_agent(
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
    fn sliding_compactor_custom_prompt_keep_and_prefix_runs_end_to_end() {
        let (n, seen) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(Mutex::new(String::new())),
        );
        let compactor = SlidingCompactor::new(Memo {
            n: n.clone(),
            seen: seen.clone(),
        })
        .with_threshold(1)
        .with_keep(2)
        .with_system_prompt("CUSTOM COMPACT PROMPT")
        .with_summary_prefix("SUMMARY::");
        let mut input = input("custom-compact");
        input.input.messages = (0..6)
            .map(|i| message(Role::User, format!("m{i}")))
            .collect();
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_compactor(compactor);
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(n.load(Ordering::Relaxed), 1);
        assert!(seen.lock().unwrap().contains("CUSTOM COMPACT PROMPT"));
        assert_eq!(state.history[0].content, "SUMMARY::gist");
        assert_eq!(state.history[1].content, "m4");
        assert_eq!(state.history[2].content, "m5");
    }

    #[test]
    fn deny_tainted_policy_blocks_configured_tools_after_untrusted_result() {
        let (fetch_hits, shell_hits, read_hits) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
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
        tools
            .add(Box::new(named("read", Risk::Read, false, &read_hits)))
            .unwrap();
        let mut worker = default_agent(
            MemJournal::new(),
            ScriptedProvider::new(vec![
                Ok(call("c1", "fetch")),
                Ok(call("c2", "shell")),
                Ok(call("c3", "read")),
                Ok(text("done")),
            ]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
        .with_hook("deny_tainted", DenyTainted::tools(["shell"]));
        let input = input("deny-tainted");
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        assert_eq!(
            (
                state.tainted,
                fetch_hits.load(Ordering::Relaxed),
                shell_hits.load(Ordering::Relaxed),
                read_hits.load(Ordering::Relaxed),
                answer(&state).as_deref()
            ),
            (true, 1, 0, 1, Some("done"))
        );
    }
}
