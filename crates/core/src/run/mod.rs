//! The runner reads the journal, folds it, and performs what `next` decides.
//! It claims a higher epoch, and every append uses that epoch and a key of
//! run, claim epoch, expected seq, and event kind. `Sleep` awaits [`Clock`]. `Park`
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
//! With a delta sink set, text a provider streams passes through the guard's
//! [`crate::TextStream`] to the sink while the call runs.

use std::borrow::Cow;
use std::future::Future;
use std::pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;

use crate::lineage::{ChildLimits, ChildPin, narrow_pin};
use crate::scrub::{self, Engine, NoopEngine};
use crate::tool::{Effect, Risk, ToolSpec};
use crate::wake::{NoopWaker, Waker};
use crate::{
    CallId, ChildTask, CompactionPlan, Completion, Decision, DeltaSink, Deltas, Epoch, Event,
    EventKind, EventSink, HookList, Hooks, IdemKey, Journal, Message, ModelContext, ModelProvider,
    NoCompact, Pin, Recorded, Request, Role, RunId, RunInput, RunMeta, RunState, Seq, Signal,
    Started, Step, StopReason, Timestamp, ToolCall, ToolOutcome, ToolRegistry, Verdict, Wait,
    WaitId, fold, fold_one, legal, next, observe, start_child,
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
    journal: J,
    model: M,
    tools: ToolRegistry,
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
            tools: ToolRegistry::new(),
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
    /// Runs until the run ends or parks.
    pub async fn run(&mut self, input: &Input) -> Result<Outcome, crate::HarnessError> {
        self.drive(input, u32::MAX).await
    }

    async fn drive(
        &mut self,
        input: &Input,
        max_steps: u32,
    ) -> Result<Outcome, crate::HarnessError> {
        let mut state = self.load(&input.run).await?;
        let mut epoch = Epoch::new(state.epoch.as_u64().saturating_add(1));
        for _ in 0..max_steps {
            if state.epoch > epoch {
                epoch = Epoch::new(state.epoch.as_u64().saturating_add(1));
            }
            let claim = Event::RunClaimed { epoch };
            if state.epoch < epoch && legal(state.state, &claim) {
                match self.record_step(state, epoch, claim).await {
                    Ok(next_state) => {
                        state = next_state;
                        continue;
                    }
                    Err(WriteError::Conflict(s, _)) => {
                        state = *s;
                        epoch = Epoch::new(state.epoch.as_u64().saturating_add(1));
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
                        let key = wait_key(&state.id, state.turn, &wait);
                        let event = Event::WaitResolved {
                            wait,
                            signal: Signal::expired(),
                        };
                        match self.write_step(state, epoch, key, event).await {
                            Ok(next_state) => {
                                state = next_state;
                                continue;
                            }
                            Err(WriteError::Conflict(s, _)) => {
                                state = *s;
                                continue;
                            }
                            Err(WriteError::Idempotency(s)) => {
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
                    Err(WriteError::Conflict(s, _)) => state = *s,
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
        _input: &Input,
        model: &str,
    ) -> Result<RunState, WriteError> {
        if !state.before_run_done && state.turn == 0 {
            let run_input = RunInput {
                messages: state.history.clone(),
            };
            if let Some(event) = self.hooks.before_run(&state, &run_input).await {
                return self.record_step(state, epoch, event).await;
            }
            return self.record_step(state, epoch, Event::BeforeRunPassed).await;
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
        if !blocked && (state.compact_now || opens_turn) {
            match self.compactor.plan(&state, state.compact_now) {
                Some(plan) => return self.compact(state, epoch, plan, target_turn).await,
                None if state.compact_now => {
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
                None => {}
            }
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
        let mut ctx = model_context(&state, turn, attempt);
        ctx.deltas = self.deltas(&state, turn, attempt);
        let result = self.model.complete(&ctx, request).await;
        ctx.deltas.close();
        let event = match result {
            Ok(response) => {
                let mut reply = response.message();
                self.hooks.after_model(&state, &mut reply).await;
                Event::ModelDone {
                    turn,
                    reply,
                    usage: response.usage,
                    finish: response.finish,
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
        target_turn: u32,
    ) -> Result<RunState, WriteError> {
        if scrub::scrub_request(&self.guard, &mut plan.request)
            .await
            .is_err()
        {
            return Err(WriteError::Other(self.fail_redaction(state, epoch).await));
        }
        let ctx = model_context(&state, target_turn, 0);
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
        let key = compact_key(&state.id, target_turn);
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

    fn deltas(&self, state: &RunState, turn: u32, attempt: u32) -> Deltas {
        let Some(sink) = &self.delta_sink else {
            return Deltas::default();
        };
        let Some(stream) = self.guard.stream() else {
            return Deltas::default();
        };
        Deltas::open(sink.clone(), stream, state.id.clone(), turn, attempt)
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

fn due_timer(state: &RunState, now: Timestamp) -> Option<WaitId> {
    state.waits.iter().find_map(|wait| match wait {
        Wait::Timer { id, until } if *until <= now => Some(id.clone()),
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

fn answer(state: &RunState) -> Option<String> {
    if state.stop != Some(StopReason::Completed) {
        return None;
    }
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

mod children;
mod control;
mod tools;
mod write;

use children::{background_enabled, background_spec};
use tools::{required, tool_key};
use write::{WriteError, cancel_key, compact_key, step_key, still_legal, wait_key};

#[cfg(test)]
mod tests;
