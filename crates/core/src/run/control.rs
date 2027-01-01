//! Operator commands: resolve a wait, signal, stop, refuse. And the stop a
//! fired [`CancelToken`] journals.

use super::*;
use crate::{Cancelled, ResolveError};

/// Resolves the open wait `wait` of `run` with `signal`, from the journal
/// alone, without resuming the run. A host that has no model or tools at
/// hand, such as a request handler, calls this; [`Agent::resolve_wait`] is
/// the same with the agent's parts and sinks.
///
/// The resolution passes `guard` and is appended at the journal's epoch, so
/// it needs no claim. A wait may resolve in any state the run is in while
/// it is open. Repeating a signal that already resolved `wait` returns the
/// run and writes nothing, as does losing a race to a writer that resolved
/// it with the same signal.
///
/// - [`ResolveError::NoSuchWait`]: the run has no open wait `wait`, and no
///   resolution of it. A wait a stop closed is one.
/// - [`ResolveError::AlreadyResolved`]: `wait` resolved with another signal,
///   which the error holds.
/// - [`ResolveError::Harness`]: the run has no journal (`NoSuchRun`), the
///   journal or the guard failed, or the signal does not fit the wait, such
///   as an approval for a timer.
pub async fn resolve<J: Journal, G: Engine, C: Clock>(
    journal: &J,
    guard: &G,
    clock: &C,
    run: &RunId,
    wait: &WaitId,
    signal: Signal,
) -> Result<RunState, ResolveError> {
    let (state, _) = resolve_recorded(journal, guard, clock, run, wait, signal).await?;
    Ok(state)
}

/// [`resolve`], with the record it appended.
async fn resolve_recorded<J: Journal, G: Engine, C: Clock>(
    journal: &J,
    guard: &G,
    clock: &C,
    run: &RunId,
    wait: &WaitId,
    signal: Signal,
) -> Result<(RunState, Option<Recorded>), ResolveError> {
    let signal = scrub::scrub_signal(guard, signal).await?;
    let event = Event::WaitResolved {
        wait: wait.clone(),
        signal: signal.clone(),
    };
    let events = std::slice::from_ref(&event);
    for _ in 0..32 {
        let log = journal.read(run, Seq::new(0)).await?;
        if log.is_empty() {
            return Err(crate::HarnessError::NoSuchRun.into());
        }
        let state = fold(run, &log)?;
        if !state.waits.iter().any(|w| w.id() == wait) {
            resolved_before(&log, wait, &signal)?;
            return Ok((state, None));
        }
        let at = clock.now();
        let next = fold_events(&state, events, at)?;
        let key = wait_key(run, state.seq, wait);
        match journal
            .append(run, state.seq, state.epoch, &key, at, events)
            .await
        {
            Ok(end) if end == next.seq => {
                let rec = Recorded {
                    schema: crate::SCHEMA_VERSION,
                    seq: end,
                    at,
                    event,
                };
                return Ok((next, Some(rec)));
            }
            // Another writer moved the run first, such as one that resolved
            // the wait or claimed the run. Read what it wrote.
            Ok(_)
            | Err(
                crate::HarnessError::Conflict(_)
                | crate::HarnessError::Idempotency
                | crate::HarnessError::Fenced(_),
            ) => {}
            Err(err) => return Err(err.into()),
        }
    }
    Err(crate::HarnessError::Unavailable("resolve kept losing races".into()).into())
}

/// `Ok` when `wait` resolved with `signal` before, else why the signal
/// resolves nothing.
fn resolved_before(log: &[Recorded], wait: &WaitId, signal: &Signal) -> Result<(), ResolveError> {
    let mut latest = None;
    for rec in log {
        if let Event::WaitResolved {
            wait: id,
            signal: prev,
        } = &rec.event
            && id == wait
        {
            if prev == signal {
                return Ok(());
            }
            latest = Some(prev);
        }
    }
    Err(latest.map_or(ResolveError::NoSuchWait, |signal| {
        ResolveError::AlreadyResolved {
            signal: signal.clone(),
        }
    }))
}

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Resolves an open wait without resuming the run, as [`resolve`] does,
    /// and hands the record it appends to the sinks.
    pub async fn resolve_wait(
        &mut self,
        run: &RunId,
        wait: &WaitId,
        signal: Signal,
    ) -> Result<RunState, ResolveError> {
        let (state, rec) =
            resolve_recorded(&self.journal, &self.guard, &self.clock, run, wait, signal).await?;
        emit(&self.sinks, run, rec.as_slice()).await;
        Ok(state)
    }

    /// Resolves an open wait and continues the run to its next stop. The
    /// resolution is on record when this returns
    /// [`crate::HarnessError::Fenced`], and the worker that claimed the run
    /// goes on from it.
    pub async fn signal(
        &mut self,
        run: &RunId,
        wait: &WaitId,
        signal: Signal,
        cancel: &CancelToken,
    ) -> Result<RunState, ResolveError> {
        let state = self.resolve_wait(run, wait, signal).await?;
        Ok(self.continue_run(run, &state, cancel).await?)
    }

    /// Stops a run no one is driving and ends it, with `reason` and `detail`
    /// on `RunStopping` and `RunEnded`. Legal once the run has started. A
    /// call that started and has no result gets `ToolDone` `Unknown`, and
    /// open waits close. A child that a `start_background` call started and
    /// the run has not recorded gets its `ChildSpawned` first. A run already closing ends with its own reason, and
    /// an ended run comes back unchanged with nothing written. A driven run
    /// stops through its [`CancelToken`]. A run parked on an unknown outcome
    /// ends here without an answer, where a token writes nothing. A worker
    /// still driving a run this stopped ends with this stop at its next
    /// write. A run with an empty journal has nothing to stop (`NoSuchRun`):
    /// [`Self::refuse`] it.
    pub async fn stop(
        &mut self,
        run: &RunId,
        reason: StopReason,
        detail: Option<&str>,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(run).await?;
        self.end(state, None, None, reason, detail).await
    }

    /// Journals a run that ends before any model call: `RunStarted` from
    /// `input`, then `RunStopping` and `RunEnded` with `reason` and `detail`.
    /// A run that has already started is stopped as [`Self::stop`] does.
    pub async fn refuse(
        &mut self,
        input: &Input,
        reason: StopReason,
        detail: Option<&str>,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(&input.run).await?;
        self.end(state, None, Some(input), reason, detail).await
    }

    /// Ends the run with what [`stop_batch`] derives. Writes at `epoch`, or at
    /// the journal's epoch when it is `None`.
    pub(super) async fn end(
        &mut self,
        state: RunState,
        epoch: Option<Epoch>,
        start: Option<&Input>,
        reason: StopReason,
        detail: Option<&str>,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self
            .write_derived(state, epoch, |state| {
                stop_batch(state, start, reason, detail)
            })
            .await?;
        self.complete_parent(&state, false).await?;
        Ok(state)
    }

    /// Appends what [`cancel_batch`] derives, then ends or parks like `next`
    /// would. Writes at `epoch`, the drive's, so a takeover's claim fences
    /// this.
    pub(super) async fn stop_cancelled(
        &mut self,
        state: RunState,
        epoch: Epoch,
        start: &Event,
        detail: Option<String>,
    ) -> Result<Outcome, crate::HarnessError> {
        let state = self
            .write_derived(state, Some(epoch), |state| {
                Ok(cancel_batch(state, start, detail.as_deref()))
            })
            .await?;
        let parked = !matches!(
            state.state,
            crate::State::Done | crate::State::Stopped | crate::State::Failed
        );
        self.complete_parent(&state, parked).await?;
        Ok(if parked {
            Outcome::Parked(state)
        } else {
            Outcome::Done(state)
        })
    }

    /// Appends each batch `derive` makes from the folded state until it makes
    /// none. Writes at `epoch`, or at the journal's epoch when it is `None`.
    /// A batch first records the children a lost spawn left unnamed.
    pub(super) async fn write_derived(
        &mut self,
        mut state: RunState,
        epoch: Option<Epoch>,
        derive: impl Fn(&RunState) -> Result<Vec<Event>, crate::HarnessError>,
    ) -> Result<RunState, crate::HarnessError> {
        for _ in 0..1024 {
            let derived = derive(&state)?;
            if derived.is_empty() {
                return Ok(state);
            }
            let mut batch = self.unnamed_children(&state).await?;
            batch.extend(derived);
            let fence = Fence::derived(epoch.unwrap_or(state.epoch));
            let key = stop_key(&state.id, state.seq);
            state = match self.write_batch_step(state, fence, key, &batch).await {
                Ok(state) => state,
                Err(WriteError::Conflict(s, _) | WriteError::Cancelled(s)) => *s,
                Err(WriteError::Idempotency(s)) => {
                    let after = s.seq;
                    self.catch_up(*s, after).await?
                }
                Err(WriteError::Other(err)) => return Err(err),
            };
        }
        Err(crate::HarnessError::Conflict(state.seq))
    }
}

/// The next write of a host stop, from the folded state alone. A started call
/// without a result gets `ToolDone` `Unknown`, then the run gets
/// `RunStopping`, then `RunEnded` as any closing run does.
pub(super) fn stop_batch(
    state: &RunState,
    start: Option<&Input>,
    reason: StopReason,
    detail: Option<&str>,
) -> Result<Vec<Event>, crate::HarnessError> {
    use crate::State as S;
    let stopping = Event::RunStopping {
        reason,
        hook: None,
        detail: detail.map(str::to_owned),
    };
    Ok(match state.state {
        S::Done | S::Stopped | S::Failed => Vec::new(),
        S::Closing => vec![ended(state)],
        S::Start => match start {
            Some(input) => vec![started(input, None), stopping],
            None => return Err(crate::HarnessError::NoSuchRun),
        },
        S::Compose | S::Model | S::Gate | S::Tools | S::Verify | S::Suspended => {
            let mut batch: Vec<Event> = state
                .calls
                .iter()
                .filter(|c| c.started.is_some() && c.outcome.is_none())
                .map(|c| Event::ToolDone {
                    call: c.call.id.clone(),
                    outcome: ToolOutcome::Unknown,
                    untrusted: false,
                })
                .collect();
            batch.push(stopping);
            batch
        }
    })
}

/// The next write of a fired token's stop, from the folded state alone, so a
/// rerun after a crash writes the same. Running tools get `ToolDone`
/// `Cancelled` and the run gets `RunStopping`, then `RunEnded` as any closing
/// run does. A running `Effect::Once` tool gets a `ToolLost` that keeps the
/// cancel, and the run parks until the host answers. A run already parked on
/// an unknown outcome gets nothing.
pub(super) fn cancel_batch(state: &RunState, start: &Event, detail: Option<&str>) -> Vec<Event> {
    use crate::State as S;
    let stopping = Event::RunStopping {
        reason: StopReason::Cancelled,
        hook: None,
        detail: detail.map(str::to_owned),
    };
    match state.state {
        S::Done | S::Stopped | S::Failed => Vec::new(),
        S::Closing => vec![ended(state)],
        S::Start => vec![start.clone(), stopping],
        S::Suspended
            if state
                .waits
                .iter()
                .any(|wait| matches!(wait, Wait::UnknownOutcome { .. })) =>
        {
            Vec::new()
        }
        S::Tools => {
            let mut batch = Vec::new();
            let mut lost = false;
            for c in state.calls.iter().filter(|c| c.outcome.is_none()) {
                let call = c.call.id.clone();
                match c.started {
                    Some(Effect::Once) => {
                        lost = true;
                        batch.push(Event::ToolLost {
                            call,
                            cancelled: Some(Cancelled {
                                detail: detail.map(str::to_owned),
                            }),
                            noted: true,
                        });
                    }
                    Some(_) => batch.push(Event::ToolDone {
                        call,
                        outcome: ToolOutcome::Cancelled,
                        untrusted: false,
                    }),
                    None => {}
                }
            }
            if !lost {
                batch.push(stopping);
            }
            batch
        }
        S::Compose | S::Model | S::Gate | S::Verify | S::Suspended => vec![stopping],
    }
}
