//! Operator commands: resolve a wait, signal, cancel. And the stop a fired
//! [`CancelToken`] journals.

use super::*;

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Resolves an open wait without resuming the run.
    pub async fn resolve_wait(
        &mut self,
        run: &RunId,
        wait: &WaitId,
        signal: Signal,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(run).await?;
        if state.state == crate::State::Start {
            return Err(crate::HarnessError::NoSuchRun);
        }
        let signal = scrub::scrub_signal(&self.guard, signal).await?;
        let event = Event::WaitResolved {
            wait: wait.clone(),
            signal: signal.clone(),
        };
        if state.waits.iter().any(|w| w.id() == wait) && legal(state.state, &event) {
            if !still_legal(&state, std::slice::from_ref(&event), self.clock.now()) {
                return Err(crate::HarnessError::StaleSignal);
            }
            let (epoch, key) = (state.epoch, wait_key(run, state.turn, wait));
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
        cancel: &CancelToken,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.resolve_wait(run, wait, signal).await?;
        self.continue_run(run, &state, cancel).await
    }

    /// Requests a cancel of a run no one is driving. The next [`Self::run`]
    /// records `RunEnded`. A driven run is cancelled through its [`CancelToken`].
    pub async fn cancel(&mut self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        let mut state = self.load(run).await?;
        if state.state == crate::State::Start {
            return Err(crate::HarnessError::NoSuchRun);
        }
        let event = Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
            detail: None,
        };
        let key = cancel_key(run);
        for _ in 0..32 {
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
            let at = self.clock.now();
            if !still_legal(&state, std::slice::from_ref(&event), at) {
                return Err(crate::HarnessError::IllegalTransition {
                    from: state.state,
                    event: event.kind().as_str(),
                });
            }
            let epoch = state.epoch;
            match self
                .write_step(state, Fence::new(epoch), key.clone(), event.clone())
                .await
            {
                Ok(state) => return Ok(state),
                Err(WriteError::Idempotency(_)) => return self.load(run).await,
                Err(WriteError::Conflict(s, _) | WriteError::Cancelled(s)) => {
                    state = *s;
                    continue;
                }
                Err(WriteError::Other(err)) => return Err(err),
            }
        }
        Err(crate::HarnessError::Conflict(state.seq))
    }

    /// Appends what [`cancel_batch`] derives, then ends or parks like `next`
    /// would. Writes at the drive's epoch once it has claimed, so a takeover's
    /// claim fences this, and at the journal's epoch before that.
    pub(super) async fn stop_cancelled(
        &mut self,
        mut state: RunState,
        epoch: Epoch,
        input: &Input,
        detail: Option<String>,
    ) -> Result<Outcome, crate::HarnessError> {
        for _ in 0..32 {
            let batch = cancel_batch(&state, input, detail.as_deref());
            if batch.is_empty() {
                let parked = !matches!(
                    state.state,
                    crate::State::Done | crate::State::Stopped | crate::State::Failed
                );
                self.complete_parent(&state, parked).await?;
                return Ok(if parked {
                    Outcome::Parked(state)
                } else {
                    Outcome::Done(state)
                });
            }
            let fence = Fence::new(epoch.min(state.epoch));
            let key = step_key(&state.id, fence.epoch, state.seq, batch[0].kind());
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

/// The next write of a fired token's stop, from the folded state alone, so a
/// rerun after a crash writes the same. Running tools get `ToolDone`
/// `Cancelled` and the run gets `RunStopping`, then `RunEnded` as any closing
/// run does. A running `Effect::Once` tool is lost as in a crash instead: the
/// run parks on its unknown outcome and stops once the host has answered it.
pub(super) fn cancel_batch(state: &RunState, input: &Input, detail: Option<&str>) -> Vec<Event> {
    use crate::State as S;
    let stopping = Event::RunStopping {
        reason: StopReason::Cancelled,
        hook: None,
        detail: detail.map(str::to_owned),
    };
    match state.state {
        S::Done | S::Stopped | S::Failed => Vec::new(),
        S::Closing => vec![ended(state)],
        S::Start => vec![started(input), stopping],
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
                        batch.push(Event::ToolLost { call });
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
