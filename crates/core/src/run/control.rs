//! Operator commands: resolve a wait, signal, cancel.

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
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.resolve_wait(run, wait, signal).await?;
        self.continue_run(run, &state).await
    }

    /// Requests a cancel. The next [`Self::run`] records `RunEnded`.
    pub async fn cancel(&mut self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        let mut state = self.load(run).await?;
        if state.state == crate::State::Start {
            return Err(crate::HarnessError::NoSuchRun);
        }
        let event = Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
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
                .write_step(state, epoch, key.clone(), event.clone())
                .await
            {
                Ok(state) => return Ok(state),
                Err(WriteError::Idempotency(_)) => return self.load(run).await,
                Err(WriteError::Conflict(s, _)) => {
                    state = *s;
                    continue;
                }
                Err(WriteError::Other(err)) => return Err(err),
            }
        }
        Err(crate::HarnessError::Conflict(state.seq))
    }
}
