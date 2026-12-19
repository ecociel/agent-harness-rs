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
        let signal = scrub::scrub_signal(&self.guard, signal).await?;
        let event = Event::WaitResolved {
            wait: wait.clone(),
            signal: signal.clone(),
        };
        if state.waits.iter().any(|w| w.id() == wait) && legal(state.state, &event) {
            if !still_legal(&state, std::slice::from_ref(&event), self.clock.now()) {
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
}
