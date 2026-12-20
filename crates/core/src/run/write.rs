//! Journal writes: redact, check legality, append, and emit to sinks.

use super::*;

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    pub(super) async fn write(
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

    pub(super) async fn write_step(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, WriteError> {
        self.write_batch_step(state, epoch, key, &[event]).await
    }

    pub(super) async fn write_batch_step(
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

    pub(super) async fn stop_for_redaction(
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

    pub(super) async fn fail_redaction(
        &mut self,
        state: RunState,
        epoch: Epoch,
    ) -> crate::HarnessError {
        let key = step_key(&state.id, epoch, state.seq, EventKind::RunStopping);
        self.stop_for_redaction(state, epoch, key, &[]).await
    }

    pub(super) async fn append_plain_step(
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

    pub(super) async fn catch_up(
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

    pub(super) async fn record_step(
        &mut self,
        state: RunState,
        epoch: Epoch,
        event: Event,
    ) -> Result<RunState, WriteError> {
        let key = step_key(&state.id, epoch, state.seq, event.kind());
        self.write_step(state, epoch, key, event).await
    }
}

/// True when `events` can still be recorded, in order, from `state`.
pub(super) fn still_legal(state: &RunState, events: &[Event], at: Timestamp) -> bool {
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

pub(super) fn failure_batch(state: &RunState, failed: &[Event]) -> Vec<Event> {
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

pub(super) async fn emit(sinks: &mut [Box<dyn EventSink>], recorded: &[Recorded]) {
    let mut refs: Vec<&mut dyn EventSink> = Vec::with_capacity(sinks.len());
    for sink in sinks {
        refs.push(sink.as_mut());
    }
    for rec in recorded {
        observe(&mut refs, rec).await;
    }
}

pub(super) fn step_key(run: &RunId, epoch: Epoch, seq: Seq, kind: EventKind) -> IdemKey {
    IdemKey::new(format!(
        "{run}:{}:{}:{}",
        epoch.as_u64(),
        seq.as_u64(),
        kind.as_str()
    ))
}

pub(super) fn wait_key(run: &RunId, turn: u32, wait: &WaitId) -> IdemKey {
    IdemKey::new(format!("{run}:wait:{turn}:{}", wait.as_str()))
}

pub(super) fn cancel_key(run: &RunId) -> IdemKey {
    IdemKey::new(format!("{run}:cancel"))
}

pub(super) fn compact_key(run: &RunId, turn: u32) -> IdemKey {
    IdemKey::new(format!("{run}:compact:{turn}"))
}

pub(super) enum WriteError {
    Conflict(Box<RunState>, Seq),
    Idempotency(Box<RunState>),
    Other(crate::HarnessError),
}

impl WriteError {
    pub(super) fn into_harness(self) -> crate::HarnessError {
        match self {
            WriteError::Conflict(_, seq) => crate::HarnessError::Conflict(seq),
            WriteError::Idempotency(_) => crate::HarnessError::Idempotency,
            WriteError::Other(err) => err,
        }
    }
}
