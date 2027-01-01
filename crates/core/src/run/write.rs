//! Journal writes: redact, check legality, append, and emit to sinks.

use std::hash::{BuildHasher, RandomState};
use std::time::SystemTime;

use super::*;

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    pub(super) async fn write(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        self.write_step(state, Fence::new(epoch), key, event)
            .await
            .map_err(WriteError::into_harness)
    }

    pub(super) async fn write_step(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, WriteError> {
        self.write_batch_step(state, fence, key, &[event]).await
    }

    pub(super) async fn write_batch_step(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, WriteError> {
        let clean = match scrub::scrub_events(&self.guard, events).await {
            Ok(clean) => clean,
            Err(crate::HarnessError::Redaction) => {
                return Err(WriteError::Other(
                    self.stop_for_redaction(state, fence.epoch, key, events)
                        .await,
                ));
            }
            Err(err) => return Err(WriteError::Other(err)),
        };
        self.append_plain_step(state, fence, key, &clean).await
    }

    pub(super) async fn stop_for_redaction(
        &mut self,
        state: RunState,
        epoch: Epoch,
        key: IdemKey,
        failed: &[Event],
    ) -> crate::HarnessError {
        let batch = failure_batch(&state, failed);
        let ended = if batch.is_empty() {
            state
        } else {
            match self
                .append_plain_step(state, Fence::new(epoch), key, &batch)
                .await
            {
                Ok(next) => next,
                Err(err) => return err.into_harness(),
            }
        };
        if let Err(err) = self.complete_parent(&ended, false).await {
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
        fence: Fence<'_>,
        key: IdemKey,
        events: &[Event],
    ) -> Result<RunState, WriteError> {
        for _ in 0..32 {
            if fence.cancelled() {
                return Err(WriteError::Cancelled(Box::new(state)));
            }
            let expected = state.seq;
            let at = self.clock.now();
            fold_events(&state, events, at).map_err(WriteError::Other)?;
            match self
                .journal
                .append(&state.id, expected, fence.epoch, &key, at, events)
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
                        for rec in &fresh {
                            state = fold_one(state, rec).map_err(WriteError::Other)?;
                        }
                        emit(&self.sinks, &state.id, &fresh).await;
                        return Ok(state);
                    }
                    return self
                        .catch_up(state, expected)
                        .await
                        .map_err(WriteError::Other);
                }
                Err(crate::HarnessError::Conflict(seq)) => {
                    let prior_tainted = state.tainted;
                    let prior_usage = state.usage;
                    state = self
                        .catch_up(state, expected)
                        .await
                        .map_err(WriteError::Other)?;
                    if fence.derived
                        || conflict_start_after_guardrail_flip(
                            events,
                            prior_tainted,
                            prior_usage,
                            &state,
                        )
                        || !still_legal(&state, events, at)
                    {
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
        &self,
        mut state: RunState,
        after: Seq,
    ) -> Result<RunState, crate::HarnessError> {
        let fresh = self.journal.read(&state.id, after).await?;
        for rec in &fresh {
            state = fold_one(state, rec)?;
        }
        emit(&self.sinks, &state.id, &fresh).await;
        Ok(state)
    }

    pub(super) async fn record_step(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        event: Event,
    ) -> Result<RunState, WriteError> {
        let key = step_key(&state.id, fence.epoch, state.seq, event.kind());
        self.write_step(state, fence, key, event).await
    }
}

/// What a runner write must pass: the run's epoch, which the journal checks,
/// and for a driven step the cancel token, checked before every append.
#[derive(Clone, Copy)]
pub(super) struct Fence<'a> {
    pub(super) epoch: Epoch,
    cancel: Option<&'a CancelToken>,
    derived: bool,
}

impl<'a> Fence<'a> {
    /// A write no token stops: an operator command, the stop a token or a
    /// redaction failure causes, or the record of a started child.
    pub(super) fn new(epoch: Epoch) -> Self {
        Self {
            epoch,
            cancel: None,
            derived: false,
        }
    }

    /// As [`Self::new`], for a batch derived from the folded state. A conflict
    /// returns the newer state to derive from, and never retries the batch.
    pub(super) fn derived(epoch: Epoch) -> Self {
        Self {
            derived: true,
            ..Self::new(epoch)
        }
    }

    /// A step of a driven run. Refused once `cancel` fires.
    pub(super) fn step(epoch: Epoch, cancel: &'a CancelToken) -> Self {
        Self {
            epoch,
            cancel: Some(cancel),
            derived: false,
        }
    }

    pub(super) fn token(&self) -> Option<&'a CancelToken> {
        self.cancel
    }

    pub(super) fn cancelled(&self) -> bool {
        self.cancel.is_some_and(CancelToken::is_cancelled)
    }

    /// Awaits `call` unless the token fires first, which drops the call. A
    /// token the call itself fires while it is polled counts too.
    pub(super) async fn unless_cancelled<F: Future>(self, call: F) -> Option<F::Output> {
        use std::task::Poll;
        let Some(token) = self.cancel else {
            return Some(call.await);
        };
        let mut call = pin::pin!(call);
        let mut fired = pin::pin!(token.cancelled());
        std::future::poll_fn(|cx| {
            if fired.as_mut().poll(cx).is_ready() {
                return Poll::Ready(None);
            }
            match call.as_mut().poll(cx) {
                Poll::Ready(value) => Poll::Ready(Some(value)),
                Poll::Pending if token.is_cancelled() => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    }
}

pub(super) fn fold_events(
    state: &RunState,
    events: &[Event],
    at: Timestamp,
) -> Result<RunState, crate::HarnessError> {
    let mut cursor = state.clone();
    for event in events {
        if !legal(cursor.state, event) {
            return Err(crate::HarnessError::IllegalTransition {
                from: cursor.state,
                event: event.kind().as_str(),
            });
        }
        let Some(seq) = cursor.seq.as_u64().checked_add(1) else {
            return Err(crate::HarnessError::IllegalTransition {
                from: cursor.state,
                event: event.kind().as_str(),
            });
        };
        let recorded = Recorded {
            schema: crate::SCHEMA_VERSION,
            seq: Seq::new(seq),
            at,
            event: event.clone(),
        };
        cursor = fold_one(cursor, &recorded)?;
    }
    Ok(cursor)
}

fn still_legal(state: &RunState, events: &[Event], at: Timestamp) -> bool {
    fold_events(state, events, at).is_ok()
}

fn conflict_start_after_guardrail_flip(
    events: &[Event],
    prior_tainted: bool,
    prior_usage: crate::Usage,
    state: &RunState,
) -> bool {
    let starts = events.iter().any(|event| {
        matches!(
            event,
            Event::ToolStarted { .. } | Event::ModelStarted { .. }
        )
    });
    starts && (state.tainted != prior_tainted || state.usage != prior_usage)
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
        pin.texts = Box::default();
        batch.push(Event::RunStarted {
            input: RunInput::default(),
            pin,
            parent: parent.clone(),
            tainted: *tainted,
            stored: None,
        });
    }
    let detail = Some("redaction failed".to_owned());
    let stopping = Event::RunStopping {
        reason: StopReason::Failed,
        hook: None,
        detail: detail.clone(),
    };
    let ended = Event::RunEnded {
        reason: StopReason::Failed,
        output: None,
        detail,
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

pub(super) async fn emit(sinks: &[Box<dyn EventSink>], run: &RunId, recorded: &[Recorded]) {
    let refs: Vec<&dyn EventSink> = sinks.iter().map(|sink| sink.as_ref()).collect();
    for rec in recorded {
        observe(&refs, run, rec).await;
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

/// A claim's key, with a random nonce. Two workers that read the same journal
/// claim the same epoch at the same seq. Under one key the journal would take
/// the second claim for a retry of the first, and both would drive the run.
/// Workers forked from one process inherit the same `RandomState` seed, so the
/// process id and the time go in too.
pub(super) fn claim_key(run: &RunId, epoch: Epoch, seq: Seq) -> IdemKey {
    let step = step_key(run, epoch, seq, EventKind::RunClaimed);
    let nonce = claim_nonce(&RandomState::new(), std::process::id(), SystemTime::now());
    IdemKey::new(format!("{step}:{nonce:016x}"))
}

pub(super) fn claim_nonce(seed: &RandomState, process: u32, at: SystemTime) -> u64 {
    seed.hash_one((process, at))
}

/// A stop's key, for a host's and a fired token's alike. It differs from the
/// driver's keys, so a worker still driving the run gets a conflict and folds
/// the stop.
pub(super) fn stop_key(run: &RunId, seq: Seq) -> IdemKey {
    IdemKey::new(format!("{run}:stop:{}", seq.as_u64()))
}

/// Keys a wait's resolution by the seq it follows. A rerun may open a wait
/// under an id that already resolved, and that resolution must still write.
pub(super) fn wait_key(run: &RunId, seq: Seq, wait: &WaitId) -> IdemKey {
    IdemKey::new(format!("{run}:wait:{}:{}", seq.as_u64(), wait.as_str()))
}

pub(super) fn compact_key(run: &RunId, turn: u32) -> IdemKey {
    IdemKey::new(format!("{run}:compact:{turn}"))
}

pub(super) enum WriteError {
    Conflict(Box<RunState>, Seq),
    Idempotency(Box<RunState>),
    /// The drive's token fired, so nothing was appended.
    Cancelled(Box<RunState>),
    Other(crate::HarnessError),
}

impl WriteError {
    pub(super) fn into_harness(self) -> crate::HarnessError {
        match self {
            WriteError::Conflict(_, seq) => crate::HarnessError::Conflict(seq),
            WriteError::Cancelled(state) => crate::HarnessError::Conflict(state.seq),
            WriteError::Idempotency(_) => crate::HarnessError::Idempotency,
            WriteError::Other(err) => err,
        }
    }
}
