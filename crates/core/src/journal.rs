//! The durable journal. Append is the only write, and `read` replays it.
//!
//! `MemJournal` keeps each run's log inside the value. It reads no clock: the
//! caller passes the timestamp that every event in the batch records.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Mutex;

use crate::{Epoch, Event, HarnessError, IdemKey, Recorded, RunId, SCHEMA_VERSION, Seq, Timestamp};

/// A durable, ordered log of events for each run.
///
/// `append` is idempotent on `idem`. The same key and the same events return
/// the original seq and write nothing when the caller's epoch is at least the
/// stored one. The same key with different events is
/// [`HarnessError::Idempotency`]. An epoch older than the one stored for the
/// run is [`HarnessError::Fenced`] even when the idem key matches, and that
/// call writes nothing.
///
/// The returned future is ready immediately for [`MemJournal`]. The trait
/// returns `impl Future` so a later journal can await IO without a runtime
/// baked into this crate.
pub trait Journal: Send + Sync {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send;

    /// Events with `seq > after`, in journal order.
    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send;
}

struct Log {
    epoch: Epoch,
    events: Vec<Recorded>,
    idem: BTreeMap<IdemKey, (Seq, Vec<Event>)>,
}

impl Default for Log {
    fn default() -> Self {
        Self {
            epoch: Epoch::new(0),
            events: Vec::new(),
            idem: BTreeMap::new(),
        }
    }
}

/// An in-memory [`Journal`]. Two values do not share a log.
#[derive(Default)]
pub struct MemJournal {
    runs: Mutex<BTreeMap<RunId, Log>>,
}

impl MemJournal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run ids present in this journal, sorted. Hosts with durable journals
    /// supply their own listing; this is the in-memory seam for tests.
    pub fn run_ids(&self) -> Vec<RunId> {
        self.lock().keys().cloned().collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<RunId, Log>> {
        self.runs.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl crate::lineage::LineageReader for MemJournal {
    fn children(
        &self,
        parent: &RunId,
    ) -> impl Future<Output = Result<Vec<RunId>, HarnessError>> + Send {
        let runs = self.lock();
        let Some(log) = runs.get(parent) else {
            return std::future::ready(Ok(Vec::new()));
        };
        let mut children = Vec::new();
        for rec in &log.events {
            if let Event::ChildSpawned { child, .. } = &rec.event
                && !children.contains(child)
            {
                children.push(child.clone());
            }
        }
        std::future::ready(Ok(children))
    }
}

impl Journal for MemJournal {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        std::future::ready(self.append_sync(run, expected, epoch, idem, at, events))
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        std::future::ready(self.read_sync(run, after))
    }
}

impl MemJournal {
    fn append_sync(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        let mut runs = self.lock();
        if let Some(log) = runs.get(run) {
            if epoch < log.epoch {
                return Err(HarnessError::Fenced(log.epoch));
            }
            if let Some((seq, prev)) = log.idem.get(idem) {
                return if prev == events {
                    Ok(*seq)
                } else {
                    Err(HarnessError::Idempotency)
                };
            }
            let last = log.events.last().map(|e| e.seq).unwrap_or(Seq::new(0));
            if last != expected {
                return Err(HarnessError::Conflict(last));
            }
        } else if expected.as_u64() != 0 {
            return Err(HarnessError::Conflict(Seq::new(0)));
        }
        if events.is_empty() {
            return Ok(expected);
        }

        let mut next = expected.as_u64();
        let mut recorded = Vec::with_capacity(events.len());
        for event in events {
            next = next
                .checked_add(1)
                .ok_or_else(|| HarnessError::Unavailable("seq exhausted".into()))?;
            recorded.push(Recorded {
                schema: SCHEMA_VERSION,
                seq: Seq::new(next),
                at,
                event: event.clone(),
            });
        }
        let end = Seq::new(next);
        let log = runs.entry(run.clone()).or_default();
        log.events.extend(recorded);
        log.idem.insert(idem.clone(), (end, events.to_vec()));
        log.epoch = epoch;
        Ok(end)
    }

    fn read_sync(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        let runs = self.lock();
        let Some(log) = runs.get(run) else {
            return Ok(Vec::new());
        };
        Ok(log
            .events
            .iter()
            .filter(|e| e.seq > after)
            .cloned()
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::future::Future;
    use std::task::Context;
    use std::task::Poll;

    use super::*;
    use crate::{Event, Pin, Request, RunInput, fold, fold_one};

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("mem journal future stayed pending"),
        }
    }

    fn sample() -> Vec<Event> {
        let pin = Pin {
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: Default::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let request = Request {
            model: "m".into(),
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            temperature: None,
            response_format: None,
        };
        vec![
            Event::RunStarted {
                input: RunInput::default(),
                pin,
                parent: None,
                tainted: false,
            },
            Event::ModelStarted {
                turn: 1,
                attempt: 0,
                request,
            },
            Event::ModelLost { turn: 1 },
        ]
    }

    #[test]
    fn mem_journal_is_send_sync_and_not_shared() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MemJournal>();
        let (run, events) = (RunId::new("r"), sample());
        let first = MemJournal::new();
        let at = Timestamp::new(1_000);
        let key = IdemKey::new("a");
        ready(first.append(&run, Seq::new(0), Epoch::new(1), &key, at, &events)).unwrap();
        let second = MemJournal::new();
        assert!(ready(second.read(&run, Seq::new(0))).unwrap().is_empty());
    }

    #[test]
    fn append_replays_in_order_and_rejects_a_bad_retry() {
        let (j, run, events) = (MemJournal::new(), RunId::new("r"), sample());
        let (at, key) = (Timestamp::new(1_000), IdemKey::new("a"));
        let epoch = Epoch::new(1);
        let seq = ready(j.append(&run, Seq::new(0), epoch, &key, at, &events)).unwrap();
        assert_eq!(seq, Seq::new(3));
        let stale_idem = ready(j.append(&run, Seq::new(99), Epoch::new(0), &key, at, &events));
        assert!(matches!(stale_idem, Err(HarnessError::Fenced(e)) if e == epoch));
        let again = ready(j.append(&run, Seq::new(99), Epoch::new(2), &key, at, &events)).unwrap();
        assert_eq!(again, seq);

        let all = ready(j.read(&run, Seq::new(0))).unwrap();
        assert!(all.windows(2).all(|w| w[0].seq < w[1].seq));
        let whole = fold(&run, &all).unwrap();
        let suffix = ready(j.read(&run, all[0].seq)).unwrap();
        let resumed = suffix
            .iter()
            .try_fold(fold(&run, &all[..1]).unwrap(), fold_one)
            .unwrap();
        assert_eq!(resumed, whole);

        let clash = ready(j.append(&run, seq, epoch, &key, at, &events[..1]));
        assert!(matches!(clash, Err(HarnessError::Idempotency)));
        let stale = ready(j.append(
            &run,
            seq,
            Epoch::new(0),
            &IdemKey::new("b"),
            at,
            &events[..1],
        ));
        assert!(matches!(stale, Err(HarnessError::Fenced(e)) if e == epoch));
        let conflict = ready(j.append(
            &run,
            Seq::new(0),
            epoch,
            &IdemKey::new("c"),
            at,
            &events[..1],
        ));
        assert!(matches!(conflict, Err(HarnessError::Conflict(s)) if s == seq));
        assert_eq!(
            ready(j.read(&run, Seq::new(0))).unwrap().len(),
            events.len()
        );
    }
}
