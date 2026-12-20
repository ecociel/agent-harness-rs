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
        #[cfg(test)]
        rebuild_requests(run, &log.events, &recorded);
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

/// In this crate's tests, every `ModelStarted` a `MemJournal` stores must
/// rebuild to its hash after the log goes through Postgres `jsonb`.
#[cfg(test)]
fn rebuild_requests(run: &RunId, log: &[Recorded], fresh: &[Recorded]) {
    if !fresh
        .iter()
        .any(|rec| matches!(rec.event, Event::ModelStarted { .. }))
    {
        return;
    }
    let back = through_jsonb(log.iter().chain(fresh));
    let mut state = crate::RunState::new(run.clone());
    for rec in &back {
        if let Event::ModelStarted { request, .. } = &rec.event
            && let Err(err) = request.rebuild(&state)
        {
            panic!("{run}: {err}");
        }
        state = crate::fold_one(state, rec)
            .unwrap_or_else(|err| panic!("{run}: seq {} does not fold: {err}", rec.seq));
    }
}

/// `log` as Postgres `jsonb` gives it back (measured on Postgres 16): object
/// keys ordered by length then bytes, and each number in plain decimal, so
/// `-0.0` reads back as `0.0` and `1e17` as `100000000000000000`.
#[cfg(test)]
pub(crate) fn through_jsonb<'a>(log: impl IntoIterator<Item = &'a Recorded>) -> Vec<Recorded> {
    use serde_json::Value;

    fn jsonb(json: Value) -> Value {
        match json {
            Value::Object(map) => {
                let mut keys: Vec<_> = map.into_iter().map(|(k, v)| (k, jsonb(v))).collect();
                keys.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
                Value::Object(keys.into_iter().collect())
            }
            Value::Array(items) => Value::Array(items.into_iter().map(jsonb).collect()),
            Value::Number(number) => {
                serde_json::from_str(&numeric(&number.to_string())).expect("numeric reads")
            }
            other => other,
        }
    }

    fn numeric(text: &str) -> String {
        let (mantissa, exp) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
        let exp: i64 = exp.parse().expect("exponent");
        let negative = mantissa.starts_with('-');
        let (int, frac) = mantissa
            .trim_start_matches('-')
            .split_once('.')
            .unwrap_or((mantissa.trim_start_matches('-'), ""));
        let scale = (frac.len() as i64 - exp).max(0) as usize;
        let mut digits = format!("{int}{frac}");
        let point = int.len() as i64 + exp;
        if point <= 0 {
            digits.insert_str(0, &"0".repeat((1 - point) as usize));
        } else if point as usize > digits.len() {
            digits.push_str(&"0".repeat(point as usize - digits.len()));
        }
        let point = digits.len() - scale;
        let int = digits[..point].trim_start_matches('0');
        let int = if int.is_empty() { "0" } else { int };
        let frac = &digits[point..];
        let zero = int == "0" && frac.bytes().all(|b| b == b'0');
        let sign = if negative && !zero { "-" } else { "" };
        if frac.is_empty() {
            format!("{sign}{int}")
        } else {
            format!("{sign}{int}.{frac}")
        }
    }

    log.into_iter()
        .map(|rec| {
            let json = jsonb(serde_json::to_value(rec).expect("record encodes"));
            serde_json::from_value(json).expect("record decodes")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::Context;
    use std::task::Poll;

    use super::*;
    use crate::journaltest::sample;
    use crate::{fold, fold_one};

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("mem journal future stayed pending"),
        }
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
