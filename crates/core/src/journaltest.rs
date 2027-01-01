//! Journal conformance. Phase 4 runs the same checks against Postgres.
//!
//! [`conformance`] takes a constructor so each check starts from an empty log.
//! It is `async` and awaits each journal call. The caller drives the future:
//! a Postgres test under a runtime, and the in-crate `MemJournal` test through
//! a private noop-waker helper.

use std::collections::BTreeMap;

use crate::{
    ChildKey, ChildTask, Epoch, Event, HarnessError, IdemKey, Journal, LineageReader, Pin,
    Recorded, Request, RequestRecord, RunId, RunInput, RunState, SCHEMA_VERSION, Seq, Timestamp,
    fold,
};

pub(crate) fn sample() -> Vec<Event> {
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
        max_model_losses: None,
        fallback_models: Vec::new(),
        compact_tokens: None,
        meta: Default::default(),
        response_format: None,
        tools: BTreeMap::new(),
        texts: Default::default(),
        stop_on_reject: false,
    };
    let request = Request {
        model: "m".into(),
        messages: vec![],
        tools: vec![],
        max_tokens: None,
        temperature: None,
        response_format: None,
    };
    let mut started = RunState::new(RunId::new("sample"));
    started.pin = Some(pin.clone());
    let request = RequestRecord::new(&started, &request);
    vec![
        Event::RunStarted {
            input: RunInput::default(),
            pin,
            parent: None,
            tainted: false,
            stored: None,
        },
        Event::ModelStarted {
            turn: 1,
            attempt: 0,
            request,
        },
        Event::ModelLost { turn: 1 },
    ]
}

async fn append<J: Journal>(
    j: &J,
    run: &RunId,
    expected: u64,
    epoch: u64,
    key: &str,
    at: Timestamp,
    events: &[Event],
) -> Result<Seq, HarnessError> {
    j.append(
        run,
        Seq::new(expected),
        Epoch::new(epoch),
        &IdemKey::new(key),
        at,
        events,
    )
    .await
}

fn recorded(events: &[Event], at: Timestamp) -> Vec<Recorded> {
    events
        .iter()
        .enumerate()
        .map(|(i, event)| Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(i as u64 + 1),
            at,
            event: event.clone(),
        })
        .collect()
}

/// Runs the journal checks. `make` must return an empty journal.
///
/// Callers that need an async constructor for Postgres can wrap it; this
/// suite keeps a sync factory so `MemJournal` needs no runtime.
pub async fn conformance<J: LineageReader>(make: impl Fn() -> J) {
    let events = sample();
    let (run, at) = (RunId::new("r"), Timestamp::new(5_000));
    let j = make();
    let seq = append(&j, &run, 0, 1, "a", at, &events).await.unwrap();
    assert_eq!(seq, Seq::new(events.len() as u64));
    let stale_idem = append(&j, &run, 0, 0, "a", at, &events).await;
    assert!(matches!(stale_idem, Err(HarnessError::Fenced(e)) if e == Epoch::new(1)));
    let replay = append(&j, &run, 0, 9, "a", at, &events).await.unwrap();
    assert_eq!(
        replay, seq,
        "same key and events, higher epoch still replays"
    );
    let read = async |after| j.read(&run, Seq::new(after)).await.unwrap();
    assert_eq!(read(0).await.len(), events.len());

    let clash = append(&j, &run, seq.as_u64(), 1, "a", at, &events[..1]).await;
    assert!(matches!(clash, Err(HarnessError::Idempotency)));
    let stale = append(&j, &run, seq.as_u64(), 0, "b", at, &events[..1]).await;
    assert!(matches!(stale, Err(HarnessError::Fenced(e)) if e == Epoch::new(1)));
    let conflict = append(&j, &run, 0, 1, "c", at, &events[..1]).await;
    assert!(matches!(conflict, Err(HarnessError::Conflict(s)) if s == seq));
    let empty = append(&j, &run, seq.as_u64(), 1, "empty", at, &[])
        .await
        .unwrap();
    assert_eq!(empty, seq);
    assert_eq!(
        read(0).await.len(),
        events.len(),
        "rejected and empty appends write nothing"
    );

    let later = read(1).await;
    assert!(later.windows(2).all(|w| w[0].seq < w[1].seq));
    assert!(later.iter().all(|e| e.seq > Seq::new(1)));
    assert_eq!(later.len(), events.len() - 1);

    let other = RunId::new("other");
    append(&j, &other, 0, 1, "a", at, &events[..1])
        .await
        .unwrap();
    assert_eq!(read(0).await.len(), events.len());
    assert_eq!(j.read(&other, Seq::new(0)).await.unwrap().len(), 1);

    let from_journal = fold(&run, &read(0).await).unwrap();
    let from_events = fold(&run, &recorded(&events, at)).unwrap();
    assert_eq!(from_journal, from_events);

    let parent = RunId::new("parent");
    let spawned = |child: &str| Event::ChildSpawned {
        child: RunId::new(child),
        key: ChildKey::new(child),
        task: ChildTask {
            prompt: "go".into(),
        },
    };
    append(&j, &parent, 0, 1, "spawn-a", at, &[spawned("a")])
        .await
        .unwrap();
    append(&j, &parent, 0, 1, "spawn-a", at, &[spawned("a")])
        .await
        .unwrap();
    append(&j, &parent, 1, 1, "spawn-b", at, &[spawned("b")])
        .await
        .unwrap();
    assert_eq!(
        j.children(&parent).await.unwrap(),
        vec![RunId::new("a"), RunId::new("b")]
    );
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll};

    use super::*;
    use crate::MemJournal;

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
    fn mem_journal_passes_conformance() {
        ready(conformance(MemJournal::new));
    }
}
