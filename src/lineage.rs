//! Derived child runs. The id is `child:{parent}:{call}`.
//!
//! `call` is the tool [`IdemKey`]. A retried tool call reuses that key, so
//! the retry names the same child. The id uses no clock and no randomness.

use std::future::Future;

use crate::{
    ChildKey, ChildTask, Epoch, Event, HarnessError, IdemKey, Journal, Message, ParentRef, Pin,
    Role, RunId, RunInput, Seq, Timestamp,
};

/// The child run a spawn of `call` under `parent` always reaches.
pub fn child_id(parent: &RunId, call: &IdemKey) -> RunId {
    RunId::new(format!("child:{parent}:{}", call.as_str()))
}

/// Appends `ChildSpawned` on the parent, then `RunStarted` on the child.
///
/// Returns the child id only after the child start is durable. The same call
/// again writes nothing and returns the same id.
pub async fn spawn_child<J: Journal>(
    journal: &J,
    parent: &RunId,
    epoch: Epoch,
    call: &IdemKey,
    task: &ChildTask,
    pin: &Pin,
    at: Timestamp,
) -> Result<RunId, HarnessError> {
    let child = child_id(parent, call);
    let parent_log = journal.read(parent, Seq::new(0)).await?;
    if parent_log.is_empty() {
        return Err(HarnessError::Unavailable("parent has not started".into()));
    }
    let expected = parent_log.last().map(|rec| rec.seq).unwrap_or(Seq::new(0));
    let spawned = Event::ChildSpawned {
        child: child.clone(),
        key: ChildKey::new(call.as_str()),
        task: task.clone(),
    };
    journal
        .append(
            parent,
            expected,
            epoch,
            &IdemKey::new(format!("{parent}:spawn:{}", call.as_str())),
            at,
            &[spawned],
        )
        .await?;
    let started = Event::RunStarted {
        input: RunInput {
            messages: vec![Message {
                role: Role::User,
                content: task.prompt.clone(),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
            }],
        },
        pin: pin.clone(),
        parent: Some(ParentRef {
            run: parent.clone(),
        }),
    };
    let child_log = journal.read(&child, Seq::new(0)).await?;
    let child_at = child_log.last().map(|rec| rec.seq).unwrap_or(Seq::new(0));
    journal
        .append(
            &child,
            child_at,
            epoch,
            &IdemKey::new(format!("{child}:start")),
            at,
            &[started],
        )
        .await?;
    Ok(child)
}

/// Lists the children of a parent in spawn order.
pub trait LineageReader: Journal {
    fn children(
        &self,
        parent: &RunId,
    ) -> impl Future<Output = Result<Vec<RunId>, HarnessError>> + Send;
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::sync::Mutex;
    use std::task::{Context, Poll};

    use super::*;
    use crate::{Journal, MemJournal, Recorded};

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut.as_mut().poll(&mut Context::from_waker(waker)) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("lineage future stayed pending"),
        }
    }

    fn pin() -> Pin {
        Pin {
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            temperature: None,
            tools: std::collections::BTreeMap::new(),
        }
    }

    fn start(journal: &MemJournal, parent: &RunId) {
        let event = Event::RunStarted {
            input: RunInput::default(),
            pin: pin(),
            parent: None,
        };
        ready(journal.append(
            parent,
            Seq::new(0),
            Epoch::new(1),
            &IdemKey::new(format!("{parent}:start")),
            Timestamp::new(1),
            &[event],
        ))
        .unwrap();
    }

    struct Cut {
        inner: MemJournal,
        fail_second: Mutex<bool>,
        writes: Mutex<usize>,
    }

    impl Journal for Cut {
        fn append(
            &self,
            run: &RunId,
            expected: Seq,
            epoch: Epoch,
            idem: &IdemKey,
            at: Timestamp,
            events: &[Event],
        ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
            let outcome = (|| {
                let mut writes = self.writes.lock().unwrap();
                if *self.fail_second.lock().unwrap() && *writes == 1 {
                    return Err(HarnessError::Unavailable("crash".into()));
                }
                let seq = ready(self.inner.append(run, expected, epoch, idem, at, events))?;
                *writes += 1;
                Ok(seq)
            })();
            std::future::ready(outcome)
        }

        fn read(
            &self,
            run: &RunId,
            after: Seq,
        ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
            self.inner.read(run, after)
        }
    }

    #[test]
    fn a_retried_spawn_reaches_the_same_child() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start(&journal, &parent);
        let call = IdemKey::new("parent:c1");
        let task = ChildTask {
            prompt: "look".into(),
        };
        let first = ready(spawn_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        let again = ready(spawn_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        assert_eq!(again, first);
        assert_eq!(first.as_str(), "child:parent:parent:c1");
        let parent_log = ready(journal.read(&parent, Seq::new(0))).unwrap();
        let spawned = parent_log
            .iter()
            .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
            .count();
        let child_log = ready(journal.read(&first, Seq::new(0))).unwrap();
        assert_eq!(spawned, 1);
        assert_eq!(child_log.len(), 1);
        assert!(matches!(
            &child_log[0].event,
            Event::RunStarted { parent: Some(p), .. } if p.run == parent
        ));
        assert_eq!(
            ready(LineageReader::children(&journal, &parent)).unwrap(),
            vec![first]
        );
    }

    #[test]
    fn a_crash_between_the_appends_finishes_on_retry() {
        let parent = RunId::new("parent");
        let inner = MemJournal::new();
        start(&inner, &parent);
        let journal = Cut {
            inner,
            fail_second: Mutex::new(true),
            writes: Mutex::new(0),
        };
        let call = IdemKey::new("parent:c1");
        let task = ChildTask {
            prompt: "look".into(),
        };
        let err = ready(spawn_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap_err();
        assert!(matches!(err, HarnessError::Unavailable(_)));
        let child = child_id(&parent, &call);
        assert!(ready(journal.read(&child, Seq::new(0))).unwrap().is_empty());
        *journal.fail_second.lock().unwrap() = false;
        let resumed = ready(spawn_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        assert_eq!(resumed, child);
        let spawned = ready(journal.read(&parent, Seq::new(0)))
            .unwrap()
            .iter()
            .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
            .count();
        assert_eq!(
            (
                spawned,
                ready(journal.read(&child, Seq::new(0))).unwrap().len()
            ),
            (1, 1)
        );
    }

    #[test]
    fn two_calls_spawn_two_children_in_order() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start(&journal, &parent);
        let task = ChildTask {
            prompt: "look".into(),
        };
        let mut ids = Vec::new();
        for name in ["parent:c1", "parent:c2"] {
            ids.push(
                ready(spawn_child(
                    &journal,
                    &parent,
                    Epoch::new(1),
                    &IdemKey::new(name),
                    &task,
                    &pin(),
                    Timestamp::new(2),
                ))
                .unwrap(),
            );
        }
        assert_ne!(ids[0], ids[1]);
        assert_eq!(
            ready(LineageReader::children(&journal, &parent)).unwrap(),
            ids
        );
    }
}
