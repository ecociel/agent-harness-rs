//! Derived child runs. The id is `child:{parent}:{call}`.
//!
//! `call` is the tool [`CallId`]. The same call always names the same child.
//! The id uses no clock and no randomness. Only the child's journal is written
//! here. The runner records `ChildSpawned` on the parent.
//!
//! [`unfinished_children`] returns every non-terminal run whose `RunStarted`
//! named a parent. The host supplies the run list.

use std::future::Future;

use crate::{
    CallId, ChildKey, ChildTask, Epoch, Event, HarnessError, IdemKey, Journal, Message, ParentRef,
    Pin, Role, RunId, RunInput, Seq, State, Timestamp, fold,
};

/// The child run a spawn of `call` under `parent` always reaches.
pub fn child_id(parent: &RunId, call: &CallId) -> RunId {
    RunId::new(format!("child:{parent}:{}", call.as_str()))
}

/// A durable child start and the parent event the runner must record.
#[derive(Clone, Debug, PartialEq)]
pub struct Started {
    pub child: RunId,
    pub spawned: Event,
}

/// Writes only the child's `RunStarted { parent }`.
///
/// Returns the child id after that start is durable, plus the `ChildSpawned`
/// event the caller must append on the parent. The same call again is a
/// no-op on the child journal and returns the same values.
pub async fn start_child<J: Journal>(
    journal: &J,
    parent: &RunId,
    epoch: Epoch,
    call: &CallId,
    task: &ChildTask,
    pin: &Pin,
    at: Timestamp,
) -> Result<Started, HarnessError> {
    let child = child_id(parent, call);
    let spawned = Event::ChildSpawned {
        child: child.clone(),
        key: ChildKey::new(call.as_str()),
        task: task.clone(),
    };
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
    let expected = child_log.last().map(|rec| rec.seq).unwrap_or(Seq::new(0));
    journal
        .append(
            &child,
            expected,
            epoch,
            &IdemKey::new(format!("{child}:start")),
            at,
            &[started],
        )
        .await?;
    Ok(Started { child, spawned })
}

/// Lists the children of a parent in spawn order.
pub trait LineageReader: Journal {
    fn children(
        &self,
        parent: &RunId,
    ) -> impl Future<Output = Result<Vec<RunId>, HarnessError>> + Send;
}

/// Non-terminal runs whose `RunStarted` named a parent.
///
/// The host passes every run id it can see (for example [`crate::MemJournal::run_ids`]).
/// This function does not discover runs. A Postgres journal will plug the same
/// scan into its own listing later.
pub async fn unfinished_children<J: Journal>(
    journal: &J,
    runs: &[RunId],
) -> Result<Vec<RunId>, HarnessError> {
    let mut unfinished = Vec::new();
    for run in runs {
        let log = journal.read(run, Seq::new(0)).await?;
        let state = fold(run, &log)?;
        if state.parent.is_none() {
            continue;
        }
        if matches!(
            state.state,
            State::Done | State::Stopped | State::Failed | State::Start
        ) {
            continue;
        }
        unfinished.push(run.clone());
    }
    Ok(unfinished)
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll};

    use super::*;
    use crate::{Journal, MemJournal};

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
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            tools: std::collections::BTreeMap::new(),
        }
    }

    fn record_spawned(journal: &MemJournal, parent: &RunId, expected: Seq, spawned: Event) {
        ready(journal.append(
            parent,
            expected,
            Epoch::new(1),
            &IdemKey::new(format!(
                "{parent}:spawn:{}",
                match &spawned {
                    Event::ChildSpawned { child, .. } => child.as_str(),
                    _ => panic!("expected ChildSpawned"),
                }
            )),
            Timestamp::new(2),
            &[spawned],
        ))
        .unwrap();
    }

    fn start_parent(journal: &MemJournal, parent: &RunId) {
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

    #[test]
    fn a_retried_start_reaches_the_same_child() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start_parent(&journal, &parent);
        let call = CallId::new("c1");
        let task = ChildTask {
            prompt: "look".into(),
        };
        let first = ready(start_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        let again = ready(start_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        assert_eq!(again.child, first.child);
        assert_eq!(again.spawned, first.spawned);
        assert_eq!(first.child.as_str(), "child:parent:c1");
        let child_log = ready(journal.read(&first.child, Seq::new(0))).unwrap();
        assert_eq!(child_log.len(), 1);
        assert!(matches!(
            &child_log[0].event,
            Event::RunStarted { parent: Some(p), .. } if p.run == parent
        ));
        assert!(
            ready(journal.read(&parent, Seq::new(0)))
                .unwrap()
                .iter()
                .all(|rec| !matches!(rec.event, Event::ChildSpawned { .. }))
        );
    }

    #[test]
    fn a_crash_before_the_parent_record_finishes_on_retry() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start_parent(&journal, &parent);
        let call = CallId::new("c1");
        let task = ChildTask {
            prompt: "look".into(),
        };
        let first = ready(start_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        // Crash before the runner appends ChildSpawned. Retry the start.
        let resumed = ready(start_child(
            &journal,
            &parent,
            Epoch::new(1),
            &call,
            &task,
            &pin(),
            Timestamp::new(2),
        ))
        .unwrap();
        assert_eq!(resumed.child, first.child);
        record_spawned(&journal, &parent, Seq::new(1), resumed.spawned);
        let spawned = ready(journal.read(&parent, Seq::new(0)))
            .unwrap()
            .iter()
            .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
            .count();
        assert_eq!(
            (
                spawned,
                ready(journal.read(&first.child, Seq::new(0)))
                    .unwrap()
                    .len()
            ),
            (1, 1)
        );
        assert_eq!(
            ready(LineageReader::children(&journal, &parent)).unwrap(),
            vec![first.child]
        );
    }

    #[test]
    fn two_calls_spawn_two_children_in_order() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start_parent(&journal, &parent);
        let task = ChildTask {
            prompt: "look".into(),
        };
        let mut ids = Vec::new();
        let mut expected = Seq::new(1);
        for name in ["c1", "c2"] {
            let started = ready(start_child(
                &journal,
                &parent,
                Epoch::new(1),
                &CallId::new(name),
                &task,
                &pin(),
                Timestamp::new(2),
            ))
            .unwrap();
            ids.push(started.child.clone());
            record_spawned(&journal, &parent, expected, started.spawned);
            expected = Seq::new(expected.as_u64() + 1);
        }
        assert_ne!(ids[0], ids[1]);
        assert_eq!(
            ready(LineageReader::children(&journal, &parent)).unwrap(),
            ids
        );
    }
}
