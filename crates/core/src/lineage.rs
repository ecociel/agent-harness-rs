//! Derived child runs. The id is `child:{parent}:{turn}:{call}`.
//!
//! `call` is the tool [`CallId`] and `turn` is the parent turn that spawned it.
//! The same `(turn, call)` always names the same child. The id uses no clock
//! and no randomness. Only the child's journal is written here. The runner
//! records `ChildSpawned` on the parent.
//!
//! [`unfinished_children`] returns child runs that have not ended, or whose
//! end the parent has not recorded. The host supplies the run list.

use std::future::Future;

use crate::{
    CallId, ChildKey, ChildTask, Completion, Epoch, Event, HarnessError, IdemKey, Journal, Message,
    ParentRef, Pin, Recorded, Role, RunId, RunInput, RunState, Seq, State, Timestamp, fold,
};

/// Caps a spawn may ask for. Absent fields inherit the parent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChildLimits {
    pub max_turns: Option<u32>,
    pub max_repeat_calls: Option<u32>,
    pub max_model_attempts: Option<u32>,
    pub max_child_depth: Option<u32>,
    pub max_children: Option<u32>,
    pub budget_tokens: Option<u64>,
    pub fallback_models: Vec<String>,
}

/// Child pin journaled on `RunStarted`. A request can only tighten.
///
/// `spent` is the parent's folded `Usage::total` at spawn. `budget_tokens`
/// is the minimum of the request and the parent's remaining budget.
/// `None` on one side of an optional cap keeps the other side.
pub(crate) fn narrow_pin(parent: &Pin, spent: u64, request: &ChildLimits) -> Pin {
    let mut pin = parent.clone();
    if let Some(turns) = request.max_turns {
        pin.max_turns = parent.max_turns.min(turns);
    }
    pin.max_repeat_calls = tighter(parent.max_repeat_calls, request.max_repeat_calls);
    pin.max_model_attempts = tighter(parent.max_model_attempts, request.max_model_attempts);
    pin.max_child_depth = tighter(parent.max_child_depth, request.max_child_depth);
    pin.max_children = tighter(parent.max_children, request.max_children);
    pin.budget_tokens = tighter(
        remaining(parent.budget_tokens, spent),
        request.budget_tokens,
    );
    let mut fallbacks = Vec::new();
    for model in &request.fallback_models {
        let allowed = parent.model == model.as_str()
            || parent.fallback_models.iter().any(|have| have == model);
        if allowed && !fallbacks.iter().any(|have| have == model) {
            fallbacks.push(model.clone());
        }
    }
    pin.fallback_models = fallbacks;
    pin
}

fn tighter<T: Copy + Ord>(parent: Option<T>, requested: Option<T>) -> Option<T> {
    match (parent, requested) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

fn remaining(budget: Option<u64>, spent: u64) -> Option<u64> {
    budget.map(|cap| cap.saturating_sub(spent))
}

/// Pin and taint written on the child's `RunStarted`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChildPin {
    pub pin: Pin,
    pub tainted: bool,
}

/// The child run a spawn of `call` under `parent` on `turn` always reaches.
pub fn child_id(parent: &RunId, call: &CallId, turn: u32) -> RunId {
    RunId::new(format!("child:{parent}:{turn}:{}", call.as_str()))
}

/// A durable child start and the parent event the runner must record.
#[derive(Clone, Debug, PartialEq)]
pub struct Started {
    pub child: RunId,
    pub spawned: Event,
}

/// Writes only the child's `RunStarted { parent }`, and only to an empty
/// child journal.
///
/// Returns the child id after that start is durable, plus the `ChildSpawned`
/// event the caller must append on the parent. The same call again is a
/// no-op on the child journal and returns the same values, however far the
/// child has run. If the child's journal starts with any other event, this
/// returns [`HarnessError::Idempotency`].
pub async fn start_child<J: Journal>(
    journal: &J,
    parent: &RunId,
    call: &CallId,
    turn: u32,
    task: &ChildTask,
    child_pin: &ChildPin,
    at: Timestamp,
) -> Result<Started, HarnessError> {
    let child = child_id(parent, call, turn);
    let spawned = Event::ChildSpawned {
        child: child.clone(),
        key: ChildKey::new(format!("{turn}:{}", call.as_str())),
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
                failed: false,
            }],
        },
        pin: child_pin.pin.clone(),
        parent: Some(ParentRef {
            run: parent.clone(),
        }),
        tainted: child_pin.tainted,
        stored: None,
    };
    let key = IdemKey::new(format!("{child}:start"));
    let events = [started];
    for _ in 0..32 {
        if let Some(first) = journal.read(&child, Seq::new(0)).await?.first() {
            return if first.event == events[0] {
                Ok(Started { child, spawned })
            } else {
                Err(HarnessError::Idempotency)
            };
        }
        match journal
            .append(&child, Seq::new(0), Epoch::new(0), &key, at, &events)
            .await
        {
            Ok(_) => return Ok(Started { child, spawned }),
            // Another worker started the child first. Read what it wrote.
            Err(HarnessError::Conflict(_) | HarnessError::Fenced(_)) => {}
            Err(err) => return Err(err),
        }
    }
    Err(HarnessError::Unavailable(
        "child start kept losing races".into(),
    ))
}

/// The `ChildSpawned` that records `child` on `parent`, rebuilt from the
/// child's own `log`. `None` when [`start_child`] did not write that log's
/// start for `parent`, as when the child has no journal yet.
pub(crate) fn spawned_from(parent: &RunId, child: &RunId, log: &[Recorded]) -> Option<Event> {
    let Event::RunStarted {
        input,
        parent: Some(link),
        ..
    } = &log.first()?.event
    else {
        return None;
    };
    if &link.run != parent {
        return None;
    }
    let key = child.as_str().strip_prefix(&format!("child:{parent}:"))?;
    Some(Event::ChildSpawned {
        child: child.clone(),
        key: ChildKey::new(key),
        task: ChildTask {
            prompt: input.messages.first()?.content.clone(),
        },
    })
}

/// Lists the children of a parent in spawn order.
pub trait LineageReader: Journal {
    fn children(
        &self,
        parent: &RunId,
    ) -> impl Future<Output = Result<Vec<RunId>, HarnessError>> + Send;
}

/// Child runs that have not ended, and ended ones whose end the parent has
/// not recorded, as when a worker died in between. [`crate::Agent::run_child`]
/// on an ended child runs nothing and delivers that report, and on a child
/// whose parent was stopped before recording it ends the child. A child whose
/// parent has no journal is left out, because its report has nowhere to go.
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
        let Some(link) = fold(run, &log)?.parent else {
            continue;
        };
        let parent = fold(&link.run, &journal.read(&link.run, Seq::new(0)).await?)?;
        let heard = log
            .iter()
            .find(|rec| matches!(rec.event, Event::RunEnded { .. }))
            .is_some_and(|end| reported(&parent, run, end.seq).is_some());
        if parent.state != State::Start && !heard {
            unfinished.push(run.clone());
        }
    }
    Ok(unfinished)
}

/// The completion `parent` holds for `child` at `seq` of the child's journal,
/// or at a later one. An ended child's journal still grows when a child of its
/// own reports to it.
pub(crate) fn reported<'a>(
    parent: &'a RunState,
    child: &RunId,
    seq: Seq,
) -> Option<&'a Completion> {
    parent
        .undelivered
        .iter()
        .chain(&parent.delivered)
        .find(|have| &have.child == child && have.end_seq >= seq)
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
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: Default::default(),
            response_format: None,
            tools: std::collections::BTreeMap::new(),
            texts: Default::default(),
            stop_on_reject: false,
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
            tainted: false,
            stored: None,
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
            &call,
            1,
            &task,
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(2),
        ))
        .unwrap();
        let again = ready(start_child(
            &journal,
            &parent,
            &call,
            1,
            &task,
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(2),
        ))
        .unwrap();
        assert_eq!(again.child, first.child);
        assert_eq!(again.spawned, first.spawned);
        assert_eq!(first.child.as_str(), "child:parent:1:c1");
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
            &call,
            1,
            &task,
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
            Timestamp::new(2),
        ))
        .unwrap();
        // Crash before the runner appends ChildSpawned. Retry the start.
        let resumed = ready(start_child(
            &journal,
            &parent,
            &call,
            1,
            &task,
            &ChildPin {
                pin: pin(),
                tainted: false,
            },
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
                &CallId::new(name),
                1,
                &task,
                &ChildPin {
                    pin: pin(),
                    tainted: false,
                },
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

    #[test]
    fn a_request_cannot_loosen_the_parent() {
        let mut parent = pin();
        parent.max_turns = 4;
        parent.max_repeat_calls = Some(2);
        parent.max_model_attempts = None;
        parent.max_child_depth = Some(3);
        parent.max_children = None;
        parent.budget_tokens = Some(100);
        parent.model = "main".into();
        parent.fallback_models = vec!["a".into(), "b".into()];
        let child = narrow_pin(
            &parent,
            30,
            &ChildLimits {
                max_turns: Some(9),
                max_repeat_calls: None,
                max_model_attempts: Some(1),
                max_child_depth: Some(8),
                max_children: Some(2),
                budget_tokens: Some(80),
                fallback_models: vec!["b".into(), "nope".into(), "a".into(), "b".into()],
            },
        );
        assert_eq!(
            (
                child.max_turns,
                child.max_repeat_calls,
                child.max_model_attempts,
                child.max_child_depth,
                child.max_children,
                child.budget_tokens,
                child.fallback_models,
                child.model,
            ),
            (
                4,
                Some(2),
                Some(1),
                Some(3),
                Some(2),
                Some(70),
                vec!["b".into(), "a".into()],
                "main".into(),
            )
        );
        let inherited = narrow_pin(&parent, 0, &ChildLimits::default());
        assert_eq!(
            (inherited.budget_tokens, inherited.fallback_models.len()),
            (Some(100), 0)
        );
        parent.budget_tokens = None;
        let open = narrow_pin(
            &parent,
            40,
            &ChildLimits {
                budget_tokens: Some(12),
                ..ChildLimits::default()
            },
        );
        assert_eq!(open.budget_tokens, Some(12));
        parent.budget_tokens = Some(10);
        let spent = narrow_pin(
            &parent,
            10,
            &ChildLimits {
                budget_tokens: Some(5),
                ..ChildLimits::default()
            },
        );
        assert_eq!(spent.budget_tokens, Some(0));
    }

    #[test]
    fn a_crash_replay_keeps_the_journaled_pin() {
        let journal = MemJournal::new();
        let parent = RunId::new("parent");
        start_parent(&journal, &parent);
        let mut parent_pin = pin();
        parent_pin.budget_tokens = Some(40);
        let narrowed = narrow_pin(
            &parent_pin,
            15,
            &ChildLimits {
                max_turns: Some(99),
                budget_tokens: Some(1000),
                ..ChildLimits::default()
            },
        );
        let task = ChildTask {
            prompt: "look".into(),
        };
        let call = CallId::new("c1");
        let first = ready(start_child(
            &journal,
            &parent,
            &call,
            1,
            &task,
            &ChildPin {
                pin: narrowed.clone(),
                tainted: false,
            },
            Timestamp::new(2),
        ))
        .unwrap();
        let mut loose = narrowed.clone();
        loose.max_turns = 99;
        loose.budget_tokens = Some(1000);
        let clash = ready(start_child(
            &journal,
            &parent,
            &call,
            1,
            &task,
            &ChildPin {
                pin: loose,
                tainted: false,
            },
            Timestamp::new(2),
        ));
        assert!(matches!(clash, Err(HarnessError::Idempotency)));
        let log = ready(journal.read(&first.child, Seq::new(0))).unwrap();
        let folded = fold(&first.child, &log).unwrap();
        let again = fold(&first.child, &log).unwrap();
        assert_eq!(folded.pin, again.pin);
        assert_eq!(
            folded
                .pin
                .as_ref()
                .map(|pin| (pin.max_turns, pin.budget_tokens)),
            Some((4, Some(25)))
        );
        assert_eq!(log.len(), 1);
    }
}
