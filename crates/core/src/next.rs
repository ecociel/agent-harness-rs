//! The next step, decided from folded state and the current time. Deciding
//! does no IO and reads no clock, so the same state and time give the same step.

use crate::{CallId, CallState, Decision, EventKind, RunState, State, StopReason, Timestamp, Wait};

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Start,
    /// Call the model. `model` is the fallback override, or the pin's model.
    Compose {
        model: String,
    },
    LoseModel,
    Gate {
        calls: Vec<CallId>,
    },
    Execute {
        calls: Vec<CallId>,
    },
    LoseTools {
        calls: Vec<CallId>,
    },
    Verify {
        output: String,
    },
    Close,
    /// A retry that is not due yet. Records nothing.
    Sleep {
        until: Timestamp,
    },
    /// A run with open waits. Records nothing.
    Park,
    End,
    Limit {
        reason: StopReason,
    },
}

impl Step {
    /// The kind of event the runner records for this step. `Sleep`, `Park`, and `End` record nothing.
    pub fn records(&self) -> Option<EventKind> {
        Some(match self {
            Step::Start => EventKind::RunStarted,
            Step::Compose { .. } => EventKind::ModelStarted,
            Step::LoseModel => EventKind::ModelLost,
            Step::Gate { .. } => EventKind::ToolGated,
            Step::Execute { .. } => EventKind::ToolStarted,
            Step::LoseTools { .. } => EventKind::ToolLost,
            Step::Verify { .. } => EventKind::OutputChecked,
            Step::Close => EventKind::RunEnded,
            Step::Limit { .. } => EventKind::RunStopping,
            Step::Sleep { .. } | Step::Park | Step::End => return None,
        })
    }
}

/// Decides what the runner does next. Never panics, terminal states included.
pub fn next(s: &RunState, now: Timestamp) -> Step {
    if cancel_due(s) {
        return Step::Limit {
            reason: StopReason::Cancelled,
        };
    }
    match s.state {
        State::Start => Step::Start,
        State::Compose if s.stored.is_some() => Step::Close,
        State::Compose => compose(s, now),
        State::Model => Step::LoseModel,
        State::Gate => {
            if loop_detected(s) {
                Step::Limit {
                    reason: StopReason::LoopDetected,
                }
            } else {
                Step::Gate {
                    calls: open(s, |c| c.decision.is_none()),
                }
            }
        }
        State::Tools => match open(s, |c| c.started.is_some()) {
            lost if lost.is_empty() => {
                if loop_detected(s) {
                    Step::Limit {
                        reason: StopReason::LoopDetected,
                    }
                } else {
                    Step::Execute {
                        calls: open(s, |c| {
                            c.decision == Some(Decision::Allow) && c.started.is_none()
                        }),
                    }
                }
            }
            calls => Step::LoseTools { calls },
        },
        State::Verify => Step::Verify {
            output: s
                .history
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default(),
        },
        State::Suspended => Step::Park,
        State::Closing => Step::Close,
        State::Done | State::Stopped | State::Failed => Step::End,
    }
}

/// A journaled cancel that no longer waits for an unknown outcome.
fn cancel_due(s: &RunState) -> bool {
    s.cancelled.is_some()
        && matches!(
            s.state,
            State::Compose | State::Gate | State::Tools | State::Suspended
        )
        && !s
            .waits
            .iter()
            .any(|wait| matches!(wait, Wait::UnknownOutcome { .. }))
}

/// A retry that is not due yet, and the time it becomes due.
fn waiting(s: &RunState, now: Timestamp) -> Option<Timestamp> {
    let retry = s.retry.as_ref()?;
    let after = u64::try_from(retry.after.as_millis()).unwrap_or(u64::MAX);
    let until = Timestamp::new(retry.at.as_millis().saturating_add(after));
    (now < until).then_some(until)
}

/// The next `ModelStarted` opens a turn only when this one has finished.
/// A recorded retry, or a model call lost before it finished, continues the turn.
fn opens_turn(s: &RunState) -> bool {
    s.retry.is_none() && s.pending_model.is_none()
}

fn compose(s: &RunState, now: Timestamp) -> Step {
    if losses_spent(s) {
        return Step::Limit {
            reason: StopReason::Failed,
        };
    }
    if let Some(until) = waiting(s, now) {
        return Step::Sleep { until };
    }
    if opens_turn(s)
        && let Some(reason) = turn_limit(s)
    {
        return Step::Limit { reason };
    }
    Step::Compose {
        model: s
            .model_override
            .clone()
            .or_else(|| s.pin.as_ref().map(|p| p.model.clone()))
            .unwrap_or_default(),
    }
}

/// Lost model calls a turn sends again when the pin sets no cap.
const MODEL_LOSSES: u32 = 3;

/// True when this turn lost more model calls than the pin lets it send again.
/// Nothing else caps them: a lost call opens no turn and reports no usage.
fn losses_spent(s: &RunState) -> bool {
    let max = s.pin.as_ref().and_then(|pin| pin.max_model_losses);
    s.pending_model.is_some() && s.model_losses > max.unwrap_or(MODEL_LOSSES)
}

/// Caps that apply only when a new turn would open. The gate checks the
/// repeat cap too, but a call with unreadable arguments never reaches it.
fn turn_limit(s: &RunState) -> Option<StopReason> {
    let pin = s.pin.as_ref()?;
    if loop_detected(s) {
        return Some(StopReason::LoopDetected);
    }
    if s.turn >= pin.max_turns {
        return Some(StopReason::MaxTurns);
    }
    if pin
        .budget_tokens
        .is_some_and(|budget| s.usage.total() >= budget)
    {
        return Some(StopReason::BudgetExhausted);
    }
    None
}

/// True when the folded streak is past the pin's consecutive-call cap.
fn loop_detected(s: &RunState) -> bool {
    let Some(max) = s.pin.as_ref().and_then(|pin| pin.max_repeat_calls) else {
        return false;
    };
    s.repeat.as_ref().is_some_and(|streak| streak.count > max)
}

/// Ids of the calls with no outcome that match `keep`, in batch order.
fn open(s: &RunState, keep: impl Fn(&CallState) -> bool) -> Vec<CallId> {
    let open = s.calls.iter().filter(|c| c.outcome.is_none() && keep(c));
    open.map(|c| c.call.id.clone()).collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::fold::tests::journal;
    use crate::{EDGES, ErrorClass, Event, PendingRetry, Recovery, RunId, fold, fold_one};

    fn composed(model: &str) -> Step {
        Step::Compose {
            model: model.into(),
        }
    }

    fn records_an_edge(from: State, step: &Step) -> bool {
        match step.records() {
            Some(kind) => EDGES.iter().any(|e| (e.0, e.1) == (from, kind)),
            None => matches!(step, Step::Sleep { .. } | Step::Park | Step::End),
        }
    }

    #[test]
    fn every_prefix_steps_along_an_edge() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        for n in 0..=j.len() {
            let s = fold(&run, &j[..n]).unwrap();
            for now in [0, u64::MAX].map(Timestamp::new) {
                let step = next(&s, now);
                assert!(
                    records_an_edge(s.state, &step),
                    "{n}: {:?} {step:?}",
                    s.state
                );
            }
        }
    }

    #[test]
    fn each_state_picks_its_step() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let ids = |ids: &[&str]| ids.iter().map(|id| CallId::new(*id)).collect();
        #[rustfmt::skip]
        let want = [
            (0, Step::Start), (3, Step::LoseModel), (5, Step::Execute { calls: ids(&["c1"]) }),
            (11, Step::Verify { output: "ok".into() }), (17, Step::Gate { calls: ids(&["c3"]) }),
            (18, Step::Execute { calls: ids(&["c2", "c3"]) }), (21, Step::LoseTools { calls: ids(&["c3"]) }),
            (22, Step::Park), (25, composed("m")), (35, Step::Close), (36, Step::End),
        ];
        for (n, step) in want {
            let s = fold(&run, &j[..n]).unwrap();
            assert_eq!(next(&s, Timestamp::new(0)), step, "prefix {n}");
        }
    }

    #[test]
    fn any_pending_retry_sleeps_until_it_is_due() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let s = fold(&run, &j[..14]).unwrap();
        let (at, after) = (Timestamp::new(1_000), Duration::from_secs(60));
        assert_eq!(s.retry, Some(PendingRetry { at, after }));
        assert_eq!((s.state, s.waits.len()), (State::Compose, 0));
        let step = |ms| next(&s, Timestamp::new(ms));
        let due = Timestamp::new(61_000);
        assert_eq!(
            (step(1_000), step(60_999)),
            (Step::Sleep { until: due }, Step::Sleep { until: due })
        );
        assert_eq!(step(61_000).records(), Some(EventKind::ModelStarted));

        for secs in [1, 30, 120] {
            let recovery = Recovery::Retry {
                after: Duration::from_secs(secs),
            };
            let class = ErrorClass::Transient;
            let mut item = j[13].clone();
            item.event = Event::ModelFailed {
                turn: 1,
                class,
                recovery,
                hook: None,
                usage: crate::Usage::default(),
                message: String::new(),
            };
            let s = fold(&run, &j[..13])
                .and_then(|s| fold_one(s, &item))
                .unwrap();
            let until = Timestamp::new(at.as_millis() + secs * 1_000);
            let before = Timestamp::new(until.as_millis() - 1);
            assert_eq!(next(&s, before), Step::Sleep { until }, "{secs}s early");
            assert_eq!(next(&s, until), composed("m"), "{secs}s due");
            let after = Timestamp::new(until.as_millis() + 1);
            assert_eq!(next(&s, after), composed("m"), "{secs}s late");
        }
    }

    #[test]
    fn a_retry_on_the_last_turn_still_composes() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let folded = fold(&run, &j[..14]).unwrap();
        let turn = folded.pin.as_ref().unwrap().max_turns;
        let s = RunState { turn, ..folded };
        assert_eq!(next(&s, Timestamp::new(61_000)), composed("m"));
    }

    #[test]
    fn a_lost_model_on_the_last_turn_still_composes() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let mut model = fold(&run, &j[..3]).unwrap();
        model.turn = model.pin.as_ref().unwrap().max_turns;
        let lost = crate::Recorded {
            schema: crate::SCHEMA_VERSION,
            seq: crate::Seq::new(model.seq.as_u64() + 1),
            at: Timestamp::new(1_000),
            event: Event::ModelLost { turn: 1 },
        };
        let s = fold_one(model, &lost).unwrap();
        assert_eq!(
            (s.state, next(&s, Timestamp::new(0))),
            (State::Compose, composed("m"))
        );
    }

    #[test]
    fn a_fallback_on_the_last_turn_still_composes() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let mut model = fold(&run, &j[..3]).unwrap();
        model.turn = model.pin.as_ref().unwrap().max_turns;
        let failed = crate::Recorded {
            schema: crate::SCHEMA_VERSION,
            seq: crate::Seq::new(model.seq.as_u64() + 1),
            at: Timestamp::new(1_000),
            event: Event::ModelFailed {
                turn: 1,
                class: ErrorClass::Transient,
                recovery: Recovery::Fallback {
                    model: "other".into(),
                    at: Some(0),
                },
                hook: None,
                usage: crate::Usage::default(),
                message: String::new(),
            },
        };
        let s = fold_one(model, &failed).unwrap();
        assert_eq!(
            (s.state, next(&s, Timestamp::new(0))),
            (State::Compose, composed("other"))
        );
    }

    #[test]
    fn a_fallback_model_lasts_until_the_turn_ends() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let model = fold(&run, &j[..3]).unwrap();
        let failed = crate::Recorded {
            schema: crate::SCHEMA_VERSION,
            seq: crate::Seq::new(model.seq.as_u64() + 1),
            at: Timestamp::new(1_000),
            event: Event::ModelFailed {
                turn: 1,
                class: ErrorClass::Transient,
                recovery: Recovery::Fallback {
                    model: "backup".into(),
                    at: Some(0),
                },
                hook: None,
                usage: crate::Usage::default(),
                message: String::new(),
            },
        };
        let s = fold_one(model, &failed).unwrap();
        assert_eq!(
            (
                s.model_override.as_deref(),
                s.fallback_index,
                next(&s, Timestamp::new(0))
            ),
            (Some("backup"), Some(0), composed("backup"))
        );
        let mut again = j[2].clone();
        again.seq = crate::Seq::new(s.seq.as_u64() + 1);
        if let Event::ModelStarted { attempt, .. } = &mut again.event {
            *attempt = 1;
        }
        let s = fold_one(s, &again).unwrap();
        assert_eq!(
            (s.model_override.as_deref(), s.fallback_index),
            (Some("backup"), Some(0))
        );
        let mut done = j[3].clone();
        done.seq = crate::Seq::new(s.seq.as_u64() + 1);
        let s = fold_one(s, &done).unwrap();
        assert_eq!((s.model_override, s.fallback_index), (None, None));
    }

    #[test]
    fn terminal_states_end() {
        for state in [State::Done, State::Stopped, State::Failed] {
            let s = RunState {
                state,
                ..RunState::new(RunId::new("r1"))
            };
            assert_eq!(next(&s, Timestamp::new(0)), Step::End);
        }
    }

    #[test]
    fn the_turn_cap_stops_from_compose() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let compose = fold(&run, &j[..2]).unwrap();
        let at = |turn| {
            next(
                &RunState {
                    turn,
                    ..compose.clone()
                },
                Timestamp::new(0),
            )
        };
        let limit = Step::Limit {
            reason: StopReason::MaxTurns,
        };
        assert_eq!((at(7), at(8)), (composed("m"), limit.clone()));
        assert!(records_an_edge(State::Compose, &limit));
    }

    #[test]
    fn a_spent_budget_stops_only_when_a_new_turn_opens() {
        use crate::Usage;
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let mut compose = fold(&run, &j[..2]).unwrap();
        let pin = compose.pin.as_mut().unwrap();
        pin.budget_tokens = Some(100);
        compose.usage = Usage {
            input: 80,
            output: 30,
            ..Usage::default()
        };
        let limit = Step::Limit {
            reason: StopReason::BudgetExhausted,
        };
        assert_eq!(next(&compose, Timestamp::new(0)), limit.clone());
        assert!(records_an_edge(State::Compose, &limit));

        let retrying = RunState {
            retry: Some(PendingRetry {
                at: Timestamp::new(0),
                after: Duration::from_secs(1),
            }),
            ..compose.clone()
        };
        assert_eq!(next(&retrying, Timestamp::new(1_000)), composed("m"));

        let lost = RunState {
            pending_model: Some(crate::PendingModel {
                turn: 1,
                attempt: 0,
            }),
            ..compose
        };
        assert_eq!(next(&lost, Timestamp::new(0)), composed("m"));
    }

    #[test]
    fn a_budget_at_the_same_total_stops() {
        use crate::Usage;
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let mut compose = fold(&run, &j[..2]).unwrap();
        compose.pin.as_mut().unwrap().budget_tokens = Some(10);
        compose.usage = Usage {
            input: 7,
            output: 3,
            ..Usage::default()
        };
        assert_eq!(
            next(&compose, Timestamp::new(0)),
            Step::Limit {
                reason: StopReason::BudgetExhausted,
            }
        );
    }

    #[test]
    fn a_repeat_streak_past_the_cap_stops_before_the_tool() {
        use crate::fold::RepeatStreak;
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let mut gate = fold(&run, &j[..4]).unwrap();
        gate.pin.as_mut().unwrap().max_repeat_calls = Some(2);
        gate.repeat = Some(RepeatStreak {
            name: "grep".into(),
            arguments: serde_json::json!({}),
            count: 3,
        });
        let limit = Step::Limit {
            reason: StopReason::LoopDetected,
        };
        assert_eq!(next(&gate, Timestamp::new(0)), limit.clone());
        assert!(records_an_edge(State::Gate, &limit));

        gate.repeat.as_mut().unwrap().count = 2;
        assert_eq!(
            next(&gate, Timestamp::new(0)),
            Step::Gate {
                calls: vec![CallId::new("c1")]
            }
        );

        gate.pin.as_mut().unwrap().max_repeat_calls = None;
        gate.repeat.as_mut().unwrap().count = 99;
        assert_eq!(
            next(&gate, Timestamp::new(0)),
            Step::Gate {
                calls: vec![CallId::new("c1")]
            }
        );
    }
}
