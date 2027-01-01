//! The states a run moves through, and which events each state accepts.

use EventKind as E;
use State as S;

use crate::Event;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Start,
    Compose,
    Model,
    Gate,
    Tools,
    Verify,
    Suspended,
    Closing,
    Done,
    Stopped,
    Failed,
}

impl State {
    pub const fn as_str(self) -> &'static str {
        match self {
            State::Start => "start",
            State::Compose => "compose",
            State::Model => "model",
            State::Gate => "gate",
            State::Tools => "tools",
            State::Verify => "verify",
            State::Suspended => "suspended",
            State::Closing => "closing",
            State::Done => "done",
            State::Stopped => "stopped",
            State::Failed => "failed",
        }
    }
}

/// An `Event` without its fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EventKind {
    RunStarted,
    RunClaimed,
    BeforeRunPassed,
    HistoryEdited,
    ModelStarted,
    ModelDone,
    ModelFailed,
    ModelLost,
    ToolGated,
    ToolStarted,
    ToolDone,
    ToolLost,
    ToolAwaited,
    WaitResolved,
    OutputChecked,
    RunStopping,
    RunEnded,
    ChildSpawned,
    ChildSteered,
    ChildCancelRequested,
    ChildCompleted,
    CompletionDelivered,
}

impl EventKind {
    /// The event's `kind` on the wire.
    pub const fn as_str(self) -> &'static str {
        match self {
            EventKind::RunStarted => "run_started",
            EventKind::RunClaimed => "run_claimed",
            EventKind::BeforeRunPassed => "before_run_passed",
            EventKind::HistoryEdited => "history_edited",
            EventKind::ModelStarted => "model_started",
            EventKind::ModelDone => "model_done",
            EventKind::ModelFailed => "model_failed",
            EventKind::ModelLost => "model_lost",
            EventKind::ToolGated => "tool_gated",
            EventKind::ToolStarted => "tool_started",
            EventKind::ToolDone => "tool_done",
            EventKind::ToolLost => "tool_lost",
            EventKind::ToolAwaited => "tool_awaited",
            EventKind::WaitResolved => "wait_resolved",
            EventKind::OutputChecked => "output_checked",
            EventKind::RunStopping => "run_stopping",
            EventKind::RunEnded => "run_ended",
            EventKind::ChildSpawned => "child_spawned",
            EventKind::ChildSteered => "child_steered",
            EventKind::ChildCancelRequested => "child_cancel_requested",
            EventKind::ChildCompleted => "child_completed",
            EventKind::CompletionDelivered => "completion_delivered",
        }
    }
}

impl Event {
    pub fn kind(&self) -> EventKind {
        match self {
            Event::RunStarted { .. } => EventKind::RunStarted,
            Event::RunClaimed { .. } => EventKind::RunClaimed,
            Event::BeforeRunPassed => EventKind::BeforeRunPassed,
            Event::HistoryEdited { .. } => EventKind::HistoryEdited,
            Event::ModelStarted { .. } => EventKind::ModelStarted,
            Event::ModelDone { .. } => EventKind::ModelDone,
            Event::ModelFailed { .. } => EventKind::ModelFailed,
            Event::ModelLost { .. } => EventKind::ModelLost,
            Event::ToolGated { .. } => EventKind::ToolGated,
            Event::ToolStarted { .. } => EventKind::ToolStarted,
            Event::ToolDone { .. } => EventKind::ToolDone,
            Event::ToolLost { .. } => EventKind::ToolLost,
            Event::ToolAwaited { .. } => EventKind::ToolAwaited,
            Event::WaitResolved { .. } => EventKind::WaitResolved,
            Event::OutputChecked { .. } => EventKind::OutputChecked,
            Event::RunStopping { .. } => EventKind::RunStopping,
            Event::RunEnded { .. } => EventKind::RunEnded,
            Event::ChildSpawned { .. } => EventKind::ChildSpawned,
            Event::ChildSteered { .. } => EventKind::ChildSteered,
            Event::ChildCancelRequested { .. } => EventKind::ChildCancelRequested,
            Event::ChildCompleted { .. } => EventKind::ChildCompleted,
            Event::CompletionDelivered { .. } => EventKind::CompletionDelivered,
        }
    }
}

/// Every legal transition: from a state, on an event kind, to one of these
/// states. One row per (from, kind). Terminal states have no rows.
#[rustfmt::skip]
pub const EDGES: &[(State, EventKind, &[State])] = &[
    (S::Start, E::RunStarted, &[S::Compose, S::Gate]),

    (S::Compose, E::HistoryEdited, &[S::Compose]),
    (S::Compose, E::BeforeRunPassed, &[S::Compose]),
    (S::Compose, E::ModelStarted, &[S::Model]),
    (S::Compose, E::ChildSpawned, &[S::Compose]),
    (S::Compose, E::ChildCompleted, &[S::Compose]),
    (S::Compose, E::CompletionDelivered, &[S::Compose]),
    (S::Compose, E::ChildSteered, &[S::Compose]),
    (S::Compose, E::ChildCancelRequested, &[S::Compose]),
    (S::Compose, E::RunClaimed, &[S::Compose]),
    (S::Compose, E::RunStopping, &[S::Closing]),
    (S::Compose, E::RunEnded, &[S::Done, S::Stopped, S::Failed]),

    (S::Model, E::ModelDone, &[S::Gate, S::Verify, S::Compose, S::Closing]),
    (S::Model, E::ModelFailed, &[S::Compose, S::Closing]),
    (S::Model, E::ModelLost, &[S::Compose]),
    (S::Model, E::ChildCompleted, &[S::Model]),
    (S::Model, E::ChildSteered, &[S::Model]),
    (S::Model, E::ChildCancelRequested, &[S::Model]),
    (S::Model, E::RunClaimed, &[S::Model]),
    (S::Model, E::RunStopping, &[S::Closing]),

    (S::Gate, E::ToolGated, &[S::Gate, S::Tools, S::Suspended, S::Compose, S::Closing]),
    (S::Gate, E::ChildSpawned, &[S::Gate]),
    (S::Gate, E::ChildCompleted, &[S::Gate]),
    (S::Gate, E::ChildSteered, &[S::Gate]),
    (S::Gate, E::ChildCancelRequested, &[S::Gate]),
    (S::Gate, E::RunClaimed, &[S::Gate, S::Compose]),
    (S::Gate, E::RunStopping, &[S::Closing]),
    (S::Gate, E::WaitResolved, &[S::Gate, S::Closing]),

    (S::Tools, E::ToolGated, &[S::Tools, S::Gate, S::Suspended, S::Compose, S::Closing]),
    (S::Tools, E::ToolStarted, &[S::Tools]),
    (S::Tools, E::ToolDone, &[S::Tools, S::Gate, S::Compose, S::Suspended]),
    (S::Tools, E::ToolLost, &[S::Tools, S::Gate, S::Compose, S::Suspended]),
    (S::Tools, E::ToolAwaited, &[S::Tools, S::Compose, S::Suspended]),
    (S::Tools, E::ChildSpawned, &[S::Tools]),
    (S::Tools, E::ChildCompleted, &[S::Tools]),
    (S::Tools, E::ChildSteered, &[S::Tools]),
    (S::Tools, E::ChildCancelRequested, &[S::Tools]),
    (S::Tools, E::RunClaimed, &[S::Tools, S::Gate, S::Compose]),
    (S::Tools, E::RunStopping, &[S::Closing]),

    (S::Verify, E::OutputChecked, &[S::Compose, S::Closing]),
    (S::Verify, E::ChildCompleted, &[S::Verify]),
    (S::Verify, E::ChildSteered, &[S::Verify]),
    (S::Verify, E::ChildCancelRequested, &[S::Verify]),
    (S::Verify, E::RunClaimed, &[S::Verify]),
    (S::Verify, E::RunStopping, &[S::Closing]),

    (S::Suspended, E::WaitResolved, &[S::Suspended, S::Gate, S::Tools, S::Compose, S::Closing]),
    (S::Suspended, E::ChildSpawned, &[S::Suspended]),
    (S::Suspended, E::ChildCompleted, &[S::Suspended, S::Gate, S::Tools, S::Compose]),
    (S::Suspended, E::ChildSteered, &[S::Suspended]),
    (S::Suspended, E::ChildCancelRequested, &[S::Suspended]),
    (S::Suspended, E::RunClaimed, &[S::Suspended]),
    (S::Suspended, E::RunStopping, &[S::Closing]),

    (S::Closing, E::RunEnded, &[S::Done, S::Stopped, S::Failed]),
    (S::Closing, E::ChildSpawned, &[S::Closing]),
    (S::Closing, E::ChildCompleted, &[S::Closing]),
    (S::Closing, E::ChildSteered, &[S::Closing]),
    (S::Closing, E::ChildCancelRequested, &[S::Closing]),
    (S::Closing, E::RunClaimed, &[S::Closing]),

    (S::Done, E::ChildCompleted, &[S::Done]),
    (S::Done, E::ChildSteered, &[S::Done]),
    (S::Done, E::ChildCancelRequested, &[S::Done]),
    (S::Stopped, E::ChildSpawned, &[S::Stopped]),
    (S::Stopped, E::ChildCompleted, &[S::Stopped]),
    (S::Stopped, E::ChildSteered, &[S::Stopped]),
    (S::Stopped, E::ChildCancelRequested, &[S::Stopped]),
    (S::Failed, E::ChildSpawned, &[S::Failed]),
    (S::Failed, E::ChildCompleted, &[S::Failed]),
    (S::Failed, E::ChildSteered, &[S::Failed]),
    (S::Failed, E::ChildCancelRequested, &[S::Failed]),
];

/// True when `event` may be recorded in `from`. The destination is chosen later by fold.
pub fn legal(from: State, event: &Event) -> bool {
    let kind = event.kind();
    EDGES.iter().any(|&(f, k, _)| f == from && k == kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChildKey, ChildTask, Completion, RunId, Seq, Signal, StopReason, WaitId};

    const STATES: [State; 11] = [
        S::Start,
        S::Compose,
        S::Model,
        S::Gate,
        S::Tools,
        S::Verify,
        S::Suspended,
        S::Closing,
        S::Done,
        S::Stopped,
        S::Failed,
    ];

    /// Phase 2 adds the child edges. A new kind fails to compile until it is
    /// classified here.
    fn in_table(kind: EventKind) -> bool {
        match kind {
            E::RunStarted
            | E::RunClaimed
            | E::BeforeRunPassed
            | E::HistoryEdited
            | E::ModelStarted
            | E::ModelDone
            | E::ModelFailed
            | E::ModelLost
            | E::ToolGated
            | E::ToolStarted
            | E::ToolDone
            | E::ToolLost
            | E::ToolAwaited
            | E::WaitResolved
            | E::OutputChecked
            | E::RunStopping
            | E::RunEnded
            | E::ChildSpawned
            | E::ChildSteered
            | E::ChildCancelRequested
            | E::ChildCompleted
            | E::CompletionDelivered => true,
        }
    }

    #[test]
    fn child_steer_and_cancel_are_legal_after_start() {
        let kid = RunId::new("kid");
        let completion = Completion {
            child: kid.clone(),
            end_seq: Seq::new(1),
            reason: StopReason::Completed,
            output: None,
            usage: crate::Usage::default(),
            untrusted: false,
        };
        let spawned = Event::ChildSpawned {
            child: kid.clone(),
            key: ChildKey::new("ck"),
            task: ChildTask { prompt: "p".into() },
        };
        for from in STATES {
            assert_eq!(
                legal(from, &spawned),
                !matches!(from, S::Start | S::Model | S::Verify | S::Done),
                "{}",
                from.as_str()
            );
        }
        let completed = Event::ChildCompleted { completion };
        for from in STATES {
            assert_eq!(
                legal(from, &completed),
                from != S::Start,
                "{}",
                from.as_str()
            );
        }
        for event in [
            Event::ChildSteered {
                child: kid.clone(),
                message: "m".into(),
            },
            Event::ChildCancelRequested { child: kid.clone() },
        ] {
            assert!(in_table(event.kind()), "{}", event.kind().as_str());
            for from in STATES {
                assert_eq!(
                    legal(from, &event),
                    from != S::Start,
                    "{} from {}",
                    event.kind().as_str(),
                    from.as_str()
                );
            }
        }
        let delivered = Event::CompletionDelivered {
            child: kid,
            completion: Seq::new(1),
        };
        assert!(in_table(delivered.kind()));
        for from in STATES {
            assert_eq!(
                legal(from, &delivered),
                from == S::Compose,
                "{}",
                from.as_str()
            );
        }
        for &(_, kind, _) in EDGES {
            assert!(in_table(kind), "{}", kind.as_str());
        }
    }

    #[test]
    fn legal_follows_the_table() {
        let started = Event::RunStarted {
            input: Default::default(),
            pin: crate::Pin {
                schema: 1,
                instructions: String::new(),
                model: "m".into(),
                max_turns: 1,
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
                tools: Default::default(),
                texts: Default::default(),
                stop_on_reject: false,
            },
            parent: None,
            tainted: false,
            stored: None,
        };
        let model_started = Event::ModelStarted {
            turn: 1,
            attempt: 0,
            request: crate::RequestRecord::stub("m"),
        };
        let resolved = Event::WaitResolved {
            wait: WaitId::new("w1"),
            signal: Signal::approved(None),
        };
        assert!(legal(S::Start, &started));
        assert!(!legal(S::Start, &model_started));
        for from in STATES {
            assert_eq!(
                legal(from, &resolved),
                matches!(from, S::Suspended | S::Gate),
                "{}",
                from.as_str()
            );
        }
    }
}
