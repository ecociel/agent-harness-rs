//! What a run does about model and tool calls lost with their worker.

use serde_json::{Value, json};

use super::stop::{die_mid_call, held};
use super::*;

/// Kills the worker of each of its first `deaths` calls, then answers.
struct Deadly {
    deaths: usize,
    calls: AtomicUsize,
}

impl ModelProvider for Deadly {
    async fn complete(&self, _: &ModelContext, _: Request) -> Result<Response, ModelError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) < self.deaths {
            std::future::pending::<()>().await;
        }
        Ok(text("done"))
    }
}

#[test]
fn a_turn_sends_a_lost_model_call_again_only_so_often() {
    for (max, calls) in [(Some(0), 1), (Some(1), 2), (None, 4)] {
        let mut case = input("deadly");
        case.pin.max_turns = 1;
        case.pin.max_model_losses = max;
        let model = Deadly {
            deaths: usize::MAX,
            calls: AtomicUsize::new(0),
        };
        let mut worker = Agent::new(
            MemJournal::new(),
            model,
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_hooks(allow_hooks());
        for _ in 0..calls {
            die_mid_call(worker.run(&case, &CancelToken::new()));
        }
        let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
            panic!("{max:?}: the run did not end");
        };
        assert_eq!(worker.model.calls.load(Ordering::SeqCst), calls, "{max:?}");
        assert_eq!(
            (state.state, state.stop_detail),
            (
                State::Failed,
                Some(format!("model calls lost in one turn: {calls}"))
            ),
            "{max:?}"
        );
    }
}

#[test]
fn a_run_survives_as_many_lost_model_calls_as_its_pin_allows() {
    let mut case = input("deploys");
    case.pin.max_model_losses = Some(2);
    case.pin.max_model_attempts = Some(1);
    let model = Deadly {
        deaths: 2,
        calls: AtomicUsize::new(0),
    };
    let mut worker = Agent::new(
        MemJournal::new(),
        model,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hooks(allow_hooks());
    for _ in 0..2 {
        die_mid_call(worker.run(&case, &CancelToken::new()));
    }
    let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("the run did not end");
    };
    assert_eq!((state.state, state.model_losses), (State::Done, 2));
}

/// Allows a call until it was lost, then denies or proposes it.
struct Closing(Gate);

impl Hooks for Closing {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let lost = state.calls.iter().any(|c| c.call.id == call.id && c.lost);
        hook_ready(Some(if lost { self.0.clone() } else { Gate::allow() }))
    }
}

#[test]
fn a_refused_rerun_says_the_lost_run_may_have_taken_effect() {
    let said = "an earlier run of this call may have taken effect";
    let cases = [
        (
            Gate::deny("office hours are over"),
            None,
            "denied: office hours are over",
            said,
        ),
        (
            Gate::propose("ap-1"),
            None,
            "proposed for approval: ap-1",
            said,
        ),
        (
            Gate::deny("closed"),
            Some("maybe sent"),
            "denied: closed",
            "maybe sent",
        ),
    ];
    for (gate, text_of_loss, refusal, note) in cases {
        let mut case = input("refused-rerun");
        case.pin.texts.lost = text_of_loss.map(str::to_owned);
        let mut hooks = HookList::new();
        hooks.push("closing", Closing(gate));
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "stuck")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(held(Effect::Idempotent, &Arc::default()))
        .with_hooks(hooks);
        die_mid_call(worker.run(&case, &CancelToken::new()));
        let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
            panic!("{refusal}: the run did not end");
        };
        let read = |state: &RunState| {
            let reply = state.history.iter().find(|m| m.role == Role::Tool);
            reply.unwrap().content.clone()
        };
        assert_eq!(read(&state), format!("{refusal}\n{note}"));

        // The requests the run recorded rebuild with the same text.
        let log = ready(worker.journal.read(&case.run, Seq::new(0))).unwrap();
        let rebuilt = crate::requests(&case.run, &log).unwrap();
        let rebuilt: Vec<Request> = rebuilt.into_iter().map(|(_, request)| request).collect();
        assert_eq!(rebuilt, worker.model.requests());

        // A loss recorded by 0.7.0 keeps the text that version gave it.
        let old: Vec<Recorded> = log
            .iter()
            .map(|rec| {
                let mut rec = serde_json::to_value(rec).unwrap();
                if rec["kind"] == json!("tool_lost") {
                    let noted = rec.as_object_mut().unwrap().remove("noted");
                    assert_eq!(noted, Some(Value::Bool(true)));
                }
                serde_json::from_value(rec).unwrap()
            })
            .collect();
        assert_eq!(read(&fold(&case.run, &old).unwrap()), refusal);
    }
}
