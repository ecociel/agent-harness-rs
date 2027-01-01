//! One model reply through `default_agent`, then folded back from the journal.
//!
//! `default_agent` wires `default_hooks` and universal `Rules` redaction in one call.
//! `Agent::run` records the turn.
//! `fold` rebuilds the identical `RunState` from the journal alone, and `next` returns `Step::End`.
//!
//! Run `cargo run --example one_turn`.

use ecociel_agent_harness::{
    CancelToken, Clock, FinishReason, Input, Journal, MemJournal, Message, ModelContext,
    ModelError, ModelProvider, Outcome, Pin, Request, Response, Role, RunId, RunInput, Seq, Step,
    Timestamp, Usage, default_agent, fold, next,
};

struct Reply;

impl ModelProvider for Reply {
    async fn complete(&self, _ctx: &ModelContext, _req: Request) -> Result<Response, ModelError> {
        Ok(Response {
            text: "done".into(),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage::default(),
            opaque: None,
            source: None,
        })
    }
}

struct Now;

impl Clock for Now {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _until: Timestamp) -> impl std::future::Future<Output = ()> + Send {
        std::future::ready(())
    }
}

fn pin() -> Pin {
    Pin {
        schema: 1,
        instructions: String::new(),
        model: "m".into(),
        max_turns: 4,
        max_repairs: 1,
        max_tokens: None,
        budget_tokens: None,
        temperature: None,
        tools: std::collections::BTreeMap::new(),
        max_child_depth: None,
        max_children: None,
        max_repeat_calls: None,
        max_model_attempts: None,
        max_model_losses: None,
        fallback_models: Vec::new(),
        compact_tokens: None,
        meta: Default::default(),
        response_format: None,
        texts: Default::default(),
        stop_on_reject: false,
    }
}

fn input(run: &RunId) -> Input {
    Input {
        run: run.clone(),
        input: RunInput {
            messages: vec![Message {
                role: Role::User,
                content: "hi".into(),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
                failed: false,
            }],
        },
        pin: pin(),
    }
}

fn poll<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("future stayed pending"),
    }
}

fn main() {
    let mut agent = default_agent(MemJournal::new(), Reply, Now);
    let run = RunId::new("demo");
    let outcome = poll(agent.run(&input(&run), &CancelToken::new())).unwrap();
    let Outcome::Done(done) = outcome else {
        panic!("run did not finish");
    };
    let log = poll(agent.journal().read(&run, Seq::new(0))).unwrap();
    let folded = fold(&run, &log).unwrap();
    println!("state {}", done.state.as_str());
    assert_eq!(folded, done);
    assert!(matches!(next(&folded, Timestamp::new(0)), Step::End));
}
