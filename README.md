# ecociel-agent-harness

`ecociel-agent-harness` runs an agent from a journal.

The journal is the record of the run. `fold` rebuilds `RunState` from that record. `next` chooses the next `Step` from the folded state and a `Timestamp`. `fold` and `next` do no IO. A hook reads `RunState` and returns a decision. The runner writes that decision. Replay reads the journal and does not call hooks, the model, or tools.

`MemJournal` keeps the record in memory. Implement `Journal` when the record must outlive the process. This crate does not include a database.

## Run one turn

`Agent::run` reads the journal, folds it, asks `next`, does that step, and appends the result. The same path resumes a run. The helpers that rustdoc hides are a one-reply model, a clock, the pin, and a poll function. `MemJournal` and that model are ready immediately, so one poll finishes the run. A host runtime can await `Agent::run` instead.

```rust
use ecociel_agent_harness::{
    Agent, Clock, FinishReason, HookList, Input, Journal, MemJournal, Message, ModelError,
    ModelProvider, NoCompact, NoopWaker, Outcome, Pin, Request, Response, Role, Rules, RunId,
    RunInput, Seq, Step, Timestamp, ToolRegistry, Usage, fold, next,
};

# struct Reply;
# impl ModelProvider for Reply {
#     async fn complete(&self, _req: Request) -> Result<Response, ModelError> {
#         Ok(Response {
#             text: "done".into(),
#             tool_calls: Vec::new(),
#             finish: FinishReason::Stop,
#             usage: Usage::default(),
#             opaque: None,
#             source: None,
#         })
#     }
# }
# struct Now;
# impl Clock for Now {
#     fn now(&self) -> Timestamp { Timestamp::new(0) }
#     fn sleep_until(&self, _until: Timestamp) -> impl std::future::Future<Output = ()> + Send {
#         std::future::ready(())
#     }
# }
# fn pin() -> Pin {
#     Pin {
#         schema: 1, instructions: String::new(), model: "m".into(), max_turns: 4, max_repairs: 1,
#         max_tokens: None, budget_tokens: None, temperature: None,
#         tools: std::collections::BTreeMap::new(), max_child_depth: None, max_children: None,
#         max_repeat_calls: None, max_model_attempts: None, fallback_models: Vec::new(),
#         compact_tokens: None,
#     }
# }
# fn input(run: &RunId) -> Input {
#     Input {
#         run: run.clone(),
#         input: RunInput {
#             messages: vec![Message {
#                 role: Role::User,
#                 content: "hi".into(),
#                 parts: Vec::new(),
#                 tool_calls: Vec::new(),
#                 tool_call_id: None,
#                 name: None,
#                 source: None,
#                 opaque: None,
#             }],
#         },
#         pin: pin(),
#     }
# }
# fn poll<F: std::future::Future>(fut: F) -> F::Output {
#     let mut fut = std::pin::pin!(fut);
#     let waker = std::task::Waker::noop();
#     let mut cx = std::task::Context::from_waker(&waker);
#     match fut.as_mut().poll(&mut cx) {
#         std::task::Poll::Ready(value) => value,
#         std::task::Poll::Pending => panic!("future stayed pending"),
#     }
# }
let mut agent = Agent {
    journal: MemJournal::new(),
    model: Reply,
    tools: ToolRegistry::new(),
    hooks: HookList::new(),
    clock: Now,
    waker: NoopWaker,
    sinks: Vec::new(),
    guard: Rules::new(),
    compactor: Box::new(NoCompact),
};
let run = RunId::new("demo");
let outcome = poll(agent.run(&input(&run))).unwrap();
let Outcome::Done(done) = outcome else {
    panic!("run did not finish");
};
let log = poll(agent.journal.read(&run, Seq::new(0))).unwrap();
let folded = fold(&run, &log).unwrap();
assert_eq!(folded, done);
assert!(matches!(next(&folded, Timestamp::new(0)), Step::End));
```

## Features

The default feature set is empty.

The `testing` feature exports `ScriptedProvider`. It returns a fixed list of model replies.

The `anthropic` feature exports `Anthropic`, a `ModelProvider` for the Anthropic Messages API. The host supplies HTTP through `Transport`. The feature is off by default. It depends on `base64` 0.22. The crate tests do not call the network.

## Redaction

The runner scrubs every event before append and every model request before the call. The default guard is `Rules`, which applies the built-in rules. A redaction failure stops the run.

## Crate

Minimum supported Rust is 1.88.

The license is MIT.

Design notes are in [docs/design.md](https://github.com/ecociel/agent-harness-rs/blob/main/docs/design.md).
