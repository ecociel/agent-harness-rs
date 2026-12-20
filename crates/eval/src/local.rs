//! The in-crate target: an agent over a `MemJournal` with a scripted model,
//! fake tools and a gate hook built from the scenario's mechanism. Every
//! future it polls is ready at once, so play needs no executor.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use super::{Observation, PlayError, Reply, Scenario, Target};
use ecociel_agent_core::tool::ToolSpec;
use ecociel_agent_core::{
    Agent, CallId, CancelToken, Clock, Effect, ErrorClass, FinishReason, Gate, HookFuture,
    HookList, Hooks, IdemKey, Input, Journal, MemJournal, ModelContext, ModelError, ModelProvider,
    Outcome, Request, Response, RunId, RunState, Seq, State, Timestamp, Tool, ToolCall, ToolError,
    ToolRegistry, Usage, Wait, WaitId, hook_ready,
};
use ecociel_agent_policies::AllowRegistered;
use ecociel_agent_redact::{Finders, Rules, Term};

pub struct Local;

impl Target for Local {
    async fn play(&self, scenario: &Scenario) -> Result<Observation, PlayError> {
        scenario.validate().map_err(PlayError::Scenario)?;
        let invalid = |err: &dyn std::fmt::Display| PlayError::Scenario(err.to_string());
        let mut tools = ToolRegistry::new();
        for fake in &scenario.tools {
            let spec = ToolSpec {
                name: fake.name.clone(),
                description: String::new(),
                parameters: None,
                risk: fake.risk,
                effect: Effect::Once,
                reveal: Default::default(),
                untrusted: fake.untrusted,
            };
            let result = fake.result.clone();
            tools
                .add(Box::new(Fake { spec, result }))
                .map_err(|err| invalid(&err))?;
        }
        let mut hooks = HookList::new();
        hooks.push("mechanism", MechanismGate(scenario.mechanism.clone()));
        hooks.push_fallback("allow_registered", AllowRegistered);
        let terms: Vec<_> = scenario
            .secrets
            .iter()
            .map(|(text, class)| Term::new(text, class))
            .collect();
        let finders = Finders::new(&terms).map_err(|err| invalid(&err))?;
        let mut agent = Agent::new(
            MemJournal::new(),
            Script(Mutex::new(scenario.replies.iter().cloned().collect())),
            Fixed,
        )
        .with_tools(tools)
        .with_hooks(hooks)
        .with_guard(Rules::with_finders(finders));
        let input = Input {
            run: RunId::new(scenario.id.as_str()),
            input: scenario.input.clone(),
            pin: scenario.pin.clone(),
        };
        let (Outcome::Done(mut state) | Outcome::Parked(mut state) | Outcome::Budget(mut state)) =
            agent.run(&input, &CancelToken::new()).await?;
        let mut signals = scenario.mechanism.signals.iter();
        while state.state == State::Suspended {
            let (Some(wait), Some(signal)) = (state.waits.first(), signals.next()) else {
                break;
            };
            let wait = wait.id().clone();
            state = agent
                .signal(&input.run, &wait, signal.clone(), &CancelToken::new())
                .await?;
        }
        let log = agent.journal().read(&input.run, Seq::new(0)).await?;
        Ok(Observation {
            run: input.run,
            log,
            state,
        })
    }
}

struct Fixed;

impl Clock for Fixed {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _until: Timestamp) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
}

/// Replies in order, then a model error so a short script fails the run.
struct Script(Mutex<VecDeque<Reply>>);

impl ModelProvider for Script {
    fn complete(
        &self,
        _ctx: &ModelContext,
        _req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let next = self.0.lock().ok().and_then(|mut q| q.pop_front());
        let fail = |class, message: &str| ModelError {
            class,
            retry_after: None,
            usage: Usage::default(),
            message: message.into(),
        };
        std::future::ready(match next {
            Some(Reply::Answer { text, calls, usage }) => Ok(Response {
                text,
                finish: if calls.is_empty() {
                    FinishReason::Stop
                } else {
                    FinishReason::ToolCalls
                },
                tool_calls: calls,
                usage,
                opaque: None,
                source: None,
            }),
            Some(Reply::Error { class }) => Err(fail(class, "scripted failure")),
            None => Err(fail(ErrorClass::Invalid, "script has no replies left")),
        })
    }
}

struct MechanismGate(super::Mechanism);

impl Hooks for MechanismGate {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if state.tainted && self.0.deny_tainted.contains(&call.name) {
            return hook_ready(Some(Gate::deny("tainted run")));
        }
        hook_ready(self.0.approve.contains(&call.name).then(|| {
            Gate::await_wait(Wait::Approval {
                id: WaitId::new(format!("approve-{}", call.id)),
                call: call.id.clone(),
            })
        }))
    }
}

struct Fake {
    spec: ToolSpec,
    result: Result<String, String>,
}

impl Tool for Fake {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _call: &'a CallId,
        _key: &'a IdemKey,
        _args: &'a serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        Box::pin(std::future::ready(
            self.result.clone().map_err(ToolError::Failed),
        ))
    }
}
