//! The runner reads the journal, folds it, and performs what `next` decides.
//! It claims a higher epoch, and every append uses that epoch and a key of
//! run, expected seq, and event kind. `Sleep` awaits [`Clock`]. `Park`
//! returns [`Outcome::Parked`]. Tool steps land in a later slice.

use std::future::Future;

use crate::{
    Epoch, Event, EventKind, EventSink, HookList, IdemKey, Journal, Message, ModelProvider, Pin,
    Recorded, Recovery, Request, Role, RunId, RunInput, RunState, Seq, Step, StopReason, Timestamp,
    ToolRegistry, Verdict, fold, fold_one, legal, next, observe,
};

/// Time for `Sleep`. The future is ready immediately for a test clock.
/// `Park` does not call this.
pub trait Clock: Send + Sync {
    fn now(&self) -> Timestamp;
    fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send;
}

/// What a runner needs to start or resume a run.
pub struct Input {
    pub run: RunId,
    pub input: RunInput,
    pub pin: Pin,
}

/// The run finished, `next` returned `Park`, or the step budget ran out.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Done(RunState),
    Parked(RunState),
    Budget(RunState),
}

/// Journal, model, tools, hooks, clock, and sinks for one worker.
pub struct Agent<J, M, C> {
    pub journal: J,
    pub model: M,
    pub tools: ToolRegistry,
    pub hooks: HookList,
    pub clock: C,
    pub sinks: Vec<Box<dyn EventSink>>,
}

impl<J: Journal, M: ModelProvider, C: Clock> Agent<J, M, C> {
    /// Runs until the run ends or parks.
    pub async fn run(&mut self, input: &Input) -> Result<Outcome, crate::HarnessError> {
        self.drive(input, u32::MAX).await
    }

    async fn drive(
        &mut self,
        input: &Input,
        max_steps: u32,
    ) -> Result<Outcome, crate::HarnessError> {
        let higher = self.load(&input.run).await?.epoch.as_u64();
        let epoch = Epoch::new(higher.saturating_add(1));
        for _ in 0..max_steps {
            let state = self.load(&input.run).await?;
            let claim = Event::RunClaimed { epoch };
            if state.epoch < epoch && legal(state.state, &claim) {
                self.record(state, epoch, claim).await?;
                continue;
            }
            match next(&state, self.clock.now()) {
                Step::End => return Ok(Outcome::Done(state)),
                Step::Park => return Ok(Outcome::Parked(state)),
                Step::Sleep { until } => self.clock.sleep_until(until).await,
                step => self.act(state, step, epoch, input).await?,
            }
        }
        Ok(Outcome::Budget(self.load(&input.run).await?))
    }

    async fn load(&self, run: &RunId) -> Result<RunState, crate::HarnessError> {
        fold(run, &self.journal.read(run, Seq::new(0)).await?)
    }

    async fn record(
        &mut self,
        mut state: RunState,
        epoch: Epoch,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        let expected = state.seq;
        let key = step_key(&state.id, expected, event.kind());
        self.journal
            .append(&state.id, expected, epoch, &key, self.clock.now(), &[event])
            .await?;
        let fresh = self.journal.read(&state.id, expected).await?;
        emit(&mut self.sinks, &fresh);
        for rec in fresh {
            state = fold_one(state, &rec)?;
        }
        Ok(state)
    }

    async fn act(
        &mut self,
        state: RunState,
        step: Step,
        epoch: Epoch,
        input: &Input,
    ) -> Result<(), crate::HarnessError> {
        match step {
            Step::Start => {
                let event = Event::RunStarted {
                    input: input.input.clone(),
                    pin: input.pin.clone(),
                    parent: None,
                };
                self.record(state, epoch, event).await?;
            }
            Step::Compose { model } => self.compose(state, epoch, input, &model).await?,
            Step::LoseModel => {
                let turn = state.turn;
                self.record(state, epoch, Event::ModelLost { turn }).await?;
            }
            Step::Verify { output } => {
                let event =
                    self.hooks
                        .check_output(&state, &output)
                        .unwrap_or(Event::OutputChecked {
                            verdict: Verdict::Accept,
                            hook: None,
                        });
                self.record(state, epoch, event).await?;
            }
            Step::Close => {
                let event = Event::RunEnded {
                    reason: state.stop.unwrap_or(StopReason::Completed),
                    output: answer(&state),
                };
                self.record(state, epoch, event).await?;
            }
            Step::Limit { reason } => {
                self.record(state, epoch, Event::RunStopping { reason, hook: None })
                    .await?;
            }
            Step::Gate { .. } | Step::Execute { .. } | Step::LoseTools { .. } => {
                return Err(crate::HarnessError::Unavailable(
                    "tool steps land in 11b".into(),
                ));
            }
            Step::Sleep { .. } | Step::Park | Step::End => {}
        }
        Ok(())
    }

    async fn compose(
        &mut self,
        state: RunState,
        epoch: Epoch,
        input: &Input,
        model: &str,
    ) -> Result<(), crate::HarnessError> {
        if let Some(event) = self.hooks.before_run(&state, &input.input) {
            self.record(state, epoch, event).await?;
            return Ok(());
        }
        if let Some(event) = self.hooks.context(&state, &state.history) {
            self.record(state, epoch, event).await?;
            return Ok(());
        }
        let mut request = self.request(&state, model);
        self.hooks.before_model(&state, &mut request);
        let (turn, attempt) = turn_attempt(&state);
        let started = Event::ModelStarted {
            turn,
            attempt,
            request: request.clone(),
        };
        let state = self.record(state, epoch, started).await?;
        let event = match self.model.complete(request).await {
            Ok(response) => {
                let mut reply = response.message();
                self.hooks.after_model(&state, &mut reply);
                Event::ModelDone {
                    turn,
                    reply,
                    usage: response.usage,
                }
            }
            Err(err) => self
                .hooks
                .recover(&state, &err)
                .unwrap_or(Event::ModelFailed {
                    turn,
                    class: err.class,
                    recovery: Recovery::GiveUp,
                    hook: None,
                }),
        };
        self.record(state, epoch, event).await?;
        Ok(())
    }

    fn request(&self, state: &RunState, model: &str) -> Request {
        let mut messages = Vec::new();
        if let Some(pin) = state
            .pin
            .as_ref()
            .filter(|pin| !pin.instructions.is_empty())
        {
            messages.push(message(Role::System, pin.instructions.clone()));
        }
        messages.extend(state.history.iter().cloned());
        Request {
            model: model.to_owned(),
            messages,
            tools: self.tools.specs().map(|spec| spec.model_spec()).collect(),
            max_tokens: state.pin.as_ref().and_then(|pin| pin.max_tokens),
            temperature: state.pin.as_ref().and_then(|pin| pin.temperature),
        }
    }
}

fn emit<'a>(sinks: &'a mut [Box<dyn EventSink>], recorded: &[Recorded]) {
    let mut refs: Vec<&'a mut dyn EventSink> = Vec::with_capacity(sinks.len());
    for sink in sinks {
        refs.push(sink.as_mut());
    }
    for rec in recorded {
        observe(&mut refs, rec);
    }
}

fn step_key(run: &RunId, seq: Seq, kind: EventKind) -> IdemKey {
    IdemKey::new(format!("{run}:{}:{}", seq.as_u64(), kind.as_str()))
}

fn turn_attempt(state: &RunState) -> (u32, u32) {
    if let Some(pending) = &state.pending_model {
        (pending.turn, pending.attempt.saturating_add(1))
    } else if state.retry.is_some() {
        (state.turn, 1)
    } else {
        (state.turn.saturating_add(1), 0)
    }
}

fn answer(state: &RunState) -> Option<String> {
    state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .map(|message| message.content.clone())
}

fn message(role: Role, content: String) -> Message {
    Message {
        role,
        content,
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        source: None,
        opaque: None,
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::{ErrorClass, FinishReason, MemJournal, ModelError, Response, State, Usage};

    struct Manual(Mutex<Timestamp>);

    impl Clock for Manual {
        fn now(&self) -> Timestamp {
            *self.0.lock().unwrap()
        }

        fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send {
            let mut now = self.0.lock().unwrap();
            if *now < until {
                *now = until;
            }
            std::future::ready(())
        }
    }

    struct Script(Mutex<Vec<Result<Response, ModelError>>>);

    impl ModelProvider for Script {
        fn complete(
            &self,
            req: Request,
        ) -> impl Future<Output = Result<Response, ModelError>> + Send {
            assert_eq!(req.model, "m");
            std::future::ready(self.0.lock().unwrap().remove(0))
        }
    }

    struct Retry(Duration);

    impl crate::Hooks for Retry {
        fn recover(&self, _: &RunState, _: &ModelError) -> Option<Recovery> {
            Some(Recovery::Retry { after: self.0 })
        }
    }

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("runner future stayed pending"),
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
            temperature: None,
            tools: std::collections::BTreeMap::new(),
        }
    }

    fn input(run: &str) -> Input {
        Input {
            run: RunId::new(run),
            input: RunInput {
                messages: vec![message(Role::User, "hi".into())],
            },
            pin: pin(),
        }
    }

    fn text(body: &str) -> Response {
        Response {
            text: body.into(),
            tool_calls: vec![],
            finish: FinishReason::Stop,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }
    }

    fn agent(
        replies: Vec<Result<Response, ModelError>>,
        hooks: HookList,
    ) -> Agent<MemJournal, Script, Manual> {
        Agent {
            journal: MemJournal::new(),
            model: Script(Mutex::new(replies)),
            tools: ToolRegistry::new(),
            hooks,
            clock: Manual(Mutex::new(Timestamp::new(0))),
            sinks: Vec::new(),
        }
    }

    #[test]
    fn a_text_run_claims_and_finishes() {
        let input = input("run-1");
        let mut worker = agent(vec![Ok(text("done"))], HookList::new());
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let claim = log
            .iter()
            .find_map(|rec| match &rec.event {
                Event::RunClaimed { epoch } => Some(*epoch),
                _ => None,
            })
            .expect("run was claimed");
        assert_eq!((claim, state.epoch), (Epoch::new(1), Epoch::new(1)));
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (State::Done, Some(StopReason::Completed), Some("done"))
        );
    }

    #[test]
    fn sleep_uses_the_clock_and_a_long_retry_parks() {
        let input = input("run-2");
        let mut hooks = HookList::new();
        hooks.push("retry", Retry(Duration::from_secs(1)));
        let mut worker = agent(
            vec![
                Err(ModelError {
                    class: ErrorClass::Transient,
                    retry_after: None,
                    usage: Usage::default(),
                    message: "down".into(),
                }),
                Ok(text("later")),
            ],
            hooks,
        );
        let Outcome::Done(state) = ready(worker.run(&input)).unwrap() else {
            panic!("short retry did not finish");
        };
        assert_eq!(
            (worker.clock.now(), answer(&state).as_deref()),
            (Timestamp::new(1_000), Some("later"))
        );

        let mut hooks = HookList::new();
        hooks.push("retry", Retry(Duration::from_secs(31)));
        let mut worker = agent(
            vec![
                Err(ModelError {
                    class: ErrorClass::Transient,
                    retry_after: None,
                    usage: Usage::default(),
                    message: "down".into(),
                }),
                Ok(text("later")),
            ],
            hooks,
        );
        assert!(matches!(
            ready(worker.run(&input)).unwrap(),
            Outcome::Parked(_)
        ));
        assert_eq!(
            (worker.clock.now(), worker.model.0.lock().unwrap().len()),
            (Timestamp::new(0), 1)
        );
    }
}
