//! Tool calls: resolve, gate, execute, and finish.

use super::*;
use crate::{CallState, Tool, ToolCtx, ToolError, ToolOutput};

/// What a call's name resolves to on this step.
enum Lookup {
    Builtin(ToolSpec),
    Tool(Arc<dyn Tool>),
    Missing,
    Failed(ToolError),
    Cancelled,
}

impl Lookup {
    fn spec(&self) -> Option<&ToolSpec> {
        match self {
            Lookup::Builtin(spec) => Some(spec),
            Lookup::Tool(tool) => Some(tool.spec()),
            Lookup::Missing | Lookup::Failed(_) | Lookup::Cancelled => None,
        }
    }
}

/// A call that is cleared to run, with its tool.
type Ready = (CallState, Arc<dyn Tool>);

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    pub(super) async fn gate(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let call = find_call(&state, &id).map_err(WriteError::Other)?.call;
        let found = match self.lookup(&state, fence, &call.name).await {
            Lookup::Failed(err) => return self.source_failed(state, fence, &err).await,
            Lookup::Cancelled => return Ok(state),
            found => found,
        };
        let hook = match &state.stored {
            Some(stored) => Some(granted_by_person(&id, stored)),
            None => self.hooks.before_tool(&state, &call, found.spec()).await,
        };
        let event = match found.spec() {
            None => unresolved(&id, &call, hook),
            Some(_) => {
                hook.unwrap_or_else(|| denied(&id, format!("tool not allowed: {}", call.name)))
            }
        };
        let event = keep_arguments(&state, allow_if_granted(&state, event));
        self.record_step(state, fence, event).await
    }

    pub(super) async fn execute(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let first = find_call(&state, &id).map_err(WriteError::Other)?;
        let found = match self.lookup(&state, fence, &first.call.name).await {
            Lookup::Failed(err) => return self.source_failed(state, fence, &err).await,
            Lookup::Cancelled => return Ok(state),
            found => found,
        };
        let fresh = match &state.stored {
            Some(stored) => Some(granted_by_person(&id, stored)),
            None => {
                self.hooks
                    .before_tool(&state, &first.call, found.spec())
                    .await
            }
        };
        if found.spec().is_none() {
            let event = unresolved(&id, &first.call, fresh);
            return self.record_step(state, fence, event).await;
        }
        match gate_now(&state, &id, fresh.as_ref()) {
            GateNow::Run => {}
            GateNow::Refuse | GateNow::Rule => {
                let event = fresh.unwrap_or_else(|| Event::ToolGated {
                    call: id.clone(),
                    decision: Decision::Deny {
                        reason: format!("tool not allowed: {}", first.call.name),
                    },
                    by: None,
                    tags: Vec::new(),
                    arguments: None,
                });
                let event = keep_arguments(&state, event);
                return self.record_step(state, fence, event).await;
            }
        }
        let tool = match found {
            Lookup::Tool(tool) => tool,
            _ => {
                return self
                    .execute_background(state, fence, &id, &first.runs())
                    .await;
            }
        };
        if tool.spec().effect == Effect::Read {
            return self
                .execute_reads(state, fence, (first, tool), &calls[1..])
                .await;
        }
        self.execute_one(state, fence, (first, tool)).await
    }

    /// The tool `name` resolves to. The builtin answers its own name, and
    /// the source answers every other name.
    async fn lookup(&self, state: &RunState, fence: Fence<'_>, name: &str) -> Lookup {
        if name == START_BACKGROUND {
            return if background_enabled(state) {
                Lookup::Builtin(background_spec())
            } else {
                Lookup::Missing
            };
        }
        match fence
            .unless_cancelled(self.tools.resolve(state, name))
            .await
        {
            None => Lookup::Cancelled,
            Some(Ok(Some(tool))) => Lookup::Tool(tool),
            Some(Ok(None)) => Lookup::Missing,
            Some(Err(err)) => Lookup::Failed(err),
        }
    }

    pub(super) async fn source_failed(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        err: &ToolError,
    ) -> Result<RunState, WriteError> {
        let event = Event::RunStopping {
            reason: StopReason::Failed,
            hook: None,
            detail: Some(format!("tool source failed: {err}")),
        };
        self.record_step(state, fence, event).await
    }

    async fn collect_read_batch(
        &self,
        state: &RunState,
        fence: Fence<'_>,
        first: Ready,
        rest: &[CallId],
    ) -> Result<Vec<Ready>, WriteError> {
        let untrusted = first.1.spec().untrusted;
        let mut batch = vec![first];
        if !state.tainted && untrusted {
            return Ok(batch);
        }
        for next_id in rest {
            let next = find_call(state, next_id).map_err(WriteError::Other)?;
            let Lookup::Tool(tool) = self.lookup(state, fence, &next.call.name).await else {
                break;
            };
            let spec = tool.spec();
            if spec.effect != Effect::Read {
                break;
            }
            let fresh = self.hooks.before_tool(state, &next.call, Some(spec)).await;
            if !matches!(gate_now(state, next_id, fresh.as_ref()), GateNow::Run) {
                break;
            }
            let untrusted = spec.untrusted;
            batch.push((next, tool));
            if !state.tainted && untrusted {
                break;
            }
        }
        Ok(batch)
    }

    async fn reveal_call(&self, call: &ToolCall, spec: &ToolSpec) -> Option<serde_json::Value> {
        self.guard.reveal(&spec.reveal, &call.arguments).await.ok()
    }

    /// The record that ends a call's run: `ToolAwaited` when the tool asked
    /// for a wait, else `ToolDone` with the outcome after `after_tool`.
    /// `result` is `None` when the arguments could not be revealed.
    async fn finish_tool_call(
        &self,
        state: &RunState,
        call: ToolCall,
        result: Option<Result<ToolOutput, ToolError>>,
        untrusted_tool: bool,
    ) -> Event {
        // Without a result the tool never ran, and the text is the runner's own.
        let untrusted = untrusted_tool && result.is_some();
        let mut outcome = match result {
            Some(Err(ToolError::Await { wait, tags })) => {
                return Event::ToolAwaited {
                    call: call.id,
                    wait,
                    tags,
                };
            }
            Some(result) => settled(result),
            None => reveal_failed(),
        };
        self.hooks.after_tool(state, &call, &mut outcome).await;
        let untrusted =
            untrusted && matches!(outcome, ToolOutcome::Ok { .. } | ToolOutcome::Failed { .. });
        Event::ToolDone {
            call: call.id,
            outcome,
            untrusted,
        }
    }

    async fn execute_reads(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        first: Ready,
        rest: &[CallId],
    ) -> Result<RunState, WriteError> {
        let batch = self.collect_read_batch(&state, fence, first, rest).await?;
        let keys: Vec<IdemKey> = batch
            .iter()
            .map(|(c, _)| tool_key(&state, &c.call.id))
            .collect();
        let started: Vec<Event> = batch
            .iter()
            .zip(&keys)
            .map(|((c, tool), key)| Event::ToolStarted {
                call: c.call.id.clone(),
                effect: Effect::Read,
                key: key.clone(),
                untrusted: tool.spec().untrusted,
            })
            .collect();
        let start_key = step_key(&state.id, fence.epoch, state.seq, EventKind::ToolStarted);
        let state = self
            .write_batch_step(state, fence, start_key, &started)
            .await?;

        let runs: Vec<ToolCall> = batch.iter().map(|(c, _)| c.runs()).collect();
        let mut revealed = Vec::with_capacity(batch.len());
        for ((_, tool), call) in batch.iter().zip(&runs) {
            revealed.push(self.reveal_call(call, tool.spec()).await);
        }

        let mut futures = Vec::new();
        let mut indices = Vec::new();
        for (i, ((((c, tool), call), key), args)) in batch
            .iter()
            .zip(&runs)
            .zip(&keys)
            .zip(&revealed)
            .enumerate()
        {
            if let Some(args) = args {
                futures.push(tool.call(ctx(&state.id, c, call, key), args));
                indices.push(i);
            }
        }
        let Some(joined) = fence.unless_cancelled(join_all(futures)).await else {
            return Ok(state);
        };
        let mut results: Vec<Option<Result<ToolOutput, ToolError>>> =
            (0..batch.len()).map(|_| None).collect();
        for (idx, result) in indices.into_iter().zip(joined) {
            results[idx] = Some(result);
        }

        let mut done = Vec::with_capacity(batch.len());
        for ((c, tool), result) in batch.into_iter().zip(results) {
            done.push(
                self.finish_tool_call(&state, c.call, result, tool.spec().untrusted)
                    .await,
            );
        }
        let done_key = step_key(&state.id, fence.epoch, state.seq, EventKind::ToolDone);
        self.write_batch_step(state, fence, done_key, &done).await
    }

    async fn execute_one(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        (c, tool): Ready,
    ) -> Result<RunState, WriteError> {
        let key = tool_key(&state, &c.call.id);
        let started = Event::ToolStarted {
            call: c.call.id.clone(),
            effect: tool.spec().effect,
            key: key.clone(),
            untrusted: tool.spec().untrusted,
        };
        let state = self.record_step(state, fence, started).await?;
        let runs = c.runs();
        let result = match self.reveal_call(&runs, tool.spec()).await {
            Some(args) => {
                let call = tool.call(ctx(&state.id, &c, &runs, &key), &args);
                let Some(result) = fence.unless_cancelled(call).await else {
                    return Ok(state);
                };
                Some(result)
            }
            None => None,
        };
        let done = self
            .finish_tool_call(&state, c.call, result, tool.spec().untrusted)
            .await;
        self.record_step(state, fence, done).await
    }

    pub(super) async fn reject_tool(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        call: &ToolCall,
        id: &CallId,
        message: &str,
    ) -> Result<RunState, WriteError> {
        let mut outcome = ToolOutcome::Failed {
            message: message.into(),
        };
        self.hooks.after_tool(&state, call, &mut outcome).await;
        self.record_step(
            state,
            fence,
            Event::ToolDone {
                call: id.clone(),
                outcome,
                untrusted: false,
            },
        )
        .await
    }
}

fn ctx<'a>(run: &'a RunId, c: &'a CallState, call: &'a ToolCall, key: &'a IdemKey) -> ToolCtx<'a> {
    ToolCtx {
        run,
        call,
        key,
        tags: &c.tags,
        resolved: &c.resolved,
    }
}

fn settled(result: Result<ToolOutput, ToolError>) -> ToolOutcome {
    match result {
        Ok(output) => output.into(),
        Err(err) => ToolOutcome::Failed {
            message: err.to_string(),
        },
    }
}

fn reveal_failed() -> ToolOutcome {
    ToolOutcome::Failed {
        message: "reveal failed".into(),
    }
}

/// The ruling on a call whose name resolves to no tool. A hook's deny or
/// halt keeps its reason. Anything else denies the call as unknown.
fn unresolved(id: &CallId, call: &ToolCall, hook: Option<Event>) -> Event {
    match hook {
        Some(
            event @ Event::ToolGated {
                decision: Decision::Deny { .. } | Decision::Halt { .. },
                ..
            },
        ) => event,
        _ => denied(id, format!("unknown tool: {}", call.name)),
    }
}

/// The ruling on a stored call: a person approved it before the run, so no
/// hook rules on it again.
fn granted_by_person(id: &CallId, stored: &StoredCall) -> Event {
    Event::ToolGated {
        call: id.clone(),
        decision: Decision::Allow,
        by: None,
        tags: stored.tags.clone(),
        arguments: None,
    }
}

fn denied(id: &CallId, reason: String) -> Event {
    Event::ToolGated {
        call: id.clone(),
        decision: Decision::Deny { reason },
        by: None,
        tags: Vec::new(),
        arguments: None,
    }
}

pub(super) async fn join_all<T: Send>(
    futures: Vec<pin::Pin<Box<dyn Future<Output = T> + Send + '_>>>,
) -> Vec<T> {
    let len = futures.len();
    let mut pending: Vec<Option<_>> = futures.into_iter().map(Some).collect();
    let mut results: Vec<Option<T>> = (0..len).map(|_| None).collect();
    let mut remaining = len;

    std::future::poll_fn(|cx| {
        loop {
            let mut progressed = false;
            for (slot, result) in pending.iter_mut().zip(results.iter_mut()) {
                if let Some(fut) = slot.as_mut()
                    && let std::task::Poll::Ready(value) = fut.as_mut().poll(cx)
                {
                    *result = Some(value);
                    *slot = None;
                    remaining -= 1;
                    progressed = true;
                }
            }
            if remaining == 0 {
                let done = results
                    .iter_mut()
                    .map(|r| r.take().expect("all joined futures completed"))
                    .collect();
                return std::task::Poll::Ready(done);
            }
            if !progressed {
                return std::task::Poll::Pending;
            }
        }
    })
    .await
}

/// The journaled `Allow` runs, with the journaled ruling's arguments, when
/// the hook allows or repeats a wait fold already granted. A hook that
/// abstains refuses. Anything else is a new ruling.
pub(super) fn gate_now(state: &RunState, call: &CallId, event: Option<&Event>) -> GateNow {
    let Some(Event::ToolGated { decision, .. }) = event else {
        return GateNow::Refuse;
    };
    match decision {
        Decision::Halt { .. } | Decision::Propose { .. } => GateNow::Rule,
        Decision::Deny { .. } => GateNow::Refuse,
        Decision::Await { wait } => {
            if granted(state, call, wait.id()) {
                GateNow::Run
            } else {
                GateNow::Rule
            }
        }
        Decision::Allow => GateNow::Run,
    }
}

fn granted(state: &RunState, call: &CallId, wait: &WaitId) -> bool {
    state
        .calls
        .iter()
        .any(|c| &c.call.id == call && c.granted(wait))
}

fn allow_if_granted(state: &RunState, event: Event) -> Event {
    match event {
        Event::ToolGated {
            call,
            decision: Decision::Await { wait },
            by,
            tags,
            arguments,
        } if granted(state, &call, wait.id()) => Event::ToolGated {
            call,
            decision: Decision::Allow,
            by,
            tags,
            arguments,
        },
        other => other,
    }
}

/// A ruling on a call whose arguments are fixed carries those arguments.
fn keep_arguments(state: &RunState, mut event: Event) -> Event {
    if let Event::ToolGated {
        call, arguments, ..
    } = &mut event
        && let Some(c) = state.calls.iter().find(|c| c.fixed && c.call.id == *call)
    {
        *arguments = c.arguments.clone();
    }
    event
}

fn find_call(state: &RunState, id: &CallId) -> Result<CallState, crate::HarnessError> {
    state
        .calls
        .iter()
        .find(|call| &call.call.id == id)
        .cloned()
        .ok_or_else(|| crate::HarnessError::Unavailable(format!("missing call {id}")))
}

pub(super) fn required(calls: &[CallId]) -> Result<CallId, crate::HarnessError> {
    calls
        .first()
        .cloned()
        .ok_or_else(|| crate::HarnessError::Unavailable("step had no call".into()))
}

/// The key `call` starts under: the one it kept from a crash, else a new one.
pub(super) fn tool_key(state: &RunState, call: &CallId) -> IdemKey {
    let lost = state.calls.iter().find(|c| &c.call.id == call);
    lost.and_then(|c| c.key.clone())
        .unwrap_or_else(|| IdemKey::new(format!("{}:{}:{call}", state.id, state.seq.as_u64())))
}

pub(super) enum GateNow {
    Run,
    Refuse,
    /// A new ruling to journal: ask, halt, or propose.
    Rule,
}
