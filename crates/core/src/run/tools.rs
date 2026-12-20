//! Tool calls: gate, execute, and finish.

use super::*;

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    pub(super) async fn gate(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let call = find_call(&state, &id).map_err(WriteError::Other)?;
        let spec = self.tool_spec(&state, &call.name);
        let hook = self.hooks.before_tool(&state, &call, spec.as_deref()).await;
        let event = if spec.is_none() {
            match hook {
                Some(
                    event @ Event::ToolGated {
                        decision: Decision::Deny { .. } | Decision::Halt { .. },
                        ..
                    },
                ) => event,
                _ => Event::ToolGated {
                    call: id.clone(),
                    decision: Decision::Deny {
                        reason: format!("unknown tool: {}", call.name),
                    },
                    by: None,
                    tags: Vec::new(),
                },
            }
        } else {
            hook.unwrap_or_else(|| Event::ToolGated {
                call: id.clone(),
                decision: Decision::Deny {
                    reason: format!("tool not allowed: {}", call.name),
                },
                by: None,
                tags: Vec::new(),
            })
        };
        let event = allow_if_granted(&state, event);
        self.record_step(state, fence, event).await
    }

    pub(super) async fn execute(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        calls: &[CallId],
    ) -> Result<RunState, WriteError> {
        let id = required(calls).map_err(WriteError::Other)?;
        let call = find_call(&state, &id).map_err(WriteError::Other)?;
        let spec = self.tool_spec(&state, &call.name);
        let fresh = self.hooks.before_tool(&state, &call, spec.as_deref()).await;
        match gate_now(&state, &id, fresh.as_ref()) {
            GateNow::Run => {}
            GateNow::Refuse(reason) => {
                return self.reject_tool(state, fence, &call, &id, &reason).await;
            }
            GateNow::Ask | GateNow::Halt => {
                let Some(event) = fresh else {
                    return Ok(state);
                };
                return self.record_step(state, fence, event).await;
            }
        }
        if call.name == START_BACKGROUND {
            return self.execute_background(state, fence, &id, &call).await;
        }
        let effect = self
            .tools
            .get(&call.name)
            .map(|tool| tool.spec().effect)
            .ok_or_else(|| {
                WriteError::Other(crate::HarnessError::Unavailable(format!(
                    "unknown tool: {}",
                    call.name
                )))
            })?;
        if effect == Effect::Read {
            return self.execute_reads(state, fence, call, &calls[1..]).await;
        }
        self.execute_one(state, fence, id, call, effect).await
    }

    pub(super) async fn collect_read_batch(
        &self,
        state: &RunState,
        first: ToolCall,
        rest: &[CallId],
    ) -> Result<Vec<ToolCall>, WriteError> {
        let mut batch = vec![first];
        if !state.tainted
            && self
                .tools
                .get(&batch[0].name)
                .is_some_and(|tool| tool.spec().untrusted)
        {
            return Ok(batch);
        }
        for next_id in rest {
            let next_call = find_call(state, next_id).map_err(WriteError::Other)?;
            if next_call.name == START_BACKGROUND {
                break;
            }
            let Some(tool) = self.tools.get(&next_call.name) else {
                break;
            };
            let spec = tool.spec();
            if spec.effect != Effect::Read {
                break;
            }
            let fresh = self.hooks.before_tool(state, &next_call, Some(spec)).await;
            if !matches!(gate_now(state, next_id, fresh.as_ref()), GateNow::Run) {
                break;
            }
            let untrusted = spec.untrusted;
            batch.push(next_call);
            if !state.tainted && untrusted {
                break;
            }
        }
        Ok(batch)
    }

    pub(super) async fn reveal_call(&self, call: &ToolCall) -> Option<serde_json::Value> {
        let paths = self
            .tools
            .get(&call.name)
            .map(|tool| tool.spec().reveal.clone())
            .unwrap_or_default();
        self.guard.reveal(&paths, &call.arguments).await.ok()
    }

    pub(super) async fn finish_tool_call(
        &self,
        state: &RunState,
        call: ToolCall,
        mut outcome: ToolOutcome,
        allow_untrusted: bool,
    ) -> Event {
        self.hooks.after_tool(state, &call, &mut outcome).await;
        let untrusted = allow_untrusted
            && matches!(outcome, ToolOutcome::Ok { .. })
            && self
                .tools
                .get(&call.name)
                .is_some_and(|tool| tool.spec().untrusted);
        Event::ToolDone {
            call: call.id,
            outcome,
            untrusted,
        }
    }

    pub(super) async fn execute_reads(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        first: ToolCall,
        rest: &[CallId],
    ) -> Result<RunState, WriteError> {
        let batch = self.collect_read_batch(&state, first, rest).await?;
        let keys: Vec<IdemKey> = batch
            .iter()
            .map(|call| tool_key(&state.id, state.seq, &call.id))
            .collect();
        let started: Vec<Event> = batch
            .iter()
            .zip(&keys)
            .map(|(call, key)| Event::ToolStarted {
                call: call.id.clone(),
                effect: Effect::Read,
                key: key.clone(),
            })
            .collect();
        let start_key = step_key(&state.id, fence.epoch, state.seq, EventKind::ToolStarted);
        let state = self
            .write_batch_step(state, fence, start_key, &started)
            .await?;

        let mut revealed = Vec::with_capacity(batch.len());
        for call in &batch {
            revealed.push(self.reveal_call(call).await);
        }

        let mut futures = Vec::new();
        let mut indices = Vec::new();
        for (i, ((call, key), args)) in batch.iter().zip(&keys).zip(&revealed).enumerate() {
            if let Some(args) = args {
                let tool = self.tools.get(&call.name).ok_or_else(|| {
                    WriteError::Other(crate::HarnessError::Unavailable(format!(
                        "unknown tool: {}",
                        call.name
                    )))
                })?;
                futures.push(tool.execute(&call.id, key, &call.arguments, args));
                indices.push(i);
            }
        }
        let Some(joined) = fence.unless_cancelled(join_all(futures)).await else {
            return Ok(state);
        };
        let mut results: Vec<Option<Result<String, crate::ToolError>>> =
            (0..batch.len()).map(|_| None).collect();
        for (idx, result) in indices.into_iter().zip(joined) {
            results[idx] = Some(result);
        }

        let mut done = Vec::with_capacity(batch.len());
        for (call, result) in batch.into_iter().zip(results) {
            let (outcome, allow_untrusted) = match result {
                Some(Ok(content)) => (ToolOutcome::Ok { content }, true),
                Some(Err(err)) => (
                    ToolOutcome::Failed {
                        message: err.to_string(),
                    },
                    false,
                ),
                None => (
                    ToolOutcome::Failed {
                        message: "reveal failed".into(),
                    },
                    false,
                ),
            };
            done.push(
                self.finish_tool_call(&state, call, outcome, allow_untrusted)
                    .await,
            );
        }
        let done_key = step_key(&state.id, fence.epoch, state.seq, EventKind::ToolDone);
        self.write_batch_step(state, fence, done_key, &done).await
    }

    pub(super) async fn execute_one(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        id: CallId,
        call: ToolCall,
        effect: Effect,
    ) -> Result<RunState, WriteError> {
        let key = tool_key(&state.id, state.seq, &id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect,
            key: key.clone(),
        };
        let state = self.record_step(state, fence, started).await?;
        let (outcome, allow_untrusted) = match self.reveal_call(&call).await {
            Some(args) => {
                let call = self
                    .tools
                    .execute(&call.name, &id, &key, &call.arguments, &args);
                let Some(result) = fence.unless_cancelled(call).await else {
                    return Ok(state);
                };
                match result {
                    Ok(content) => (ToolOutcome::Ok { content }, true),
                    Err(err) => (
                        ToolOutcome::Failed {
                            message: err.to_string(),
                        },
                        false,
                    ),
                }
            }
            None => (
                ToolOutcome::Failed {
                    message: "reveal failed".into(),
                },
                false,
            ),
        };
        let done = self
            .finish_tool_call(&state, call, outcome, allow_untrusted)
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

    pub(super) fn tool_spec<'a>(
        &'a self,
        state: &RunState,
        name: &str,
    ) -> Option<Cow<'a, ToolSpec>> {
        if name == START_BACKGROUND {
            return background_enabled(state).then(|| Cow::Owned(background_spec()));
        }
        self.tools.get(name).map(|tool| Cow::Borrowed(tool.spec()))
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

/// The journaled `Allow` still runs when the hook abstains, allows, or repeats
/// an approval wait that fold already resolved. Anything else is a new ruling.
pub(super) fn gate_now(state: &RunState, call: &CallId, event: Option<&Event>) -> GateNow {
    let Some(Event::ToolGated { decision, .. }) = event else {
        return GateNow::Run;
    };
    match decision {
        Decision::Allow => GateNow::Run,
        Decision::Deny { reason } => GateNow::Refuse(reason.clone()),
        Decision::Halt { .. } => GateNow::Halt,
        Decision::Await { wait } => {
            if granted(state, call, wait.id()) {
                GateNow::Run
            } else {
                GateNow::Ask
            }
        }
    }
}

fn granted(state: &RunState, call: &CallId, wait: &WaitId) -> bool {
    state
        .calls
        .iter()
        .any(|c| &c.call.id == call && c.granted.as_ref() == Some(wait))
}

fn allow_if_granted(state: &RunState, event: Event) -> Event {
    match event {
        Event::ToolGated {
            call,
            decision: Decision::Await { wait },
            by,
            tags,
        } if granted(state, &call, wait.id()) => Event::ToolGated {
            call,
            decision: Decision::Allow,
            by,
            tags,
        },
        other => other,
    }
}

pub(super) fn find_call(state: &RunState, id: &CallId) -> Result<ToolCall, crate::HarnessError> {
    state
        .calls
        .iter()
        .find(|call| &call.call.id == id)
        .map(|call| call.call.clone())
        .ok_or_else(|| crate::HarnessError::Unavailable(format!("missing call {id}")))
}

pub(super) fn required(calls: &[CallId]) -> Result<CallId, crate::HarnessError> {
    calls
        .first()
        .cloned()
        .ok_or_else(|| crate::HarnessError::Unavailable("step had no call".into()))
}

pub(super) fn tool_key(run: &RunId, seq: Seq, call: &CallId) -> IdemKey {
    IdemKey::new(format!("{run}:{}:{call}", seq.as_u64()))
}

pub(super) enum GateNow {
    Run,
    Refuse(String),
    Ask,
    Halt,
}
