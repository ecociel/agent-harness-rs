//! Background child runs: start, run, steer, cancel, and complete the parent.

use std::collections::BTreeSet;

use super::*;

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Advances a child by id. The host schedules; this reuses [`Self::run`].
    ///
    /// The child uses this agent's hooks. There is no per-child hook list,
    /// so a child cannot drop the parent's gate, recover, or other hooks.
    ///
    /// A panic inside the child run is caught here. The child ends `Failed`
    /// and still appends `ChildCompleted` to its parent.
    pub async fn run_child(
        &mut self,
        child: &RunId,
        cancel: &CancelToken,
    ) -> Result<Outcome, crate::HarnessError> {
        let state = self.load(child).await?;
        let pin = state
            .pin
            .clone()
            .ok_or_else(|| crate::HarnessError::Unavailable("child has no pin".into()))?;
        let input = Input {
            run: child.clone(),
            input: RunInput::default(),
            pin,
        };
        let outcome = {
            let mut driven = std::pin::pin!(self.drive(&input, u32::MAX, cancel));
            std::future::poll_fn(|cx| {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    driven.as_mut().poll(cx)
                })) {
                    Ok(poll) => poll.map(Ok),
                    Err(payload) => std::task::Poll::Ready(Err(payload)),
                }
            })
            .await
        };
        match outcome {
            Ok(result) => result,
            // Payload text is dropped: sinks only observe journaled Recorded
            // events, and neither RunStopping nor RunEnded has a free-text
            // field without schema churn. RunEnded.output stays None.
            Err(_) => self.fail_panicked(child).await,
        }
    }

    pub(super) async fn fail_panicked(
        &mut self,
        child: &RunId,
    ) -> Result<Outcome, crate::HarnessError> {
        let mut state = self.load(child).await?;
        let stopping = Event::RunStopping {
            reason: StopReason::Failed,
            hook: None,
            detail: None,
        };
        if legal(state.state, &stopping) {
            let epoch = state.epoch;
            state = self
                .write(
                    state,
                    epoch,
                    IdemKey::new(format!("{child}:panic-stop")),
                    stopping,
                )
                .await?;
        }
        let ended = Event::RunEnded {
            reason: state.stop.unwrap_or(StopReason::Failed),
            output: None,
            detail: state.stop_detail.clone(),
        };
        if legal(state.state, &ended) {
            let epoch = state.epoch;
            state = self
                .write(
                    state,
                    epoch,
                    IdemKey::new(format!("{child}:panic-end")),
                    ended,
                )
                .await?;
        }
        self.complete_parent(&state, false).await?;
        Ok(Outcome::Done(state))
    }

    /// Resolves a user wait on `child`, records `ChildSteered`, then signals.
    ///
    /// Writes nothing when `child` is not this parent's child or has no matching
    /// wait. Re-delivering the same signal is `Ok` and appends no second resolution.
    pub async fn steer(
        &mut self,
        parent: &RunId,
        child: &RunId,
        message: &str,
        cancel: &CancelToken,
    ) -> Result<RunState, crate::HarnessError> {
        self.require_child(parent, child).await?;
        let wait = self.steer_target(child, message).await?;
        let state = self
            .record_child_fact(
                parent,
                IdemKey::new(format!("{parent}:steer:{child}:{}", wait.as_str())),
                Event::ChildSteered {
                    child: child.clone(),
                    message: message.to_owned(),
                },
            )
            .await?;
        self.signal(child, &wait, Signal::value(message, None), cancel)
            .await?;
        Ok(state)
    }

    /// Records `ChildCancelRequested` then `RunStopping` on a live child of `parent`.
    ///
    /// A terminal child returns the parent unchanged and writes nothing.
    pub async fn cancel_child(
        &mut self,
        parent: &RunId,
        child: &RunId,
    ) -> Result<RunState, crate::HarnessError> {
        let child_state = self.require_child(parent, child).await?;
        let stopping = Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
            detail: None,
        };
        if !legal(child_state.state, &stopping) {
            return if matches!(
                child_state.state,
                crate::State::Done
                    | crate::State::Stopped
                    | crate::State::Failed
                    | crate::State::Closing
            ) {
                self.load(parent).await
            } else {
                Err(crate::HarnessError::IllegalTransition {
                    from: child_state.state,
                    event: stopping.kind().as_str(),
                })
            };
        }
        let state = self
            .record_child_fact(
                parent,
                IdemKey::new(format!("{parent}:cancel-child:{child}")),
                Event::ChildCancelRequested {
                    child: child.clone(),
                },
            )
            .await?;
        self.cancel(child).await?;
        Ok(state)
    }

    pub(super) async fn require_child(
        &self,
        parent: &RunId,
        child: &RunId,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(child).await?;
        if state
            .parent
            .as_ref()
            .is_some_and(|link| &link.run == parent)
        {
            Ok(state)
        } else {
            Err(crate::HarnessError::NotAChild)
        }
    }

    pub(super) async fn record_child_fact(
        &mut self,
        parent: &RunId,
        key: IdemKey,
        event: Event,
    ) -> Result<RunState, crate::HarnessError> {
        let state = self.load(parent).await?;
        if !legal(state.state, &event) {
            return Err(crate::HarnessError::IllegalTransition {
                from: state.state,
                event: event.kind().as_str(),
            });
        }
        let epoch = state.epoch;
        match self.write(state, epoch, key, event).await {
            Ok(state) => Ok(state),
            Err(crate::HarnessError::Idempotency) => self.load(parent).await,
            Err(err) => Err(err),
        }
    }

    pub(super) async fn steer_target(
        &self,
        child: &RunId,
        message: &str,
    ) -> Result<WaitId, crate::HarnessError> {
        let signal = scrub::scrub_signal(&self.guard, Signal::value(message, None)).await?;
        let state = self.load(child).await?;
        if let Some(id) = state.waits.iter().find_map(|wait| match wait {
            Wait::User { id } => Some(id.clone()),
            _ => None,
        }) {
            return Ok(id);
        }
        let logged = self.journal.read(child, Seq::new(0)).await?;
        let user_waits: BTreeSet<WaitId> = logged
            .iter()
            .filter_map(|rec| match &rec.event {
                Event::ToolGated {
                    decision:
                        Decision::Await {
                            wait: Wait::User { id },
                        },
                    ..
                } => Some(id.clone()),
                _ => None,
            })
            .collect();
        logged
            .iter()
            .rev()
            .find_map(|rec| match &rec.event {
                Event::WaitResolved { wait, signal: prev }
                    if prev == &signal && user_waits.contains(wait) =>
                {
                    Some(wait.clone())
                }
                _ => None,
            })
            .ok_or(crate::HarnessError::StaleSignal)
    }

    /// Appends `ChildCompleted` to the parent at the parent's epoch. No claim.
    /// A seq race retries the same idem key. A terminal parent is not woken.
    pub(super) async fn complete_parent(
        &mut self,
        state: &RunState,
        parked: bool,
    ) -> Result<(), crate::HarnessError> {
        let Some(parent) = state.parent.as_ref().map(|parent| parent.run.clone()) else {
            return Ok(());
        };
        let report = if parked {
            state
                .waits
                .iter()
                .any(|wait| matches!(wait, Wait::Approval { .. } | Wait::UnknownOutcome { .. }))
        } else {
            matches!(
                state.state,
                crate::State::Done | crate::State::Stopped | crate::State::Failed
            )
        };
        if !report {
            return Ok(());
        }
        let key = IdemKey::new(format!(
            "{parent}:child:{}:{}",
            state.id,
            state.seq.as_u64()
        ));
        for _ in 0..32 {
            let parent_state = self.load(&parent).await?;
            let credited = parent_state
                .children
                .get(&state.id)
                .map(|child| child.usage_credited)
                .unwrap_or_default();
            let completion = Completion {
                child: state.id.clone(),
                end_seq: state.seq,
                reason: state.stop.unwrap_or(StopReason::Suspended),
                output: answer(state),
                usage: state.usage.saturating_sub(&credited),
                untrusted: state.tainted,
            };
            let event = Event::ChildCompleted {
                completion: completion.clone(),
            };
            let event = scrub::scrub_event(&self.guard, &event).await?;
            if !legal(parent_state.state, &event) {
                return Err(crate::HarnessError::IllegalTransition {
                    from: parent_state.state,
                    event: "child_completed",
                });
            }
            let terminal = matches!(
                parent_state.state,
                crate::State::Done | crate::State::Stopped | crate::State::Failed
            );
            let batch = [event];
            let after = parent_state.seq;
            match self
                .journal
                .append(
                    &parent,
                    after,
                    parent_state.epoch,
                    &key,
                    self.clock.now(),
                    &batch,
                )
                .await
            {
                Ok(_) => {
                    let fresh = self.journal.read(&parent, after).await?;
                    emit(&self.sinks, &parent, &fresh).await;
                    if !terminal {
                        self.waker.wake(&parent, &completion).await;
                    }
                    return Ok(());
                }
                Err(crate::HarnessError::Conflict(_)) | Err(crate::HarnessError::Fenced(_)) => {
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        Err(crate::HarnessError::Unavailable(
            "parent completion conflict".into(),
        ))
    }

    pub(super) async fn execute_background(
        &mut self,
        state: RunState,
        fence: Fence<'_>,
        id: &CallId,
        call: &ToolCall,
    ) -> Result<RunState, WriteError> {
        let pin = state.pin.clone().ok_or_else(|| {
            WriteError::Other(crate::HarnessError::Unavailable("run has no pin".into()))
        })?;
        if !pin.tools.contains_key(START_BACKGROUND) {
            return Err(WriteError::Other(crate::HarnessError::Unavailable(
                "start_background is not pinned".into(),
            )));
        }
        let Some(mut task) = child_task(&call.arguments) else {
            return self
                .reject_tool(state, fence, call, id, "start_background requires prompt")
                .await;
        };
        if let Some(message) = self
            .child_cap(&state, &pin)
            .await
            .map_err(WriteError::Other)?
        {
            return self.reject_tool(state, fence, call, id, message).await;
        }
        task.prompt = match self.guard.text(&task.prompt).await {
            Ok(prompt) => prompt,
            Err(_) => {
                return Err(WriteError::Other(
                    self.fail_redaction(state, fence.epoch).await,
                ));
            }
        };
        let key = tool_key(&state.id, state.seq, id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect: Effect::Idempotent,
            key: key.clone(),
        };
        let child_pin = ChildPin {
            pin: narrow_pin(&pin, state.usage.total(), &child_limits(&call.arguments)),
            tainted: state.tainted,
        };
        let turn = state.turn;
        let state = self.record_step(state, fence, started).await?;
        let child_run = child_id(&state.id, id, turn);
        let after = self
            .journal
            .read(&child_run, Seq::new(0))
            .await
            .map_err(WriteError::Other)?
            .last()
            .map(|rec| rec.seq)
            .unwrap_or(Seq::new(0));
        let (Started { child, spawned }, child_pin) = match start_child(
            &self.journal,
            &state.id,
            id,
            turn,
            &task,
            &child_pin,
            self.clock.now(),
        )
        .await
        {
            Ok(started) => (started, child_pin),
            Err(crate::HarnessError::Idempotency) => self
                .reconcile_background(&state.id, &child_run, id, turn, &task)
                .await
                .map_err(WriteError::Other)?,
            Err(err) => return Err(WriteError::Other(err)),
        };
        let fresh = self
            .journal
            .read(&child, after)
            .await
            .map_err(WriteError::Other)?;
        emit(&self.sinks, &child, &fresh).await;
        let mut outcome = ToolOutcome::Ok {
            content: child.as_str().to_owned(),
        };
        self.hooks.after_tool(&state, call, &mut outcome).await;
        let done = Event::ToolDone {
            call: id.clone(),
            outcome,
            untrusted: child_pin.tainted,
        };
        self.write_batch_step(state, fence, key, &[spawned, done])
            .await
    }

    async fn reconcile_background(
        &self,
        parent: &RunId,
        child: &RunId,
        call: &CallId,
        turn: u32,
        task: &ChildTask,
    ) -> Result<(Started, ChildPin), crate::HarnessError> {
        let log = self.journal.read(child, Seq::new(0)).await?;
        let Some(rec) = log.first() else {
            return Err(crate::HarnessError::Idempotency);
        };
        let Event::RunStarted {
            input,
            pin,
            parent: Some(link),
            tainted,
        } = &rec.event
        else {
            return Err(crate::HarnessError::Idempotency);
        };
        if &link.run != parent {
            return Err(crate::HarnessError::Idempotency);
        }
        if input
            .messages
            .first()
            .is_none_or(|message| message.content != task.prompt)
        {
            return Err(crate::HarnessError::Idempotency);
        }
        Ok((
            Started {
                child: child.clone(),
                spawned: Event::ChildSpawned {
                    child: child.clone(),
                    key: ChildKey::new(format!("{turn}:{}", call.as_str())),
                    task: task.clone(),
                },
            },
            ChildPin {
                pin: pin.clone(),
                tainted: *tainted,
            },
        ))
    }

    pub(super) async fn child_cap(
        &self,
        state: &RunState,
        pin: &Pin,
    ) -> Result<Option<&'static str>, crate::HarnessError> {
        if let Some(max) = pin.max_children {
            let max = usize::try_from(max).unwrap_or(usize::MAX);
            if state.children.len() >= max {
                return Ok(Some("child fan-out cap exceeded"));
            }
        }
        if let Some(max) = pin.max_child_depth {
            let depth = ancestry(&self.journal, state).await?.saturating_add(1);
            // A ParentRef walk past 64 is treated as over any depth cap so a
            // cyclic or hostile chain cannot understate depth and slip through.
            if depth > max || depth > 64 {
                return Ok(Some("child depth cap exceeded"));
            }
        }
        Ok(None)
    }
}

/// How many `ParentRef` links sit between `state` and a root.
///
/// Stops after 65 so a cyclic chain cannot loop forever. Callers that enforce
/// a depth cap treat a value over 64 as exceeded.
pub(super) async fn ancestry<J: Journal>(
    journal: &J,
    state: &RunState,
) -> Result<u32, crate::HarnessError> {
    let mut depth = 0u32;
    let mut parent = state.parent.clone();
    while let Some(link) = parent {
        depth = depth.saturating_add(1);
        if depth > 64 {
            break;
        }
        parent = fold(&link.run, &journal.read(&link.run, Seq::new(0)).await?)?.parent;
    }
    Ok(depth)
}

pub(super) fn background_enabled(state: &RunState) -> bool {
    state
        .pin
        .as_ref()
        .is_some_and(|pin| pin.tools.contains_key(START_BACKGROUND))
}

pub(super) fn background_spec() -> ToolSpec {
    ToolSpec {
        name: START_BACKGROUND.into(),
        description: "Start a background child run.".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string" },
                "max_turns": { "type": "integer" },
                "budget_tokens": { "type": "integer" },
                "max_repeat_calls": { "type": "integer" },
                "max_model_attempts": { "type": "integer" },
                "max_child_depth": { "type": "integer" },
                "max_children": { "type": "integer" },
                "fallback_models": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["prompt"]
        })),
        risk: Risk::Write,
        effect: Effect::Idempotent,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    }
}

pub(super) fn child_task(args: &serde_json::Value) -> Option<ChildTask> {
    let prompt = args.get("prompt").and_then(|value| value.as_str())?;
    Some(ChildTask {
        prompt: prompt.to_owned(),
    })
}

pub(super) fn child_limits(args: &serde_json::Value) -> ChildLimits {
    ChildLimits {
        max_turns: u32_arg(args, "max_turns"),
        max_repeat_calls: u32_arg(args, "max_repeat_calls"),
        max_model_attempts: u32_arg(args, "max_model_attempts"),
        max_child_depth: u32_arg(args, "max_child_depth"),
        max_children: u32_arg(args, "max_children"),
        budget_tokens: args.get("budget_tokens").and_then(|value| value.as_u64()),
        fallback_models: args
            .get("fallback_models")
            .and_then(|value| value.as_array())
            .map(|list| {
                list.iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

pub(super) fn u32_arg(args: &serde_json::Value, key: &str) -> Option<u32> {
    args.get(key)
        .and_then(|value| value.as_u64())
        .and_then(|n| u32::try_from(n).ok())
}
