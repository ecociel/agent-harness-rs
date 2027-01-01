//! Background child runs: start, run, steer, cancel, and complete the parent.

use super::control::stop_batch;
use super::*;
use crate::fold::credited;
use crate::lineage::{reported, spawned_from};

impl<J: Journal, M: ModelProvider, C: Clock, W: Waker, G: Engine> Agent<J, M, C, W, G> {
    /// Advances a child by id. The host schedules; this reuses [`Self::run`].
    ///
    /// The child uses this agent's hooks. There is no per-child hook list,
    /// so a child cannot drop the parent's gate, recover, or other hooks.
    ///
    /// A child whose parent was stopped before it recorded the child runs
    /// nothing. It ends `Cancelled`, and the parent then records it.
    ///
    /// A panic inside the child run is caught here. The child ends `Failed`
    /// and still appends `ChildCompleted` to its parent, unless another worker
    /// has claimed the child, which is [`crate::HarnessError::Fenced`].
    pub async fn run_child(
        &mut self,
        child: &RunId,
        cancel: &CancelToken,
    ) -> Result<Outcome, crate::HarnessError> {
        let state = self.load(child).await?;
        if let Some(link) = state.parent.clone() {
            let parent = self.load(&link.run).await?;
            if let Some(state) = self.stop_orphan(&parent, child).await? {
                return Ok(Outcome::Done(state));
            }
        }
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
            let start = started(&input, None);
            let mut driven = std::pin::pin!(self.drive(child, &start, u32::MAX, cancel));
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
            Err(payload) => {
                let text = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
                let detail = text.map_or("panicked".into(), |text| format!("panicked: {text}"));
                // A drive claims at most once, so a takeover's epoch is higher.
                let claimed = Epoch::new(state.epoch.as_u64().saturating_add(1));
                let state = self.load(child).await?;
                let epoch = Some(state.epoch.min(claimed));
                let state = self
                    .end(state, epoch, None, StopReason::Failed, Some(&detail))
                    .await?;
                Ok(Outcome::Done(state))
            }
        }
    }

    /// Resolves a user wait on `child`, records `ChildSteered`, then signals.
    ///
    /// Writes nothing when `child` is not this parent's child or has no matching
    /// wait, which is [`crate::ResolveError::NoSuchWait`]. Re-delivering the same
    /// message is `Ok`, writes nothing and drives nothing, unless `child` has
    /// another user wait open, which the message then answers.
    pub async fn steer(
        &mut self,
        parent: &RunId,
        child: &RunId,
        message: &str,
        cancel: &CancelToken,
    ) -> Result<RunState, crate::ResolveError> {
        self.require_child(parent, child).await?;
        let (wait, opened, answered) = self.steer_target(child, message).await?;
        let state = self
            .record_child_fact(
                parent,
                IdemKey::new(format!(
                    "{parent}:steer:{child}:{}:{}",
                    opened.as_u64(),
                    wait.as_str()
                )),
                Event::ChildSteered {
                    child: child.clone(),
                    message: message.to_owned(),
                },
            )
            .await?;
        if !answered {
            self.signal(child, &wait, Signal::value(message, None), cancel)
                .await?;
        }
        Ok(state)
    }

    /// Records `ChildCancelRequested`, then stops a live child of `parent`
    /// as [`Self::stop`] does with `Cancelled`.
    ///
    /// A terminal or closing child returns the parent unchanged and writes nothing.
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
        self.stop(child, StopReason::Cancelled, None).await?;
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

    /// The user wait `message` answers on `child`, with the seq of the record
    /// that opened it and whether the message has already resolved it: the
    /// first open one, or the latest one this message resolved. A wait id may
    /// open again, so the seq tells its openings apart.
    async fn steer_target(
        &self,
        child: &RunId,
        message: &str,
    ) -> Result<(WaitId, Seq, bool), crate::ResolveError> {
        let signal = scrub::scrub_signal(&self.guard, Signal::value(message, None)).await?;
        let log = self.journal.read(child, Seq::new(0)).await?;
        let mut open: Vec<(WaitId, Seq)> = Vec::new();
        let mut steered = None;
        for rec in &log {
            match &rec.event {
                Event::ToolGated {
                    decision:
                        Decision::Await {
                            wait: Wait::User { id },
                        },
                    ..
                }
                | Event::ToolAwaited {
                    wait: Wait::User { id },
                    ..
                } => open.push((id.clone(), rec.seq)),
                Event::WaitResolved { wait, signal: prev } => {
                    if let Some(at) = open.iter().position(|(id, _)| id == wait) {
                        let opening = open.remove(at);
                        if prev == &signal {
                            steered = Some(opening);
                        }
                    }
                }
                _ => {}
            }
        }
        // A stop closes a run's waits without resolving them.
        let waits = fold(child, &log)?.waits;
        let answered = !waits.iter().any(|wait| matches!(wait, Wait::User { .. }));
        let target = if answered {
            steered
        } else {
            open.into_iter().next()
        };
        let (wait, opened) = target.ok_or(crate::ResolveError::NoSuchWait)?;
        Ok((wait, opened, answered))
    }

    /// A `ChildSpawned` for each child that a `start_background` call of this
    /// batch started and `state` does not name, because a worker died between
    /// the two writes.
    pub(super) async fn unnamed_children(
        &self,
        state: &RunState,
    ) -> Result<Vec<Event>, crate::HarnessError> {
        let mut spawned = Vec::new();
        for c in &state.calls {
            let ran = c.started.is_some() || c.lost;
            let child = child_id(&state.id, &c.call.id, state.turn);
            if !ran || c.call.name != START_BACKGROUND || state.children.contains_key(&child) {
                continue;
            }
            let log = self.journal.read(&child, Seq::new(0)).await?;
            spawned.extend(spawned_from(&state.id, &child, &log));
        }
        Ok(spawned)
    }

    /// Ends `child` and records it on `parent` when `parent` was stopped
    /// before it named the child, so whoever stopped the parent could not
    /// find it. Returns the ended child, or `None` when `child` is no such
    /// orphan.
    ///
    /// The child ends before the parent names it, so a child of a stopped
    /// parent that is still unnamed is one this has not finished with.
    async fn stop_orphan(
        &mut self,
        parent: &RunState,
        child: &RunId,
    ) -> Result<Option<RunState>, crate::HarnessError> {
        let stopped = matches!(
            parent.state,
            crate::State::Closing | crate::State::Stopped | crate::State::Failed
        ) && parent.stop != Some(StopReason::Completed);
        if !stopped || parent.children.contains_key(child) {
            return Ok(None);
        }
        let log = self.journal.read(child, Seq::new(0)).await?;
        let Some(spawned) = spawned_from(&parent.id, child, &log) else {
            return Ok(None);
        };
        let detail = Some("parent stopped before it recorded this child");
        let state = self
            .write_derived(fold(child, &log)?, None, |state| {
                stop_batch(state, None, StopReason::Cancelled, detail)
            })
            .await?;
        let key = IdemKey::new(format!("{}:spawn:{child}", parent.id));
        self.record_child_fact(&parent.id, key, spawned).await?;
        self.complete_parent(&state, false).await?;
        Ok(Some(state))
    }

    /// Appends `ChildCompleted` to the parent at the parent's epoch. No claim.
    /// A seq race retries the same idem key. A completion the parent already
    /// holds is not appended again, only woken again. A terminal parent is
    /// not woken.
    ///
    /// An ended child is reported at the seq of its `RunEnded`, so its end is
    /// reported once although its journal still grows when a child of its own
    /// reports to it. Usage such a late report adds does not reach the parent.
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
        let end_seq = if parked {
            state.seq
        } else {
            let log = self.journal.read(&state.id, Seq::new(0)).await?;
            log.iter()
                .find(|rec| matches!(rec.event, Event::RunEnded { .. }))
                .map_or(state.seq, |end| end.seq)
        };
        let key = IdemKey::new(format!("{parent}:child:{}:{}", state.id, end_seq.as_u64()));
        for _ in 0..32 {
            let parent_state = self.load(&parent).await?;
            let terminal = matches!(
                parent_state.state,
                crate::State::Done | crate::State::Stopped | crate::State::Failed
            );
            if let Some(known) = reported(&parent_state, &state.id, end_seq) {
                if !terminal {
                    self.waker.wake(&parent, known).await;
                }
                return Ok(());
            }
            let credited = credited(&parent_state, &state.id);
            let completion = Completion {
                child: state.id.clone(),
                end_seq,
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
                // `Idempotency` is another worker's report of this end, made
                // before or after a late usage change.
                Err(
                    crate::HarnessError::Conflict(_)
                    | crate::HarnessError::Fenced(_)
                    | crate::HarnessError::Idempotency,
                ) => continue,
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
        let key = tool_key(&state, id);
        let started = Event::ToolStarted {
            call: id.clone(),
            effect: Effect::Idempotent,
            key: key.clone(),
            untrusted: false,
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
        if fence.cancelled() {
            return Ok(state);
        }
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
            meta: None,
        };
        self.hooks.after_tool(&state, call, &mut outcome).await;
        let done = Event::ToolDone {
            call: id.clone(),
            outcome,
            untrusted: child_pin.tainted,
        };
        // The child exists, so the parent records it even once the token fires.
        let written = self
            .write_batch_step(state, Fence::new(fence.epoch), key, &[spawned, done])
            .await;
        let Err(WriteError::Conflict(parent, seq)) = written else {
            return written;
        };
        // A stop may have landed before the child existed, so it named none.
        self.stop_orphan(&parent, &child)
            .await
            .map_err(WriteError::Other)?;
        let parent = self.load(&parent.id).await.map_err(WriteError::Other)?;
        Err(WriteError::Conflict(Box::new(parent), seq))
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
            stored: None,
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
