use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::io::{self, Write};
use std::pin::Pin as BoxPin;
use std::sync::{Arc, Mutex};

use ecociel_agent_harness::tool::ToolSpec;
use ecociel_agent_harness::{
    CallId, Clock, CompactionPlan, Compactor, Completion, Decision, Delta, DeltaKind, DeltaSink,
    Engine, Epoch, Event, EventSink, FinishReason, Gate, HarnessError, HookFuture, Hooks, IdemKey,
    Journal, Message, ModelContext, ModelError, ModelObserve, Part, PartKind, Recorded, Recovery,
    Request, Resolution, Response, RevealError, RevealPaths, Role, RunId, RunInput, RunState,
    SCHEMA_VERSION, Seq, SinkFuture, State, Step, TextStream, Timestamp, Tool, ToolCall, ToolCtx,
    ToolError, ToolFuture, ToolObserve, ToolOutcome, ToolOutput, ToolSource, Usage, Verdict, Wait,
    Waker, fold_one, hook_ready, next,
};
use serde_json::Value;

use crate::ui::{
    MAX_PREVIEW_CHARS, RenderMode, format_trace_record, quote_single_line, sanitize_single_line,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceSurface {
    Journal,
    Clock,
    Engine,
    Compactor,
    Hook,
    Event,
    Model,
    Delta,
    Tool,
    ToolSource,
    Waker,
}

impl TraceSurface {
    pub const fn as_str(self) -> &'static str {
        match self {
            TraceSurface::Journal => "journal",
            TraceSurface::Clock => "clock",
            TraceSurface::Engine => "engine",
            TraceSurface::Compactor => "compactor",
            TraceSurface::Hook => "hook",
            TraceSurface::Event => "event",
            TraceSurface::Model => "model",
            TraceSurface::Delta => "delta",
            TraceSurface::Tool => "tool",
            TraceSurface::ToolSource => "tool_source",
            TraceSurface::Waker => "waker",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceTier {
    Primary,
    Standard,
    Plumbing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceFilter {
    All,
    Lifecycle,
    States,
}

impl TraceFilter {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "all" => Some(TraceFilter::All),
            "lifecycle" => Some(TraceFilter::Lifecycle),
            "states" => Some(TraceFilter::States),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            TraceFilter::All => "all",
            TraceFilter::Lifecycle => "lifecycle",
            TraceFilter::States => "states",
        }
    }

    pub const fn allows(self, tier: TraceTier) -> bool {
        match self {
            TraceFilter::All => true,
            TraceFilter::Lifecycle => !matches!(tier, TraceTier::Plumbing),
            TraceFilter::States => matches!(tier, TraceTier::Primary),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub key: &'static str,
    pub value: String,
}

impl Param {
    pub fn raw(key: &'static str, value: impl ToString) -> Self {
        Self {
            key,
            value: sanitize_single_line(&value.to_string(), MAX_PREVIEW_CHARS),
        }
    }

    pub fn quoted(key: &'static str, value: &str) -> Self {
        Self {
            key,
            value: quote_single_line(value, MAX_PREVIEW_CHARS),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceRecord {
    State {
        to: &'static str,
        prev: &'static str,
        via: &'static str,
        run: String,
        seq: u64,
        turn: u32,
        usage_in: u64,
        usage_out: u64,
        waits: usize,
        tainted: bool,
        next_step: String,
    },
    Callback {
        surface: TraceSurface,
        method: &'static str,
        tier: TraceTier,
        params: Vec<Param>,
    },
}

impl TraceRecord {
    fn tier(&self) -> TraceTier {
        match self {
            TraceRecord::State { .. } => TraceTier::Primary,
            TraceRecord::Callback { tier, .. } => *tier,
        }
    }
}

enum OutputTarget {
    StdStreams,
    #[cfg(test)]
    Buffer {
        ui: Vec<String>,
        trace: Vec<String>,
    },
}

struct TracerInner {
    ui_mode: RenderMode,
    trace_mode: RenderMode,
    filter: TraceFilter,
    output: OutputTarget,
    capture: bool,
    captured_trace: Vec<String>,
    seen_states: BTreeSet<&'static str>,
    seen_callbacks: BTreeSet<String>,
    sleeping: Option<RunState>,
}

pub struct Tracer {
    inner: Mutex<TracerInner>,
}

impl Tracer {
    pub fn to_std_streams(
        ui_mode: RenderMode,
        trace_mode: RenderMode,
        filter: TraceFilter,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(TracerInner {
                ui_mode,
                trace_mode,
                filter,
                output: OutputTarget::StdStreams,
                capture: false,
                captured_trace: Vec::new(),
                seen_states: BTreeSet::new(),
                seen_callbacks: BTreeSet::new(),
                sleeping: None,
            }),
        })
    }

    #[cfg(test)]
    pub fn to_buffer(
        ui_mode: RenderMode,
        trace_mode: RenderMode,
        filter: TraceFilter,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(TracerInner {
                ui_mode,
                trace_mode,
                filter,
                output: OutputTarget::Buffer {
                    ui: Vec::new(),
                    trace: Vec::new(),
                },
                capture: true,
                captured_trace: Vec::new(),
                seen_states: BTreeSet::new(),
                seen_callbacks: BTreeSet::new(),
                sleeping: None,
            }),
        })
    }

    pub fn ui_mode(&self) -> RenderMode {
        self.lock().ui_mode
    }

    pub fn trace_mode(&self) -> RenderMode {
        self.lock().trace_mode
    }

    pub fn filter(&self) -> TraceFilter {
        self.lock().filter
    }

    pub fn set_filter(&self, filter: TraceFilter) {
        self.lock().filter = filter;
    }

    pub fn is_capturing(&self) -> bool {
        self.lock().capture
    }

    pub fn set_capture(&self, enabled: bool) {
        let mut inner = self.lock();
        inner.capture = enabled;
        if !enabled {
            inner.captured_trace.clear();
        }
    }

    pub fn captured_trace(&self) -> Vec<String> {
        self.lock().captured_trace.clone()
    }

    #[cfg(test)]
    pub fn ui_lines(&self) -> Vec<String> {
        match &self.lock().output {
            OutputTarget::Buffer { ui, .. } => ui.clone(),
            OutputTarget::StdStreams => Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn trace_lines(&self) -> Vec<String> {
        match &self.lock().output {
            OutputTarget::Buffer { trace, .. } => trace.clone(),
            OutputTarget::StdStreams => Vec::new(),
        }
    }

    pub fn seen_states(&self) -> BTreeSet<&'static str> {
        self.lock().seen_states.clone()
    }

    pub fn seen_callbacks(&self) -> BTreeSet<String> {
        self.lock().seen_callbacks.clone()
    }

    pub fn write_ui(&self, text: &str) {
        let mut inner = self.lock();
        write_ui_target(&mut inner.output, text);
    }

    pub fn write_prompt(&self, prompt: &str) {
        let mut inner = self.lock();
        write_prompt_target(&mut inner.output, prompt);
    }

    pub fn emit(&self, record: TraceRecord) {
        let mut inner = self.lock();
        if !inner.filter.allows(record.tier()) {
            return;
        }
        match &record {
            TraceRecord::State { to, .. } => {
                inner.seen_states.insert(*to);
            }
            TraceRecord::Callback {
                surface, method, ..
            } => {
                inner
                    .seen_callbacks
                    .insert(format!("{}.{method}", surface.as_str()));
            }
        }
        let line = format_trace_record(inner.trace_mode, &record);
        debug_assert!(!line.contains('\n') && !line.contains('\r'));
        if inner.capture {
            inner.captured_trace.push(line.clone());
        }
        write_trace_target(&mut inner.output, &line);
    }

    pub fn emit_state(
        &self,
        prev: Option<State>,
        via: &'static str,
        state: &RunState,
        step: &Step,
    ) {
        self.emit(TraceRecord::State {
            to: format_state(state.state),
            prev: prev.map_or("-", format_state),
            via,
            run: sanitize_single_line(state.id.as_str(), 48),
            seq: state.seq.as_u64(),
            turn: state.turn,
            usage_in: state.usage.input,
            usage_out: state.usage.output,
            waits: state.waits.len(),
            tainted: state.tainted,
            next_step: format_step(step),
        });
    }

    pub fn emit_callback(
        &self,
        surface: TraceSurface,
        method: &'static str,
        tier: TraceTier,
        params: Vec<Param>,
    ) {
        self.emit(TraceRecord::Callback {
            surface,
            method,
            tier,
            params,
        });
    }

    fn set_sleeping(&self, state: Option<RunState>) {
        self.lock().sleeping = state;
    }

    fn clear_sleeping_for(&self, run: &RunId) {
        let mut inner = self.lock();
        if inner.sleeping.as_ref().is_some_and(|s| &s.id == run) {
            inner.sleeping = None;
        }
    }

    fn take_sleeping(&self) -> Option<RunState> {
        self.lock().sleeping.take()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, TracerInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }
}

fn write_ui_target(target: &mut OutputTarget, text: &str) {
    match target {
        OutputTarget::StdStreams => {
            let mut stdout = io::stdout().lock();
            let _ = writeln!(stdout, "{text}");
            let _ = stdout.flush();
        }
        #[cfg(test)]
        OutputTarget::Buffer { ui, .. } => {
            ui.push(text.to_owned());
        }
    }
}

fn write_prompt_target(target: &mut OutputTarget, prompt: &str) {
    match target {
        OutputTarget::StdStreams => {
            let mut stdout = io::stdout().lock();
            let _ = write!(stdout, "{prompt}");
            let _ = stdout.flush();
        }
        #[cfg(test)]
        OutputTarget::Buffer { ui, .. } => {
            ui.push(prompt.to_owned());
        }
    }
}

fn write_trace_target(target: &mut OutputTarget, text: &str) {
    match target {
        OutputTarget::StdStreams => {
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "{text}");
            let _ = stderr.flush();
        }
        #[cfg(test)]
        OutputTarget::Buffer { trace, .. } => {
            trace.push(text.to_owned());
        }
    }
}

#[derive(Clone)]
pub struct HarnessTracer(pub Arc<Tracer>);

impl EventSink for HarnessTracer {
    fn emit<'a>(&'a self, run: &'a RunId, recorded: &'a Recorded) -> SinkFuture<'a> {
        let mut params = vec![
            Param::raw("run", run),
            Param::raw("seq", recorded.seq),
            Param::raw("at", recorded.at.as_millis()),
            Param::raw("kind", recorded.event.kind().as_str()),
        ];
        params.extend(format_event_params(&recorded.event));
        self.0
            .emit_callback(TraceSurface::Event, "emit", TraceTier::Standard, params);
        Box::pin(std::future::ready(Ok(())))
    }
}

impl DeltaSink for HarnessTracer {
    fn delta(&self, delta: Delta) {
        if let DeltaKind::Text(text) = delta.kind {
            self.0.emit_callback(
                TraceSurface::Delta,
                "text",
                TraceTier::Standard,
                vec![
                    Param::raw("run", &delta.run),
                    Param::raw("turn", delta.turn),
                    Param::raw("attempt", delta.attempt),
                    Param::quoted("text", &text),
                ],
            );
        }
    }
}

impl Hooks for HarnessTracer {
    fn before_run<'a>(
        &'a self,
        state: &'a RunState,
        input: &'a RunInput,
    ) -> HookFuture<'a, Option<ecociel_agent_harness::StopReason>> {
        self.0.emit_callback(
            TraceSurface::Hook,
            "before_run",
            TraceTier::Standard,
            vec![
                Param::raw("run", &state.id),
                Param::raw("state", format_state(state.state)),
                Param::raw("input_messages", input.messages.len()),
            ],
        );
        hook_ready(None)
    }

    fn context<'a>(
        &'a self,
        state: &'a RunState,
        history: &'a [Message],
    ) -> HookFuture<'a, Option<ecociel_agent_harness::HistoryEdit>> {
        self.0.emit_callback(
            TraceSurface::Hook,
            "context",
            TraceTier::Standard,
            vec![
                Param::raw("run", &state.id),
                Param::raw("turn", state.turn),
                Param::raw("history", history.len()),
            ],
        );
        hook_ready(None)
    }

    fn before_model<'a>(
        &'a self,
        state: &'a RunState,
        request: &'a mut Request,
    ) -> HookFuture<'a, ()> {
        let mut params = vec![
            Param::raw("run", &state.id),
            Param::raw("turn", state.turn),
            Param::raw("model", &request.model),
            Param::raw("messages", request.messages.len()),
            Param::raw("tools", request.tools.len()),
        ];
        if let Some(max_tokens) = request.max_tokens {
            params.push(Param::raw("max_tokens", max_tokens));
        }
        if let Some(format) = &request.response_format {
            params.push(Param::raw("response_format", &format.name));
        }
        self.0.emit_callback(
            TraceSurface::Hook,
            "before_model",
            TraceTier::Standard,
            params,
        );
        hook_ready(())
    }

    fn after_model<'a>(
        &'a self,
        state: &'a RunState,
        reply: &'a mut Message,
    ) -> HookFuture<'a, ()> {
        self.0.emit_callback(
            TraceSurface::Hook,
            "after_model",
            TraceTier::Standard,
            vec![
                Param::raw("run", &state.id),
                Param::raw("turn", state.turn),
                Param::raw("role", format_role(reply.role)),
                Param::raw("content_bytes", reply.content.len()),
                Param::raw("tool_calls", format_tool_call_refs(&reply.tool_calls)),
            ],
        );
        hook_ready(())
    }

    fn recover<'a>(
        &'a self,
        state: &'a RunState,
        err: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        let mut params = vec![
            Param::raw("run", &state.id),
            Param::raw("turn", state.turn),
            Param::raw("attempts", state.model_attempts),
            Param::raw("class", err.class),
            Param::raw("usage", format_usage(err.usage)),
        ];
        if let Some(retry_after) = err.retry_after {
            params.push(Param::raw("retry_after_ms", retry_after.as_millis()));
        }
        self.0
            .emit_callback(TraceSurface::Hook, "recover", TraceTier::Standard, params);
        hook_ready(None)
    }

    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let mut params = vec![
            Param::raw("run", &state.id),
            Param::raw("call", &call.id),
            Param::raw("name", &call.name),
            Param::raw("tainted", state.tainted),
        ];
        if let Some(spec) = spec {
            params.push(Param::raw("risk", spec.risk));
            params.push(Param::raw("effect", spec.effect));
            params.push(Param::raw("untrusted", spec.untrusted));
        }
        params.push(Param::raw("args", call.arguments.to_string()));
        self.0.emit_callback(
            TraceSurface::Hook,
            "before_tool",
            TraceTier::Standard,
            params,
        );
        hook_ready(None)
    }

    fn after_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        outcome: &'a mut ToolOutcome,
    ) -> HookFuture<'a, ()> {
        let (kind, bytes) = outcome_summary_safe(outcome);
        self.0.emit_callback(
            TraceSurface::Hook,
            "after_tool",
            TraceTier::Standard,
            vec![
                Param::raw("run", &state.id),
                Param::raw("call", &call.id),
                Param::raw("name", &call.name),
                Param::raw("outcome", kind),
                Param::raw("bytes", bytes),
            ],
        );
        hook_ready(())
    }

    fn check_output<'a>(
        &'a self,
        state: &'a RunState,
        output: &'a str,
    ) -> HookFuture<'a, Option<Verdict>> {
        self.0.emit_callback(
            TraceSurface::Hook,
            "check_output",
            TraceTier::Standard,
            vec![
                Param::raw("run", &state.id),
                Param::raw("turn", state.turn),
                Param::raw("repairs", state.repairs),
                Param::quoted("output", output),
            ],
        );
        hook_ready(None)
    }
}

impl ModelObserve for HarnessTracer {
    async fn before(&self, ctx: &ModelContext, req: &Request) {
        let mut params = vec![
            Param::raw("run", ctx.run.as_ref().map_or("-", RunId::as_str)),
            Param::raw("turn", ctx.turn),
            Param::raw("attempt", ctx.attempt),
            Param::raw("model", &req.model),
            Param::raw("messages", req.messages.len()),
            Param::raw("tools", req.tools.len()),
        ];
        if let Some(owner) = &ctx.meta.owner {
            params.push(Param::raw("owner", owner));
        }
        if let Some(tenant) = &ctx.meta.tenant {
            params.push(Param::raw("tenant", tenant));
        }
        self.0
            .emit_callback(TraceSurface::Model, "before", TraceTier::Standard, params);
    }

    async fn after(&self, ctx: &ModelContext, result: &Result<Response, ModelError>) {
        let mut params = vec![
            Param::raw("run", ctx.run.as_ref().map_or("-", RunId::as_str)),
            Param::raw("turn", ctx.turn),
            Param::raw("attempt", ctx.attempt),
        ];
        match result {
            Ok(resp) => {
                params.push(Param::raw("status", "ok"));
                params.push(Param::raw("finish", format_finish(resp.finish)));
                params.push(Param::raw("text_bytes", resp.text.len()));
                params.push(Param::raw(
                    "tool_calls",
                    format_tool_call_refs(&resp.tool_calls),
                ));
                params.push(Param::raw("usage", format_usage(resp.usage)));
            }
            Err(err) => {
                params.push(Param::raw("status", "err"));
                params.push(Param::raw("class", err.class));
                if let Some(retry_after) = err.retry_after {
                    params.push(Param::raw("retry_after_ms", retry_after.as_millis()));
                }
                params.push(Param::raw("usage", format_usage(err.usage)));
            }
        }
        self.0
            .emit_callback(TraceSurface::Model, "after", TraceTier::Standard, params);
    }
}

impl ToolObserve for HarnessTracer {
    async fn before(&self, ctx: ToolCtx<'_>) {
        let mut params = vec![
            Param::raw("run", ctx.run),
            Param::raw("name", &ctx.call.name),
            Param::raw("call", &ctx.call.id),
            Param::raw("key", ctx.key),
            Param::raw("args", ctx.call.arguments.to_string()),
        ];
        if !ctx.tags.is_empty() {
            params.push(Param::raw("tags", ctx.tags.len()));
        }
        if !ctx.resolved.is_empty() {
            params.push(Param::raw("resolved", ctx.resolved.len()));
        }
        self.0
            .emit_callback(TraceSurface::Tool, "before", TraceTier::Standard, params);
    }

    async fn after(&self, ctx: ToolCtx<'_>, result: &Result<ToolOutput, ToolError>) {
        let mut params = vec![
            Param::raw("run", ctx.run),
            Param::raw("name", &ctx.call.name),
            Param::raw("call", &ctx.call.id),
            Param::raw("key", ctx.key),
        ];
        match result {
            Ok(output) => {
                params.push(Param::raw("result", "ok"));
                params.push(Param::raw("bytes", output.content.len()));
                if output.meta.is_some() {
                    params.push(Param::raw("has_meta", true));
                }
            }
            Err(ToolError::Await { tags, .. }) => {
                params.push(Param::raw("result", "err"));
                params.push(Param::raw("err_kind", "await"));
                params.push(Param::raw("tags", tags.len()));
            }
            Err(err) => {
                let (kind, bytes) = tool_error_summary_safe(err);
                params.push(Param::raw("result", "err"));
                params.push(Param::raw("err_kind", kind));
                params.push(Param::raw("bytes", bytes));
            }
        }
        self.0
            .emit_callback(TraceSurface::Tool, "after", TraceTier::Standard, params);
    }
}

pub struct TracingToolSource<S> {
    inner: S,
    tracer: Arc<Tracer>,
}

impl<S> TracingToolSource<S> {
    pub fn new(inner: S, tracer: Arc<Tracer>) -> Self {
        Self { inner, tracer }
    }
}

impl<S: ToolSource> ToolSource for TracingToolSource<S> {
    fn specs<'a>(
        &'a self,
        state: &'a RunState,
    ) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        Box::pin(async move {
            let result = self.inner.specs(state).await;
            let mut params = vec![Param::raw("run", &state.id), Param::raw("turn", state.turn)];
            match &result {
                Ok(specs) => {
                    let names = specs
                        .iter()
                        .map(|spec| spec.name.as_str())
                        .collect::<Vec<_>>()
                        .join(",");
                    params.push(Param::raw("count", specs.len()));
                    params.push(Param::raw("tools", format!("[{names}]")));
                }
                Err(err) => {
                    let (kind, bytes) = tool_error_summary_safe(err);
                    params.push(Param::raw("err_kind", kind));
                    params.push(Param::raw("bytes", bytes));
                }
            }
            self.tracer.emit_callback(
                TraceSurface::ToolSource,
                "specs",
                TraceTier::Plumbing,
                params,
            );
            result
        })
    }

    fn resolve<'a>(
        &'a self,
        state: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        Box::pin(async move {
            let result = self.inner.resolve(state, name).await;
            let mut params = vec![
                Param::raw("run", &state.id),
                Param::raw("turn", state.turn),
                Param::raw("name", name),
            ];
            match &result {
                Ok(found) => params.push(Param::raw("found", found.is_some())),
                Err(err) => {
                    let (kind, bytes) = tool_error_summary_safe(err);
                    params.push(Param::raw("err_kind", kind));
                    params.push(Param::raw("bytes", bytes));
                }
            }
            self.tracer.emit_callback(
                TraceSurface::ToolSource,
                "resolve",
                TraceTier::Plumbing,
                params,
            );
            result
        })
    }
}

impl Waker for HarnessTracer {
    fn wake(&self, parent: &RunId, completion: &Completion) -> impl Future<Output = ()> + Send {
        let mut params = vec![
            Param::raw("parent", parent),
            Param::raw("child", &completion.child),
            Param::raw("end_seq", completion.end_seq),
            Param::raw("reason", completion.reason.as_str()),
            Param::raw("usage", format_usage(completion.usage)),
            Param::raw("untrusted", completion.untrusted),
        ];
        if let Some(output) = &completion.output {
            params.push(Param::raw("output_bytes", output.len()));
        }
        self.0
            .emit_callback(TraceSurface::Waker, "wake", TraceTier::Standard, params);
        std::future::ready(())
    }
}

pub struct TracingJournal<J> {
    inner: J,
    tracer: Arc<Tracer>,
    states: Mutex<BTreeMap<RunId, RunState>>,
}

impl<J> TracingJournal<J> {
    pub fn new(inner: J, tracer: Arc<Tracer>) -> Self {
        Self {
            inner,
            tracer,
            states: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn inner(&self) -> &J {
        &self.inner
    }

    pub fn tracked_state(&self, run: &RunId) -> Option<RunState> {
        self.states
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(run)
            .cloned()
    }
}

impl<J: Journal> Journal for TracingJournal<J> {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        let result = self
            .inner
            .append(run, expected, epoch, idem, at, events)
            .await;
        let kinds = events
            .iter()
            .map(|e| e.kind().as_str())
            .collect::<Vec<_>>()
            .join(",");
        let outcome_str = match &result {
            Ok(end) => format!("ok({end})"),
            Err(err) => format!("err({err})"),
        };
        self.tracer.emit_callback(
            TraceSurface::Journal,
            "append",
            TraceTier::Standard,
            vec![
                Param::raw("run", run),
                Param::raw("expected", expected),
                Param::raw("epoch", epoch),
                Param::raw("idem", idem),
                Param::raw("at", at.as_millis()),
                Param::raw("count", events.len()),
                Param::raw("kinds", format!("[{kinds}]")),
                Param::raw("result", outcome_str),
            ],
        );

        if let Ok(end) = result
            && !events.is_empty()
            && expected.as_u64().checked_add(events.len() as u64) == Some(end.as_u64())
        {
            let transitions = {
                let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
                let entry = states
                    .entry(run.clone())
                    .or_insert_with(|| RunState::new(run.clone()));
                let mut out = Vec::with_capacity(events.len());
                if entry.seq == expected {
                    for (i, event) in events.iter().enumerate() {
                        let rec = Recorded {
                            schema: SCHEMA_VERSION,
                            seq: Seq::new(expected.as_u64() + i as u64 + 1),
                            at,
                            event: event.clone(),
                        };
                        let prev = entry.state;
                        if let Ok(folded) = fold_one(entry.clone(), &rec) {
                            let step = next(&folded, at);
                            *entry = folded.clone();
                            out.push((prev, event.kind().as_str(), folded, step));
                        }
                    }
                }
                out
            };

            self.tracer.clear_sleeping_for(run);
            for (prev, via, folded, step) in transitions {
                let is_sleep = matches!(step, Step::Sleep { .. });
                self.tracer.emit_state(Some(prev), via, &folded, &step);
                if is_sleep {
                    self.tracer.set_sleeping(Some(folded));
                }
            }
        }
        result
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        let result = self.inner.read(run, after).await;
        let mut params = vec![Param::raw("run", run), Param::raw("after", after)];
        match &result {
            Ok(records) => params.push(Param::raw("count", records.len())),
            Err(err) => params.push(Param::raw("err", err)),
        }
        self.tracer
            .emit_callback(TraceSurface::Journal, "read", TraceTier::Plumbing, params);

        if let Ok(records) = &result
            && after == Seq::new(0)
            && records.is_empty()
        {
            let initial = {
                let mut states = self.states.lock().unwrap_or_else(|p| p.into_inner());
                if states.contains_key(run) {
                    None
                } else {
                    let state = RunState::new(run.clone());
                    states.insert(run.clone(), state.clone());
                    Some(state)
                }
            };
            if let Some(state) = initial {
                let step = next(&state, Timestamp::new(0));
                self.tracer.emit_state(None, "init", &state, &step);
            }
        }
        result
    }
}

pub struct TracingClock<C> {
    inner: C,
    tracer: Arc<Tracer>,
}

impl<C> TracingClock<C> {
    pub fn new(inner: C, tracer: Arc<Tracer>) -> Self {
        Self { inner, tracer }
    }
}

impl<C: Clock> Clock for TracingClock<C> {
    fn now(&self) -> Timestamp {
        let ts = self.inner.now();
        self.tracer.emit_callback(
            TraceSurface::Clock,
            "now",
            TraceTier::Plumbing,
            vec![Param::raw("ms", ts.as_millis())],
        );
        ts
    }

    async fn sleep_until(&self, until: Timestamp) {
        let from = self.inner.now();
        self.inner.sleep_until(until).await;
        let now = self.inner.now();
        self.tracer.emit_callback(
            TraceSurface::Clock,
            "sleep_until",
            TraceTier::Standard,
            vec![
                Param::raw("from", from.as_millis()),
                Param::raw("until", until.as_millis()),
                Param::raw("now", now.as_millis()),
            ],
        );
        if let Some(sleeping) = self.tracer.take_sleeping() {
            let step = next(&sleeping, now);
            self.tracer
                .emit_state(Some(sleeping.state), "sleep_done", &sleeping, &step);
        }
    }
}

pub struct TracingEngine<G> {
    inner: G,
    tracer: Arc<Tracer>,
}

impl<G> TracingEngine<G> {
    pub fn new(inner: G, tracer: Arc<Tracer>) -> Self {
        Self { inner, tracer }
    }
}

impl<G: Engine> Engine for TracingEngine<G> {
    async fn text(&self, input: &str) -> Result<String, HarnessError> {
        let in_bytes = input.len();
        let result = self.inner.text(input).await;
        match &result {
            Ok(out) => {
                let changed = out.as_str() != input;
                let tier = if changed {
                    TraceTier::Standard
                } else {
                    TraceTier::Plumbing
                };
                let mut params = vec![
                    Param::raw("in_bytes", in_bytes),
                    Param::raw("out_bytes", out.len()),
                    Param::raw("changed", changed),
                ];
                if changed {
                    params.push(Param::quoted("out", out));
                }
                self.tracer
                    .emit_callback(TraceSurface::Engine, "text", tier, params);
            }
            Err(_) => {
                self.tracer.emit_callback(
                    TraceSurface::Engine,
                    "text",
                    TraceTier::Standard,
                    vec![
                        Param::raw("in_bytes", in_bytes),
                        Param::raw("result", "err"),
                    ],
                );
            }
        }
        result
    }

    async fn value(&self, value: &mut Value) -> Result<(), HarnessError> {
        let before = value.to_string();
        let in_bytes = before.len();
        let result = self.inner.value(value).await;
        match &result {
            Ok(()) => {
                let after = value.to_string();
                let changed = after != before;
                let tier = if changed {
                    TraceTier::Standard
                } else {
                    TraceTier::Plumbing
                };
                let mut params = vec![
                    Param::raw("in_bytes", in_bytes),
                    Param::raw("out_bytes", after.len()),
                    Param::raw("changed", changed),
                ];
                if changed {
                    params.push(Param::quoted("out", &after));
                }
                self.tracer
                    .emit_callback(TraceSurface::Engine, "value", tier, params);
            }
            Err(_) => {
                self.tracer.emit_callback(
                    TraceSurface::Engine,
                    "value",
                    TraceTier::Standard,
                    vec![
                        Param::raw("in_bytes", in_bytes),
                        Param::raw("result", "err"),
                    ],
                );
            }
        }
        result
    }

    async fn reveal(&self, paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
        let result = self.inner.reveal(paths, args).await;
        let path_list = paths.iter().collect::<Vec<_>>().join(",");
        let paths_str = if path_list.is_empty() {
            "none".to_owned()
        } else {
            format!("[{path_list}]")
        };
        let status = if result.is_ok() { "ok" } else { "err" };
        self.tracer.emit_callback(
            TraceSurface::Engine,
            "reveal",
            TraceTier::Standard,
            vec![Param::raw("paths", paths_str), Param::raw("result", status)],
        );
        result
    }

    fn check_part(&self, part: &Part) -> Result<(), HarnessError> {
        let result = self.inner.check_part(part);
        let status = if result.is_ok() { "ok" } else { "err" };
        let has_ref = part.reference.as_ref().is_some_and(|r| !r.is_empty());
        self.tracer.emit_callback(
            TraceSurface::Engine,
            "check_part",
            TraceTier::Standard,
            vec![
                Param::raw("kind", format_part_kind(part.kind)),
                Param::raw("media_type", &part.media_type),
                Param::raw("has_ref", has_ref),
                Param::raw("result", status),
            ],
        );
        result
    }

    fn stream(&self) -> Option<Box<dyn TextStream>> {
        self.inner.stream()
    }
}

pub struct TracingCompactor<C> {
    inner: C,
    tracer: Arc<Tracer>,
}

impl<C> TracingCompactor<C> {
    pub fn new(inner: C, tracer: Arc<Tracer>) -> Self {
        Self { inner, tracer }
    }
}

impl<C: Compactor> Compactor for TracingCompactor<C> {
    fn plan(&self, state: &RunState, force: bool) -> Option<CompactionPlan> {
        let plan = self.inner.plan(state, force);
        let tier = if plan.is_some() {
            TraceTier::Standard
        } else {
            TraceTier::Plumbing
        };
        let mut params = vec![
            Param::raw("run", &state.id),
            Param::raw("turn", state.turn),
            Param::raw("force", force),
            Param::raw("history", state.history.len()),
        ];
        match &plan {
            Some(p) => {
                params.push(Param::raw("plan", format!("{}..{}", p.from, p.to)));
                params.push(Param::raw("model", &p.request.model));
            }
            None => params.push(Param::raw("plan", "none")),
        }
        self.tracer
            .emit_callback(TraceSurface::Compactor, "plan", tier, params);
        plan
    }

    fn summarize<'a>(
        &'a self,
        ctx: &'a ModelContext,
        req: Request,
    ) -> BoxPin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>> {
        let run = ctx
            .run
            .as_ref()
            .map_or_else(|| "-".to_owned(), |id| id.as_str().to_owned());
        let turn = ctx.turn;
        let model = req.model.clone();
        let messages = req.messages.len();
        Box::pin(async move {
            let result = self.inner.summarize(ctx, req).await;
            let mut params = vec![
                Param::raw("run", run),
                Param::raw("turn", turn),
                Param::raw("model", model),
                Param::raw("messages", messages),
            ];
            match &result {
                Ok(resp) => {
                    params.push(Param::raw("status", "ok"));
                    params.push(Param::raw("finish", format_finish(resp.finish)));
                    params.push(Param::raw("tokens", resp.usage.total()));
                    params.push(Param::raw("chars", resp.text.chars().count()));
                }
                Err(err) => {
                    params.push(Param::raw("status", "err"));
                    params.push(Param::raw("class", err.class));
                    params.push(Param::raw("tokens", err.usage.total()));
                }
            }
            self.tracer.emit_callback(
                TraceSurface::Compactor,
                "summarize",
                TraceTier::Standard,
                params,
            );
            result
        })
    }

    fn finish(&self, response: &Response) -> Vec<Message> {
        let inserted = self.inner.finish(response);
        let chars: usize = inserted.iter().map(|m| m.content.chars().count()).sum();
        self.tracer.emit_callback(
            TraceSurface::Compactor,
            "finish",
            TraceTier::Standard,
            vec![
                Param::raw("finish", format_finish(response.finish)),
                Param::raw("tokens", response.usage.total()),
                Param::raw("inserted", inserted.len()),
                Param::raw("chars", chars),
            ],
        );
        inserted
    }
}

pub const fn format_state(state: State) -> &'static str {
    match state {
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

pub fn format_step(step: &Step) -> String {
    match step {
        Step::Start => "start".into(),
        Step::Compose { model } => format!("compose(model={})", sanitize_single_line(model, 32)),
        Step::LoseModel => "lose_model".into(),
        Step::Gate { calls } => format!("gate(calls=[{}])", join_calls(calls)),
        Step::Execute { calls } => format!("execute(calls=[{}])", join_calls(calls)),
        Step::LoseTools { calls } => format!("lose_tools(calls=[{}])", join_calls(calls)),
        Step::Verify { output } => format!("verify(bytes={})", output.len()),
        Step::Close => "close".into(),
        Step::Sleep { until } => format!("sleep(until={})", until.as_millis()),
        Step::Park => "park".into(),
        Step::End => "end".into(),
        Step::Limit { reason } => format!("limit(reason={})", reason.as_str()),
    }
}

pub fn format_event_params(event: &Event) -> Vec<Param> {
    match event {
        Event::RunStarted {
            input,
            pin,
            parent,
            tainted,
            stored,
        } => {
            let mut params = vec![
                Param::raw("model", &pin.model),
                Param::raw("messages", input.messages.len()),
                Param::raw("max_turns", pin.max_turns),
                Param::raw("tainted", tainted),
            ];
            if let Some(parent) = parent {
                params.push(Param::raw("parent", &parent.run));
            }
            if let Some(stored) = stored {
                params.push(Param::raw(
                    "stored_call",
                    format!("{}:{}", stored.call.id, stored.call.name),
                ));
            }
            if let Some(last) = input.messages.last() {
                params.push(Param::quoted("last_input", &last.content));
            }
            params
        }
        Event::RunClaimed { epoch } => vec![Param::raw("epoch", epoch)],
        Event::BeforeRunPassed => vec![Param::raw("passed", true)],
        Event::HistoryEdited { hook, edit } => {
            let mut params = vec![
                Param::raw("hook", hook),
                Param::raw("range", format!("{}..{}", edit.from, edit.to)),
                Param::raw("inserted", edit.insert.len()),
                Param::raw("usage", format_usage(edit.usage)),
            ];
            if let Some(source) = &edit.source {
                params.push(Param::raw("source", source));
            }
            params
        }
        Event::ModelStarted {
            turn,
            attempt,
            request,
        } => {
            let mut params = vec![
                Param::raw("turn", turn),
                Param::raw("attempt", attempt),
                Param::raw("model", &request.model),
                Param::raw("edits", request.edits.len()),
                Param::raw("hash", request.hash.as_str()),
            ];
            if let Some(tools) = &request.tools {
                params.push(Param::raw("tools", tools.len()));
            }
            params
        }
        Event::ModelDone {
            turn,
            reply,
            usage,
            finish,
        } => {
            let mut params = vec![
                Param::raw("turn", turn),
                Param::raw("finish", format_finish(*finish)),
                Param::raw("tool_calls", format_tool_call_refs(&reply.tool_calls)),
                Param::raw("usage", format_usage(*usage)),
            ];
            if !reply.content.is_empty() {
                params.push(Param::quoted("text", &reply.content));
            }
            params
        }
        Event::ModelFailed {
            turn,
            class,
            recovery,
            hook,
            usage,
            message,
        } => {
            let mut params = vec![
                Param::raw("turn", turn),
                Param::raw("class", class),
                Param::raw("recovery", format_recovery(recovery)),
                Param::raw("usage", format_usage(*usage)),
            ];
            if let Some(hook) = hook {
                params.push(Param::raw("hook", hook));
            }
            if !message.is_empty() {
                params.push(Param::quoted("message", message));
            }
            params
        }
        Event::ModelLost { turn } => vec![Param::raw("turn", turn)],
        Event::ToolGated {
            call,
            decision,
            by,
            tags,
            arguments,
        } => {
            let mut params = vec![
                Param::raw("call", call),
                Param::raw("decision", format_decision(decision)),
            ];
            if let Some(by) = by {
                params.push(Param::raw("by", by));
            }
            if !tags.is_empty() {
                let tag_list = tags
                    .iter()
                    .map(|t| format!("{}={}", t.key, t.value))
                    .collect::<Vec<_>>()
                    .join(",");
                params.push(Param::raw("tags", format!("[{tag_list}]")));
            }
            if arguments.is_some() {
                params.push(Param::raw("rewrote_args", true));
            }
            params
        }
        Event::ToolStarted {
            call,
            effect,
            key,
            untrusted,
        } => vec![
            Param::raw("call", call),
            Param::raw("effect", effect),
            Param::raw("key", key),
            Param::raw("untrusted", untrusted),
        ],
        Event::ToolDone {
            call,
            outcome,
            untrusted,
        } => vec![
            Param::raw("call", call),
            Param::raw("outcome", format_outcome_scrubbed(outcome)),
            Param::raw("untrusted", untrusted),
        ],
        Event::ToolLost {
            call, cancelled, ..
        } => {
            let mut params = vec![Param::raw("call", call)];
            if let Some(cancelled) = cancelled {
                let detail = cancelled.detail.as_deref().unwrap_or_default();
                params.push(Param::quoted("cancelled", detail));
            }
            params
        }
        Event::ToolAwaited { call, wait, tags } => {
            let mut params = vec![
                Param::raw("call", call),
                Param::raw("wait", format_wait(wait)),
            ];
            if !tags.is_empty() {
                let tag_list = tags
                    .iter()
                    .map(|t| format!("{}={}", t.key, t.value))
                    .collect::<Vec<_>>()
                    .join(",");
                params.push(Param::raw("tags", format!("[{tag_list}]")));
            }
            params
        }
        Event::WaitResolved { wait, signal } => {
            let mut params = vec![
                Param::raw("wait", wait.as_str()),
                Param::raw("resolution", format_resolution(&signal.resolution)),
            ];
            if let Some(by) = &signal.by {
                params.push(Param::raw("by", by));
            }
            params
        }
        Event::OutputChecked { verdict, hook } => {
            let mut params = vec![Param::raw("verdict", format_verdict(verdict))];
            if let Some(hook) = hook {
                params.push(Param::raw("hook", hook));
            }
            params
        }
        Event::RunStopping {
            reason,
            hook,
            detail,
        } => {
            let mut params = vec![Param::raw("reason", reason.as_str())];
            if let Some(hook) = hook {
                params.push(Param::raw("hook", hook));
            }
            if let Some(detail) = detail {
                params.push(Param::quoted("detail", detail));
            }
            params
        }
        Event::RunEnded {
            reason,
            output,
            detail,
        } => {
            let mut params = vec![Param::raw("reason", reason.as_str())];
            if let Some(output) = output {
                params.push(Param::quoted("output", output));
            }
            if let Some(detail) = detail {
                params.push(Param::quoted("detail", detail));
            }
            params
        }
        Event::ChildSpawned { child, key, task } => vec![
            Param::raw("child", child),
            Param::raw("key", key),
            Param::quoted("prompt", &task.prompt),
        ],
        Event::ChildSteered { child, message } => vec![
            Param::raw("child", child),
            Param::quoted("message", message),
        ],
        Event::ChildCancelRequested { child } => vec![Param::raw("child", child)],
        Event::ChildCompleted { completion } => {
            let mut params = vec![
                Param::raw("child", &completion.child),
                Param::raw("end_seq", completion.end_seq),
                Param::raw("reason", completion.reason.as_str()),
                Param::raw("usage", format_usage(completion.usage)),
                Param::raw("untrusted", completion.untrusted),
            ];
            if let Some(output) = &completion.output {
                params.push(Param::quoted("output", output));
            }
            params
        }
        Event::CompletionDelivered { child, completion } => vec![
            Param::raw("child", child),
            Param::raw("completion_seq", completion),
        ],
        _ => vec![Param::raw("event", event.kind().as_str())],
    }
}

fn format_recovery(recovery: &Recovery) -> String {
    match recovery {
        Recovery::Retry { after } => format!("retry({}ms)", after.as_millis()),
        Recovery::Fallback { model, at } => match at {
            Some(idx) => format!("fallback({},at={idx})", sanitize_single_line(model, 32)),
            None => format!("fallback({})", sanitize_single_line(model, 32)),
        },
        Recovery::GiveUp => "give_up".into(),
    }
}

fn format_decision(decision: &Decision) -> String {
    match decision {
        Decision::Allow => "allow".into(),
        Decision::Deny { reason } => format!("deny({})", sanitize_single_line(reason, 64)),
        Decision::Await { wait } => format!("await({})", format_wait(wait)),
        Decision::Halt { reason } => format!("halt({})", reason.as_str()),
        Decision::Propose { approval } => {
            format!("propose({})", sanitize_single_line(approval, 64))
        }
    }
}

fn format_wait(wait: &Wait) -> String {
    match wait {
        Wait::Approval { id, call } => format!("approval(id={},call={call})", id.as_str()),
        Wait::Connector { id, call } => format!("connector(id={},call={call})", id.as_str()),
        Wait::User { id } => format!("user(id={})", id.as_str()),
        Wait::Timer { id, until, call } => {
            if call.as_str().is_empty() {
                format!("timer(id={},until={})", id.as_str(), until.as_millis())
            } else {
                format!(
                    "timer(id={},until={},call={call})",
                    id.as_str(),
                    until.as_millis()
                )
            }
        }
        Wait::UnknownOutcome { id, call } => {
            format!("unknown_outcome(id={},call={call})", id.as_str())
        }
        Wait::Child { id, child } => format!("child(id={},child={child})", id.as_str()),
    }
}

fn format_resolution(resolution: &Resolution) -> String {
    match resolution {
        Resolution::Approved => "approved".into(),
        Resolution::Rejected { reason } => {
            format!("rejected({})", sanitize_single_line(reason, 64))
        }
        Resolution::Expired => "expired".into(),
        Resolution::Rerun => "rerun".into(),
        Resolution::Value { content } => format!("value({})", sanitize_single_line(content, 64)),
    }
}

fn format_verdict(verdict: &Verdict) -> String {
    match verdict {
        Verdict::Accept => "accept".into(),
        Verdict::Revise { output } => format!("revise({})", sanitize_single_line(output, 64)),
        Verdict::Block { reason } => format!("block({})", sanitize_single_line(reason, 64)),
    }
}

fn format_outcome_scrubbed(outcome: &ToolOutcome) -> String {
    match outcome {
        ToolOutcome::Ok { content, meta } => {
            let text = sanitize_single_line(content, 64);
            if meta.is_some() {
                format!("ok({text},meta=true)")
            } else {
                format!("ok({text})")
            }
        }
        ToolOutcome::Denied { reason } => format!("denied({})", sanitize_single_line(reason, 64)),
        ToolOutcome::Cancelled => "cancelled".into(),
        ToolOutcome::Proposed { approval } => {
            format!("proposed({})", sanitize_single_line(approval, 64))
        }
        ToolOutcome::Failed { message } => {
            format!("failed({})", sanitize_single_line(message, 64))
        }
        ToolOutcome::Unknown => "unknown".into(),
    }
}

fn outcome_summary_safe(outcome: &ToolOutcome) -> (&'static str, usize) {
    match outcome {
        ToolOutcome::Ok { content, .. } => ("ok", content.len()),
        ToolOutcome::Denied { reason } => ("denied", reason.len()),
        ToolOutcome::Cancelled => ("cancelled", 0),
        ToolOutcome::Proposed { approval } => ("proposed", approval.len()),
        ToolOutcome::Failed { message } => ("failed", message.len()),
        ToolOutcome::Unknown => ("unknown", 0),
    }
}

fn tool_error_summary_safe(err: &ToolError) -> (&'static str, usize) {
    match err {
        ToolError::EmptyName => ("empty_name", 0),
        ToolError::Duplicate(name) => ("duplicate", name.len()),
        ToolError::Failed(msg) => ("failed", msg.len()),
        ToolError::Await { tags, .. } => ("await", tags.len()),
    }
}

fn format_tool_call_refs(calls: &[ToolCall]) -> String {
    if calls.is_empty() {
        return "[]".into();
    }
    let refs = calls
        .iter()
        .map(|call| format!("{}:{}", call.id, call.name))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{refs}]")
}

fn join_calls(calls: &[CallId]) -> String {
    calls
        .iter()
        .map(CallId::as_str)
        .collect::<Vec<_>>()
        .join(",")
}

fn format_usage(usage: Usage) -> String {
    format!("{}+{}", usage.input, usage.output)
}

const fn format_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

const fn format_finish(finish: FinishReason) -> &'static str {
    match finish {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::Refusal => "refusal",
    }
}

const fn format_part_kind(kind: PartKind) -> &'static str {
    match kind {
        PartKind::Image => "image",
        PartKind::Audio => "audio",
        PartKind::Document => "document",
    }
}
