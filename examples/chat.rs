//! Interactive and scripted terminal chat with chat on stdout and state/callback traces on stderr.
//!
//! Run `cargo run --example chat`, `cargo run --example chat 2> chat.log`, or `cargo run --example chat -- --demo`.

#![forbid(unsafe_code)]

#[path = "chat/backend.rs"]
mod backend;
#[path = "support/mod.rs"]
mod support;
#[path = "chat/trace.rs"]
mod trace;
#[path = "chat/ui.rs"]
mod ui;

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, IsTerminal};
use std::sync::Arc;

use ecociel_agent_harness::{
    Agent, CancelToken, DenyTainted, HarnessError, Input, Journal, MemJournal, Message, Outcome,
    Part, RequireApproval, ResolveError, Role, Rules, RunId, RunInput, RunMeta, RunState,
    START_BACKGROUND, Seq, Signal, SlidingCompactor, State, StopReason, Usage, Wait, WrapModel,
    default_hooks, fold, unfinished_children,
};

use backend::{ChatClock, ChatPolicyHook, LocalChatModel, LocalSummarizer, NoteStore};
use trace::{
    HarnessTracer, TraceFilter, Tracer, TracingClock, TracingCompactor, TracingEngine,
    TracingJournal, TracingToolSource, format_state,
};
use ui::{AttachmentRef, RenderMode, SlashCommand, StatusSnapshot, UserInput, WaitAction};

type ChatAgent = Agent<
    TracingJournal<MemJournal>,
    WrapModel<LocalChatModel, HarnessTracer>,
    TracingClock<ChatClock>,
    HarnessTracer,
    TracingEngine<Rules>,
>;

const ALL_STATES: [&str; 11] = [
    "start",
    "compose",
    "model",
    "gate",
    "tools",
    "verify",
    "suspended",
    "closing",
    "done",
    "stopped",
    "failed",
];

const REQUIRED_CALLBACKS: [&str; 28] = [
    "journal.read",
    "journal.append",
    "clock.now",
    "clock.sleep_until",
    "engine.text",
    "engine.value",
    "engine.reveal",
    "engine.check_part",
    "compactor.plan",
    "compactor.summarize",
    "compactor.finish",
    "hook.before_run",
    "hook.context",
    "hook.before_model",
    "hook.after_model",
    "hook.recover",
    "hook.before_tool",
    "hook.after_tool",
    "hook.check_output",
    "event.emit",
    "model.before",
    "model.after",
    "delta.text",
    "tool.before",
    "tool.after",
    "tool_source.specs",
    "tool_source.resolve",
    "waker.wake",
];

fn main() {
    let config = match ui::parse_cli(env::args().skip(1)) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("{err}");
            eprintln!("{}", ui::format_usage());
            std::process::exit(2);
        }
    };
    if config.help {
        println!("{}", ui::format_usage());
        return;
    }

    let stdin_is_tty = io::stdin().is_terminal();
    let no_color = env::var_os("NO_COLOR").is_some();
    let term = env::var("TERM").ok();
    let ui_mode = ui::detect_render_mode(
        io::stdout().is_terminal(),
        no_color,
        term.as_deref(),
        config.plain,
    );
    let trace_mode = ui::detect_render_mode(
        io::stderr().is_terminal(),
        no_color,
        term.as_deref(),
        config.plain,
    );

    let tracer = Tracer::to_std_streams(ui_mode, trace_mode, config.trace_filter);
    let mut session = ChatSession::with_tracer(tracer, stdin_is_tty);

    if config.demo {
        if let Err(err) = session.run_demo() {
            eprintln!("demo failed: {err}");
            std::process::exit(1);
        }
        return;
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    if stdin_is_tty {
        session.print_banner();
        session.print_status();
        if let Err(err) = session.run_interactive(&mut reader) {
            eprintln!("session error: {err}");
            std::process::exit(1);
        }
        return;
    }

    let mut first_line = String::new();
    match reader.read_line(&mut first_line) {
        Ok(0) => {
            if let Err(err) = session.run_demo() {
                eprintln!("demo failed: {err}");
                std::process::exit(1);
            }
        }
        Ok(_) => {
            if let Err(err) = session.run_piped(Some(first_line), &mut reader) {
                eprintln!("session error: {err}");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("read error: {err}");
            std::process::exit(1);
        }
    }
}

struct ChatSession {
    agent: ChatAgent,
    tracer: Arc<Tracer>,
    notes: NoteStore,
    history: Vec<Message>,
    total_usage: Usage,
    turn_counter: usize,
    stdin_is_tty: bool,
}

impl ChatSession {
    fn with_tracer(tracer: Arc<Tracer>, stdin_is_tty: bool) -> Self {
        let notes = NoteStore::default();
        let harness_tracer = HarnessTracer(tracer.clone());
        let journal = TracingJournal::new(MemJournal::new(), tracer.clone());
        let model = WrapModel::new(LocalChatModel, harness_tracer.clone());
        let clock = TracingClock::new(ChatClock::new(1_000), tracer.clone());
        let engine = TracingEngine::new(Rules::new(), tracer.clone());
        let compactor = TracingCompactor::new(
            SlidingCompactor::new(LocalSummarizer)
                .with_keep(4)
                .with_part_tokens(24),
            tracer.clone(),
        );
        let tools = TracingToolSource::new(
            backend::build_tools(notes.clone(), tracer.clone()),
            tracer.clone(),
        );
        let agent = Agent::new(journal, model, clock)
            .with_waker(harness_tracer.clone())
            .with_guard(engine)
            .with_tools(tools)
            .with_compactor(compactor)
            .with_hooks(default_hooks())
            .with_hook("trace", harness_tracer.clone())
            .with_hook("chat_policy", ChatPolicyHook)
            .with_hook(
                "deny_tainted",
                DenyTainted::tools(["notes_save"])
                    .with_reason("write blocked after untrusted content"),
            )
            .with_hook("require_approval", RequireApproval::tools(["notes_save"]))
            .with_delta_sink(harness_tracer.clone())
            .with_sink(harness_tracer);

        Self {
            agent,
            tracer,
            notes,
            history: Vec::new(),
            total_usage: Usage::default(),
            turn_counter: 0,
            stdin_is_tty,
        }
    }

    fn ui_mode(&self) -> RenderMode {
        self.tracer.ui_mode()
    }

    fn trace_mode(&self) -> RenderMode {
        self.tracer.trace_mode()
    }

    fn print_banner(&self) {
        self.tracer.write_ui(&ui::format_banner(
            self.ui_mode(),
            self.trace_mode(),
            self.tracer.filter(),
        ));
    }

    fn status_snapshot(&self) -> StatusSnapshot {
        StatusSnapshot {
            runs: self.agent.journal().inner().run_ids().len(),
            history_len: self.history.len(),
            total_usage: self.total_usage,
            notes: self.notes.len(),
            trace_filter: self.tracer.filter(),
            ui_mode: self.ui_mode(),
            trace_mode: self.trace_mode(),
        }
    }

    fn print_status(&self) {
        self.tracer.write_ui(&ui::format_status_line(
            self.ui_mode(),
            &self.status_snapshot(),
        ));
    }

    fn run_interactive<R: BufRead>(&mut self, reader: &mut R) -> Result<(), String> {
        let mut line = String::new();
        loop {
            self.tracer
                .write_prompt(&ui::format_prompt(self.ui_mode(), "you"));
            line.clear();
            let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if read == 0 {
                return Ok(());
            }
            if self.handle_line(&line, reader)? {
                return Ok(());
            }
        }
    }

    fn run_piped<R: BufRead>(
        &mut self,
        first_line: Option<String>,
        reader: &mut R,
    ) -> Result<(), String> {
        if let Some(first) = first_line
            && self.handle_line(&first, reader)?
        {
            return Ok(());
        }
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if read == 0 {
                return Ok(());
            }
            if self.handle_line(&line, reader)? {
                return Ok(());
            }
        }
    }

    fn handle_line<R: BufRead>(&mut self, line: &str, reader: &mut R) -> Result<bool, String> {
        match ui::parse_user_input(line) {
            UserInput::Empty => Ok(false),
            UserInput::Command(cmd) => self.handle_command(cmd),
            UserInput::Prompt { text, attachments } => {
                let stdin_is_tty = self.stdin_is_tty;
                let tracer = self.tracer.clone();
                self.run_turn(&text, &attachments, !stdin_is_tty, &mut || {
                    read_wait_action(reader, stdin_is_tty, &tracer)
                })?;
                if stdin_is_tty {
                    self.print_status();
                }
                Ok(false)
            }
        }
    }

    fn handle_command(&mut self, cmd: SlashCommand) -> Result<bool, String> {
        match cmd {
            SlashCommand::Help => {
                self.tracer.write_ui(&ui::format_help(self.ui_mode()));
                Ok(false)
            }
            SlashCommand::Status => {
                self.print_status();
                Ok(false)
            }
            SlashCommand::Notes => {
                let notes = self.notes.list();
                if notes.is_empty() {
                    self.tracer.write_ui("chat=notes count=0");
                } else {
                    for (idx, note) in notes.iter().enumerate() {
                        self.tracer.write_ui(&format!(
                            "chat=note index={} text={}",
                            idx + 1,
                            ui::quote_single_line(note, ui::MAX_PREVIEW_CHARS)
                        ));
                    }
                }
                Ok(false)
            }
            SlashCommand::Replay => {
                let count = self.verify_replay()?;
                self.tracer
                    .write_ui(&format!("chat=replay status=ok runs={count}"));
                Ok(false)
            }
            SlashCommand::Demo => {
                self.run_demo()?;
                Ok(false)
            }
            SlashCommand::Trace(Some(filter)) => {
                self.tracer.set_filter(filter);
                self.tracer
                    .write_ui(&format!("chat=trace filter={}", filter.as_str()));
                Ok(false)
            }
            SlashCommand::Trace(None) => {
                self.tracer.write_ui(&format!(
                    "chat=trace filter={}",
                    self.tracer.filter().as_str()
                ));
                Ok(false)
            }
            SlashCommand::Quit => Ok(true),
            SlashCommand::Invalid(msg) => {
                self.tracer.write_ui(&format!(
                    "chat=error message={}",
                    ui::quote_single_line(&msg, ui::MAX_PREVIEW_CHARS)
                ));
                Ok(false)
            }
        }
    }

    fn run_demo(&mut self) -> Result<(), String> {
        let was_capturing = self.tracer.is_capturing();
        self.tracer.set_capture(true);
        let script: [(&str, Option<WaitAction>); 8] = [
            ("hello from ada@example.com", None),
            ("retry both 6 * 7", None),
            ("save contact ada@example.com", Some(WaitAction::Approve)),
            ("/attach doc:spec bg check totals", None),
            ("fetch policy", None),
            ("draft notes", None),
            ("save cancel me", Some(WaitAction::Cancel)),
            ("fail", None),
        ];

        let outcome = (|| -> Result<usize, String> {
            for (raw_line, auto_wait) in script {
                let UserInput::Prompt { text, attachments } = ui::parse_user_input(raw_line) else {
                    return Err(format!("invalid demo line: {raw_line}"));
                };
                let mut action = auto_wait;
                self.run_turn(&text, &attachments, true, &mut || {
                    Ok(action.take().unwrap_or(WaitAction::Approve))
                })?;
            }
            self.verify_demo_invariants()
        })();

        if !was_capturing {
            self.tracer.set_capture(false);
        }
        let runs = outcome?;
        self.tracer
            .write_ui(&format!("chat=replay status=ok runs={runs}"));
        self.print_status();
        Ok(())
    }

    fn run_turn<F>(
        &mut self,
        text: &str,
        attachments: &[AttachmentRef],
        echo_user: bool,
        resolve_wait: &mut F,
    ) -> Result<RunState, String>
    where
        F: FnMut() -> Result<WaitAction, String>,
    {
        self.turn_counter += 1;
        let run_id = RunId::new(format!("chat-{}", self.turn_counter));

        if let Some(divider) =
            ui::format_turn_divider(self.ui_mode(), run_id.as_str(), self.turn_counter)
        {
            self.tracer.write_ui(&divider);
        }
        if echo_user {
            self.tracer.write_ui(&ui::format_chat_user_line(
                self.ui_mode(),
                run_id.as_str(),
                text,
                attachments,
            ));
        }

        let input = self.build_input(&run_id, text, attachments);
        let outcome = support::block_on(self.agent.run(&input, &CancelToken::new()))
            .map_err(format_harness_err)?;
        let final_state = self.drive_until_settled(&input, outcome, resolve_wait)?;

        self.total_usage = self.total_usage.add(&final_state.usage);
        if final_state.state == State::Done {
            self.history = final_state.history.clone();
            if let Some(reply) = fresh_assistant_reply(&final_state) {
                self.tracer.write_ui(&ui::format_assistant_card(
                    self.ui_mode(),
                    run_id.as_str(),
                    final_state.turn,
                    final_state.usage,
                    reply,
                ));
            } else {
                let stop = final_state.stop.map_or("completed", StopReason::as_str);
                self.tracer.write_ui(&ui::format_terminal_card(
                    self.ui_mode(),
                    run_id.as_str(),
                    format_state(final_state.state),
                    stop,
                ));
            }
        } else {
            let stop = final_state.stop.map_or("unknown", StopReason::as_str);
            self.tracer.write_ui(&ui::format_terminal_card(
                self.ui_mode(),
                run_id.as_str(),
                format_state(final_state.state),
                stop,
            ));
        }

        Ok(final_state)
    }

    fn drive_until_settled<F>(
        &mut self,
        input: &Input,
        mut outcome: Outcome,
        resolve_wait: &mut F,
    ) -> Result<RunState, String>
    where
        F: FnMut() -> Result<WaitAction, String>,
    {
        loop {
            match outcome {
                Outcome::Done(state) | Outcome::Budget(state) => return Ok(state),
                Outcome::Parked(parked) => {
                    if let Some(target_child) = parked.waits.iter().find_map(|w| match w {
                        Wait::Child { child, .. } => Some(child.clone()),
                        _ => None,
                    }) {
                        let all_runs = self.agent.journal().inner().run_ids();
                        let open =
                            support::block_on(unfinished_children(self.agent.journal(), &all_runs))
                                .map_err(format_harness_err)?;
                        for child in open {
                            let _ = support::block_on(
                                self.agent.run_child(&child, &CancelToken::new()),
                            )
                            .map_err(format_harness_err)?;
                        }
                        if self.agent.journal().tracked_state(&target_child).is_none() {
                            let _ = support::block_on(
                                self.agent.run_child(&target_child, &CancelToken::new()),
                            )
                            .map_err(format_harness_err)?;
                        }
                        outcome = support::block_on(self.agent.run(input, &CancelToken::new()))
                            .map_err(format_harness_err)?;
                        continue;
                    }

                    if let Some((wait_id, call_id)) = parked.waits.iter().find_map(|w| match w {
                        Wait::Approval { id, call } => Some((id.clone(), call.clone())),
                        _ => None,
                    }) {
                        let (tool_name, args_json) = parked
                            .calls
                            .iter()
                            .find(|c| c.call.id == call_id)
                            .map_or_else(
                                || ("unknown".to_owned(), "{}".to_owned()),
                                |c| (c.call.name.clone(), c.call.arguments.to_string()),
                            );
                        self.tracer.write_ui(&ui::format_approval_card(
                            self.ui_mode(),
                            input.run.as_str(),
                            wait_id.as_str(),
                            call_id.as_str(),
                            &tool_name,
                            &args_json,
                        ));
                        match resolve_wait()? {
                            WaitAction::Approve => {
                                let next_state = support::block_on(self.agent.signal(
                                    &input.run,
                                    &wait_id,
                                    Signal::approved(Some("operator".into())),
                                    &CancelToken::new(),
                                ))
                                .map_err(format_resolve_err)?;
                                outcome = outcome_from_state(next_state);
                            }
                            WaitAction::Reject(reason) => {
                                let next_state = support::block_on(self.agent.signal(
                                    &input.run,
                                    &wait_id,
                                    Signal::rejected(reason, Some("operator".into())),
                                    &CancelToken::new(),
                                ))
                                .map_err(format_resolve_err)?;
                                outcome = outcome_from_state(next_state);
                            }
                            WaitAction::Expire => {
                                let next_state = support::block_on(self.agent.signal(
                                    &input.run,
                                    &wait_id,
                                    Signal::expired(),
                                    &CancelToken::new(),
                                ))
                                .map_err(format_resolve_err)?;
                                outcome = outcome_from_state(next_state);
                            }
                            WaitAction::Cancel => {
                                let stopped = support::block_on(self.agent.stop(
                                    &input.run,
                                    StopReason::Cancelled,
                                    Some("cancelled by operator"),
                                ))
                                .map_err(format_harness_err)?;
                                outcome = Outcome::Done(stopped);
                            }
                        }
                        continue;
                    }

                    return Ok(parked);
                }
            }
        }
    }

    fn build_input(&self, run: &RunId, text: &str, attachments: &[AttachmentRef]) -> Input {
        let mut messages = self.history.clone();
        let parts = attachments
            .iter()
            .map(|a| Part {
                kind: a.kind,
                media_type: a.media_type.clone(),
                name: Some(a.name.clone()),
                reference: Some(a.reference.clone()),
                text: None,
                bytes: Vec::new(),
            })
            .collect();
        messages.push(Message {
            role: Role::User,
            content: text.to_owned(),
            parts,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
            failed: false,
        });

        let mut pin = support::pin();
        pin.model = "local-chat".into();
        pin.instructions = "Local offline harness chat assistant.".into();
        pin.max_turns = 8;
        pin.max_repairs = 2;
        pin.compact_tokens = Some(240);
        pin.meta = RunMeta {
            owner: Some("terminal".into()),
            tenant: Some("local".into()),
            tags: BTreeMap::from([("example".into(), "chat".into())]),
        };
        pin.tools.insert(START_BACKGROUND.into(), "builtin".into());

        Input {
            run: run.clone(),
            input: RunInput { messages },
            pin,
        }
    }

    fn verify_replay(&self) -> Result<usize, String> {
        let inner = self.agent.journal().inner();
        let run_ids = inner.run_ids();
        for run_id in &run_ids {
            let log =
                support::block_on(inner.read(run_id, Seq::new(0))).map_err(format_harness_err)?;
            let replayed = fold(run_id, &log).map_err(format_harness_err)?;
            let tracked = self
                .agent
                .journal()
                .tracked_state(run_id)
                .ok_or_else(|| format!("missing tracked state for {run_id}"))?;
            if replayed != tracked {
                return Err(format!("replay mismatch for {run_id}"));
            }
        }
        let open =
            support::block_on(unfinished_children(inner, &run_ids)).map_err(format_harness_err)?;
        if !open.is_empty() {
            return Err(format!("unfinished children remain: {open:?}"));
        }
        Ok(run_ids.len())
    }

    fn verify_demo_invariants(&self) -> Result<usize, String> {
        let runs = self.verify_replay()?;
        let inner = self.agent.journal().inner();
        for run_id in inner.run_ids() {
            let log =
                support::block_on(inner.read(&run_id, Seq::new(0))).map_err(format_harness_err)?;
            for rec in &log {
                let encoded = serde_json::to_string(rec).map_err(|e| e.to_string())?;
                if encoded.contains("ada@example.com") {
                    return Err(format!(
                        "raw email leaked into journal for {run_id} seq {}",
                        rec.seq
                    ));
                }
            }
        }

        let captured = self.tracer.captured_trace();
        for line in &captured {
            if line.contains('\n') || line.contains('\r') {
                return Err(format!("multi-line trace emitted: {line:?}"));
            }
            if line.contains("ada@example.com") {
                return Err(format!("raw email leaked into trace line: {line}"));
            }
        }

        let seen_states = self.tracer.seen_states();
        for required in ALL_STATES {
            if !seen_states.contains(required) {
                return Err(format!("demo missed state '{required}'"));
            }
        }

        if self.tracer.filter() == TraceFilter::All {
            let seen_callbacks = self.tracer.seen_callbacks();
            for required in REQUIRED_CALLBACKS {
                if !seen_callbacks.contains(required) {
                    return Err(format!("demo missed callback '{required}'"));
                }
            }
        }

        Ok(runs)
    }
}

fn fresh_assistant_reply(state: &RunState) -> Option<&str> {
    if state.state != State::Done || state.turn == 0 {
        return None;
    }
    state
        .history
        .last()
        .filter(|m| m.role == Role::Assistant && m.tool_calls.is_empty() && !m.content.is_empty())
        .map(|m| m.content.as_str())
}

fn outcome_from_state(state: RunState) -> Outcome {
    if state.state == State::Suspended {
        Outcome::Parked(state)
    } else {
        Outcome::Done(state)
    }
}

fn format_harness_err(err: HarnessError) -> String {
    err.to_string()
}

fn format_resolve_err(err: ResolveError) -> String {
    err.to_string()
}

fn read_wait_action<R: BufRead>(
    reader: &mut R,
    stdin_is_tty: bool,
    tracer: &Tracer,
) -> Result<WaitAction, String> {
    let mut line = String::new();
    loop {
        if stdin_is_tty {
            tracer.write_prompt(&ui::format_prompt(tracer.ui_mode(), "approve [a/r/e/c]"));
        }
        line.clear();
        let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if read == 0 {
            return Ok(WaitAction::Cancel);
        }
        match ui::parse_wait_action(&line) {
            Ok(action) => return Ok(action),
            Err(msg) => {
                if stdin_is_tty {
                    tracer.write_ui(&msg);
                } else {
                    return Ok(WaitAction::Reject(format!("invalid piped input: {msg}")));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::time::Duration;

    use ecociel_agent_harness::{
        CallId, Cancelled, ChildKey, ChildTask, Completion, Decision, Effect, Epoch, ErrorClass,
        Event, FinishReason, HistoryEdit, IdemKey, Message, Params, ParentRef, Recovery, Request,
        RequestHash, RequestRecord, Resolution, Role, RunId, RunInput, Seq, Signal, Splice, State,
        Step, StopReason, StoredCall, Tag, Timestamp, ToolCall, ToolOutcome, Usage, Verdict, Wait,
        WaitId,
    };
    use serde_json::json;

    use super::*;
    use crate::trace::{
        Param, TraceRecord, TraceSurface, TraceTier, format_event_params, format_state, format_step,
    };
    use crate::ui::{
        CliConfig, MAX_PREVIEW_CHARS, RenderMode, SlashCommand, UserInput, WaitAction,
        format_trace_record, parse_cli, parse_user_input, parse_wait_action, sanitize_single_line,
    };

    fn strip_ansi(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut chars = input.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    #[test]
    fn parse_cli_flags_and_errors() {
        assert_eq!(parse_cli(Vec::<&str>::new()), Ok(CliConfig::default()));
        assert_eq!(
            parse_cli(["--demo", "--plain", "--trace=lifecycle"]),
            Ok(CliConfig {
                demo: true,
                plain: true,
                trace_filter: TraceFilter::Lifecycle,
                help: false,
            })
        );
        assert_eq!(
            parse_cli(["--trace", "states"]),
            Ok(CliConfig {
                demo: false,
                plain: false,
                trace_filter: TraceFilter::States,
                help: false,
            })
        );
        assert_eq!(
            parse_cli(["-h"]),
            Ok(CliConfig {
                help: true,
                ..CliConfig::default()
            })
        );
        assert!(parse_cli(["--trace"]).is_err());
        assert!(parse_cli(["--trace=verbose"]).is_err());
        assert!(parse_cli(["--bogus"]).is_err());
    }

    #[test]
    fn parse_user_input_commands_attachments_and_prompts() {
        assert_eq!(parse_user_input("   \n"), UserInput::Empty);
        assert_eq!(
            parse_user_input("calc 6 * 7"),
            UserInput::Prompt {
                text: "calc 6 * 7".into(),
                attachments: Vec::new(),
            }
        );
        assert_eq!(
            parse_user_input("/help"),
            UserInput::Command(SlashCommand::Help)
        );
        assert_eq!(
            parse_user_input("/status"),
            UserInput::Command(SlashCommand::Status)
        );
        assert_eq!(
            parse_user_input("/notes"),
            UserInput::Command(SlashCommand::Notes)
        );
        assert_eq!(
            parse_user_input("/replay"),
            UserInput::Command(SlashCommand::Replay)
        );
        assert_eq!(
            parse_user_input("/demo"),
            UserInput::Command(SlashCommand::Demo)
        );
        assert_eq!(
            parse_user_input("/quit"),
            UserInput::Command(SlashCommand::Quit)
        );
        assert_eq!(
            parse_user_input("/trace"),
            UserInput::Command(SlashCommand::Trace(None))
        );
        assert_eq!(
            parse_user_input("/trace lifecycle"),
            UserInput::Command(SlashCommand::Trace(Some(TraceFilter::Lifecycle)))
        );
        assert!(matches!(
            parse_user_input("/trace bad"),
            UserInput::Command(SlashCommand::Invalid(_))
        ));
        assert!(matches!(
            parse_user_input("/attach doc:spec"),
            UserInput::Command(SlashCommand::Invalid(_))
        ));
        match parse_user_input("/attach doc:spec bg check totals") {
            UserInput::Prompt { text, attachments } => {
                assert_eq!(text, "bg check totals");
                assert_eq!(attachments.len(), 1);
                assert_eq!(attachments[0].reference, "doc:spec");
                assert_eq!(attachments[0].media_type, "application/pdf");
                assert_eq!(attachments[0].name, "spec.pdf");
            }
            other => panic!("unexpected parse result: {other:?}"),
        }
    }

    #[test]
    fn parse_wait_action_all_variants() {
        assert_eq!(parse_wait_action("a"), Ok(WaitAction::Approve));
        assert_eq!(parse_wait_action("APPROVE"), Ok(WaitAction::Approve));
        assert_eq!(
            parse_wait_action("r"),
            Ok(WaitAction::Reject("rejected by operator".into()))
        );
        assert_eq!(
            parse_wait_action("reject too risky"),
            Ok(WaitAction::Reject("too risky".into()))
        );
        assert_eq!(parse_wait_action("e"), Ok(WaitAction::Expire));
        assert_eq!(parse_wait_action("cancel"), Ok(WaitAction::Cancel));
        assert!(parse_wait_action("").is_err());
        assert!(parse_wait_action("maybe").is_err());
    }

    #[test]
    fn sanitize_single_line_escapes_and_truncates_utf8() {
        let dirty = "line1\nline2\r\t\x1b[31mred\x00";
        let clean = sanitize_single_line(dirty, MAX_PREVIEW_CHARS);
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\r'));
        assert!(!clean.contains('\t'));
        assert!(!clean.contains('\x1b'));
        assert!(clean.contains("\\n"));
        assert!(clean.contains("\\r"));
        assert!(clean.contains("\\t"));

        let multi = "🦀".repeat(40);
        let truncated = sanitize_single_line(&multi, 10);
        assert!(!truncated.contains('\n'));
        assert!(truncated.ends_with(&format!("...({}B)", multi.len())));
        assert_eq!(
            truncated.chars().take(10).collect::<String>(),
            "🦀".repeat(10)
        );
    }

    #[test]
    fn ansi_and_plain_trace_formatting_match_and_stay_single_line() {
        let state_rec = TraceRecord::State {
            to: "tools",
            prev: "gate",
            via: "tool_gated",
            run: "chat-1".into(),
            seq: 5,
            turn: 1,
            usage_in: 7,
            usage_out: 4,
            waits: 0,
            tainted: false,
            next_step: "execute(calls=[c1])".into(),
        };
        let plain_state = format_trace_record(RenderMode::Plain, &state_rec);
        let ansi_state = format_trace_record(RenderMode::AnsiTui, &state_rec);
        assert!(!plain_state.contains('\n') && !plain_state.contains('\r'));
        assert!(!ansi_state.contains('\n') && !ansi_state.contains('\r'));
        assert_eq!(strip_ansi(&ansi_state), plain_state);

        for (surface, tier) in [
            (TraceSurface::Event, TraceTier::Standard),
            (TraceSurface::Delta, TraceTier::Standard),
            (TraceSurface::ToolSource, TraceTier::Plumbing),
            (TraceSurface::Clock, TraceTier::Plumbing),
            (TraceSurface::Hook, TraceTier::Primary),
        ] {
            let cb_rec = TraceRecord::Callback {
                surface,
                method: "test",
                tier,
                params: vec![
                    Param::raw("run", "chat-1"),
                    Param::quoted("note", "a\nb\tc"),
                ],
            };
            let plain = format_trace_record(RenderMode::Plain, &cb_rec);
            let ansi = format_trace_record(RenderMode::AnsiTui, &cb_rec);
            assert!(!plain.contains('\n') && !plain.contains('\r'));
            assert!(!ansi.contains('\n') && !ansi.contains('\r'));
            assert_eq!(strip_ansi(&ansi), plain);
        }
    }

    #[test]
    fn exhaustive_state_step_and_event_formatters() {
        let states = [
            State::Start,
            State::Compose,
            State::Model,
            State::Gate,
            State::Tools,
            State::Verify,
            State::Suspended,
            State::Closing,
            State::Done,
            State::Stopped,
            State::Failed,
        ];
        let state_names: Vec<&str> = states.into_iter().map(format_state).collect();
        assert_eq!(state_names, ALL_STATES);

        let steps = [
            Step::Start,
            Step::Compose { model: "m".into() },
            Step::LoseModel,
            Step::Gate {
                calls: vec![CallId::new("c1")],
            },
            Step::Execute {
                calls: vec![CallId::new("c1"), CallId::new("c2")],
            },
            Step::LoseTools {
                calls: vec![CallId::new("c1")],
            },
            Step::Verify {
                output: "hello".into(),
            },
            Step::Close,
            Step::Sleep {
                until: Timestamp::new(500),
            },
            Step::Park,
            Step::End,
            Step::Limit {
                reason: StopReason::MaxTurns,
            },
        ];
        for step in &steps {
            let text = format_step(step);
            assert!(!text.is_empty() && !text.contains('\n') && !text.contains('\r'));
        }

        let msg = support::message(Role::User, "line1\nline2");
        let request_hash = RequestHash::of(&Request {
            model: "m".into(),
            messages: vec![msg.clone()],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            response_format: None,
        });
        let events = vec![
            Event::RunStarted {
                input: RunInput {
                    messages: vec![msg.clone()],
                },
                pin: support::pin(),
                parent: Some(ParentRef {
                    run: RunId::new("p1"),
                }),
                tainted: false,
                stored: Some(Box::new(StoredCall {
                    call: ToolCall {
                        id: CallId::new("c0"),
                        name: "calc".into(),
                        arguments: json!({"expr": "1+1"}),
                        invalid: None,
                    },
                    tags: vec![Tag {
                        key: "approval_id".into(),
                        value: "ap-0".into(),
                    }],
                })),
            },
            Event::RunClaimed {
                epoch: Epoch::new(1),
            },
            Event::BeforeRunPassed,
            Event::HistoryEdited {
                hook: "compact".into(),
                edit: HistoryEdit {
                    from: 0,
                    to: 2,
                    insert: vec![msg.clone()],
                    source: Some("compact".into()),
                    usage: Usage::default(),
                },
            },
            Event::ModelStarted {
                turn: 1,
                attempt: 0,
                request: RequestRecord {
                    model: "m".into(),
                    params: Some(Params {
                        max_tokens: Some(128),
                        temperature: None,
                        response_format: None,
                    }),
                    tools: Some(Vec::new()),
                    edits: vec![Splice {
                        from: 0,
                        to: 0,
                        with: vec![msg.clone()],
                    }],
                    settings: None,
                    hash: request_hash,
                },
            },
            Event::ModelDone {
                turn: 1,
                reply: Message {
                    tool_calls: vec![ToolCall {
                        id: CallId::new("c1"),
                        name: "calc".into(),
                        arguments: json!({}),
                        invalid: None,
                    }],
                    ..support::message(Role::Assistant, "ok")
                },
                usage: support::tokens(4, 2),
                finish: FinishReason::ToolCalls,
            },
            Event::ModelFailed {
                turn: 1,
                class: ErrorClass::Transient,
                recovery: Recovery::Retry {
                    after: Duration::from_millis(200),
                },
                hook: Some("default_recover".into()),
                usage: Usage::default(),
                message: "upstream\nerror".into(),
            },
            Event::ModelLost { turn: 1 },
            Event::ToolGated {
                call: CallId::new("c1"),
                decision: Decision::Await {
                    wait: Wait::Approval {
                        id: WaitId::new("w1"),
                        call: CallId::new("c1"),
                    },
                },
                by: Some("require_approval".into()),
                tags: vec![Tag {
                    key: "policy".into(),
                    value: "require_approval".into(),
                }],
                arguments: Some(json!({"expr": "6 * 7"})),
            },
            Event::ToolStarted {
                call: CallId::new("c1"),
                effect: Effect::Read,
                key: IdemKey::new("k1"),
                untrusted: false,
            },
            Event::ToolDone {
                call: CallId::new("c1"),
                outcome: ToolOutcome::Ok {
                    content: "42".into(),
                    meta: Some(json!({"spill": "mem"})),
                },
                untrusted: false,
            },
            Event::ToolLost {
                call: CallId::new("c1"),
                cancelled: Some(Cancelled {
                    detail: Some("stop\npressed".into()),
                }),
                noted: true,
            },
            Event::ToolAwaited {
                call: CallId::new("c1"),
                wait: Wait::Connector {
                    id: WaitId::new("w2"),
                    call: CallId::new("c1"),
                },
                tags: vec![Tag {
                    key: "connector_id".into(),
                    value: "mail".into(),
                }],
            },
            Event::WaitResolved {
                wait: WaitId::new("w1"),
                signal: Signal {
                    resolution: Resolution::Approved,
                    by: Some("ops".into()),
                },
            },
            Event::OutputChecked {
                verdict: Verdict::Revise {
                    output: "fix\nit".into(),
                },
                hook: Some("chat_policy".into()),
            },
            Event::RunStopping {
                reason: StopReason::Cancelled,
                hook: None,
                detail: Some("cancelled\nby operator".into()),
            },
            Event::RunEnded {
                reason: StopReason::Completed,
                output: Some("done".into()),
                detail: Some("finished\ncleanly".into()),
            },
            Event::ChildSpawned {
                child: RunId::new("child:r1:c1"),
                key: ChildKey::new("c1"),
                task: ChildTask {
                    prompt: "check".into(),
                },
            },
            Event::ChildSteered {
                child: RunId::new("child:r1:c1"),
                message: "focus".into(),
            },
            Event::ChildCancelRequested {
                child: RunId::new("child:r1:c1"),
            },
            Event::ChildCompleted {
                completion: Completion {
                    child: RunId::new("child:r1:c1"),
                    end_seq: Seq::new(4),
                    reason: StopReason::Completed,
                    output: Some("verified".into()),
                    usage: support::tokens(3, 2),
                    untrusted: false,
                },
            },
            Event::CompletionDelivered {
                child: RunId::new("child:r1:c1"),
                completion: Seq::new(4),
            },
        ];
        assert_eq!(events.len(), 22);
        for event in &events {
            let params = format_event_params(event);
            assert!(!params.is_empty());
            for param in params {
                assert!(!param.value.contains('\n') && !param.value.contains('\r'));
            }
        }
    }

    #[test]
    fn eval_expr_arithmetic_and_errors() {
        assert_eq!(backend::eval_expr("6 * 7"), Ok("42".into()));
        assert_eq!(backend::eval_expr("(2 + 3) * -4"), Ok("-20".into()));
        assert_eq!(backend::eval_expr("7 / 2"), Ok("3.5".into()));
        assert!(backend::eval_expr("1 / 0").is_err());
        assert!(backend::eval_expr("1 +").is_err());
    }

    #[test]
    fn demo_plain_and_ansi_cover_all_states_callbacks_replay_and_redaction() {
        for mode in [RenderMode::Plain, RenderMode::AnsiTui] {
            let tracer = Tracer::to_buffer(mode, mode, TraceFilter::All);
            let mut session = ChatSession::with_tracer(tracer.clone(), false);
            session.run_demo().expect("demo succeeds");

            let trace_lines = tracer.trace_lines();
            assert!(!trace_lines.is_empty());
            assert_eq!(trace_lines, tracer.captured_trace());
            for line in &trace_lines {
                assert!(!line.contains('\n') && !line.contains('\r'));
                let plain = strip_ansi(line);
                assert!(
                    plain.starts_with("state=") || plain.starts_with("callback="),
                    "unexpected trace line: {plain}"
                );
                assert!(
                    !plain.contains("ada@example.com"),
                    "PII leaked into trace: {plain}"
                );
            }

            let plain_traces: Vec<String> = trace_lines.iter().map(|l| strip_ansi(l)).collect();
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.starts_with("callback=engine.text ") && l.contains("changed=true")),
                "expected engine.text changed=true"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.starts_with("callback=engine.value ") && l.contains("changed=true")),
                "expected engine.value changed=true"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.starts_with("callback=compactor.summarize ")
                        && l.contains("status=ok")),
                "expected compactor.summarize during demo"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.starts_with("callback=delta.text ")),
                "expected streamed delta.text during demo"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.starts_with("callback=tool_source.specs "))
                    && plain_traces
                        .iter()
                        .any(|l| l.starts_with("callback=tool_source.resolve ")),
                "expected tool_source.specs and tool_source.resolve during demo"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.contains("kind=output_checked") && l.contains("revise(")),
                "expected Verdict::Revise in output_checked"
            );
            assert!(
                plain_traces
                    .iter()
                    .any(|l| l.contains("kind=tool_gated") && l.contains("by=deny_tainted")),
                "expected DenyTainted denial"
            );

            let ui_lines = tracer.ui_lines();
            assert!(!ui_lines.is_empty());
            let plain_ui: Vec<String> = ui_lines.iter().map(|l| strip_ansi(l)).collect();
            for entry in &plain_ui {
                for sub in entry.lines() {
                    assert!(
                        !sub.starts_with("state=") && !sub.starts_with("callback="),
                        "trace leaked into stdout UI: {sub}"
                    );
                }
            }
            assert!(
                !plain_ui
                    .iter()
                    .any(|l| l.contains("run=chat-7") && l.contains("state=done")),
                "cancelled run must not display done assistant output"
            );
            assert!(
                !plain_ui
                    .iter()
                    .any(|l| l.contains("run=chat-8") && l.contains("state=done")),
                "failed run must not display done assistant output"
            );
        }
    }

    #[test]
    fn split_rendering_ansi_stdout_and_plain_stderr_log() {
        assert_eq!(
            ui::detect_render_mode(true, false, Some("xterm-256color"), false),
            RenderMode::AnsiTui
        );
        assert_eq!(
            ui::detect_render_mode(false, false, Some("xterm-256color"), false),
            RenderMode::Plain
        );
        assert_eq!(
            ui::detect_render_mode(true, true, Some("xterm-256color"), false),
            RenderMode::Plain
        );
        assert_eq!(
            ui::detect_render_mode(true, false, Some("dumb"), false),
            RenderMode::Plain
        );
        assert_eq!(
            ui::detect_render_mode(true, false, Some("xterm-256color"), true),
            RenderMode::Plain
        );

        let worst_banner = strip_ansi(&ui::format_banner(
            RenderMode::AnsiTui,
            RenderMode::Plain,
            TraceFilter::Lifecycle,
        ));
        assert!(worst_banner.contains("ui=ansi log=plain trace=lifecycle"));
        for line in worst_banner.lines() {
            assert!(
                line.chars().count() <= 80,
                "banner line exceeded 80 cols ({}): {line}",
                line.chars().count()
            );
        }

        let tracer = Tracer::to_buffer(RenderMode::AnsiTui, RenderMode::Plain, TraceFilter::All);
        let mut session = ChatSession::with_tracer(tracer.clone(), false);
        session.print_banner();
        session.run_demo().expect("demo succeeds");

        let ui_lines = tracer.ui_lines();
        assert!(!ui_lines.is_empty());
        assert!(ui_lines.iter().any(|l| l.contains('\x1b')));
        let plain_ui: Vec<String> = ui_lines.iter().map(|l| strip_ansi(l)).collect();
        assert!(
            plain_ui
                .iter()
                .any(|l| l.contains("ui=ansi log=plain trace=all"))
        );
        assert!(plain_ui.iter().any(|l| l.contains("ui=ansi log=plain")));
        for entry in &plain_ui {
            for sub in entry.lines() {
                assert!(
                    !sub.starts_with("state=") && !sub.starts_with("callback="),
                    "trace line leaked into ui_lines: {sub}"
                );
            }
        }

        let trace_lines = tracer.trace_lines();
        assert!(!trace_lines.is_empty());
        assert_eq!(trace_lines, tracer.captured_trace());
        for line in &trace_lines {
            assert!(!line.contains('\n') && !line.contains('\r'));
            assert!(
                !line.contains('\x1b'),
                "ANSI escape leaked into plain trace stream: {line:?}"
            );
            assert!(
                line.starts_with("state=") || line.starts_with("callback="),
                "non-trace line leaked into trace stream: {line}"
            );
            assert!(!line.contains("chat="));
            assert!(!line.contains("╭─"));
            assert!(!line.contains("you>"));
            assert!(!line.contains("approve ["));
            assert!(!line.contains("[status]"));
            assert!(
                !line.contains("ada@example.com"),
                "raw email leaked into trace stream: {line}"
            );
        }
    }

    #[test]
    fn interactive_prompts_and_invalid_approval_hints_stay_on_stdout() {
        let script = "save buy milk\nwat\na\n/quit\n";
        let tracer = Tracer::to_buffer(RenderMode::AnsiTui, RenderMode::Plain, TraceFilter::All);
        let mut session = ChatSession::with_tracer(tracer.clone(), true);
        let mut cursor = Cursor::new(script.as_bytes());
        session
            .run_interactive(&mut cursor)
            .expect("interactive session succeeds");

        assert_eq!(session.notes.list(), vec!["buy milk".to_owned()]);
        let ui_plain: Vec<String> = tracer.ui_lines().iter().map(|l| strip_ansi(l)).collect();
        assert!(ui_plain.iter().any(|l| l == "you> "));
        assert!(ui_plain.iter().any(|l| l == "approve [a/r/e/c]> "));
        assert!(
            ui_plain
                .iter()
                .any(|l| l.contains("enter [a]pprove, [r]eject [reason], [e]xpire, or [c]ancel"))
        );

        let trace_lines = tracer.trace_lines();
        assert!(!trace_lines.is_empty());
        for line in &trace_lines {
            assert!(!line.contains('\x1b'));
            assert!(line.starts_with("state=") || line.starts_with("callback="));
            assert!(!line.contains("you>"));
            assert!(!line.contains("approve ["));
            assert!(!line.contains("enter [a]pprove"));
        }
    }

    #[test]
    fn piped_session_handles_calc_approval_and_quit() {
        let script = "hello from ada@example.com\ncalc 6 * 7\nsave buy milk\na\n/quit\n";
        let tracer = Tracer::to_buffer(RenderMode::Plain, RenderMode::Plain, TraceFilter::All);
        let mut session = ChatSession::with_tracer(tracer.clone(), false);
        let mut cursor = Cursor::new(script.as_bytes());
        session
            .run_piped(None, &mut cursor)
            .expect("piped session succeeds");

        assert_eq!(session.notes.list(), vec!["buy milk".to_owned()]);
        assert_eq!(session.verify_replay().expect("replay matches"), 3);
        let trace_lines = tracer.trace_lines();
        assert!(!trace_lines.is_empty());
        for line in &trace_lines {
            assert!(!line.contains('\n') && !line.contains('\r'));
            assert!(!line.contains('\x1b'));
            assert!(line.starts_with("state=") || line.starts_with("callback="));
            assert!(!line.contains("ada@example.com"));
        }
        let ui_lines = tracer.ui_lines();
        assert!(ui_lines.iter().any(|l| l.contains("calc => 42")));
        assert!(
            ui_lines
                .iter()
                .any(|l| l.contains("saved note #1: buy milk"))
        );
        for line in &ui_lines {
            assert!(!line.starts_with("state=") && !line.starts_with("callback="));
        }
    }
}
