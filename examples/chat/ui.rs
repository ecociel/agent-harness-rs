use ecociel_agent_harness::{PartKind, Usage};

use crate::trace::{TraceFilter, TraceRecord, TraceSurface, TraceTier};

pub const MAX_PREVIEW_CHARS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    AnsiTui,
    Plain,
}

impl RenderMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            RenderMode::AnsiTui => "ansi",
            RenderMode::Plain => "plain",
        }
    }
}

pub fn detect_render_mode(
    is_tty: bool,
    no_color: bool,
    term: Option<&str>,
    force_plain: bool,
) -> RenderMode {
    if force_plain || !is_tty || no_color || term == Some("dumb") {
        RenderMode::Plain
    } else {
        RenderMode::AnsiTui
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliConfig {
    pub demo: bool,
    pub plain: bool,
    pub trace_filter: TraceFilter,
    pub help: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            demo: false,
            plain: false,
            trace_filter: TraceFilter::All,
            help: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliError(pub String);

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub fn parse_cli<I, S>(args: I) -> Result<CliConfig, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut config = CliConfig::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let arg = arg.as_ref();
        match arg {
            "--demo" => config.demo = true,
            "--plain" => config.plain = true,
            "--help" | "-h" => config.help = true,
            "--trace" => {
                let value = iter
                    .next()
                    .ok_or_else(|| CliError("missing value for --trace".into()))?;
                config.trace_filter = parse_trace_filter(value.as_ref())?;
            }
            _ if arg.starts_with("--trace=") => {
                let value = &arg["--trace=".len()..];
                config.trace_filter = parse_trace_filter(value)?;
            }
            other => return Err(CliError(format!("unknown argument: {other}"))),
        }
    }
    Ok(config)
}

fn parse_trace_filter(value: &str) -> Result<TraceFilter, CliError> {
    TraceFilter::parse(value).ok_or_else(|| {
        CliError(format!(
            "invalid trace filter '{value}': expected all, lifecycle, or states"
        ))
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachmentRef {
    pub kind: PartKind,
    pub media_type: String,
    pub name: String,
    pub reference: String,
}

impl AttachmentRef {
    pub fn from_reference(reference: &str) -> Self {
        let lower = reference.to_ascii_lowercase();
        let (kind, media_type, ext) = if lower.starts_with("img:")
            || lower.ends_with(".png")
            || lower.ends_with(".jpg")
            || lower.ends_with(".jpeg")
        {
            (PartKind::Image, "image/png", "png")
        } else if lower.starts_with("audio:") || lower.ends_with(".wav") || lower.ends_with(".mp3")
        {
            (PartKind::Audio, "audio/wav", "wav")
        } else {
            (PartKind::Document, "application/pdf", "pdf")
        };
        let tail = reference
            .rsplit([':', '/'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("attachment");
        let name = if tail.contains('.') {
            tail.to_owned()
        } else {
            format!("{tail}.{ext}")
        };
        Self {
            kind,
            media_type: media_type.into(),
            name,
            reference: reference.to_owned(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Status,
    Notes,
    Replay,
    Demo,
    Trace(Option<TraceFilter>),
    Quit,
    Invalid(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UserInput {
    Empty,
    Prompt {
        text: String,
        attachments: Vec<AttachmentRef>,
    },
    Command(SlashCommand),
}

pub fn parse_user_input(line: &str) -> UserInput {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return UserInput::Empty;
    }
    if !trimmed.starts_with('/') {
        return UserInput::Prompt {
            text: trimmed.to_owned(),
            attachments: Vec::new(),
        };
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let rest = parts.next().map(str::trim).unwrap_or("");
    match cmd {
        "/help" | "/h" => UserInput::Command(SlashCommand::Help),
        "/status" => UserInput::Command(SlashCommand::Status),
        "/notes" => UserInput::Command(SlashCommand::Notes),
        "/replay" => UserInput::Command(SlashCommand::Replay),
        "/demo" => UserInput::Command(SlashCommand::Demo),
        "/quit" | "/exit" | "/q" => UserInput::Command(SlashCommand::Quit),
        "/trace" => {
            if rest.is_empty() {
                UserInput::Command(SlashCommand::Trace(None))
            } else if let Some(filter) = TraceFilter::parse(rest) {
                UserInput::Command(SlashCommand::Trace(Some(filter)))
            } else {
                UserInput::Command(SlashCommand::Invalid(
                    "usage: /trace <all|lifecycle|states>".into(),
                ))
            }
        }
        "/attach" => {
            let mut attach_parts = rest.splitn(2, char::is_whitespace);
            let reference = attach_parts.next().map(str::trim).unwrap_or("");
            let prompt = attach_parts.next().map(str::trim).unwrap_or("");
            if reference.is_empty() || prompt.is_empty() {
                UserInput::Command(SlashCommand::Invalid(
                    "usage: /attach <ref> <prompt>".into(),
                ))
            } else {
                UserInput::Prompt {
                    text: prompt.to_owned(),
                    attachments: vec![AttachmentRef::from_reference(reference)],
                }
            }
        }
        other => UserInput::Command(SlashCommand::Invalid(format!(
            "unknown command '{other}'. Type /help for commands."
        ))),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaitAction {
    Approve,
    Reject(String),
    Expire,
    Cancel,
}

pub fn parse_wait_action(line: &str) -> Result<WaitAction, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err("enter [a]pprove, [r]eject [reason], [e]xpire, or [c]ancel".into());
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let verb = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.next().map(str::trim).unwrap_or("");
    match verb.as_str() {
        "a" | "approve" | "y" | "yes" => Ok(WaitAction::Approve),
        "r" | "reject" | "n" | "no" => {
            let reason = if rest.is_empty() {
                "rejected by operator".into()
            } else {
                rest.to_owned()
            };
            Ok(WaitAction::Reject(reason))
        }
        "e" | "expire" => Ok(WaitAction::Expire),
        "c" | "cancel" => Ok(WaitAction::Cancel),
        _ => Err("enter [a]pprove, [r]eject [reason], [e]xpire, or [c]ancel".into()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatusSnapshot {
    pub runs: usize,
    pub history_len: usize,
    pub total_usage: Usage,
    pub notes: usize,
    pub trace_filter: TraceFilter,
    pub ui_mode: RenderMode,
    pub trace_mode: RenderMode,
}

pub fn sanitize_single_line(text: &str, max_chars: usize) -> String {
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if c.is_control() => {
                for esc in c.escape_default() {
                    escaped.push(esc);
                }
            }
            c => escaped.push(c),
        }
    }
    let char_count = escaped.chars().count();
    if char_count <= max_chars {
        return escaped;
    }
    let cut = escaped
        .char_indices()
        .nth(max_chars)
        .map_or(escaped.len(), |(idx, _)| idx);
    format!("{}...({}B)", &escaped[..cut], text.len())
}

pub fn quote_single_line(text: &str, max_chars: usize) -> String {
    let clean = sanitize_single_line(text, max_chars).replace('"', "\\\"");
    format!("\"{clean}\"")
}

pub fn format_usage() -> String {
    [
        "cargo run --example chat",
        "cargo run --example chat 2> chat.log",
        "cargo run --example chat -- --demo",
        "cargo run --example chat -- --plain --trace=lifecycle",
        "Flags: --demo | --plain | --trace <all|lifecycle|states> | --help",
    ]
    .join("\n")
}

pub fn format_banner(ui_mode: RenderMode, trace_mode: RenderMode, filter: TraceFilter) -> String {
    let mode_line = format!(
        "ui={} log={} trace={} (chat=stdout, trace=stderr)",
        ui_mode.as_str(),
        trace_mode.as_str(),
        filter.as_str()
    );
    let lines = [
        "ecociel-agent-harness :: Live Terminal Chat",
        &mode_line,
        "commands: /help /status /notes /replay /trace /attach /demo /quit",
        "triggers: calc | notes | save | bg | fetch | draft | retry | fail",
    ];
    match ui_mode {
        RenderMode::Plain => lines.join("\n"),
        RenderMode::AnsiTui => render_box("Agent Harness Chat", &lines, "1;36"),
    }
}

pub fn format_help(mode: RenderMode) -> String {
    let lines = [
        "Commands: /help /status /notes /replay /demo /quit",
        "Controls: /trace <all|lifecycle|states>  /attach <ref> <prompt>",
        "Triggers: calc 6 * 7 | notes | save <note> | bg <task>",
        "More:     fetch <topic> | draft <topic> | retry both 6 * 7 | fail",
        "Approval: [a]pprove | [r]eject [reason] | [e]xpire | [c]ancel",
    ];
    match mode {
        RenderMode::Plain => lines.join("\n"),
        RenderMode::AnsiTui => render_box("Help", &lines, "36"),
    }
}

pub fn format_turn_divider(mode: RenderMode, run: &str, turn_index: usize) -> Option<String> {
    match mode {
        RenderMode::Plain => None,
        RenderMode::AnsiTui => Some(format!(
            "\x1b[2;36m─── Turn {turn_index} ({run}) ────────────────────────────────────────\x1b[0m"
        )),
    }
}

pub fn format_trace_record(mode: RenderMode, record: &TraceRecord) -> String {
    match record {
        TraceRecord::State {
            to,
            prev,
            via,
            run,
            seq,
            turn,
            usage_in,
            usage_out,
            waits,
            tainted,
            next_step,
        } => match mode {
            RenderMode::Plain => format!(
                "state={to} prev={prev} via={via} run={run} seq={seq} turn={turn} usage={usage_in}+{usage_out} waits={waits} tainted={tainted} next={next_step}"
            ),
            RenderMode::AnsiTui => format!(
                "\x1b[1;35mstate={to}\x1b[0m prev={prev} via={via} run={run} seq={seq} turn={turn} usage={usage_in}+{usage_out} waits={waits} tainted={tainted} \x1b[1;36mnext={next_step}\x1b[0m"
            ),
        },
        TraceRecord::Callback {
            surface,
            method,
            tier,
            params,
        } => {
            let mut suffix = String::new();
            for param in params {
                suffix.push(' ');
                suffix.push_str(param.key);
                suffix.push('=');
                suffix.push_str(&param.value);
            }
            let prefix = format!("callback={}.{method}", surface.as_str());
            match mode {
                RenderMode::Plain => format!("{prefix}{suffix}"),
                RenderMode::AnsiTui => match tier {
                    TraceTier::Plumbing => format!("\x1b[2;90m{prefix}{suffix}\x1b[0m"),
                    TraceTier::Standard => {
                        let color = surface_color(*surface);
                        format!("\x1b[{color}m{prefix}\x1b[0m{suffix}")
                    }
                    TraceTier::Primary => format!("\x1b[1;35m{prefix}\x1b[0m{suffix}"),
                },
            }
        }
    }
}

fn surface_color(surface: TraceSurface) -> &'static str {
    match surface {
        TraceSurface::Event => "32",
        TraceSurface::Hook => "33",
        TraceSurface::Model
        | TraceSurface::Delta
        | TraceSurface::Tool
        | TraceSurface::ToolSource => "36",
        TraceSurface::Engine => "35",
        TraceSurface::Journal
        | TraceSurface::Clock
        | TraceSurface::Compactor
        | TraceSurface::Waker => "34",
    }
}

pub fn format_chat_user_line(
    mode: RenderMode,
    run: &str,
    text: &str,
    attachments: &[AttachmentRef],
) -> String {
    let quoted = quote_single_line(text, MAX_PREVIEW_CHARS);
    let attach = if attachments.is_empty() {
        String::new()
    } else {
        let refs = attachments
            .iter()
            .map(|a| sanitize_single_line(&a.reference, 32))
            .collect::<Vec<_>>()
            .join(",");
        format!(" attachments=[{refs}]")
    };
    match mode {
        RenderMode::Plain => format!("chat=user run={run} text={quoted}{attach}"),
        RenderMode::AnsiTui => {
            format!("\x1b[1;34mchat=user\x1b[0m run={run} text={quoted}{attach}")
        }
    }
}

pub fn format_approval_card(
    mode: RenderMode,
    run: &str,
    wait_id: &str,
    call_id: &str,
    tool: &str,
    args: &str,
) -> String {
    let clean_args = sanitize_single_line(args, MAX_PREVIEW_CHARS);
    match mode {
        RenderMode::Plain => format!(
            "chat=wait run={run} wait={wait_id} kind=approval call={call_id} tool={tool} args={clean_args}"
        ),
        RenderMode::AnsiTui => {
            let line1 = format!("run={run} wait={wait_id} call={call_id} tool={tool}");
            let line2 = format!("args={clean_args}");
            let line3 = "action: [a]pprove | [r]eject [reason] | [e]xpire | [c]ancel".to_owned();
            render_box("Approval Required", &[&line1, &line2, &line3], "1;33")
        }
    }
}

pub fn format_assistant_card(
    mode: RenderMode,
    run: &str,
    turns: u32,
    usage: Usage,
    text: &str,
) -> String {
    let quoted = quote_single_line(text, 240);
    match mode {
        RenderMode::Plain => format!(
            "chat=assistant run={run} state=done turns={turns} usage={}+{} text={quoted}",
            usage.input, usage.output
        ),
        RenderMode::AnsiTui => {
            let meta = format!(
                "run={run} state=done turns={turns} usage={}+{}",
                usage.input, usage.output
            );
            let clean = sanitize_single_line(text, 240);
            render_box("Assistant", &[&meta, &clean], "1;32")
        }
    }
}

pub fn format_terminal_card(mode: RenderMode, run: &str, state: &str, stop_reason: &str) -> String {
    match mode {
        RenderMode::Plain => {
            format!("chat=system run={run} state={state} stop={stop_reason}")
        }
        RenderMode::AnsiTui => {
            let line = format!("run={run} state={state} stop={stop_reason}");
            let color = if state == "failed" { "1;31" } else { "1;33" };
            render_box("Run Ended", &[&line], color)
        }
    }
}

pub fn format_status_line(mode: RenderMode, status: &StatusSnapshot) -> String {
    let body = format!(
        "runs={} history={} usage={}+{} notes={} trace={} ui={} log={}",
        status.runs,
        status.history_len,
        status.total_usage.input,
        status.total_usage.output,
        status.notes,
        status.trace_filter.as_str(),
        status.ui_mode.as_str(),
        status.trace_mode.as_str(),
    );
    match mode {
        RenderMode::Plain => format!("chat=status {body}"),
        RenderMode::AnsiTui => format!("\x1b[2;37m[status] {body}\x1b[0m"),
    }
}

pub fn format_prompt(mode: RenderMode, label: &str) -> String {
    match mode {
        RenderMode::Plain => format!("{label}> "),
        RenderMode::AnsiTui => format!("\x1b[1;36m{label}>\x1b[0m "),
    }
}

fn render_box(title: &str, lines: &[&str], color: &str) -> String {
    let inner_width = lines
        .iter()
        .map(|line| line.chars().count())
        .chain(std::iter::once(title.chars().count() + 2))
        .max()
        .unwrap_or(20)
        .max(40);
    let top_fill = inner_width.saturating_sub(title.chars().count() + 1);
    let mut out = String::new();
    out.push_str(&format!(
        "\x1b[{color}m╭─ {title} {}╮\x1b[0m\n",
        "─".repeat(top_fill)
    ));
    for line in lines {
        let pad = inner_width.saturating_sub(line.chars().count());
        out.push_str(&format!(
            "\x1b[{color}m│\x1b[0m {line}{} \x1b[{color}m│\x1b[0m\n",
            " ".repeat(pad)
        ));
    }
    out.push_str(&format!(
        "\x1b[{color}m╰{}╯\x1b[0m",
        "─".repeat(inner_width + 2)
    ));
    out
}
