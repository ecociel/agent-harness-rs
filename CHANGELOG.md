# Changelog

## 0.4.0

Workspace version bump for the state-machine and callback audit in [#69](https://github.com/ecociel/agent-harness-rs/issues/69).
`0.3.0` on crates.io already shipped without these fixes, so this release carries the audit work.

### Breaking

- `EventSink::emit` takes `&self` and `&RunId` (was `&mut self` only). Child start, parent completion, and catch-up now emit the same records as other journal writes.
- `start_child` always journals at `Epoch(0)` (no parent claim epoch parameter).
- `HookList::before_tool` / `check_output` compose by severity across primary and fallback hooks instead of first-`Some`-wins.
- `SCHEMA_VERSION` is `2` (`BeforeRunPassed`, `ModelDone.finish`, and related fields).

### Fixed

- Epoch fencing on journal idempotency, claim recompute after conflict, and child journals that no longer fence permanently after parent resume.
- `before_run` runs once before turn 1 against journaled scrubbed history.
- Wait and call transitions: claim leaves waits/calls alone, scoped idempotency keys, granted gates, child wait clearance, deferred user messages past tool replies, unique `CallId`s.
- Compaction keys use `target_turn`; fail when `compact_now` has no plan; deduped fallbacks with index-based progression.
- Journal pre-fold validation and conflict when taint or usage drifts before model/tool start.
- Run and child outputs only on `StopReason::Completed`; child usage credited as deltas; redaction and fenced parent completion paths notify the parent.
- Noted cleanups: `RunEnded.reason`, timer waits with `CallId`, `WrapTool` observe path, `EDGES`, schema checks, `NoSuchRun`, per-turn context edit cap.
- Consider follow-ups: execute refusal journaling, `Response.finish` stop reasons, sliding compact tool accounting, scrub-once requests, sleep remaining duration, background retry and steer targeting.
