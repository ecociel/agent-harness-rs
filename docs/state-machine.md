# State machine

A run is always in one state. Its journal is replayed from `start`, and each
recorded event must be legal from the current state. `legal(from, event)` checks
the event's kind against `EDGES` in `src/state.rs`. The destination is chosen
later, when the event is folded.

The live states are `compose`, `model`, `gate`, `tools`, `verify`, `suspended`
and `closing`. The terminal states `done`, `stopped` and `failed` accept
`child_completed` and stay there. `start` accepts only `run_started`.

<!-- transitions -->
| From | Event | To |
|---|---|---|
| `start` | `run_started` | `compose` |
| `compose` | `history_edited` | `compose` |
| `compose` | `model_started` | `model` |
| `compose` | `child_spawned` | `compose` |
| `compose` | `child_completed` | `compose` |
| `model` | `model_done` | `gate`, `verify`, `compose`, `closing` |
| `model` | `model_failed` | `compose`, `suspended`, `closing` |
| `model` | `model_lost` | `compose` |
| `model` | `child_completed` | `model` |
| `gate` | `tool_gated` | `gate`, `tools`, `suspended`, `compose`, `closing` |
| `gate` | `child_completed` | `gate` |
| `tools` | `tool_started` | `tools` |
| `tools` | `tool_done` | `tools`, `compose`, `suspended`, `closing` |
| `tools` | `tool_lost` | `tools`, `gate`, `compose`, `suspended` |
| `tools` | `child_spawned` | `tools` |
| `tools` | `child_completed` | `tools` |
| `verify` | `output_checked` | `compose`, `closing` |
| `verify` | `child_completed` | `verify` |
| `suspended` | `wait_resolved` | `suspended`, `gate`, `tools`, `compose` |
| `suspended` | `child_completed` | `suspended`, `gate`, `tools`, `compose` |
| `closing` | `run_ended` | `done`, `stopped`, `failed` |
| `closing` | `child_completed` | `closing` |
| `done` | `child_completed` | `done` |
| `stopped` | `child_completed` | `stopped` |
| `failed` | `child_completed` | `failed` |
<!-- /transitions -->

Every live state also takes `run_claimed`, and every live state except `closing`
takes `run_stopping` into `closing`.

A `suspended` run leaves on `wait_resolved`, which names the wait by its id.
`child_spawned` stays in `compose` or `tools`. `child_completed` is legal from
every state except `start`. It stays put, except a `suspended` parent parked
on `Wait::Child` for that child settles. `child_steered`,
`child_cancel_requested` and `completion_delivered` are not legal from any
state yet.
