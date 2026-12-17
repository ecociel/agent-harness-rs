# State machine

A run is always in one state. Its journal is replayed from `start`, and each
recorded event must be legal from the current state. `legal(from, event)` checks
the event's kind against `EDGES` in `src/state.rs`. The destination is chosen
later, when the event is folded.

The live states are `compose`, `model`, `gate`, `tools`, `verify`, `suspended`
and `closing`. The terminal states `done`, `stopped` and `failed` accept no
events. `start` accepts only `run_started`.

<!-- transitions -->
| From | Event | To |
|---|---|---|
| `start` | `run_started` | `compose` |
| `compose` | `history_edited` | `compose` |
| `compose` | `model_started` | `model` |
| `compose` | `child_spawned` | `compose` |
| `model` | `model_done` | `gate`, `verify`, `compose`, `closing` |
| `model` | `model_failed` | `compose`, `suspended`, `closing` |
| `model` | `model_lost` | `compose` |
| `gate` | `tool_gated` | `gate`, `tools`, `suspended`, `compose`, `closing` |
| `tools` | `tool_started` | `tools` |
| `tools` | `tool_done` | `tools`, `compose`, `suspended`, `closing` |
| `tools` | `tool_lost` | `tools`, `gate`, `compose`, `suspended` |
| `tools` | `child_spawned` | `tools` |
| `verify` | `output_checked` | `compose`, `closing` |
| `suspended` | `wait_resolved` | `suspended`, `gate`, `tools`, `compose` |
| `closing` | `run_ended` | `done`, `stopped`, `failed` |
<!-- /transitions -->

Every live state also takes `run_claimed`, and every live state except `closing`
takes `run_stopping` into `closing`.

A `suspended` run leaves on `wait_resolved`, which names the wait by its id.
`child_spawned` stays in `compose` or `tools`. `child_steered`,
`child_cancel_requested`, `child_completed` and `completion_delivered` are
not legal from any state yet.
