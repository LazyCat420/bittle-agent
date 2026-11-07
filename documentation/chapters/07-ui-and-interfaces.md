---
part: Runtime & Pipeline
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:static/index.html, bittle-agent:static/js/agent-ui.js, bittle-agent:app/main.py, bittle-agent:mcp/bittle.json, bittle-agent:documentation/serve.py
---

# UI and interfaces

## Control panel

`static/index.html` is a single-page 3D control deck served at `/` (and `/ui`). It starts
in **SIM**; the REAL HARDWARE toggle is inert unless the backend is armed. The header
carries an E-STOP, a controlled (two-stage deceleration) stop and a clear-E-stop action;
the drive pad sends gait commands, and the timeline can rewind, step, loop and save a
moveset.

Tabs:

| Tab | What it shows |
|---|---|
| GLM Agent | Chat with the local-model harness; training mode exposes trainer tools |
| Primitives | Named joint primitives with parameters |
| Movesets & Replay | Saved sequences, playback and timeline control |
| Joints | Per-joint sliders bounded by the effective safe ranges |
| Skills & Gaits | Whitelisted skills, locomotion flag, ack requirement |
| Training | Trainer health, runs, benchmarks, recorded GLM cycles |
| Activity | Recent commands, refusals and agent steps |

`static/js/viewer.js` renders the URDF-derived model with isometric/front/side/top
cameras and a wireframe toggle; `agent-ui.js`, `training-dash.js`, `obstacle_course.js`
and `builtin_movesets.js` drive the other tabs.

## REST API

The API is grouped by concern (`app/main.py`):

- **Status/limits:** `/health`, `/api/status`, `/api/joints`, `/api/joints/state`,
  `/api/skills`, `/api/profiles`.
- **Motion:** `/api/move`, `/api/skill`, `/api/preview`, `/api/sequence`,
  `/api/estop`, `/api/estop/clear`, `/api/stop/controlled`.
- **Skill lifecycle:** `/api/skills/draft`, `/validate`, `/simulate`, `/canary`,
  `/manifests`, `/approve`, `/promote`, `/run-approved`.
- **Movesets/library:** `/api/movesets`, `/save`, `/play`, `/api/library`,
  `/api/primitives`, `/api/compose`, `/api/iterate`, `/api/evaluate`.
- **Obstacles:** `/api/obstacles/presets`, `/layout/{preset}`, `/evaluate`.
- **Agent:** `/api/agent/config`, `/api/agent/step`, `/api/agent/chat`.
- **Training:** `/api/training/health`, `/runs`, `/tasks`, `/run/{id}`,
  `/benchmark/{id}`, `/baselines`, `/compare`, `/sessions`, `/sessions/live`,
  `/sessions/{id}`, `/rollout/{id}`, `/artifact/{id}/{name}`, `/baselines/{name}/rollout`.
- **Docs:** `/documentation` and `/documentation/` serve the generated `index.html`
  (503 with the build command when it is missing); `/documentation/media` is a static
  mount.

Errors are structured: `{"error", "reason", "detail"}` with `400` invalid, `403` target
blocked, `409` E-stop, `429` rate limit.

## MCP tools

`mcp/bittle.json` is the manifest lazy-agent-service loads. It declares 13 tools:

`bittle_list_capabilities`, `bittle_status`, `bittle_do_skill`, `bittle_move_joints`,
`bittle_estop`, `bittle_execute_sequence`, `bittle_save_moveset`,
`bittle_list_primitives`, `bittle_compose_move`, `bittle_iterate_move`,
`bittle_evaluate_move`, `bittle_list_library`, `bittle_load_moveset`.

Read-only tools are tier 0; motion tools describe their safety preconditions in the
description so a model reads the limits before calling. `mcp/client.py` is the local
client used for testing the same surface.

## Documentation interfaces

- `python3 documentation/build_docs.py` writes `documentation/index.html` from the 13
  chapters plus the two graphs and the ledger; `--check` fails when it is stale and
  `--status` prints front matter as JSON.
- `python3 documentation/serve.py` serves the docs locally.
- The app serves the same built page at `/documentation` so the panel and the TDD share
  one artifact.
