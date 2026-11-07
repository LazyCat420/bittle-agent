---
part: Architecture
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/main.py, bittle-agent:app/safety.py, bittle-agent:app/controller.py, bittle-agent:app/protocol.py, bittle-agent:app/trainer_client.py, bittle-agent:trainer/service.py
---

# Execution pipeline

## Motion command path

A command is a single pass through five gates. The order is deliberate: the E-stop
outranks the rate limiter, and validation happens before target resolution so an unsafe
request is refused identically whether the target is `sim` or `real`.

1. **HTTP surface.** `POST /api/move`, `/api/skill`, `/api/sequence`, `/api/movesets/play`
   parse the body into pydantic models. `/api/preview` runs the same path and returns the
   wire bytes without sending.
2. **Safety validation.** `SafetyValidator._assert_operational()` raises `EStopEngaged`
   when the latching E-stop or controlled stop is set; `_assert_rate()` consumes the
   token bucket (`BITTLE_RATE_PER_SEC`, `BITTLE_RATE_BURST`). `validate_move()` rejects
   NaN, unknown joints, and clamps to the active profile envelope; `validate_skill()`
   checks the whitelist and refuses locomotion without `ack_locomotion`.
3. **Target resolution.** `Controller._resolve()` returns the sim backend for `target=sim`.
   For `target=real` it requires `allow_real_hardware`, a matching confirm token when one
   is configured, and a connected serial backend; each failure is a `TargetUnavailable`
   mapped to `403`.
4. **Encoding.** `protocol.encode_ascii()` / `encode_binary()` turn the validated move or
   skill into OpenCat tokens. The binary encoder raises on out-of-range values instead of
   letting `struct.pack('b', …)` wrap them.
5. **Transport.** The backend writes the bytes under one serial lock (OpenCat has no
   command IDs, so interleaved writes cannot be matched to replies) or updates the
   simulated joint state and returns the same `CommandResult` shape.

Every refusal is a structured error; every success reports adjustments
(`wire_clipped`, clamped joints) so the caller can see what was actually sent.

## Skill lifecycle path

`/api/skills/draft` → `SkillIR` → `/api/skills/validate` (`TrajectoryValidator` +
`SkillCompiler`) → `/api/skills/simulate` → `/api/skills/canary` → `/api/skills/approve`
→ `/api/skills/promote`. `SkillLifecycleManager` stores manifests under `storage/`, and
`/api/skills/run-approved` only runs a promoted manifest. Firmware silently ignores
unknown skill names, which reads as a hang, so the whitelist in `app/skills.py` is part
of safety, not convenience.

## Moveset composition path

`/api/compose` → `MovesetComposer.compose_move()` expands named primitives into a joint
timeline; `/api/iterate` adjusts a move against an objective; `/api/evaluate` scores it
(including terrain clearance via `app/motion/obstacles.py`). `/api/movesets/save` writes
JSON under `storage/movesets/`; `/api/movesets/play` re-enters the motion command path.

## Training cycle path

The LLM harness (`app/agent.py`) exposes training tools from `app/training_tools.py`.
A cycle is: read trainer health → submit a run (`POST /runs`, `202`) → poll tasks/runs →
benchmark (`POST /runs/{id}/benchmark`) → compare or roll out a baseline → record the
session in `storage/training_sessions/`. The trainer executes `train/run.py`, stores run
state in its run store, and evaluates the gate suite in `trainer/eval/gates.py`. When
`BITTLE_TRAINER_URL` is empty the tools are absent, not broken.

## Stage table

| Stage | Node | What runs |
|---|---|---|
| 0 | `api_boot` | FastAPI lifespan, sim connect, optional serial connect, static/docs mounts |
| 1 | `safety_gate` | E-stop/rate/limits/whitelist validation |
| 2 | `sim_backend`, `llm_agent` | Transport and the model tool loop |
| 3 | `motion_lifecycle` | IR compile, canary, approval, movesets |
| 4 | `trainer_service` | RL run, benchmark, baselines, artifacts |
| 5 | `docs_build` | Render chapters, graphs and ledger into `index.html` |

The docs build is the only stage that never touches the robot; it reads chapters,
`execution_graph.json`, `data_flow_graph.json` and `tickets.jsonl` and writes one
self-contained page.
