---
part: Runtime & Pipeline
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/agent.py, bittle-agent:app/training_tools.py, bittle-agent:app/training_sessions.py, bittle-agent:app/research_tools.py, bittle-agent:trainer/store/runs.py, bittle-agent:trainer/eval/gates.py
---

# Modules and services

## Control-plane modules (`app/`)

| Module | Responsibility | Key symbols |
|---|---|---|
| `main.py` | FastAPI app, routes, static mounts, docs route, error mapping | `app`, `lifespan` |
| `config.py` | Frozen `Settings` from env with safe defaults | `Settings`, `settings` |
| `controller.py` | Owns both backends, target resolution, command dispatch | `Controller`, `TargetUnavailable` |
| `safety.py` | E-stop, controlled stop, rate limiter, limit/whitelist validation | `SafetyValidator`, `RateLimiter`, `ValidatedMove` |
| `protocol.py` | OpenCat ASCII/binary token encoders | `encode_ascii`, `encode_binary`, `encode_joint_move` |
| `joints.py` | Joint map, firmware/wire limit intersection, profiles | `Joint`, `get_active_profile` |
| `profiles.py` | Hardware profile loading (`hardware_profiles/*.json`) | profile selection |
| `skills.py` | Whitelisted firmware skills, `locomotes` flag | `Skill`, `resolve` |
| `agent.py` | Local-model tool loop and harness | `GLMAgentHarness` |
| `training_tools.py` | Trainer-facing tool surface | `TrainingTools` |
| `training_sessions.py` | Records training-mode chat cycles for the dashboard | `TrainingSession`, `SessionRecorder` |
| `trainer_client.py` | HTTP client for `trainer/service.py` | `TrainerClient`, `TrainerUnavailable` |
| `research_tools.py` | Web search / arXiv / page-reader tools through lazy-agent-service | `bittle_web_search` |

## Motion modules (`app/motion/`)

`schema.py` defines the skill IR; `validator.py` checks kinematics and envelope;
`compiler.py` turns an IR into a manifest; `lifecycle.py` owns
draft/validate/simulate/canary/approve/promote; `primitives.py` and
`builtin_library.py` provide the named building blocks; `composer.py` composes and
iterates movesets; `obstacles.py` holds course layouts, terrain-clearance evaluation,
stair-climb simulation and ground-contact geometry.

## Backends (`app/backends/`)

`base.py` is the `Backend` protocol; `sim.py` is the always-connected default that keeps
joint state in memory; `serial_backend.py` opens the serial device, uses one lock, and is
only imported and constructed when `allow_real_hardware` is true.

## Trainer modules (`trainer/`)

| Module | Responsibility |
|---|---|
| `config.py` | Strict pydantic config: reward weights, commands, domain randomisation, terrain, PPO, reflexes, observations |
| `env/` | Gym-style environment (`cpu_env.py`, `gpu_env.py`), terrain, observation spec, domain randomisation |
| `train/` | PPO (`ppo.py`), run entrypoint (`run.py`), smoke and bar-eval helpers |
| `eval/` | Evaluator, gates (`gates.py`), benchmark CLI, rollout, dual-sim comparison, render, suites |
| `policy/` | MLP policy, wrappers, export, conventional/fly/null reflexes |
| `store/runs.py` | JSON run store (`RunStore`), run IDs and state files |
| `service.py` | FastAPI service: validate config, submit runs, poll, benchmark, compare, artifacts |
| `campaign/driver.py` | Multi-cycle campaign loop over HTTP or in-process |

## Two services, one boundary

- **bittle-agent** (port `8008`, `HOST`/`PORT` env) — control plane, browser panel and
  docs route. It never trains.
- **trainer service** (`trainer/service.py`, run on the GPU box) — RL runs and
  benchmarks. The control plane reaches it only through `app/trainer_client.py`; an
  empty `BITTLE_TRAINER_URL` disables training tools instead of failing requests.

## Test modules

`tests/` covers the control plane (API, agent, safety, motion compiler/validator,
primitives, movesets, obstacles, hardware profiles, docs route). `trainer/tests/` covers
env, terrain, gates, PPO export, reflexes, store/service, campaign, scenes and the
basketball benchmark. Chapter 09 maps each file to the contract it protects.
