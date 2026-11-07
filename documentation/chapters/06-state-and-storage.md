---
part: Runtime & Pipeline
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/training_sessions.py, bittle-agent:app/profiles.py, bittle-agent:app/config.py, bittle-agent:trainer/store/runs.py, bittle-agent:storage/movesets, bittle-agent:storage/training_sessions
---

# State and storage

## What is in memory, what is on disk

| State | Where | Lifetime | Writer |
|---|---|---|---|
| Active profile | `app/joints.py` + `hardware_profiles/*.json` | process; selected profile persisted by `profiles.py` | `/api/profiles/select` |
| E-stop / controlled stop / rate tokens | `SafetyValidator` | process | `/api/estop`, `/api/estop/clear`, `/api/stop/controlled` |
| Sim joint angles | `SimBackend` | process | every command |
| Validated move | stack-local `ValidatedMove` | one command | `SafetyValidator.validate_move()` |
| Movesets and primitives | `storage/movesets/*.json` | permanent | `/api/movesets/save`, `/api/library` |
| Skill manifests | `storage/` via `SkillLifecycleManager` | permanent | lifecycle routes |
| Training-mode chat sessions | `storage/training_sessions/` | permanent | `SessionRecorder` |
| Trainer runs | `runs/` on the trainer box (`TRAINER_RUNS_DIR`) | permanent | `RunStore` |

There is no database in bittle-agent. Everything durable is a JSON file, which keeps a
single-container deployment reproducible and lets a run directory be copied as evidence.

## Hardware profiles

`hardware_profiles/` ships three profiles: `bittle-standard-biboard-v1-p1s.json`,
`bittle-standard-nyboard-v1-p1s.json` and `bittle-tail-installed-nyboard-v1-p1s.json`.
A profile carries joint indices, firmware limits and middle shifts; the effective safe
range is the intersection of the firmware table and the wire encoding range, so switching
a profile changes `/api/joints` without changing code. The tail profile exists because a
tail narrows the tail-joint envelope (±85, not ±125).

## Settings

`app/config.py` builds a frozen `Settings` from env at import time. The safety-relevant
defaults are the closed ones: `BITTLE_ALLOW_REAL_HARDWARE` off, `BITTLE_CONFIRM_TOKEN`
empty, `BITTLE_ALLOW_LOCOMOTION` on (but every gait still needs `ack_locomotion`),
rate 8/s with burst 16. `requires_confirm_token` is a property so a deployment that arms
hardware without a token gets an explicit startup warning.

## Trainer run store

`RunStore` (`trainer/store/runs.py`) is the source of truth for training:

```
runs/
  index.json                    rebuilt from run directories
  baselines/<gait>/report.json  replayed OpenCat gait reports
  <run_id>/
    config.json                 resolved TrainConfig
    state.json                  status, progress, error, timestamps
    metrics.json                reward-curve summary
    curves.jsonl                one line per eval point
    policy/policy.npz           weights + normaliser + observation layout
    benchmark/<suite>@<ver>/report.json
    benchmark/<suite>@<ver>/rollouts/seed_N.json
    train.log
```

Statuses are `queued`, `training`, `trained`, `benchmarking`, `done`, `failed`,
`cancelled`. Writes go through a temp file and `os.replace`, and `update_state` is
serialised by an `RLock` because the job loop, fake job threads and request handlers all
mutate `state.json`. bittle-agent caches run ids only; the trainer owns the files.

## Data-flow contract

`documentation/data_flow_graph.json` names these stores and their writers/readers. The
important invariant: `controller_state`, `validated_moves` and `joint_state` never leave
the process, while `movesets` and `training_runs` outlive it. A store whose writer or
reader is not a declared execution node fails graph validation.
