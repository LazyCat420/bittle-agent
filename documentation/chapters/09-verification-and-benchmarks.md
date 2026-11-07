---
part: Operations & Quality
type: reference
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:tests, bittle-agent:trainer/tests, bittle-agent:trainer/eval/gates.py, bittle-agent:trainer/tests/golden_flat_92f2ccb.json, bittle-agent:documentation/build_docs.py
---

# Verification and benchmarks

## Control-plane tests (`tests/`)

| File | Contract it protects |
|---|---|
| `test_api.py` | HTTP surface, structured refusals, docs route |
| `test_agent.py` | Harness tool loop and agent config/step endpoints |
| `test_safety.py` | Clamp ∩ wire range, NaN rejection, E-stop precedence, rate limit |
| `test_hardware_profiles.py` | Profile loading and per-profile limits |
| `test_model_kinematics.py`, `test_standing_pose.py` | URDF kinematics and the rest pose |
| `test_motion_compiler.py`, `test_motion_validator.py` | IR → manifest and trajectory validation |
| `test_motion_sequences.py`, `test_primitives.py` | Sequence expansion and primitive parameters |
| `test_composer.py`, `test_campaign_stub.py` | Moveset composition and the campaign stub |
| `test_obstacles.py` | Course layouts, clearance and stair simulation |
| `test_scene_locomotion_and_training.py` | Scene locomotion and training wiring |
| `test_skill_lifecycle.py` | Draft → approve → promote hash binding |
| `test_locomotion_displacement.py`, `test_locomotion_speeds.py` | Gait displacement and speed bounds |
| `test_ground_contact.py`, `test_ground_plane_collision.py` | Foot contact and ground-plane collision |
| `test_mesh_locomotion_alignment.py` | Mesh vs joint-frame alignment |
| `test_mcp_motion.py` | MCP manifest and motion tool contracts |
| `test_docs_route.py` | `/documentation` serves the built page |
| `test_training_tools.py` | Trainer tool schemas and error mapping |

Run them with `npm test` (`.venv/bin/python -m pytest tests -q`); README records 36
tests in the control-plane suite.

## Trainer tests (`trainer/tests/`)

`test_env_cpu.py`, `test_gpu_terrain.py`, `test_terrain.py`, `test_gates.py`,
`test_policy_wrapper.py`, `test_policy_export.py`, `test_reflex_controllers.py`,
`test_store_and_service.py`, `test_config.py`, `test_tasks.py`, `test_scenes.py`,
`test_gpu_lock.py`, `test_campaign.py`, `test_models.py`, `test_basketball_physics.py`,
`test_basketball_benchmark.py`.

`golden_flat_92f2ccb.json` is the known-answer fixture for the flat suite: a change that
alters the observation layout or reward arithmetic shows up as a golden mismatch instead
of a plausible-looking new score.

## Gate suites

`trainer/eval/suites/` holds `flat_v1`, `slope_v1`, `rough_v1`, `stairs_v1`, `rubble_v1`,
`house_v1`, `spin_v1`, `statue_v1`, `ball_v1`, `backward_v1` and `_servo_safety`. Each
YAML suite declares scenes and a protocol; `gates.py` merges includes, hashes the suite
(`suite_hash`), evaluates thresholds and writes a report. Scores are comparable only
within a suite, and a benchmark report is stored under
`runs/<run_id>/benchmark/<suite>@<ver>/report.json`.

## Benchmark and rollout endpoints

`POST /runs/{run_id}/benchmark` queues a suite run; `GET /runs/{run_id}/benchmark`
returns the report; `GET /runs/{run_id}/rollout` and
`GET /baselines/{name}/rollout` return per-seed rollouts; `POST /runs/compare` compares
two runs; `POST /baselines/compute` replays OpenCat gait baselines once and caches them.
The dashboard reads the same endpoints.

## Documentation checks

`python3 documentation/build_docs.py --check` fails when `index.html` does not match the
chapters. The workspace V2 builder additionally validates front matter, graph references
and the ticket ledger schema.

## Known blocked verification

The fly-brain vs conventional-reflex A/B is blocked: its Stage 2 metric saturates, so a
pilot cannot separate the arms. No pass/fail claim is made for that comparison until the
metric is redesigned and rerun; it is carried in the ledger as blocked work.
