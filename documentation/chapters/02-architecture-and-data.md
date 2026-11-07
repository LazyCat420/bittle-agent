---
part: Architecture
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/main.py, bittle-agent:app/controller.py, bittle-agent:app/motion/composer.py, bittle-agent:trainer/service.py, bittle-agent:mcp/bittle.json
---

# Architecture and data

## Component topology

```
                       ┌──────────────────────────────────────────────┐
  browser panel ──────▶│ app/main.py — FastAPI, static UI, docs route  │
  MCP tool call ──────▶│                                              │
                       └───────┬───────────────┬──────────────┬───────┘
                               │               │              │
                        ┌──────▼──────┐ ┌──────▼──────┐ ┌─────▼──────┐
                        │ Controller  │ │ motion/*    │ │ GLMAgent   │
                        │ + Safety    │ │ IR→manifest │ │ harness    │
                        └──────┬──────┘ └──────┬──────┘ └─────┬──────┘
                               │               │              │ HTTP
                     ┌─────────▼──────┐ ┌──────▼──────┐ ┌─────▼──────────┐
                     │ SimBackend     │ │ storage/    │ │ trainer/service │
                     │ SerialBackend  │ │ movesets    │ │ (GPU box)       │
                     └────────────────┘ └─────────────┘ └─────────────────┘
```

- `app/` is the control plane: HTTP surface, safety, protocol encoding, joint tables,
  skills, motion composition, the LLM harness, training tools and session recording.
- `app/motion/` holds a real pipeline: `schema.py` (IR) → `validator.py` →
  `compiler.py` (manifest) → `lifecycle.py` (draft/canary/approve/promote), with
  `composer.py`, `primitives.py`, `builtin_library.py` and `obstacles.py` on top.
- `app/backends/` has exactly two transports: `sim.py` (default, always connected) and
  `serial_backend.py` (constructed only when `BITTLE_ALLOW_REAL_HARDWARE` is true).
- `trainer/` is a separate service (`trainer/service.py`) plus environment, PPO,
  evaluation gates, run store and campaign driver. It is not imported by the control
  plane; the boundary is HTTP through `app/trainer_client.py`.
- `mcp/bittle.json` is the tool manifest lazy-agent-service loads; it describes the 13
  bittle tools and their permissions/tiers.

## Dependency direction

`main.py` → `controller.py` → `safety.py` / `protocol.py` / `backends/*`; `main.py` →
`motion/*` and `agent.py`; `agent.py` → `training_tools.py` → `trainer_client.py` →
trainer HTTP. Nothing under `trainer/` imports `app/`.

## Execution graph

`documentation/execution_graph.json` declares seven nodes:

| Node | Stage | Entry | Role |
|---|---|---|---|
| `api_boot` | 0 | `app/main.py:app` | FastAPI app, lifespan, settings, static/docs mounts |
| `safety_gate` | 1 | `app/safety.py:SafetyValidator` | Clamp, whitelist, rate-limit, E-stop |
| `sim_backend` | 2 | `app/backends/sim.py:SimBackend` | Default transport and joint-state feedback |
| `llm_agent` | 2 | `app/agent.py:GLMAgentHarness` | Local-model tool loop, training tools, web research |
| `motion_lifecycle` | 3 | `app/motion/lifecycle.py:SkillLifecycleManager` | IR → validated manifest → approved skill |
| `trainer_service` | 4 | `trainer/service.py:health` | Run submission, benchmark, baselines, artifacts |
| `docs_build` | 5 | `documentation/build_docs.py:build` | Render the 13 chapters and four views |

Edges are control (`api_boot` → `safety_gate` → `sim_backend`), parallel (`llm_agent` →
`motion_lifecycle`) and async (`llm_agent` → `trainer_service` → `docs_build`).

## Data state-flow

`documentation/data_flow_graph.json` declares eight stores across six layers:

| Layer | Store | Kind | Lifetime |
|---|---|---|---|
| 0 | `hardware_profiles` | JSON files | permanent |
| 0 | `agent_rules` | config + MCP manifest | per-deploy |
| 1 | `controller_state` | in-memory | per-process |
| 2 | `validated_moves` | in-memory | per-command |
| 2 | `joint_state` | in-memory | per-command |
| 3 | `movesets` | JSON files | permanent |
| 4 | `training_runs` | JSON run store | permanent |
| 5 | `docs_index` | generated HTML | per-build |

Every store lists the execution nodes that write and read it; the builder and
`check_graphs.py` reject a store that references an undeclared node.
