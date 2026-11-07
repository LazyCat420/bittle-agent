---
part: Overview
type: reference
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:README.md, bittle-agent:documentation/build_docs.py, bittle-agent:documentation/serve.py, bittle-agent:app/main.py
---

# Start here: how this documentation works

This is the technical design document (TDD) for **bittle-agent**, the safety-gated
control plane for a Petoi Bittle X quadruped, and its RL walking trainer. It replaces
the old build-log chapters with the four-view V2 documentation architecture:

1. **Execution Graph (`documentation/execution_graph.json`)** — seven nodes across
   stages 0–5, from the FastAPI boot through the safety gate, sim backend, LLM harness,
   motion lifecycle and trainer service to the docs build.
2. **Data State-Flow (`documentation/data_flow_graph.json`)** — layers 0–5 from
   hardware profiles and agent configuration through controller state, validated moves,
   joint state, movesets, training runs and the rendered documentation.
3. **Ticket Ledger (`documentation/tickets.jsonl`)** — one JSON object per line, each
   ticket naming its owning execution node and covering code paths.
4. **Reference Specs (`documentation/chapters/00..12`)** — a fixed 13-chapter table of
   contents, rewritten in place as the codebase evolves.

## The 13 canonical chapters

| Chapter | Part | Type | Question it answers |
|---|---|---|---|
| `00-start-here.md` | Overview | `reference` | How this TDD works, quick commands, repo layout |
| `01-context-and-goals.md` | Overview | `spec` | What bittle-agent is, what it refuses to do, and the safety goals |
| `02-architecture-and-data.md` | Architecture | `spec` | `app/`, `motion/`, `backends/`, `trainer/`, `mcp/` topology and the graphs |
| `03-execution-pipeline.md` | Architecture | `spec` | Request path from API/MCP to validated wire bytes; training cycle path |
| `04-modules-and-services.md` | Runtime & Pipeline | `spec` | Module-by-module responsibilities and the two services |
| `05-domain-features.md` | Runtime & Pipeline | `spec` | Skills, movesets, obstacle courses, RL walking, fly-brain A/B, web research |
| `06-state-and-storage.md` | Runtime & Pipeline | `spec` | Moveset/training-session JSON, trainer run store, profiles, settings |
| `07-ui-and-interfaces.md` | Runtime & Pipeline | `spec` | Control panel tabs, viewer, REST API, MCP tools, docs route |
| `08-operations-and-runbooks.md` | Operations & Quality | `runbook` | venv, pytest, dev server, trainer service, docs build, troubleshooting |
| `09-verification-and-benchmarks.md` | Operations & Quality | `reference` | Test map, gate suites, golden fixture, benchmark/rollout endpoints |
| `10-decisions.md` | Governance | `decisions` | Settled decisions: sim default, two hardware switches, clamp ∩ wire range |
| `11-tickets.md` | Governance | `ledger` | Generated ledger view backed by `documentation/tickets.jsonl` |
| `12-security-and-dependencies.md` | Governance | `reference` | Secrets, tokens, serial lock, container isolation, Python pins |

## Quick commands

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q          # control-plane tests
npm run dev                                   # http://localhost:8008
python3 documentation/build_docs.py           # regenerate documentation/index.html
python3 documentation/build_docs.py --check   # fail if index.html is stale
python3 documentation/serve.py                # local docs server
```

The trainer has its own requirements (`trainer/requirements.txt`) and service
(`trainer/service.py`); the control plane reaches it over HTTP only when
`BITTLE_TRAINER_URL` is set.

## Repo layout

| Path | What lives there |
|---|---|
| `app/` | FastAPI surface (`main.py`), controller, safety, protocol, joints, skills, agent harness, training tools |
| `app/motion/` | Skill IR compiler, validator, composer, primitives, obstacle course, lifecycle |
| `app/backends/` | `sim.py` (default) and `serial_backend.py` (only constructed when armed) |
| `trainer/` | RL environment, PPO training, evaluation gates, run store, HTTP service, campaign driver |
| `mcp/` | `bittle.json` tool manifest for lazy-agent-service and `client.py` |
| `static/` | Control-panel UI (`index.html`, `js/`, `assets/`) |
| `tests/` | Control-plane pytest suite |
| `storage/` | Movesets and recorded training sessions (runtime data) |
| `documentation/` | This TDD, its graphs, ledger and builder |

## Three switches before a real servo moves

Real hardware needs all three: `BITTLE_ALLOW_REAL_HARDWARE=true` (otherwise the serial
backend is never constructed), a matching `BITTLE_CONFIRM_TOKEN` on the request when a
token is configured, and the serial device mapped into the container. Simulation is the
default target and needs no ceremony.
