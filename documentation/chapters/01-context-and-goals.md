---
part: Overview
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:README.md, bittle-agent:SAFETY.md, bittle-agent:app/config.py, bittle-agent:app/controller.py
---

# Context and goals

## What bittle-agent is

A safety-gated control plane for a Petoi Bittle X quadruped. An LLM can make the robot
move, but **it never touches the serial port**:

```
LLM ──MCP tool──▶ lazy-agent-service ──HTTP──▶ bittle-agent ──▶ SAFETY ──▶ sim | serial
```

The service is a FastAPI app (`app/main.py`) that owns the only serial connection, a
safety validator, a simulation backend, a motion/moveset layer, a local-LLM agent
harness, and a client for a separate GPU trainer service. A browser control panel is
served from the same process.

## Goals

1. **No single mistake reaches the hardware.** Simulation is the default. Real hardware
   requires the deployment flag, a per-request confirm token, and a mapped serial
   device — three independent switches.
2. **Refusals are machine-readable.** Unsafe commands return structured
   `{"error", "reason", "detail"}` errors with `400` (invalid), `403` (target blocked),
   `409` (E-stop) or `429` (rate limit), so a model can tell "you asked for something
   unsafe" from "the service broke".
3. **Wire-safe angles.** Firmware-legal angles are clamped to
   `firmware_limit ∩ wire_range`; the binary encoder raises rather than wrapping a
   signed char. See `SAFETY.md` and chapter 10.
4. **A verified skill lifecycle.** Skills are drafted, validated, simulated, canaried,
   approved and promoted through `app/motion/lifecycle.py`; only approved skills run.
5. **Training is a separate service.** The RL trainer runs on a GPU box behind
   `trainer/service.py`; the control plane talks to it over HTTP and degrades to
   "training disabled" when `BITTLE_TRAINER_URL` is empty.
6. **The documentation is one TDD.** The 13 chapters, two graphs and the ticket ledger
   are the authoritative description; the legacy `PLAN-*.md` files are history, not
   contract.

## Non-goals

- Bittle is not driven by a cloud model in the control loop: the agent harness points at
  a local GoldSpark endpoint (`BITTLE_LLM_API_BASE`, default `http://10.0.0.141:8000/v1`)
  and reads the model name at call time rather than hardcoding one.
- The control plane does not train policies. It submits, watches and benchmarks runs
  owned by the trainer.
- It is not a general robotics SDK. Joints, skill names and limits come from the Bittle
  firmware tables transcribed in `SAFETY.md`.

## Who reads this

A developer returning to the repo needs three things: how a command reaches a servo
(chapters 02–03), where state lives (06), and how to run and verify it (08–09). The
ledger (11) records what is open and what was proven.
