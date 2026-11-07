---
part: Governance
type: decisions
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/config.py, bittle-agent:app/safety.py, bittle-agent:app/controller.py, bittle-agent:app/protocol.py, bittle-agent:app/motion/lifecycle.py
---

# Decisions

Settled choices, each with the reason it survives. Changing one requires a new decision
recorded here, not an edit buried in code.

## D1 — Simulation is the default target

Every command defaults to `target=sim`, and the serial backend is not even constructed
unless `BITTLE_ALLOW_REAL_HARDWARE` is true. **Because** the failure mode of a wrong
angle is a damaged servo or a robot walking off a desk; a default that needs no ceremony
must be the safe one.

## D2 — Three independent switches for real hardware

Flag + per-request confirm token + mapped device. **Because** one mistake (a prompt
injection, a stale env var, a copied compose file) should not be sufficient to reach
hardware.

## D3 — Clamp to firmware ∩ wire range, and raise on encode

Bittle's knees are `{-80, 200}` but binary tokens pack a signed char (−128..127). A
clamp to the firmware table alone would send `200` as `−56`, driving the joint the
opposite way. **Because** a validator that looks correct while inverting a command is
worse than no validator. `encode_binary()` raises rather than wrapping, so a future
caller that bypasses the clamp still cannot emit a wrapped angle.

## D4 — One serial lock, no command IDs

OpenCat has no command IDs, so replies cannot be matched to requests. **Because** two
interleaved writes would make every reply ambiguous; a single lock is the only correct
transport policy without firmware support.

## D5 — E-stop outranks the rate limiter

`_assert_operational()` runs before `_assert_rate()`. **Because** a latching stop must
refuse commands even when the limiter would have allowed them; "rate ok" is not a reason
to move a stopped robot.

## D6 — Unknown skills are refused before the wire

The firmware silently ignores unknown skill names, which a caller experiences as a hang.
**Because** a whitelist converts a silent no-op into a structured `400` the model can act
on.

## D7 — Skills are hash-bound through a lifecycle

Approval records the manifest hash, and only a promoted manifest can run. **Because** an
approved skill that can be edited in place is not an approval.

## D8 — No database

All durable state is JSON files (`storage/movesets`, `storage/training_sessions`,
trainer `runs/`). **Because** a single-container deployment stays reproducible, a run
directory can be copied as evidence, and there is no migration surface for a service this
small.

## D9 — The trainer is a separate HTTP service

`app/trainer_client.py` is the only boundary; an empty `BITTLE_TRAINER_URL` disables
training tools. **Because** training needs a GPU and a large JAX/mujoco stack that must
not be in the control-plane image or its restart path.

## D10 — Read the model name at call time

The harness targets a local endpoint (`BITTLE_LLM_API_BASE`) and does not hardcode a model
name. **Because** the endpoint serves whatever model is loaded; a pinned name goes stale
and produces a confusing "endpoint_error".

## D11 — One documentation contract

Thirteen canonical chapters plus two graphs and one JSONL ledger; legacy build-log
chapters and root `PLAN-*.md` files are history, not contract. **Because** a fixed table
of contents rewritten in place is what keeps a TDD current, and a graph/ledger pair makes
"what runs" and "what is open" machine-readable.
