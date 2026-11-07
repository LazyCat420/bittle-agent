---
part: Governance
type: reference
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:requirements.txt, bittle-agent:trainer/requirements.txt, bittle-agent:Dockerfile, bittle-agent:app/config.py, bittle-agent:app/research_tools.py
---

# Security and dependencies

## Secrets

- Secrets never enter chat or committed files. `.env*` is never opened or printed; a
  deployment's values are passed by env var or file path.
- `BITTLE_CONFIRM_TOKEN` is the hardware confirm token. An empty token with hardware
  armed logs an explicit startup warning rather than silently accepting every request.
- `BITTLE_LLM_API_KEY` and `EXECUTE_API_KEY` are read from env. The research client sends
  `x-api-key` to lazy-agent-service only when `EXECUTE_API_KEY` is set; no key is baked
  into the image or the docs.
- Committed examples use placeholders, never literal credentials.

## Network boundaries

| Caller | Target | Boundary |
|---|---|---|
| Browser panel | bittle-agent `:8008` | same-origin static UI + REST |
| MCP client / lazy-agent-service | bittle-agent `:8008` | tool calls; no serial access |
| bittle-agent | local LLM endpoint (`BITTLE_LLM_API_BASE`) | agent harness only |
| bittle-agent | lazy-agent-service (`BITTLE_SEARCH_SERVICE_URL`) | `POST /execute/web_search` |
| bittle-agent | trainer service (`BITTLE_TRAINER_URL`) | HTTP; empty disables training |

The control plane is the only process that can touch the serial device. MCP tools and
the LLM cannot reach it directly; every motion request re-enters the safety gate.

## Container isolation

The image runs the FastAPI app as the only entrypoint. A real deployment must map the
serial device explicitly; without that mapping the serial backend fails to connect and
reports `403 serial backend not connected` rather than falling back silently. The
trainer image is separate (`trainer/Dockerfile`) and is never part of the control-plane
container.

## Dependency hygiene

- `requirements.txt` pins direct dependencies and the security-critical transitives
  explicitly (`starlette`, `certifi`, `h11`, `idna`, `setuptools`), refreshed on
  2026-10-22 after `pip-audit` on the fully resolved set. A `--no-deps` audit is not
  accepted: it skips transitives such as `starlette`.
- `trainer/requirements.txt` pins the CUDA/JAX stack; `warp-lang==1.16.0` is required by
  `mujoco-mjx` 3.12.0. Upgrading it without checking the vendored shim produces an
  ImportError, not a performance change.
- Container base images are `python:3.11-slim` for the control plane and `python:3.12-slim`
  for the trainer.

## Robot-specific hazards

- Firmware-legal angles are not always wire-representable (see D3 in chapter 10).
- NaN is rejected before clamping; a NaN that survives clamping would encode as garbage.
- Servo duty cycle is protected by the token bucket; the E-stop protects against
  sustained motion and outranks the limiter.
- The tail profile narrows the tail envelope; running a tail-installed robot on the
  standard profile can command outside its physical range.
- `BITTLE_ALLOW_LOCOMOTION=false` removes gaits entirely; every gait also requires an
  explicit `ack_locomotion` on the request.

## Workspace rules that apply here

The sun workspace rules govern this repo: no secrets in chat, no recursive searches from
the workspace root, every heavy run through `testrun`, and no edits to collaborator
repos. bittle-agent is LazyCat420's repo; its docs are part of the workspace V2
documentation set.
