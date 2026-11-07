---
part: Runtime & Pipeline
type: spec
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:app/skills.py, bittle-agent:app/motion/composer.py, bittle-agent:app/motion/obstacles.py, bittle-agent:app/research_tools.py, bittle-agent:trainer/eval/suites/flat_v1.yaml
---

# Domain features

## Skills and gaits

`app/skills.py` resolves firmware skill names (postures, gaits, behaviors) and flags the
ones that locomote. A gait carries the robot across a surface, so `/api/skill` refuses it
without `ack_locomotion: true`; `BITTLE_ALLOW_LOCOMOTION=false` disables gaits entirely.
Unknown names are refused before the wire because the firmware silently ignores them,
which a caller experiences as a hang.

## Verified skill lifecycle

`app/motion/lifecycle.py` runs the draft → validate → compile → simulate → canary →
approve → promote chain. Approval is hash-bound to the manifest, so a promoted skill
cannot be swapped for an edited one. `/api/skills/manifests` lists the states and
`/api/skills/run-approved` is the only route that executes a promoted manifest.

## Movesets and primitives

`MovesetComposer` composes named primitives into a joint timeline, iterates a move
against an objective, and evaluates it. Built-in primitives and movesets come from
`builtin_library.py`; user movesets live in `storage/movesets/*.json` and are exposed
through `/api/movesets` and `/api/library`. Composed moves still pass through the same
safety gate as a direct joint move.

## Obstacle courses and terrain checks

`app/motion/obstacles.py` provides named course presets, terrain-clearance evaluation,
obstacle proximity and a stair-climb episode simulation, plus leg-reach and posture
ground-contact geometry. `/api/obstacles/presets`, `/api/obstacles/layout/{preset}` and
`/api/obstacles/evaluate` expose them; `/api/evaluate` uses the same clearance check when
scoring a composed move.

## RL walking training

The trainer trains locomotion policies against YAML gate suites in
`trainer/eval/suites/`: `flat_v1`, `slope_v1`, `rough_v1`, `stairs_v1`, `rubble_v1`,
`house_v1`, `spin_v1`, `statue_v1`, `ball_v1`, `backward_v1`, plus `_servo_safety`.
Each suite pins scenes and a protocol; scores are comparable only within a suite. The
run ledger records every policy run with its suite, so a "champion" is always a champion
of a named suite, not a universal walker.

## Fly-brain A/B

`trainer/policy/fly_reflex.py` and `conventional_reflex.py` are two reflex arms compared
against a null reflex. The A/B is documented as blocked on an owner question: the
saturated Stage 2 metric cannot separate the arms, so the benchmark cannot be read as a
win for either. It is recorded in the ledger rather than claimed as shipped.

## Web research for the agent

`app/research_tools.py` gives the agent web search, arXiv and page reading while it tunes
a run. Search goes through lazy-agent-service (`BITTLE_SEARCH_SERVICE_URL`, default
`http://10.0.0.16:5591`) at `POST /execute/web_search`; the client sends `x-api-key` when
`EXECUTE_API_KEY` is set. It no longer scrapes DuckDuckGo lite.

## Training-mode chat recording

Training-mode chats are recorded by `SessionRecorder` into
`storage/training_sessions/`, so the Training tab can show GLM's cycles to every viewer
rather than only the session that ran them. Recorded sessions are compacted summaries,
not raw model transcripts.
