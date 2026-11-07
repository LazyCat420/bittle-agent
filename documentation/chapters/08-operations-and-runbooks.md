---
part: Operations & Quality
type: runbook
status: verified
updated: 2026-11-06
last-verified: 2026-11-06
review-by: 2026-12-06
covers: bittle-agent:package.json, bittle-agent:deploy.sh, bittle-agent:Dockerfile, bittle-agent:trainer/scripts/setup_venv.sh, bittle-agent:trainer/scripts/run_service.sh, bittle-agent:documentation/build_docs.py
---

# Operations and runbooks

## Control plane

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q        # npm test
npm run dev                                 # uvicorn app.main:app --reload --port 8008
```

Open `http://localhost:8008/`. It starts in SIM. The REAL toggle does nothing unless the
deployment armed hardware.

## Trainer service

```bash
bash trainer/scripts/setup_venv.sh          # creates .venv-trainer on the GPU box
bash trainer/scripts/run_service.sh         # starts trainer/service.py
```

`trainer/requirements.txt` pins the JAX/mujoco/brax stack; `warp-lang==1.16.0` is
mandatory because `mujoco-mjx` vendors an FFI shim built against it. Point the control
plane at the service with `BITTLE_TRAINER_URL`; leave it empty to disable training tools.

## Deployment

`npm run deploy` runs `./deploy.sh`; the image is built from `Dockerfile` and run through
`docker-compose.yml`. Real hardware additionally needs the serial device mapped into the
container, `BITTLE_ALLOW_REAL_HARDWARE=true` and a confirm token. Deployment is owned by
the workspace's deploy rules: one deploy per landing batch, then verify transfer, restart
and `/health`.

## Documentation

```bash
python3 documentation/build_docs.py           # write index.html
python3 documentation/build_docs.py --check   # exit 1 when stale
python3 documentation/build_docs.py --status  # front matter as JSON
python3 documentation/serve.py                # local viewer
```

The V2 builder used by the workspace renders these chapters, `execution_graph.json`,
`data_flow_graph.json` and `tickets.jsonl` into the four views. After changing a chapter,
a graph or the ledger, rebuild before committing.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/documentation` returns 503 | `documentation/index.html` not built | run `python3 documentation/build_docs.py` |
| `403 target blocked: real hardware is disabled` | `BITTLE_ALLOW_REAL_HARDWARE` not set | set it and restart, or use `target=sim` |
| `403 ... require a valid confirm token` | token configured but missing/wrong | send the deployment's token with the request |
| `403 serial backend not connected` | device missing or wrong `BITTLE_SERIAL_PORT` | check the mapped device and `BITTLE_SERIAL_BAUD` |
| `409` on every command | latching E-stop engaged | a human clears it via `/api/estop/clear` |
| `429` | rate limit exceeded | wait; the limit protects servo duty cycle |
| Training tools absent | `BITTLE_TRAINER_URL` empty | start the trainer service and set the URL |
| Model call times out | long training prompt queued behind other sequences | raise `BITTLE_LLM_TIMEOUT_TRAINING` (default 600 s) |
| `wire_clipped: true` on a joint | angle clamped to the wire range | expected; the effective range is firmware ∩ wire |

## Resource rules

Everything heavy on the shared WSL box runs through `testrun` per the workspace rules;
the trainer's GPU runs are booked with `--gpu` and capped by the workspace budget. The
control plane itself is light (a FastAPI process and a serial port).
