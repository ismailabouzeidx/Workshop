# Workshop

A simulation studio for robot learning, built from a fresh foundation.

The first milestone is a focused 3D workspace backed by live mjlab physics. Play,
pause, single-step, and reset control the simulation. A simple drop scene makes
gravity and collisions visible before robot assets are added.

## Development

Requires Python 3.11–3.13, Node.js 20.19+ (or 22.12+), and an NVIDIA GPU for CUDA simulation.
Use `WORKSHOP_DEVICE=cpu` for slower CPU execution.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
npm ci
make dev
```

You can reuse an existing Python environment with mjlab installed:

```bash
WORKSHOP_PYTHON=/path/to/mjlab/.venv/bin/python make dev
```

Open http://localhost:3000. The API runs at http://127.0.0.1:8010.

## Architecture

- `backend/workshop/scene.py`: scene definitions shared by physics and rendering.
- `backend/workshop/contracts.py`: shared commands and the physics adapter contract.
- `backend/workshop/engine.py`: the mjlab adapter; owns physical state.
- `backend/workshop/session.py`: simulation lifecycle and fixed-step clock.
- `backend/workshop/app.py`: HTTP controls and WebSocket snapshots.
- `frontend/src/`: studio UI and Three.js viewport; displays server state.

Physics advances on one dedicated thread. HTTP requests enqueue commands, and
the browser receives the latest authoritative snapshot at 30 Hz. A disconnected
browser reconnects to the existing session. The viewport never advances physics.

The [architecture design](docs/architecture.md) defines how robot actions,
observations, motion planning, demo recording, and agents will extend this
foundation. Future clients use the same validated execution boundary as the UI.

## Roadmap

1. **Simulation foundation** — clean studio, live physics, transport controls.
2. **Robot library and spawning** — Google DeepMind MuJoCo Menagerie assets,
   model metadata and licenses, robot selection, and spawn/remove operations.
   Scene changes rebuild mjlab's compiled world while paused.
3. **Robot actions and observations** — verified controllers, joint commands,
   sensor observations, and bounded action execution.
4. **Motion planning and demonstrations** — planned movements, execution,
   synchronized recording, and replay through the same action path.
5. **Agent integration** — typed tools around proven capabilities, then VLA or
   policy adapters for tasks that require them.
6. **Learning and evaluation** — mjlab learning tasks, training runs, checkpoints,
   metrics, policy playback, and reproducible experiment history.

Ship and verify one milestone at a time. Keep transport, simulation, assets, and
UI separate. Add abstractions when a real second implementation needs them.

See the [commit-by-commit roadmap](docs/roadmap.md) for completion gates. The
current scope remains the simulator and viewport; later phases are planned.

## Checks

```bash
make test
make lint
npm run build
```

The fast tests use a test-only engine to verify lifecycle behavior. The physics
integration test uses real mjlab when `WORKSHOP_TEST_PHYSICS=1` is set:

```bash
WORKSHOP_TEST_PHYSICS=1 WORKSHOP_PYTHON=/path/to/python make test
```

See [mjlab](https://github.com/mujocolab/mjlab) for the simulation framework and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) for the
planned robot library.
