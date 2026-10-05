# Workshop

A native desktop editor for robot simulation and learning. Built with Python,
Qt (PySide6), MuJoCo OpenGL rendering, and mjlab physics.

The initial workspace follows Blender's editor layout: a large 3D viewport,
dockable Outliner and Properties panels, compact simulation controls, and a
console. Panels resize, close, and float; the layout persists across launches.
The drop scene demonstrates gravity and collisions before robots are added.

## Run the application

Requires Python 3.11–3.13, a desktop with OpenGL, and an NVIDIA GPU for CUDA
simulation. Set `WORKSHOP_DEVICE=cpu` for slower CPU execution.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
./workshop
```

`make dev` and `make run` open the same native application. No Node.js, browser,
or development server is needed. An existing Python environment can be selected
with `WORKSHOP_PYTHON`; it must contain the dependencies in `requirements.txt`.
Copy `.env.example` to `.env` for persistent local settings.

On Linux, register the checkout in the application launcher:

```bash
make install-desktop
```

Then open **Workshop** from the desktop's application menu. This installs a
launcher pointing to this checkout and its Python environment. A distributable
installer with a bundled Python/CUDA runtime is a later packaging task.

## Controls

| Action | Shortcut |
|---|---|
| Play / pause | Space |
| Advance one physics step while paused | . |
| Reset the simulation | R |
| Frame the selected object | F |
| Reset the editor camera | Home |
| Select an object | Left click in the viewport or Outliner |
| Orbit / pan / zoom | Middle or right drag / Shift + drag / wheel |

Properties and the time ruler show authoritative simulation state. They are
read-only until editing and replay have their own validated operations.

## Architecture

- `backend/workshop/scene.py`: primitive definitions and immutable snapshots.
- `backend/workshop/geometry.py`: common geometry construction.
- `backend/workshop/contracts.py`: commands and the physics adapter contract.
- `backend/workshop/engine.py`: mjlab adapter; owns physical state and GPU tensors.
- `backend/workshop/session.py`: one physics owner, command queue, fixed-step clock.
- `backend/workshop/desktop/bridge.py`: asynchronous Qt client of the session.
- `backend/workshop/desktop/viewport.py`: native OpenGL view of published poses.
- `backend/workshop/desktop/window.py`: editor layout, selection, and controls.
- `backend/workshop/app.py`: optional headless HTTP/WebSocket adapter.

Physics advances on one dedicated thread. The editor enqueues commands and reads
immutable snapshots at 30 Hz. The viewport owns a separate render model and data;
it copies poses and computes kinematics, never steps physics. Both rendering and
physics use meters, Z-up, and MuJoCo's WXYZ quaternion order.

The optional API can run separately:

```bash
PYTHONPATH=backend .venv/bin/python -m uvicorn workshop.app:app --host 127.0.0.1 --port 8010
```

It creates its own headless session; it does not control an already running
editor. A future agent service must be injected with the editor's existing
session to share its world.

The [architecture design](docs/architecture.md) sets boundaries for robot
actions, observations, motion planning, demo recording, and agents. The
[roadmap](docs/roadmap.md) keeps these behind verified physics and robot control.
Menagerie and agents remain later phases.

## Checks

```bash
make test
make lint
WORKSHOP_TEST_PHYSICS=1 make test
WORKSHOP_TEST_DESKTOP=1 WORKSHOP_TEST_PHYSICS=1 make test
```

Fast tests check the session and transport with a test-only engine. Physics
tests verify actual mjlab gravity, collisions, and reset. Desktop tests require
a working display and OpenGL context; they check initialization responsiveness,
native controls, rendering, and shutdown. The combined run writes a screenshot
to `artifacts/native-preview.png`.

See [mjlab](https://github.com/mujocolab/mjlab) and the planned
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) robot library.
