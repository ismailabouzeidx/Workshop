# Workshop

A native desktop editor for robot simulation and learning. Built with Python,
Qt (PySide6), MuJoCo OpenGL rendering, and mjlab physics.

The initial workspace follows Blender's editor layout: a large 3D viewport,
dockable Outliner and Properties panels, compact simulation controls, and a
console. Panels resize, close, and float; the layout persists across launches.
The drop scene demonstrates gravity and collisions. The robot picker spawns
Google DeepMind Menagerie's Unitree Go2 with its original articulated model.

![Workshop native editor with a simulated Unitree Go2](docs/images/workshop-go2.png)

Go2 after two seconds of mjlab physics, paused on its four feet with a bounded
home-pose torque controller. The viewport shows the actual joint configuration.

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

## Spawn a robot

Select **Unitree Go2** in the toolbar and click **Spawn** while paused. Then
press **Play**. The robot starts above the floor, falls under gravity, and holds
its home joint pose through the original torque-limited motors. Select a robot
and use the trash button or **Scene → Remove Robot** to remove it.

Scene edits reset all objects to their saved starting poses and begin a new
episode. Up to four Go2 instances occupy separated spawn bays. The initial
catalog contains this one verified robot; additional Menagerie models need
their own controller and physics checks.

The vendored MJCF and meshes are unmodified and work offline. See
[asset provenance and licensing](assets/menagerie/PROVENANCE.md).

## Architecture

- `backend/workshop/scene.py`: saved scene definitions, live joint/body state, and immutable snapshots.
- `backend/workshop/geometry.py`: common geometry construction.
- `backend/workshop/robots.py`: allowlisted Menagerie asset metadata and loading.
- `backend/workshop/controller.py`: bounded home-pose PD torques.
- `backend/workshop/contracts.py`: lifecycle controls, versioned scene edits, and engine contract.
- `backend/workshop/engine.py`: mjlab adapter; owns physical state and GPU tensors.
- `backend/workshop/session.py`: one physics owner, command queue, fixed-step clock.
- `backend/workshop/desktop/bridge.py`: asynchronous Qt client of the session.
- `backend/workshop/desktop/render_model.py`: shared-model construction and body/joint mapping.
- `backend/workshop/desktop/viewport.py`: native OpenGL view of published articulated state.
- `backend/workshop/desktop/window.py`: editor layout, selection, and controls.
- `backend/workshop/app.py`: optional headless HTTP/WebSocket adapter.

Physics advances on one dedicated thread. The editor enqueues commands and reads
immutable snapshots at 30 Hz. The viewport owns a separate render model and data;
it copies root and joint poses and computes kinematics, never steps physics. Both rendering and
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
Planning, demo recording, robot action tools, and agents remain later phases.

## Checks

```bash
make test
make lint
WORKSHOP_TEST_PHYSICS=1 make test
WORKSHOP_TEST_DESKTOP=1 WORKSHOP_TEST_PHYSICS=1 make test
```

Fast tests check command validation, scene versions, failed rebuild rollback,
fault recovery, and transport with a test-only engine. Physics tests verify actual
mjlab gravity, collisions, articulated reset, four-foot contact, bounded torques,
and preservation of Menagerie masses, inertias, friction, and joint/motor limits. Desktop tests require
a working display and OpenGL context; they check initialization responsiveness,
native controls, Spawn/Remove, all 13 robot link transforms, rendering, and
shutdown. The combined run writes `artifacts/native-preview.png`,
`artifacts/workshop-go2.png`, and its exact physics snapshot JSON.

Robot worlds use Menagerie's elliptic friction cone and `impratio=100`.
MJWarp's native/multiple CCD modes reject the model's nonzero collision margins;
those modes are disabled to preserve the original margins. The original rubber
feet allow compliant compression. The home hold uses PD gains of 45 N·m/rad and
3 N·m·s/rad, clamped to the source motor limits; the base remains free.
This is a simulator/controller regression check, not hardware validation.

See [mjlab](https://github.com/mujocolab/mjlab) and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) robot library.
