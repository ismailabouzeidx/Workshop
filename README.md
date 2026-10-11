# Workshop

An agent harness for robotics: environment observations, validated tools, physical
execution, and measurable feedback. Its native workspace uses Python, Qt (PySide6),
MuJoCo OpenGL rendering, and mjlab physics.

Open or create a local project from the project hub. The workspace keeps the
scene central, with a compact entity list and an agent section for task setup,
execution stages, tool traces, and measured results. Playback controls float
inside the viewport; detailed entity properties open on demand.

![Workshop after a verified Go2 agent run](docs/images/workshop-agent.png)

This is the actual native application after a complete local workflow: inspect,
settle, reach a joint target, return, and verify both movements. Go2 is standing
on its four feet under mjlab physics, with the original Menagerie model and
source motor limits. The agent and viewport share the same world.

## Build and run from a fresh checkout

Workshop runs directly from the Python source checkout; installing its
requirements is the build step. There is no separate frontend build or Qt SDK
installation. Use Linux for the current MVP; Windows and macOS packaging has
not been verified.

### 1. Prepare the machine

- **OS:** Ubuntu 24.04 on x86_64 is the verified desktop environment.
- **Python:** 3.11–3.13. Ubuntu 24.04's Python 3.12 is suitable; the checks have
  also been run on Python 3.13.
- **Graphics:** a working desktop session with compatibility OpenGL 2.1 or
  newer. A terminal-only SSH session is insufficient for the editor.
- **Simulation:** an NVIDIA GPU and working NVIDIA driver for `cuda:0`.
  Verification used an RTX 3060 Laptop GPU (6 GB) with driver 580.173.02.
  `WORKSHOP_DEVICE=cpu` selects slower CPU execution.
- **Storage/network:** the initial PyTorch, CUDA, and Qt downloads are large;
  allow several GB of disk space and an internet connection for installation.

On Ubuntu 24.04, install Python tooling and the runtime libraries used by Qt's
X11 backend and OpenGL:

```bash
sudo apt-get update
sudo apt-get install -y git make python3 python3-venv python3-pip \
  libgl1 libegl1 libopengl0 libx11-xcb1 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1
```

The Python wheels provide Qt itself. Other distributions use different package
names; see [Qt's Linux runtime dependencies](https://doc.qt.io/qt-6/linux-requirements.html).
For GPU use, install the NVIDIA driver through your OS, then check that
`nvidia-smi` lists the GPU before proceeding.

### 2. Clone and install

Run these commands in Bash. If the repository is private, authenticate to
GitHub first or use its SSH clone URL.

```bash
git clone https://github.com/ismailabouzeidx/Workshop.git
cd Workshop
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
```

`requirements-dev.txt` includes `requirements.txt`, plus pytest, HTTP test
support, and lint/format tools. To only run the application, install
`requirements.txt` instead. The core physics versions and PySide6 are pinned;
upgrade the physics packages together and rerun the physics/desktop checks.
The remaining dependency ranges are not a complete transitive lockfile.

Menagerie meshes, licenses, icons, and the editor font are already in this
repository. No separate Menagerie clone or asset download is needed.

### 3. Configure and launch

```bash
cp .env.example .env
./workshop
```

The default `.env` uses `.venv/bin/python` and `WORKSHOP_DEVICE=cuda:0`.
For a machine without an NVIDIA GPU, edit `.env` to set
`WORKSHOP_DEVICE=cpu`. For an existing Python environment, set
`WORKSHOP_PYTHON` to its executable; install this repo's requirements into it.
The launcher sources `.env`, so its values override previously exported values.

`make dev` and `make run` open the same native application. No Node.js, browser,
or development server is needed. The welcome screen opens first; browsing
projects does not create a simulation. Creating or opening a project prepares
physics in the background, including compilation and a playback warmup. The
viewport stays usable while **Preparing…** is shown; Play becomes available
when preparation finishes. The project remains paused at time zero. Warp keeps
compiled kernels in its machine-local cache for later openings.

Choose **New Project**, enter a name and parent location, and select a starting
scene. **Physics playground** includes a ground plane, drop cube, and sphere;
**Empty scene** includes the ground plane. The default **Go2 agent workflow**
starts with a ground plane and Unitree Go2, ready for the task below. **Open Project** selects an existing
`project.workshop` file. Double-click a recent project to reopen it.

Optional Linux application-menu registration:

```bash
make install-desktop
```

Open **Workshop** from the desktop's application menu afterward. The launcher
points to this checkout and its Python environment; rerun registration after
moving the checkout. A bundled executable/installer is a later packaging task.

### 4. Verify your setup

Run from the repository root:

```bash
make lint
make test
WORKSHOP_TEST_PHYSICS=1 make test
WORKSHOP_TEST_DESKTOP=1 WORKSHOP_TEST_PHYSICS=1 make test
```

The default tests skip real physics and desktop integration. The final command
requires a working display and, with the default device, an NVIDIA GPU. It
checks actual Go2 physics and native controls. CPU physics checks can be run
with `WORKSHOP_DEVICE=cpu WORKSHOP_TEST_PHYSICS=1 make test`; expect slower
execution. Unlike `./workshop`, Make's test/lint targets do not
source `.env`. With another Python environment, use
`make WORKSHOP_PYTHON=/absolute/path/to/python test` (or `lint`).

For a manual smoke check, create a **Physics playground** project, then click
**Play** and confirm the cube and sphere fall.
Pause, select **Unitree Go2**, click **Spawn**, then **Play** again. The robot
should fall onto its feet, settle, and show live joint values. Pause should
freeze the clock; **Step** should advance it once; **Reset** should restore the
saved starting poses. Click the torso or a leg to check the orange selection
outline. **Inspect selected** opens detailed properties and direct joint tools. Spawn/Remove begins a new episode and resets
the scene. The project menu beside its name contains **Reset Workspace Layout**;
resize the entities, scene, and agent section at their borders. Previous editor
dock layouts are ignored by this workspace.

### Setup troubleshooting

| Symptom | What to check |
|---|---|
| Launcher says to install requirements | Run the install commands above; check `WORKSHOP_PYTHON` in `.env`. |
| `venv` or `ensurepip` is unavailable | Install `python3-venv` for the Python version you selected. |
| CUDA initialization fails or no GPU is visible | Check `nvidia-smi` and run `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"`. Check the selected device or switch `.env` to `cpu`. |
| Qt reports that `xcb` or `libxcb-cursor.so.0` cannot load | Install the Ubuntu runtime libraries above. Use `QT_DEBUG_PLUGINS=1 ./workshop` to identify a missing library. |
| Qt cannot connect to a display | Start from a graphical desktop terminal and check `DISPLAY` / `WAYLAND_DISPLAY`. |
| Viewport fails to initialize | Check OpenGL support and the graphics driver. On a Wayland desktop with XWayland, try `QT_QPA_PLATFORM=xcb ./workshop`. Reset View (**Home**) retries the viewport. |
| Project preparation or Spawn takes time | The first use of a scene compiles and caches physics kernels. Preparation runs before Play is enabled; spawning prepares the rebuilt world before completing. Check the viewport message for an error and use Retry if project preparation failed. |

For simulator-specific setup details, see the
[mjlab 1.3.0 installation guide](https://github.com/mujocolab/mjlab/blob/v1.3.0/docs/source/installation.rst).

## Projects

![Workshop project hub](docs/images/workshop-projects.png)

Creating a project makes `<location>/<name>/project.workshop`. This JSON file
stores the project identity, format version, scene definitions, starting poses,
robot references, and robot ID allocator. The bundled Menagerie assets are
referenced by catalog ID, so copying or moving a project folder within the same
Workshop installation keeps it usable.

**Save Project** (**Ctrl+S**) writes scene edits such as Spawn and Remove.
Simulation motion does not mark a project as modified. Reopening starts paused
at time zero with the saved starting poses; this is not a runtime checkpoint.
Saves replace the file atomically, and unsupported or invalid files are rejected.
Creating a project never overwrites an existing directory.

**Close Project** (**Ctrl+Shift+W**) returns to the welcome screen. Unsaved scene
edits offer Save, Discard, or Cancel; a failed save keeps the project open. A
pending scene operation must finish before closing. Only one editor and physical
world are active at a time. Recent-project preferences keep the last 12 projects;
**Remove from Recent** removes the shortcut without deleting files.

An opening project can be closed during preparation. The welcome screen waits
for that physics owner to stop before opening another project. Compiled kernels
are a local runtime cache; they are not stored in the portable project file.

To open a project directly, pass its file or folder to the launcher:

```bash
./workshop /absolute/path/to/MyProject/project.workshop
```

## Controls

| Action | Shortcut |
|---|---|
| New / open project | Ctrl+N / Ctrl+O |
| Save / close project | Ctrl+S / Ctrl+Shift+W |
| Play / pause | Space |
| Advance one physics step while paused | . |
| Reset the simulation | R |
| Frame the selected object | F |
| Reset the editor camera | Home |
| Select an object | Left click in the viewport or Entities |
| Orbit / pan / zoom | Middle or right drag / Shift + drag / wheel |

The status bar shows the physical clock and contacts. **Inspect selected** opens
read-only properties and direct Joint Control. During an agent run, playback,
reset, scene editing, and manual joint controls are disabled; **Stop** cancels
its movement and pauses physics.

## Spawn a robot

Select **Unitree Go2** below Entities and click **Spawn** while paused. Then
press **Play**. The robot starts above the floor, falls under gravity, and holds
its home joint pose through the original torque-limited motors. Select a robot
and use the trash button below Entities to remove it.

Scene edits reset all objects to their saved starting poses and begin a new
episode. Up to four Go2 instances occupy separated spawn bays. The initial
catalog contains this one verified robot; additional Menagerie models need
their own controller and physics checks.

The vendored MJCF and meshes are unmodified and work offline. See
[asset provenance and licensing](assets/menagerie/PROVENANCE.md).

## Control a robot

Select Go2, let it settle with **Play**, then pause. Open **Inspect selected → Joint
Control**, select `FR_hip_joint`, set **Target** to `0.080 rad`, and click
**Apply**. The movement is queued while paused; **Play** or **Step** advances it.
The panel shows the measured joint position and execution status.

**Minimum time** bounds the reference trajectory's duration from below;
**Timeout** bounds how long execution may wait for the measured target. Both use
simulation seconds and stop advancing while paused. A movement succeeds only
after the trajectory finishes and requested joints reach their tolerance with
low velocity. An obstructed or overloaded movement can time out. **Cancel**
holds the last commanded position; **Reset** restores saved poses and home gains.
Cancel an active movement before spawning/removing robots or starting another.
Runtime movements never change the saved project scene.

The control math comes from [mjlab's PD actuator](https://github.com/mujocolab/mjlab/blob/v1.3.0/src/mjlab/actuator/pd_actuator.py).
Smooth reference trajectories come from [Ruckig](https://github.com/pantor/ruckig),
using velocity, acceleration, and jerk bounds. Its MIT-licensed Python package
is pinned to 0.19.4 alongside mjlab 1.3.0. This first capability controls
joint positions; collision-aware planning, walking policies, recording, and VLA
integration remain later phases.

## Inspect the harness tools

Click **Inspect tools** in the Agent header. The native inspector lists the tool
contracts, current availability, input/result schemas, and the selected robot's
source joint limits. Request schemas come directly from the Pydantic models used
by the executor; adding a catalog description alone does not grant a capability.
Inspection is read-only and works before physics preparation.

| Environment tool | What it does |
|---|---|
| `observe` | Read scene/episode identity, readiness, physical clock, entity/joint/link state, contacts, and the latest action result. |
| `move_joints` | Submit named absolute joint targets in radians through Ruckig and the torque-limited controller. Return acceptance plus an action ID; observe for completion. |
| `cancel_action` | Cancel the active movement by ID and hold its last reference target. |

`capabilities(entity_id)` discovers supported tools and joint limits. Prepare,
Play, Pause, Step, and Reset are harness lifecycle controls. The scripted Go2
runner exercises these contracts as a reference client; future model policies
use the same environment and execution boundary. Planning, IK, sensor cameras,
and demonstration recording will enter the catalog when implemented and verified.

![Native harness tool inspector](docs/images/workshop-tools.png)

## Run an agent workflow

1. Launch `./workshop`, choose **New Project**, and use **Go2 agent workflow**.
2. Wait for preparation. The robot is selected and the scene stays paused.
3. In **Agent**, keep the default hip target of `0.080 rad` and click **Run task**.
4. Watch the five execution stages. The task starts playback, waits two simulation
   seconds, executes the reach and return, and pauses when finished.
5. Inspect **Trace** for tool IDs, execution results, simulation steps, and measured
   joints. **Evidence** shows the complete run record. **Export run** saves it as JSON.

The current profile is explicitly **Local · Scripted**, coordinated by
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview). It requires
no model account, API key, server, or internet after installation. The native
layout draws on [NVIDIA Isaac Sim's scene workspace](https://docs.isaacsim.omniverse.nvidia.com/latest/gui/index.html)
and [LangSmith Studio's execution inspection](https://docs.langchain.com/langsmith/studio).

This profile commands Go2's `FR_hip_joint`, with a target range of 0.050–0.120 rad.
Return uses the commanded target captured at the start. Each movement must
finish successfully with measured error ≤0.030 rad and speed ≤0.1 rad/s.
The verified default run reached 0.051 rad for its 0.080 rad target, then
returned to 0.003 rad, with four world contacts. A second full run also passed.
These tolerances describe physical control accuracy, not exact pose placement.

**Stop** cancels only the run's current action ID, holds its last reference, and
pauses without resetting the episode. Changing the scene or resetting from an
external client invalidates the run. Failures stop the graph and remain visible.
The latest record stays available until the next run; export it before rerunning
if you want to keep it. Run evidence is a task report, not a control-rate demo dataset.

LangGraph 1.2.14 is MIT licensed and supports Python 3.10+, within Workshop's
Python range. It supplies graph orchestration; Workshop supplies typed tools
and lifecycle adapters. Remote tracing is disabled for this local workflow and
physical tools are never automatically replayed from checkpoints. Language-model
planning, VLA policies, sensors, and a second simulator adapter remain future work.

## Architecture

- `backend/workshop/agents/environment.py`: simulator-independent environment port and shared-session adapter.
- `backend/workshop/agents/models.py`: typed task requests and run evidence.
- `backend/workshop/agents/tools.py`: inspectable tool descriptions and schemas from execution models.
- `backend/workshop/desktop/tool_inspector.py`: read-only tool availability and contract inspection.
- `backend/workshop/agents/runtime.py`: local LangGraph workflow and bounded tool lifecycle.
- `backend/workshop/desktop/agent_panel.py`: task configuration, progress, trace, evidence, and export.
- `backend/workshop/scene.py`: saved scene definitions, live joint/body state, and immutable snapshots.
- `backend/workshop/projects.py`: versioned project files, scene validation, and atomic saves.
- `backend/workshop/desktop/workspace.py`: project hub and single-editor lifecycle.
- `backend/workshop/geometry.py`: common geometry construction.
- `backend/workshop/robots.py`: allowlisted Menagerie asset metadata and loading.
- `backend/workshop/controller.py`: source-motor adapter for mjlab's PD actuator.
- `backend/workshop/actions.py`: named joint goals and execution records.
- `backend/workshop/motion.py`: bounded Ruckig reference trajectories.
- `backend/workshop/execution.py`: action validation, status, cancellation, and deadlines.
- `backend/workshop/contracts.py`: lifecycle controls, versioned scene edits, and engine contract.
- `backend/workshop/engine.py`: mjlab adapter; owns physical state and GPU tensors.
- `backend/workshop/session.py`: one physics owner, command queue, fixed-step clock.
- `backend/workshop/desktop/bridge.py`: asynchronous Qt client of the session.
- `backend/workshop/desktop/render_model.py`: shared-model construction and body/joint mapping.
- `backend/workshop/desktop/viewport.py`: native OpenGL view of published articulated state.
- `backend/workshop/desktop/window.py`: scene workspace, selection, and controls.
- `backend/workshop/app.py`: optional headless HTTP/WebSocket adapter.

Physics advances on one dedicated thread. The editor enqueues commands and reads
immutable snapshots at 30 Hz. The viewport owns a separate render model and data;
it copies root and joint poses and computes kinematics, never steps physics.
Both rendering and physics use meters, Z-up, and MuJoCo's WXYZ quaternion order.

The optional API can run separately:

```bash
PYTHONPATH=backend .venv/bin/python -m uvicorn workshop.app:app --host 127.0.0.1 --port 8010
```

It creates its own headless session; it does not control an already running
editor. A future agent service must be injected with the editor's existing
session to share its world.

Headless clients submit named joint goals to `POST /api/actions/joints`:

```json
{
  "entity_id": "go2_1",
  "scene_id": "<scene.id from the latest snapshot>",
  "scene_version": 1,
  "episode": 1,
  "targets": [{"name": "FR_hip_joint", "position": 0.08}],
  "minimum_duration": 1.0,
  "timeout": 5.0,
  "tolerance": 0.03
}
```

Use the current snapshot's scene ID/version and episode. The response accepts
the action; `snapshot.action` reports its ID, lifecycle, trajectory duration,
start/finish steps, and failure reason. Poll `/api/simulation` or use its stream
for completion. `POST /api/actions/cancel` accepts `{"action_id": "<action.id>"}`.
Each robot's catalog metadata supplies named joint limits. Snapshot entities
expose measured `joints` and commanded `targets`, in radians and radians/second.

Headless clients can send `{"command": "prepare"}` to
`POST /api/simulation/control` before playback. Snapshots expose `ready` and
`preparation` (`building`, `warming`, or `null`). Preparing an already ready
session preserves its state and clock, including when it is running.

The [architecture design](docs/architecture.md) sets boundaries for robot
actions, observations, motion planning, demo recording, and agents. The
[roadmap](docs/roadmap.md) keeps these behind verified physics and robot control.
A local scripted task now exercises joint tools through the shared environment
port. Collision-aware planning, demo recording, model-driven agents, and robot
sensors remain later phases. Follow the repository's
[library-first policy](.cursor/rules/library-first.mdc).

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
and preservation of Menagerie masses, inertias, friction, and joint/motor limits.
Desktop tests require a working display and OpenGL context; they check initialization responsiveness,
native controls, Spawn/Remove, all 13 robot link transforms, rendering, and
shutdown. Agent checks cover repeated physical reach-and-return runs, measured
results, cancellation, capability rejection, stale episodes, and tool failures.
The combined run writes `artifacts/workshop-agent.png`, its full run evidence
and physics snapshot JSON, alongside `artifacts/native-preview.png`,
`artifacts/workshop-go2.png`, and its exact physics snapshot JSON.

Robot worlds use Menagerie's elliptic friction cone and `impratio=100`.
MJWarp's native/multiple CCD modes reject the model's nonzero collision margins;
those modes are disabled to preserve the original margins. The original rubber
feet allow compliant compression. The home hold uses PD gains of 45 N·m/rad and
3 N·m·s/rad, clamped to the source motor limits; the base remains free.
This is a simulator/controller regression check, not hardware validation.

See [mjlab](https://github.com/mujocolab/mjlab) and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) robot library.
