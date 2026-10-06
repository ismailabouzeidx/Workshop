# Workshop

A native desktop editor for robot simulation and learning. Built with Python,
Qt (PySide6), MuJoCo OpenGL rendering, and mjlab physics.

Start in a native project hub with New Project, Open Project, and searchable
recent projects. Each project is a local folder with a versioned saved scene.

The initial workspace follows Blender's editor layout: a large 3D viewport,
dockable Outliner and Properties panels on the left, floating playback controls
inside the viewport, and a console. Panels resize, close, and float; the layout
persists across launches. Play/Pause, Step, and Reset stay centered above the view.
The drop scene demonstrates gravity and collisions. The robot picker spawns
Google DeepMind Menagerie's Unitree Go2 with its original articulated model.

![Workshop native editor with a simulated Unitree Go2](docs/images/workshop-go2.png)

Selected Go2 after two seconds of mjlab physics, paused on its four feet with a
bounded home-pose torque controller. Its orange outline follows the live meshes;
clicking the torso or any visible leg selects the whole robot and its properties.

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
**Empty scene** includes the ground plane. **Open Project** selects an existing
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
outline and left-side properties. Spawn/Remove begins a new episode and resets
the scene. **View → Reset Editor Layout** restores the left-side panels; saved
layouts from the earlier right-side arrangement migrate to this default once.

### Setup troubleshooting

| Symptom | What to check |
|---|---|
| Launcher says to install requirements | Run the install commands above; check `WORKSHOP_PYTHON` in `.env`. |
| `venv` or `ensurepip` is unavailable | Install `python3-venv` for the Python version you selected. |
| CUDA initialization fails or no GPU is visible | Check `nvidia-smi` and run `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"`. Check the selected device or switch `.env` to `cpu`. |
| Qt reports that `xcb` or `libxcb-cursor.so.0` cannot load | Install the Ubuntu runtime libraries above. Use `QT_DEBUG_PLUGINS=1 ./workshop` to identify a missing library. |
| Qt cannot connect to a display | Start from a graphical desktop terminal and check `DISPLAY` / `WAYLAND_DISPLAY`. |
| Viewport fails to initialize | Check OpenGL support and the graphics driver. On a Wayland desktop with XWayland, try `QT_QPA_PLATFORM=xcb ./workshop`. Reset View (**Home**) retries the viewport. |
| Project preparation or Spawn takes time | The first use of a scene compiles and caches physics kernels. Preparation runs before Play is enabled; spawning prepares the rebuilt world before completing. Check the Console for an error and use Retry if project preparation failed. |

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
| Select an object | Left click in the viewport or Outliner |
| Orbit / pan / zoom | Middle or right drag / Shift + drag / wheel |

Properties and the time ruler show authoritative simulation state. They are
read-only; selected robots also expose a separate Joint Control panel.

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

## Control a robot

Select Go2, let it settle with **Play**, then pause. In **Properties → Joint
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

![Native Go2 joint controls](docs/images/workshop-joint-control.png)

## Architecture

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
- `backend/workshop/desktop/window.py`: editor layout, selection, and controls.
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
Collision-aware planning, demo recording, task-level agent tools, and robot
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
