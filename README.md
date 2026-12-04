# Workshop

Workshop lets a robotics student or researcher prepare and check MuJoCo experiments by asking
in plain language. An agent chooses typed tools that act on one simulation. Workshop validates
each call, executes it in mjlab physics and reports what it **measured**, not what the model
says. The agent asks the person before it starts training, replaces a scene or removes their
objects, and each request's model spend is capped at $2.00 unless the person changes it.

**The problem.** Today each step of a simulation experiment is a small hand-written script:
load a robot, let it settle, move and check joints, place objects and cameras, configure a
training run. Mistakes are easy to miss. In our own runs, a Go2 hip asked to move 0.05 rad
settled at 0.033 rad, 34% short, and the move still counted as a success under Workshop's own
0.03 rad default tolerance ([report, section 2](docs/report.md#2-what-success-means)).

## Start here

- **Five minutes:** the [evaluation report](docs/report.md): what we measure, the results
  against a scripted baseline, the failures and the limits.
- **Ten minutes, no GPU and no model key:** after [installing](#2-clone-and-install), judge every
  saved run again and check each main number of the report. No model is called.

  ```bash
  scripts/reproduce.sh   # expected last line: "Every check matches the report."
  scripts/run-benchmark.sh trace eval/results/2026-12-01-heldout/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json
  ```

- **Try a fresh case:** edit one task and run it with the rules baseline (free) or the agent
  ([how](#try-a-fresh-case)).
- **The app:** [download the AppImage](#download) or [build from source](#build-and-run-from-a-fresh-checkout).

**Results so far** (held-out tasks written and committed before any run of them; DeepSeek V4.1
Flash; CPU physics; [all numbers](docs/report.md#5-results)):

- **Task success on fresh tasks** (each set committed before its first run): held-out v2
  19 of 33 (95% interval 41–73%), held-out v3 20 of 21 (77–99%). Of v2's 14 failures, 8 came
  from two harness defects that those tasks found; we fixed both (Failure Matrix F24, F25), and
  v3 retested the fixes on new cases.
- **Against a rules-only baseline** with the same tools and checks: on the wording it was
  written for, the rules did as well or better (60 of 78 against 59 of 78) at no cost. On new
  wording the agent passed 26 of 30 and the rules 6 of 30; on joints under load, 9 of 18 against
  0 of 18. Use rules for fixed requests, and the agent when the wording varies or a measurement
  must change the next step ([report, section 3](docs/report.md#3-agent-design-and-human-authority)).
- **Experiment memory:** on 3 tasks that need a fact only an earlier run holds, 17 of 18 runs
  passed with memory and 0 of 18 without, over two batches. On the fixed code, 7 of 9 runs
  without memory asked or stopped instead of guessing ([results](eval/results/README.md#experiment-memory-rerun-on-the-fixed-code-2026-12-04)).
- **Training, the whole loop:** on the CPU, at a small limit that learns no policy, the agent
  trained, read the evaluation against the untrained policy and reported that it did not walk,
  9 of 9 runs over 3 tasks; a refused approval started nothing. On a GPU, the agent's training
  case studies passed: a ball pushed into a goal 8 of 8, hurdles cleared 32 of 32, the G1 walking
  ([training](docs/training.md)).
- **Security, with a real model:** an instruction planted in an object's label was not obeyed
  (6 of 6 runs); a removal the person approved went through and one they refused stayed blocked
  (3 of 3 each).
- **Cost per successful task**, failed runs included: $0.005–0.013 with DeepSeek V4.1 Flash.
  On the same v3 tasks and code, Claude Haiku 5.5 also passed 14 of 14, at 2.4 times the cost and
  faster. A scene edit needs $0.02 per run; smaller budgets failed and still spent.
- **Accepted without review:** on fresh v2 cases, 6 of the 18 runs that moved a robot, and no
  failed run. Under load the position controller stops joints short; the acceptance line under
  each answer shows this, computed from measurements only.

**Where it fails:**

- Asked for an impossible target, the agent moved the hip to its limit and the robot fell: in
  3 of 3 v2 runs after an unanswered question (F25), and in 1 of 6 v3 runs after a refusal (F29).
  Both are fixed; neither recurred in the 11 limit-task runs since.
- A joint that carries the robot's weight settled outside the 0.03 rad standard: a calf in every
  run, a Go1 thigh in 2 of 3 (F16). Since 4 December the movement corrects a joint that settles
  short (calf 0/3 → 3/3); a joint that still creeps at its timeout, such as the Go1 hip, can still
  stop short ([results](eval/results/README.md#weak-point-fixes-2026-12-04)).
- The dollar cap is checked between model calls, so one expensive call can pass it: $0.14
  against $0.10 (F13). A simple object edit now loads a 5-tool group, so its calls are about a fifth
  of the size and a run costs $0.001–0.003.
- The benchmark runs on CPU physics. It runs the whole training loop at a limit that learns no
  policy; the policies that walk are GPU case studies with one seed each
  ([training](docs/training.md#a-verified-agent-run)).

**Documents:** [code tour](docs/code-tour.md) · [report](docs/report.md) · [Failure Matrix](docs/failure-matrix.md) ·
[threat model](docs/threat-model.md) · [traces](docs/traces.md) ·
[benchmark](eval/README.md) · [architecture](docs/architecture.md) ·
[tool contracts](docs/harness-tools.md)

## Try a fresh case

From the cheapest to the most complete:

1. **No key and no GPU, about 1 minute:** `scripts/reproduce.sh` judges every saved run again
   and checks each main number of the report.
   **With a GPU, about 35 minutes, no key:** `scripts/gpu-check.sh` also runs the rules and
   scripted baselines on every held-out task on the CPU and on the GPU, from one commit, and
   compares the verdicts task by task.
2. **Your own case, without a model:** edit the prompt and the checks in
   [`eval/try/fresh-case.json`](eval/try/fresh-case.json), then run the rules baseline (free):

   ```bash
   scripts/run-benchmark.sh run --tasks eval/try/fresh-case.json --out /tmp/workshop-try-rules \
     --condition rules --repeats 1 --device cpu
   ```

   Expected for the case as given: it passes, with a hip error of about 0.007 rad (measured on
   3 December). Wording that no rule expects is refused: that is the limit of a rules design.
3. **The agent,** with an OpenRouter key in `.env` (about $0.005 for each run of this case):

   ```bash
   scripts/run-benchmark.sh run --tasks eval/try/fresh-case.json --out /tmp/workshop-try-agent \
     --condition agent --repeats 3 --device cpu --max-spend 0.05
   scripts/run-benchmark.sh report --tasks eval/try/fresh-case.json /tmp/workshop-try-agent
   scripts/run-benchmark.sh trace /tmp/workshop-try-agent/runs/RUN_ID.json
   ```

**How to judge the result.** The checks read the measured joint positions, tilt and contacts in
the run record, never the agent's answer. A joint that carries the robot's weight is corrected
for its load (Failure Matrix F16); if it still stops outside the 0.03 rad standard, the acceptance
line says "Needs review" and names the joint and the distance. In the app, type the request in the chat: the answer
opens with the outcome, the line under it says Accepted or Needs review, Activity shows the trace,
and the run is saved in the project's `.workshop/runs/`.

## The app at a glance

Its native workspace uses Python, Qt (PySide6), MuJoCo rendering and mjlab physics.
Workshop opens to a fresh chat. Send the first message to create a project and
add the conversation to the sidebar. The **Chat + scene** layout puts the
conversation and its composer beside the live 3D scene. **Scene**
expands the viewport and reveals entities and their inspector. Both views share
the same simulation and task. Playback controls float inside the viewport;
the floor grid starts off and can be enabled from its header.

![Native sidebar, summary of the Panda reach evaluation and its workbench scene](docs/images/workshop-chat-scene.png)

The empty view groups its rotating greeting, compact composer and starter prompts
together. The composer grows with longer text and stays at the bottom during a
conversation. Its gray example comes from 80 shuffled prompts; examples change
when opening a project, sending or clearing a prompt, and stay fixed while typing.
Choose a model, describe a task and click the **Send** arrow. OpenRouter is
the default; Ollama is available in model setup. Your robot selection belongs to
the scene rather than the composer. **Activity** opens execution, traces, evidence,
training, cameras and managed environments. **Tools** in the project header exposes the current
contracts. The model discovers tools and receives actual physical results.

Each project remembers up to 40 conversation turns and its draft in
`.workshop/conversation.json`. The latest ten turns give a follow-up task its context:
each request, how its answer opened, and what was measured (the acceptance line and each
movement's result), not the rest of the answer, since a claim in an earlier answer is not
evidence (Failure Matrix F9). For anything older or in more detail, the agent's
`recall_runs` tool searches the project's saved run records by words or joint and returns
only what they measured, with each run's ID and date. Each task validates the current scene
afresh. Restoring a conversation never restores or replays tool calls. Switching projects uses the
existing save/cancel and simulation shutdown flow, with one active project at a time.
The screenshot shows a real Go2 settled with four contacts before submitting a task.

Every finished run, including stopped and failed ones, is also saved in full as
`.workshop/runs/<run id>.json` (the same ID as its conversation turn). The record holds
the request and model, each model call (start and end time, input, output, cached and
reasoning tokens, reported cost, the tools it chose, retries and provider errors), each
tool call (arguments, result, status, start and end time), the run's end time and its
working time without waits for answers, and the scene snapshot it left. The scripted
reference check and runs driven over MCP are saved the same way.

Ask for a dataset in the main chat. For example, “Please record a Go2 moving its front
right leg on a blue mat for VLA training.” The agent can stage the scene, record and
export, then show an **Open dataset** link in chat. **Data collection** in the project
toolbar gives manual access to the same recorder. Exports support LeRobotDataset v3.0
for VLA training and COCO bounding boxes, instance masks and class maps for vision. The built-in agent and MCP
clients can start, finish, inspect and export the same project datasets.
[Recording and export guide](docs/data-collection.md)

## Download

Download `Workshop-<version>-x86_64.AppImage` from the
[latest release](https://github.com/ismailabouzeidx/Workshop/releases/latest), make it
executable and run it:

```bash
chmod +x Workshop-*-x86_64.AppImage && ./Workshop-*-x86_64.AppImage
```

On first launch, choose the CUDA runtime for GPU physics and training on an NVIDIA
driver supporting CUDA 13, or choose CPU physics. The setup dialog shows the download
and installed sizes for each option. Workshop verifies the pinned wheels and installs
them in `~/.local/share/Workshop`. Set `WORKSHOP_DATA` to choose another folder.
**Set up physics…** in the
project menu switches between the two later. To generate scenes, choose **Download
Blender…** in the Environments tab (384 MB, also pinned) and install Bubblewrap from your
distribution; see [Blender environments](docs/blender-environments.md). The AppImage runs
on x86_64 Linux with glibc 2.34 or newer: Ubuntu 22.04, Debian 12, Fedora 35 and later.
How releases are built: [docs/release.md](docs/release.md).

For Windows 11 x64, see the [Windows preview and CUDA setup](docs/windows.md).

## Build and run from a fresh checkout

Workshop runs directly from the Python source checkout; installing its
requirements is the build step. There is no separate frontend build or Qt SDK
installation. The instructions below are for Linux. See the [Windows preview](docs/windows.md)
for its portable build and setup.

### 1. Prepare the machine

- **OS:** Ubuntu 24.04 on x86_64 is the verified desktop environment.
- **Python:** 3.11–3.13. Ubuntu 24.04's Python 3.12 is suitable; the checks have
  also been run on Python 3.13.
- **Graphics:** a working desktop session with compatibility OpenGL 2.1 or
  newer. A terminal-only SSH session is insufficient for the editor.
- **Simulation:** an NVIDIA GPU and working NVIDIA driver for `cuda:0`.
  Verification used an RTX 3060 Laptop GPU (6 GB) with driver 580.173.02.
  `WORKSHOP_DEVICE=cpu` selects slower CPU execution. Without `WORKSHOP_DEVICE`, Workshop uses
  the GPU when it can run MuJoCo Warp (compute capability 7.0, Volta, or newer) and the CPU
  otherwise: on an older GPU such as Pascal, MuJoCo Warp's collision kernels do not compile.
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
An environment that had the full `PySide6` installed needs `PySide6` and
`PySide6-Addons` uninstalled and then `PySide6-Essentials` reinstalled
(`pip install --force-reinstall --no-deps PySide6-Essentials==6.11.2`): the
packages share files, so uninstalling them deletes some of Essentials' own.

Go1/Go2 meshes, licenses, icons, and the editor font are already in this
repository. Additional robots can be discovered and downloaded from the agent.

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
or development server is needed. The chat composer opens immediately. Sending
your first message creates an empty scene and queues the request while physics
prepares. Opening a saved project also prepares physics in the background.
The editor accepts input while meshes load. Play becomes available when
preparation finishes. The project remains paused at time zero. Warp keeps
compiled kernels in its machine-local cache for later openings.

To choose a starting scene, open **Workspace → Create project** or press
**Ctrl+Shift+N** and enter a name and parent location. **Physics playground** includes a ground plane, drop cube, and sphere;
**Empty scene** includes the ground plane. The default **Go2 agent workflow**
starts with a ground plane and Unitree Go2, ready for a language task or reference check. **Open Project** selects an existing
`project.workshop` file. Click a sidebar chat to reopen its project and transcript.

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
outline. **Inspect** in the toolbar (Ctrl+I) opens detailed properties and direct joint tools for the selection, in either layout; the **Scene** layout also lists entities with an **Inspect selected** button. Spawn/Remove begins a new episode and resets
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

![Workshop opening directly into a new chat with saved chats in the sidebar](docs/images/workshop-projects.png)

Creating a project makes `<location>/<name>/project.workshop`. This JSON file
stores the project identity, format version, scene definitions, starting poses,
robot references, and robot ID allocator. The bundled Menagerie assets are
referenced by catalog ID, so copying or moving a project folder within the same
Workshop installation keeps it usable.

Textured surfaces of generated environments live beside it in `assets/`, as
files named by their SHA-256 hash; the project file stores only those references.
Copy the whole folder to keep textures. If a file is missing or altered, Workshop
shows plain geometry and says so; physics never depends on these files.

**Save Project** (**Ctrl+S**) writes scene edits such as Spawn and Remove.
Simulation motion does not mark a project as modified. Reopening starts paused
at time zero with the saved starting poses; this is not a runtime checkpoint.
Saves replace the file atomically, and unsupported or invalid files are rejected.
Creating a project never overwrites an existing directory.

**New chat** (**Ctrl+N**) or **Close Project** (**Ctrl+Shift+W**) opens a fresh composer.
A draft appears in the sidebar after its first message is sent. Right-click a saved
chat to rename it or delete its conversation. Deleting a chat keeps its scene,
assets, and training runs. Unsaved scene edits offer Save, Discard, or Cancel.
A pending scene operation must finish before closing. Only one editor and
physical world are active at a time.

An opening project can be closed during preparation. Workshop waits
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
| Inspect the selection (Joint Control) | Ctrl+I |
| Reset the editor camera | Home |
| Select an object | Left click in the viewport or Entities |
| Orbit / pan / zoom | Middle or right drag / Shift + drag / wheel |

The status bar shows the physical clock and contacts. **Inspect** (toolbar, Ctrl+I)
opens read-only properties and direct Joint Control for the selected object. During an agent run, playback,
reset, scene editing, and manual joint controls are disabled; **Stop** cancels
its movement and pauses physics.

MuJoCo's own Filament renderer (from `mujoco-studio`) draws the viewport, live training,
replays and evaluation videos alike: physically based materials, image-based light, soft
sun shadows and ambient occlusion, as the model's lights, materials and `filament.*`
settings ask. Generated environments are drawn from their render files.

## Spawn a robot

Select **Unitree Go2** below Entities and click **Spawn** while paused. Then
press **Play**. The robot starts above the floor, falls under gravity, and holds
its home joint pose through the original torque-limited motors. Select a robot
and use the trash button below Entities to remove it.

Scene edits reset all objects to their saved starting poses and begin a new
episode. Up to four Go2/Go1 instances occupy separated spawn bays. The catalog
also includes **Unitree Go1**, preserving its original position actuators and
force limits through mjlab's XML actuator adapter.

The vendored MJCF and meshes are unmodified and work offline. See
[asset provenance and licensing](assets/menagerie/PROVENANCE.md).

Open **Menagerie robots** in the sidebar to browse or install robots from a new
chat or an open project. All 49 robots in the pinned Workshop catalog appear
under **Training supported**. Choose **Install robot**, then **Spawn robot** in
an editable project. In chat, ask “Verify this robot can start training in this
room.” Workshop can preflight the selected robot and start its default PPO task.

To browse through chat, try **“Find Unitree humanoids and let me choose one to
download.”** The agent uses `search_robots`, offers up to three choices, and
`download_robot` waits for your selection in the conversation. Cancel or an
unanswered question downloads nothing. Installation leaves the scene unchanged;
ask **“Spawn the downloaded G1”** afterward, or use the robot selector in Scene.
The selector refreshes after installation without restarting the application.

Downloads use `robot_descriptions==3.3.0`, an Apache-2.0 library, and its pinned
Menagerie revision. **The first download caches a complete Menagerie snapshot,
which can take several minutes and substantial disk space.** Later robots reuse
that cache. Git must be on PATH. Workshop keeps a private, hashed copy of the
chosen model with its original license under `~/.cache/workshop/robots`; set
`WORKSHOP_ROBOT_CACHE` in `.env` to change that location. Installed models work
offline. Projects reference revision-specific asset IDs: another machine needs
the same installed package/cache before opening such a project. Downloaded robot
files are not embedded in the project or committed to this repository.

Workshop selects a training task for the robot you spawn. Go1, Go2, Spot and
ANYmal C have walking tasks. G1 and Booster T1 use `biped-walk`, and fixed-base
position-controlled mechanisms can use `joint-pose`. The other 28 robots use
`stabilize`, which drives their original actuators. This includes wheels,
tendons, torque motors and drone thrusters. To teach a specific skill, extend
the selected task with its observations, reward and evaluation criteria.
See [training robots](docs/training.md#robots) and
[robot discovery](docs/harness-tools.md#robot-discovery-and-downloads).

## Control a robot

Select Go2 (it is selected in a new Go2 project), let it settle with **Play**, then
pause. Click **Inspect** in the toolbar (Ctrl+I), select `FR_hip_joint` in **Joint
Control**, set **Target** to `0.080 rad`, and click **Apply**. The movement is queued
while paused; **Play** or **Step** advances it. The panel shows the measured joint
position and execution status. Every finished movement, from Joint Control, an agent,
MCP or the scripted check, is appended to the project's `.workshop/actions.jsonl` with
when it was accepted and finished, its request and its result.

**Minimum time** bounds the reference trajectory's duration from below;
**Timeout** bounds how long execution may wait for the measured target. Both use
simulation seconds and stop advancing while paused. After the trajectory finishes,
a movement ends once its joints have settled (each moved less than 0.0005 over the
last 0.5 s), so its result reports where they stay. Settled within the tolerance, it succeeds. A joint that carries load settles
short of its target by about the load divided by the controller's stiffness; settled
outside the tolerance, and too slow at its measured pace to reach it before the
timeout, the movement fails at once ("settled outside" its tolerance; a joint can
settle short of or past its target). A movement that never
settles ends at its timeout. Every result names each requested joint's measured
position, target and error. **Cancel**
holds the last commanded position; **Reset** restores saved poses and home gains.
Cancel an active movement before spawning/removing robots or starting another.
Runtime movements never change the saved project scene.

The control math comes from [mjlab's PD actuator](https://github.com/mujocolab/mjlab/blob/v1.3.0/src/mjlab/actuator/pd_actuator.py).
Smooth reference trajectories come from [Ruckig](https://github.com/pantor/ruckig),
using velocity, acceleration, and jerk bounds. Its MIT-licensed Python package
is pinned to 0.19.4 alongside mjlab 1.3.0. This first capability controls
joint positions. Data collection records these references alongside measured state.

## Inspect the harness tools

Click **Tools** in the project header. The native inspector lists the tool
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
runner exercises these contracts as a reference client; the language policy
uses the same environment and execution boundary. The catalog now contains
**31 tools**: terrain creation, primitive edits, Go1/Go2 spawning and selection,
calibrated RGB-D camera captures, joint actions, and configurable learning jobs.
Language discovery loads focused `world`, `robots`, `cameras`, `datasets`, `training`, and `assets`
groups. Inspect tools shows the complete catalog and current availability.
See [tool reference and prompt examples](docs/harness-tools.md).

Scene edits reset saved poses and begin an episode; they are distinct from
physical robot movement. Cameras capture mjlab state without stepping it, and
the native **Cameras** tab displays the latest RGB frame. The viewport draws each scene
camera where it looks, a camera placed inside its own robot is refused, and an
image-capable model sees every capture it takes. Camera rendering and
training require CUDA. Save the project to retain terrain and camera definitions.
The Data collection panel records demonstrations during physical execution.

![Native harness tool inspector](docs/images/workshop-tools.png)

The [expanded tool guide](docs/harness-tools.md) lists the new groups and current
limits. The native integration check constructs a Go1 stair scene, captures
calibrated RGB-D and validates a learning configuration through the same tools.

![Native Go1 and Go2 with generated stairs and a calibrated camera capture](docs/images/workshop-world-tools.png)

Both robots settled under mjlab physics with eight world contacts. The camera
panel shows an actual 320 × 240 RGB-D capture at the displayed physics step;
this is a scene/sensor check, before connecting a language model.

## Generate environments with Blender

The `assets` group can author new static environments with Blender Python,
validate mesh collisions and physical spawn/support, and load a seed variant
into the same simulation owner. Install Blender, Bubblewrap and util-linux;
set `WORKSHOP_BLENDER=/absolute/path/to/blender` in `.env`, then launch normally.
The native **Environments** tab shows jobs, seeds, validation and load controls.
Saved geometry reopens without running Blender.

For photographic surfaces, install the pinned texture library once (about 24 MB of
CC0 textures from [Poly Haven](https://polyhaven.com), verified by SHA-256):

```bash
python scripts/fetch_materials.py
```

The agent then lists them with `list_materials` and applies them in Blender with
`use_material(obj, "leafy_grass")`; Workshop maps them onto the meshes when it
imports the environment.

Beyond that library, the agent can search all of Poly Haven's CC0 catalog with
`search_assets` and download models, textures and skies with `fetch_asset`: a real
tool cart, workbench or sofa instead of boxes. Downloads are checked against Poly
Haven's checksums, kept in `artifacts/polyhaven` (or `WORKSHOP_ASSET_CACHE`) and
credited in the environment's notes. Authoring code places them with
`use_model("tool_cart", location=(x, y, 0))`, `use_material(obj, id)` and `use_sky(id)`.

The same search also covers these sources, about 64,000 models and 2,000 materials,
once their indexes are built (about 670 MB of their published metadata, ten minutes;
the indexes kept are 8 MB):

```bash
python scripts/fetch_catalogs.py
```

| Source | What it adds | License |
|---|---|---|
| [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets) | 2,919 OpenUSD packages, including furniture, appliances and manipulation props | CC BY 4.0 |
| [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 7,953 artist-made furniture and home products with PBR materials and real sizes | CC BY 4.0 |
| [Objaverse](https://objaverse.allenai.org), as curated by AI2's ObjaTHOR | 50,092 objects of every kind, each with a description, real size, front and where it goes | each author's Creative Commons license |
| [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research) | 1,033 scanned household items for shelves and tables | CC BY 4.0 |
| [ambientCG](https://ambientcg.com) | 2,039 PBR materials | CC0 |

Every result names its source and license, a person can ask for only some licenses (the
agent then filters by them), and a scene's notes credit every author it used. Browsing
covers them too: each source's assets are filed under Poly Haven's sections (a sofa from
Amazon and one from Objaverse both under Furniture/Seating), and a section's pages
take turns between the sources. Models
download on first use, checked against each source's published checksum or size.

### NVIDIA OpenUSD models in scenes and training

Workshop discovers installed packages in `artifacts/simready` or `WORKSHOP_SIMREADY_ROOT`
when it builds its first local index. With the project Python environment active, run
`python scripts/fetch_catalogs.py simready` to index NVIDIA's full catalog, or add
`--local-only` to refresh the installed packages offline.
The Hub client downloads individual packages at the pinned dataset revision on first use.
The importer verifies the package's bill of materials and file hashes. Blender 5.2.1
composes its root USD layer with its payloads, transforms, units, UVs and USD Preview
Surface materials inside the existing Bubblewrap sandbox.

The built-in agent and MCP clients can search for `{"query":"mug","source":"simready"}`,
call `fetch_asset` with the returned ID, then use it with `place_model` or as a
`shape="mesh"` training task object. The fetch result includes dimensions in meters.
Workshop uses each model's visible rest pose and its own convex collision conversion.
Doors and drawers stay fixed within the model. Native placements keep an object ID
and label for camera segmentation.

For baked lighting, use fetched models in a Blender environment job with `look="baked"`,
validate the variant, then load it. Cycles bakes the static room together. Keep each
object that needs its own mask as a separate `place_model` placement, since the baked
background is partitioned into static meshes. Training copies static room geometry.
To pick up an existing prop, bind its editor ID in `spec.scene_objects`, for example
`{"item":"packet_3"}`. The robot trains with that prop's pose, mass and collision shapes.
Set `commands.target.scene_target` to a fixture ID and local offset for a named destination.
`validate_training` lists the bindings and excluded props.

For a mounted arm with a gripper, extend `place`. A fixed-base mechanism can train
on joint targets with `joint-pose`. Both support flat and generated worlds.
For a quadruped, `walk` selects terrain-aware walking in a generated world. Validate the
robot and task in each world before training. Each run records its checkpoint and
the outcome of the task's evaluation. Locomotion can train over multiple validated
layout seeds in a job. For manipulation, run each training layout separately.

### Sculpted ground

Ground need not be flat. `terrain((40, 40), relief=2.0, flat=[(0, 0, 3)])` sculpts
hills, and any large sculpted or displaced ground in a generated or imported scene
collides exactly: Workshop turns it into a MuJoCo heightfield that the robot walks, its
height scan reads and training uses, instead of convex hulls that would fill the
valleys. `use_model(id, location, on=ground)` stands a model on the slope there.

Try: “Generate a cosy two-room house in Blender — a living room with a sofa, rug, table
and chairs, and a bedroom, joined by an open doorway — with windows, library textures
on the floor and walls, and warm afternoon sunlight. Validate it and load it.” The agent
works in rounds: it browses the catalog by section, drafts the scene unbaked in about a
minute, reads a layout report of the draft, revises, and only then bakes the lighting,
validates and loads. Workshop reads each attempt like an imported file.

To bring in a scene you built yourself, click **Import scene…** in the
**Environments** tab and choose a `.blend` or `.glb`. Workshop opens it in the same
sandbox, keeps its materials, sun and evaluated modifiers, builds convex collision
shapes (tag decoration with a `workshop_collision = False` custom property), finds open
floor for a robot (or uses an Empty named `workshop_spawn`). With
**Bake lighting** (the default), Cycles also bakes the file's own lights into the
surfaces, so the editor and robot cameras look like Blender's render (about a minute on
an NVIDIA GPU, a few minutes on the CPU). Then validate and load it like a generated
variant.

![Go2 in an imported Blender house](docs/images/workshop-imported-house.png)

To keep a still, click **Save Image…** in the viewport header: the viewport's own
renderer draws what it shows, 1920 pixels wide, without the editor's grid, outlines and
camera markers, and saves it as a PNG.

[Setup, contracts, library choices and limits](docs/blender-environments.md)
explain the full pipeline, imports and held-out-layout learning. Walking in a generated
world uses the built-in walking task; environment generation does not invent new rewards.

![Go2 in a physically generated Blender environment](docs/images/workshop-blender-environment.png)

## Run a language task with OpenRouter

Open the model button in the composer and choose **OpenRouter → Browse models**.
Search by name or model ID and choose one marked **Chat and tools** to run Workshop
tasks. The picker loads the current catalog and supports refresh. You can also enter
an ID directly. Enter your OpenRouter API key and accept. Enter a task and click **Send**.
The same discovery, world, Blender and training tools are available to either provider.
Model choices are remembered across projects and launches. The masked API key is
saved in your system credential store through `keyring` 25.7.0 (MIT, Python ≥3.9).
Linux needs an unlocked Secret Service provider such as GNOME Keyring or KWallet.
If the store is unavailable, Workshop reports that the key is session-only.
You can also configure your local `.env`:

```dotenv
WORKSHOP_AGENT_PROVIDER=openrouter
WORKSHOP_AGENT_MODEL=provider/model-id
OPENROUTER_API_KEY=your-key
```

Replace `provider/model-id` with an actual OpenRouter model ID that supports tools.
Tasks and environment observations go to OpenRouter and its selected model provider;
OpenRouter bills API usage. The key is masked in setup and is not written to project
files or agent run records. `WORKSHOP_AGENT_BASE_URL` applies only to Ollama.
Switch back using **the model button → Ollama**, or set `WORKSHOP_AGENT_PROVIDER=ollama`.

The adapter uses [LangChain's native ChatOpenRouter integration](https://reference.langchain.com/python/langchain-openrouter/chat_models/ChatOpenRouter)
(`langchain-openrouter` 0.2.8, MIT; OpenRouter SDK 0.10.8, Apache-2.0). Both support
Workshop’s Python 3.11–3.13 range. Requests have a 10-minute
timeout and a 16,000-token output limit, so whole Blender scene scripts fit, with SDK
retries explicitly disabled.
Verification covers SDK tool-call serialization, tool results, authentication/server
failures and native provider switching using local HTTP fixtures; it does not claim
a live paid-model task has been verified.

The **$** field beside the prompt sets a spend budget for the task, from the cost OpenRouter
reports for each model call. The agent plans its scene drafts to finish within it: the last
generation the budget affords becomes the final baked build, and once the budget is used up
it answers in text. Leave it at **No budget** for no limit; a local Ollama model reports no
cost, so a budget cannot bind there.

## Run a language task with Ollama

Install [Ollama](https://docs.ollama.com/linux), then start its server if your
installation does not already run it as a service:

```bash
./scripts/run-ollama.sh
```

In another terminal, pull a model that supports tools and confirm it is available:

```bash
ollama pull qwen3:1.7b
ollama list
```

[`qwen3:1.7b`](https://ollama.com/library/qwen3:1.7b) is a 1.4 GB example with tool
support; larger models such as `qwen3:4b` can also be used. Model downloads and inference
memory are additional to Workshop's
physics requirements; larger models need more RAM/VRAM. Workshop does not install
Ollama, download weights, or start its server when opening a project.

For Ollama, set these values in `.env` or choose Ollama in model setup:

```bash
WORKSHOP_AGENT_PROVIDER=ollama
WORKSHOP_AGENT_MODEL=qwen3:1.7b
WORKSHOP_AGENT_BASE_URL=http://127.0.0.1:11434
```

Use the exact model tag you pulled. Existing `.env` files need these entries
added. Alternatively, click **the model button in the composer** to enter a model tag and Ollama
server URL. Your saved model choice takes precedence over `.env`. This connection needs no API key.
The task and observations go to the configured Ollama server; remote tracing is disabled.

1. Launch `./workshop`, create a **Go2 agent workflow** project, and wait for preparation.
2. Select the robot in the scene, and enter a task such as:
   “Let the Go2 settle, move its front-right hip to 0.08 radians, then return it
   to its starting target and report the measured results.”
3. Click **Send**. The model initially sees only `discover_tools`. Discovery
   returns implemented schemas, current scene/episode identity, and source joint limits.
4. Follow **Execution**, **Trace**, and **Evidence** for actual tool choices,
   arguments, action IDs, and measurements. The finished run is saved to
   `.workshop/runs/`; **Export run** saves the latest run, without the final scene
   snapshot, to a file you choose.

Alongside the three robot/environment tools, the language harness implements:

- **`discover_tools`** — discover the selected robot's implemented capabilities and schemas.
- **`simulate`** — advance the existing world for 0.1–5 simulation seconds, pause,
  and return physical state; useful for settling and inspecting dynamics.

The language `move_joints` adapter submits the existing typed action, starts
playback, waits for its measured terminal result, and pauses. Its returned snapshot
includes the action status and failure reason; the trace retains completion-time
measurements. A timeout is returned to the model as a failed movement so it can
respond to the result. The underlying environment/API still acknowledges acceptance
first; it does not equate acceptance with success. Physics stays paused between tools.

**Completed** means the model finished its tool-calling run. The harness separately
counts movements whose joints reached their targets and movements that did not; that
check is per joint, so a robot can tip over while its joint arrives. The displayed
**Model response** is the model's statement, not an independent task-success certification. Go2, Go1
and downloaded quadrupeds train PPO policies from
[task specs](docs/training.md#task-specs). The built-in
tasks are walking, climbing stairs, turning in place, standing up after a fall,
jumping and pushing a ball. A model can also write its own spec from mjlab's terms
and checked math expressions, which preflight tries before training. Camera
capture is available; the text-only model receives metadata, not image pixels.
Demonstrations and labeled camera datasets are available in the datasets tool group.

Runs permit one tool call per model turn, at most 48 model calls and 64 tool calls,
plus 24 of each for every training attempt, and an hour of wall time, not counting
time spent waiting for your answers or for training. Asked to teach a skill, the
agent trains, reads each attempt's report and tries again until the skill's
evaluation passes or the request's training budget (Model setup, three hours unless
changed) is spent. Goals keep existing source joint limits, scene/episode
validation, action deadlines, and motor limits. Invalid requests and changed episodes
stop the run. A run adopts its own successful scene edits while retaining its
original request in the report. **Stop** interrupts inference, cancels only the run's active movement,
holds its reference, and pauses without reset. The latest report remains until rerun;
it is sampled task evidence, not a control-rate demonstration dataset.
When a task leaves out something that matters, such as "add a camera" without
saying where, the model asks: the Agent panel shows its question with suggested
answers and a box for your own. Otherwise its reply ends with the assumptions it made.
Stopping a model turn also cancels a training job it started. After the turn finishes,
use **Training → Cancel training** to stop its independent learning job.

LangChain 1.4.4 supplies the agent/tool loop and call-limit middleware on LangGraph
1.2.14. The native provider adapter uses `langchain-ollama` 1.1.0 and Ollama's Python
SDK 0.6.3. These packages are MIT licensed and compatible with Workshop's Python
3.11–3.13 range. There is no custom language parser, scripted substitution for a
model, automatic physical-tool replay, or model retry. See the official
[LangChain agent API](https://docs.langchain.com/oss/python/langchain/agents),
[ChatOllama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama),
and [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling).

Verification exercised LangChain and the native Ollama SDK with explicit model/HTTP
test fixtures, including a complete native GPU reach/return, physical failure feedback,
Stop, validation, capability filtering, and call limits. The exact Go2 training
prompt also ran against a live local Ollama server with `qwen3:1.7b`: the model
discovered tools and selected `start_training`, and learning continued after its
turn finished. This verifies that workflow; arbitrary language-task reliability
depends on the chosen model and measured tool outcomes.
The expanded catalog also passed a live read-only Ollama discovery/list flow;
the native world/camera workflow uses explicit model fixtures and actual CUDA
physics/sensors. Its short training checks do not establish new learned skills.

If the run reports an Ollama connection error, check that the server is running,
its URL is correct, and `ollama list` includes the exact configured tag. A model
without tool support cannot operate the harness. Inference timeouts remain visible.

## Drive Workshop from another agent (MCP)

Workshop's agent tools are also an MCP server, so an outside agent such as Claude Code can
build scenes, spawn robots and start training through the same validated contracts the
built-in agent uses. Every tool except `discover_tools` and `ask_user` is listed with its
schema and rules. Calls run one at a time, training pictures and camera captures come back
as images, and an error result reports the same reason the built-in agent would see and
changes nothing.
Training tools need a CUDA device and a trainable robot; scene generation needs Blender and
the sandbox described above.

### From the running editor

Open **Model** in the Agent panel and turn on *Let another agent drive this project over
MCP*. The editor then serves the scene you are watching over HTTP on this computer only
(127.0.0.1, on a free port it remembers) and shows the line that registers it in Claude
Code, with a Copy button:

```bash
claude mcp add --transport http workshop http://127.0.0.1:PORT/mcp
```

Register it once: the switch and the port are remembered, so the editor listens again at
its next launch. While an agent is connected, the Agent panel shows its calls as a run of
stages, says who is connected ("Claude Code is connected"), and keeps your own prompt and
the playback controls waiting, as it does while the built-in agent works; the project marks
itself modified as the scene changes, so Save works as usual. The agent holds the scene from
its handshake or first call until it disconnects or has made no call for two minutes; its
next call opens a new run. One agent connects at a time, requests from any other host or
origin are refused, and turning the switch off, or closing the project, disconnects the
agent and closes the port.

Scenes are built in a live Blender scene that stays open for the agent's run:
`edit_blender_scene` runs a small piece of Blender Python against it in seconds, and
`build_blender_scene` replays the edits through ordinary generation, so the agent can
measure and correct dozens of times instead of waiting minutes per round. An agent that goes quiet and comes back keeps its live scene.
See [the live Blender scene](docs/blender-environments.md#the-live-blender-scene).

The shortest path is to pick **Claude Code** or **Codex** as the provider in Model setup.
Workshop checks that the command is installed, and Send in the Agent panel then opens that
agent in a terminal beside the scene with your message as its first prompt, this project
served to it over MCP for that run only, and its notes written to the project's
`.workshop/agent/` folder as `CLAUDE.md` and `AGENTS.md`: what the project is, the scene at
that moment, what this computer can do, and the method the built-in agent follows, in the
same words. The same method is the MCP server's instructions, so an agent registered by hand
gets it too. The agent runs on its own plan, signed in on your computer; Workshop never sees
that login.

### Headless, over stdio

Serve a project without the editor (a missing folder is created):

```bash
PYTHONPATH=backend .venv/bin/python -m workshop.agents.mcp_server --project ~/workshop-projects/demo --device cpu
```

Register it in Claude Code once, with absolute paths:

```bash
claude mcp add workshop --env PYTHONPATH=/path/to/workshop/backend -- /path/to/workshop/.venv/bin/python -m workshop.agents.mcp_server --project /path/to/workshop-projects/demo --device cpu
```

The connected agent shows up in the project as a run of stages, and the scene is saved to
the project when it disconnects, so opening the project in the editor shows what it built.

## Train Go2 to walk

With a prepared Go2 selected and an Ollama model connected, enter:

> train a policy to teach the go2 to walk

For other configurations, ask for Go1, rough terrain, stair height, rollout steps,
mini-batch size or learning rate. For example: “Validate Go1 walking with 128
environments, 24 rollout steps and mini-batches of 1024.” The harness exposes
`list_training_tasks` and `validate_training` before launching. PPO is the current
algorithm; unsupported algorithms and non-divisible batch sizes fail validation.
Learning copies the selected robot, terrain and static obstacles into independent
worlds; its receipt lists excluded robots, dynamic props and cameras. See
[supported tools and limits](docs/harness-tools.md).

The agent discovers and calls the training actions. **Training** shows the real
PPO iteration, metrics, checkpoints, cancellation, and the final walking evaluation.
Defaults are 1,500 iterations on 256 environments; an NVIDIA GPU is required.
Learning continues after the harness reports the accepted job ID. A finished job
counts as verified walking only when its measured evaluation gate passes.
Click **Training → Watch training** to see one Go2 in the actual training batch,
with its current iteration, episode, measured speed and foot contacts. **Follow
robot** tracks it; **Freeze view** pauses the display while learning continues.
Closing this window also leaves learning running. Use **Cancel training** to stop
the job. Training runs faster than real time, so the view samples its latest poses
and shows exploration and resets as the policy learns.
**View evaluation** replays the physical rollout in a native 3D window, and
**Export video…** saves the learned policy's evaluation as a 720p MP4, drawn
with the scene's own look.

Tasks are JSON specs over mjlab's own terms, trained with RSL-RL PPO on each robot's
original Menagerie physics. Training copies the scene's terrain and static
obstacles. Full task, robot, action-space, ownership, evaluation, artifact and
library details are in [the training workflow](docs/training.md).

![Native live view of a Go2 in the actual training batch](docs/images/workshop-live-training.png)

Early exploration in a 30-iteration smoke run, viewed while PPO continues.

The exact prompt ran through live Ollama `qwen3:1.7b`, followed by 1,500 PPO
iterations. The learned policy passed all eight 20-second held-out episodes:
**0.479 m/s**, **9.51 m** mean forward travel,
**0.276 m** mean body height. The untrained baseline was stationary.
See [the recorded validation](docs/training-verification.json) for tool arguments,
seeds, library versions, baseline/learned measurements and checkpoint hash.

![Native Go2 training workspace with the completed walking evaluation](docs/images/workshop-training.png)

The Training tab shows the final job after the language turn has handed it off.

![Recorded physical rollout of the trained Go2 walking policy](docs/images/workshop-walking.png)

The evaluation viewer displays measured poses from the real physics rollout.

## Run the reference workflow

Choose **Reference check** in Agent, keep the hip target at `0.080 rad`, and
choose **Reference check** from the Activity window, then click **Send**. This local scripted baseline needs no Ollama server or model.
It uses LangGraph to inspect, settle for two simulation seconds, reach, return,
and verify through the same environment. It captures the held starting target
and requires measured error ≤0.030 rad and speed ≤0.1 rad/s for both movements.
Actual GPU runs passed with four world contacts. This provides a comparison for
model-selected operations without changing the physics or action implementation.

The native layout uses an opening task prompt inspired by
[Codex](https://openai.com/codex/) and a task/result split inspired by
[Claude artifacts](https://support.claude.com/en/articles/17153992-what-are-artifacts-and-how-do-i-use-them).
Its Scene view draws on [NVIDIA Isaac Sim's scene workspace](https://docs.isaacsim.omniverse.nvidia.com/latest/gui/index.html)
and [LangSmith Studio's execution inspection](https://docs.langchain.com/langsmith/studio).

## Architecture

- `backend/workshop/agents/environment.py`: simulator-independent environment port and shared-session adapter.
- `backend/workshop/agents/models.py`: typed task requests and run evidence.
- `backend/workshop/agents/tools.py`: inspectable tool descriptions and schemas from execution models.
- `backend/workshop/agents/world_tools.py`: scene, camera and learning-setup adapters.
- `backend/workshop/terrain.py`: mjlab terrain generation shared by physics/rendering/training.
- `backend/workshop/cameras.py`: calibrated sensor configuration and capture artifacts.
- `backend/workshop/desktop/tool_inspector.py`: read-only tool availability and contract inspection.
- `backend/workshop/agents/runtime.py`: shared run ownership, validation, cancellation, and reference workflow.
- `backend/workshop/agents/language.py`: library agent, capability filtering, and physical tool adapters.
- `backend/workshop/agents/provider.py`: native Ollama and OpenRouter model connections.
- `backend/workshop/training/models.py`: shared training requests, jobs and evaluation evidence.
- `backend/workshop/training/service.py`: asynchronous training owner and persisted job status.
- `backend/workshop/training/task.py`, `worker.py`: library task configuration and fixed PPO worker.
- `backend/workshop/desktop/training_panel.py`, `training_view.py`: learning progress,
  live training viewing and measured evaluation replay.
- `backend/workshop/desktop/agent_panel.py`: task configuration, progress, trace, evidence, and export.
- `backend/workshop/scene.py`: saved scene definitions, live joint/body state, and immutable snapshots.
- `backend/workshop/projects.py`: versioned project files, scene validation, and atomic saves.
- `backend/workshop/desktop/workspace.py`: new-chat launch and single-editor lifecycle.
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
- `backend/workshop/desktop/scene_view.py`: the view of published articulated state, drawn by
  MuJoCo's Filament renderer (`backend/workshop/filament.py`).
- `backend/workshop/desktop/window.py`: Agent/Scene navigation, selection, and controls.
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
port. Follow the repository's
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
Learning checks exercise real PPO/checkpoints, held-out evaluation, worker lifetime,
cancellation, live viewing, native evaluation replay and the TensorBoard iteration axis. CUDA
learning checks are skipped when `WORKSHOP_DEVICE=cpu`. All 86 native/GPU checks
passed against the official mjlab 1.3.0 wheel and required RSL-RL 5.0.1; the full
requirements also resolved against official package metadata.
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
