# Run Workshop locally

## Build and run from a fresh checkout

Workshop runs directly from the Python source checkout; installing its
requirements is the build step. There is no separate frontend build or Qt SDK
installation. Linux is the best-supported platform and this guide covers the
Linux setup. Apple Silicon users can follow the [Mac preview guide](macos.md).

### 1. Prepare the machine

- **OS:** Ubuntu 24.04 on x86_64 is the verified desktop environment.
- **Python:** 3.11–3.13. Ubuntu 24.04's Python 3.12 is suitable; the checks have
  also been run on Python 3.13.
- **Graphics:** a working desktop session with compatibility OpenGL 2.1 or
  newer. A terminal-only SSH session is insufficient for the editor.
- **Simulation** runs on CPU or a compatible NVIDIA GPU. CUDA physics requires
  compute capability 7.0 (Volta) or newer and a working driver. Verification used
  an RTX 3060 Laptop GPU (6 GB) with driver 580.173.02. Set `WORKSHOP_DEVICE=cpu`
  for CPU execution. When the source launcher picks a device automatically, it
  uses a compatible GPU when available and falls back to CPU.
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
For a machine without a compatible NVIDIA GPU, edit `.env` to set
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

Workshop runs one editor per user. Launching it again, from the application menu
or with `./workshop`, brings the open window forward instead of starting a second
editor, and `./workshop path/to/project` opens that project in it.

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
moving the checkout. For packaged installs, see the [release guide](release.md).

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
outline. Press **Ctrl+I** or click **Inspect** in either layout to open the
selection's properties and **Joint Control**. Spawn and Remove start a new
episode and reset the scene. The project menu beside its name contains **Reset Workspace Layout**;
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

![Workshop opening directly into a new chat with saved chats in the sidebar](images/workshop-projects.png)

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
| New chat / open project | Ctrl+N / Ctrl+O |
| Save / close project | Ctrl+S / Ctrl+Shift+W |
| Play / pause | Space |
| Advance one physics step while paused | . |
| Reset the simulation | R |
| Frame the selected object | F |
| Inspect the selection and open Joint Control | Ctrl+I |
| Reset the editor camera | Home |
| Select an object | Left click in the viewport or Entities |
| Orbit / pan / zoom | Middle or right drag / Shift + drag / wheel |

The status bar shows the physical clock and contacts. **Inspect** opens
read-only properties and direct Joint Control for the selected object. During an agent run, playback,
reset, scene editing, and manual joint controls are disabled; **Stop** cancels
its movement and pauses physics.

MuJoCo's own Filament renderer (from `mujoco-studio`) draws the viewport, live training,
replays and evaluation videos alike: physically based materials, image-based light, soft
sun shadows and ambient occlusion, as the model's lights, materials and `filament.*`
settings ask. Generated environments are drawn from their render files.
