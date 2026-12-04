# Workshop on Windows

The preview targets Windows 11 x64. Install Microsoft's Visual Studio Build Tools
with **Desktop development with C++** and a Windows SDK so Warp can compile CPU
physics kernels. Use a local desktop session with an OpenGL-capable driver.
Download `Workshop-…-Windows-x64.zip` from the
[latest GitHub release](https://github.com/ismailabouzeidx/Workshop/releases/latest),
extract it, and open `Workshop.cmd`. Workshop includes its own Python and stores
application data under `%LOCALAPPDATA%\Workshop`.

Create a **Go2 agent workflow** project and click **Play** to start simulating.
The CPU runtime also supports the short policy-training smoke test.

## Train on an NVIDIA GPU

Close Workshop, install a recent NVIDIA driver that supports CUDA 13, and run
`Install-CUDA.cmd` in the extracted Workshop folder. This downloads PyTorch 2.15
with CUDA 13.2 into that copy of Workshop. On the next launch, Workshop selects
`cuda:0` if PyTorch can see a compatible GPU. The Training panel uses the same Go2
PPO worker, checkpoints and held-out evaluation as the Linux app.

Run the following commands from a terminal in the extracted folder to verify the
installation. The CUDA check requires an actual visible GPU and verifies that
Go2 PPO changed the actor's weights on that device. A short smoke run does not
establish that the policy has learned to walk.

```bat
Workshop.cmd --self-test --physics --desktop
Workshop.cmd --self-test --training --device cuda:0
```

The Windows preview uses Filament over OpenGL. To select MuJoCo's classic
renderer, run `set WORKSHOP_WINDOWS_RENDERER=classic` from Command Prompt before
launching `Workshop.cmd` in the same window. Windows CI saves comparison PNGs of
the same Go2 scene with both renderers.

The Blender authoring sandbox requires Linux. Collision-checked arm routes require
OMPL's Python bindings, which are unavailable in the pinned PyPI release on
Windows. Git is needed to download additional Menagerie robots.

## Build and test from source

Use Python 3.13, Git and uv on Windows x64.

```powershell
python packaging/build_windows.py
```

The Windows Actions workflow runs the packaged app on the standard Windows runner.
For a branch build, the same ZIP is inside the `workshop-windows-x64` Actions artifact.
To exercise CUDA on Windows, dispatch it with the label of a Windows x64 runner
that has a compatible NVIDIA GPU.
