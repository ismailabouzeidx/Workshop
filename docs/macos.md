# Workshop on Mac

Linux is the best-supported platform for Workshop. Use the Mac preview for local
simulation and Go2 policy training on Apple Silicon.

The Mac build targets **Apple Silicon (M1 or later) with macOS 15 or later**. In
About This Mac, check that the processor is listed as an Apple chip. The app
includes Python and the CPU physics runtime.

1. Download and unzip `Workshop-…-macOS-arm64.zip` from the
   [latest GitHub release](https://github.com/ismailabouzeidx/Workshop/releases/latest).
2. Move `Workshop.app` to Applications and open it. This preview is ad-hoc
   signed. If macOS blocks a trusted copy, use **System Settings → Privacy &
   Security → Open Anyway**.
3. Choose **New project → Go2 agent workflow**, then click **Play** to simulate.
   Workshop stores its app data under `~/Library/Application Support/Workshop`.
   Save projects wherever you want to keep them.

Robot simulation and the viewport run locally. The viewport uses MuJoCo's
classic renderer and draws basic materials, lights, and scene geometry.

On a Mac with PyTorch MPS available, Workshop automatically runs PPO policy updates
on the Apple GPU through Metal. MuJoCo steps training physics and evaluates the
checkpoint on the CPU, so large batches can take longer than on Linux CUDA. The
Training panel shows both devices. With MPS unavailable, the CPU-only check is
limited to 20 iterations and 64 environments.

CUDA-dependent robot camera tools run on the Linux CUDA setup. Blender scene
authoring and import require the Linux sandbox. Existing Workshop projects and
their validated scenes can be opened on either platform.

## Build the app

On an Apple Silicon Mac with macOS 15 or later, install the Xcode command line
tools and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the
checkout, run these commands.

```sh
python3 packaging/build_macos.py
build/macos/Workshop.app/Contents/MacOS/Workshop --self-test --desktop
build/macos/Workshop.app/Contents/MacOS/Workshop --self-test --training metal
```

The build writes `dist/Workshop-…-macOS-arm64.zip` and a SHA-256 checksum. The
desktop self-test opens a real Go2 project, steps CPU physics, and renders that
state through the native viewport. The Metal self-test verifies that a short Go2
PPO job updates its policy weights on MPS and evaluates the saved checkpoint.
For a branch build, the same ZIP is inside the `workshop-macos-arm64` Actions artifact.

## Run from a checkout

```sh
uv venv --python 3.13
uv pip install -r requirements.txt --overrides packaging/macos-overrides.txt
WORKSHOP_DEVICE=cpu ./workshop
```

If you have a checkout-specific `.env`, set `WORKSHOP_DEVICE=cpu` there too. The
launcher uses that file's settings.
