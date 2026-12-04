# Releases

Each GitHub release includes a Linux x86_64 AppImage, an Apple Silicon macOS ZIP,
and a Windows 11 x64 ZIP, with a SHA-256 checksum for each package. Linux is the
preferred platform. The [Mac](macos.md) and [Windows](windows.md) builds are previews.

The Linux AppImage carries a portable CPython 3.13
([python-build-standalone](https://github.com/astral-sh/python-build-standalone)), Qt
(PySide6 essentials), MuJoCo, the agent stack, Workshop itself, its robots and the CC0
texture library. The image also includes mjlab, built from the exact Git revision in
`requirements.txt`. The physics runtime (PyTorch, Warp, MuJoCo Warp and RSL-RL) is
several gigabytes with CUDA, beyond GitHub's 2 GB limit per release file, so the app
downloads it on first launch, as desktop ML apps such as InvokeAI and LM Studio do.

## Pinned packages

`packaging/lock.py` splits `requirements.txt` into the AppImage's packages and the
runtime, resolves both with uv for CPython 3.13 on glibc 2.34, and writes:

- `packaging/pylock.base.toml`: installed into the AppImage at build time;
- `resources/runtime/cuda.json` and `cpu.json`: every runtime wheel's URL, size,
  SHA-256 and unpacked size (PyPI's CUDA 13 PyTorch, or PyTorch's CPU build). The
  unpacked sizes come from each wheel's zip index, read with HTTP range requests.

The setup dialog displays the download and installed size of each runtime from its manifest.

Rerun it after changing `requirements.txt`; `test_release.py` fails until the two agree.

```bash
.venv/bin/python packaging/lock.py
```

## First launch

`runtime_install.py` detects an NVIDIA GPU through the driver (CUDA 13 or newer) and the
setup dialog offers the matching runtime, or the CPU build. Downloads resume after an
interruption, come only over HTTPS from PyPI, PyTorch or NVIDIA’s package index, and must match their
pinned size and SHA-256. Wheels are unpacked into a staging folder that becomes the
runtime only when complete, so a failed or cancelled setup leaves nothing half
installed. The pinned wheels (name, version, SHA-256) name the runtime's folder, so a
release that changes them installs beside the old runtime and then removes it, while
other manifest edits do not. Training and Blender workers inherit `WORKSHOP_DATA` and
the manifests and activate the runtime themselves, including its `.pth` files.
**Set up physics…** in the project menu reopens the dialog; until a runtime is
installed, physics explains how to get one.

In the earlier MuJoCo 3 AppImage test on an RTX 3060 laptop at 0.9 MB/s, the CPU runtime downloaded, verified and
installed through the dialog in 12 minutes, after which the AppImage opened a Go2
project on `cpu`. With the CUDA runtime the AppImage ran physics on `cuda:0` in real time
and a 10-iteration training job (its own worker process) finished in 38 seconds.

## Blender

**Download Blender…** in the Environments tab fetches blender.org's Linux build of the
verified version (5.2.1, 384 MB), checks its SHA-256 with the same resumable downloader
and unpacks it into `~/.local/share/Workshop/blender`. `WORKSHOP_BLENDER` or a `blender`
on PATH still take precedence. Blender's sandbox needs Bubblewrap from the system.

## Building

```bash
python3 packaging/build_appimage.py
```

Needs git and uv. The build downloads python-build-standalone, appimagetool and the
AppImage runtime, each pinned by SHA-256, installs the base lock, copies Workshop's
tracked files (not its tests) and the texture library, removes unused parts of the
standard library and Qt, precompiles all bytecode (the AppImage is read-only) and writes
`dist/Workshop-<version>-x86_64.AppImage` with a `.sha256`. `--self-test` checks a
build without a display, network or GPU:

```bash
APPIMAGE_EXTRACT_AND_RUN=1 dist/Workshop-*-x86_64.AppImage --self-test
```

## Publishing

Tag the `main` commit you want to release. Use an unused version number such as
`v0.1.0` for the first release.

```bash
git fetch origin main
git tag -a v0.1.0 origin/main -m "Workshop 0.1.0"
git push origin v0.1.0
```

**Release Workshop** builds and tests all three packages on native runners. When
all builds and checksum checks pass, the workflow publishes one release with
all six files and GitHub-generated notes.

To get test downloads from a branch before tagging, run **Release Workshop** from
the Actions tab and select that branch. Download the packages from the run's
artifacts.
