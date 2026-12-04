"""Build Workshop's AppImage.

    python3 packaging/build_appimage.py

Needs git, uv and dpkg-deb on PATH and network access the first time; downloads are cached in
build/appimage/downloads and checked against the SHA-256s pinned below. Writes
dist/Workshop-<version>-x86_64.AppImage and a .sha256 beside it.

The AppImage carries a portable CPython, the packages pinned in pylock.base.toml (Qt,
MuJoCo, the agent), Workshop's tracked files and the CC0 texture library. The physics
runtime (PyTorch, Warp, mjlab) is downloaded on first launch; see runtime_install.py.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "appimage"
APPDIR = BUILD / "AppDir"
DIST = ROOT / "dist"
APP = APPDIR / "opt" / "workshop"
PYTHON = APPDIR / "usr" / "python" / "bin" / "python3"
STDLIB = APPDIR / "usr" / "python" / "lib" / "python3.13"
DOWNLOADS = {
    "python.tar.gz": (
        "https://github.com/astral-sh/python-build-standalone/releases/download/20261013/"
        "cpython-3.13.16%2B20261013-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "d0080766b6b74aeb81e1949ef0d9a20e6c17f7b160fb295a69b936ccb17660be",
    ),
    "appimagetool": (
        "https://github.com/AppImage/appimagetool/releases/download/1.9.1/"
        "appimagetool-x86_64.AppImage",
        "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
    ),
    "runtime-x86_64": (
        "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64",
        "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d",
    ),
    # Qt's X11 plugin needs libxcb-cursor, which Ubuntu 22.04 does not install by
    # default; its build needs only glibc 2.8.
    "libxcb-cursor0.deb": (
        "https://archive.ubuntu.com/ubuntu/pool/universe/x/xcb-util-cursor/"
        "libxcb-cursor0_0.1.1-4ubuntu1_amd64.deb",
        "c9b5d1ad4af57397b1bd77e0a92750e34419def134c0282a0836ae9efc07cf64",
    ),
}
# Parts of the standard library and Qt that Workshop never loads.
UNUSED = (
    STDLIB / "test",
    STDLIB / "idlelib",
    STDLIB / "tkinter",
    STDLIB / "turtledemo",
    STDLIB / "lib-dynload" / "_tkinter.cpython-313-x86_64-linux-gnu.so",
    STDLIB / "site-packages" / "PySide6" / "Qt" / "translations",
    STDLIB / "site-packages" / "PySide6" / "Qt" / "qml",
    STDLIB / "site-packages" / "PySide6" / "scripts",  # pyside6-deploy and project tools.
)
APPRUN = """#!/bin/sh
# Workshop's AppImage entry point: its own files are read-only, so everything it
# writes goes to the user's data directory.
HERE="$(dirname "$(readlink -f "$0")")"
export WORKSHOP_DATA="${WORKSHOP_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/Workshop}"
export WORKSHOP_MATERIALS="${WORKSHOP_MATERIALS:-$HERE/opt/workshop/materials}"
export WORKSHOP_RUNTIME_MANIFESTS="$HERE/opt/workshop/resources/runtime"
export PYTHONPATH="$HERE/opt/workshop/backend"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
if [ "$1" = "--self-test" ]; then
    exec "$HERE/usr/python/bin/python3" -m workshop.self_test
fi
exec "$HERE/usr/python/bin/python3" -m workshop.desktop "$@"
"""
DESKTOP = """[Desktop Entry]
Type=Application
Name=Workshop
Comment=Build robot worlds, simulate them and train robots with an AI agent
Exec=workshop %f
Icon=workshop
Terminal=false
Categories=Science;Development;
StartupNotify=true
StartupWMClass=Workshop
"""


def run(*command, **options):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **options)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name):
    url, expected = DOWNLOADS[name]
    return download(name, url, expected, BUILD / "downloads")


def download(name, url, expected, cache):
    path = cache / name
    if path.is_file() and sha256(path) == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    print(f"Downloading {url}", flush=True)
    urllib.request.urlretrieve(url, partial)
    if sha256(partial) != expected:
        partial.unlink()
        sys.exit(f"{name} does not match its pinned SHA-256.")
    partial.replace(path)
    return path


def version():
    command = ["git", "describe", "--tags", "--always", "--dirty"]
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        command.extend(("--match", os.environ["GITHUB_REF_NAME"]))
    described = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return described.removeprefix("v")


def copy_workshop(destination=APP):
    """Workshop's files that git tracks or would track, without its tests."""
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "backend/workshop",
            "resources",
            "assets",
            "scripts",
        ],  # fmt: skip
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.split(b"\0")
    for name in filter(None, listed):
        source = ROOT / name.decode()
        if source.is_file():
            target = destination / name.decode()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def bundle_xcb_cursor():
    with tempfile.TemporaryDirectory() as folder:
        run("dpkg-deb", "-x", fetch("libxcb-cursor0.deb"), folder)
        library = Path(folder) / "usr" / "lib" / "x86_64-linux-gnu" / "libxcb-cursor.so.0.0.0"
        shutil.copy2(
            library, STDLIB / "site-packages" / "PySide6" / "Qt" / "lib" / "libxcb-cursor.so.0"
        )


def icon():
    """A 256 px PNG of Workshop's icon for launchers that cannot show SVG."""
    script = (
        "import sys\n"
        "from PySide6.QtGui import QGuiApplication, QImage, QPainter, Qt\n"
        "from PySide6.QtSvg import QSvgRenderer\n"
        "app = QGuiApplication(['icon'])\n"
        "image = QImage(256, 256, QImage.Format.Format_ARGB32)\n"
        "image.fill(Qt.GlobalColor.transparent)\n"
        "painter = QPainter(image)\n"
        "QSvgRenderer(sys.argv[1]).render(painter)\n"
        "painter.end()\n"
        "assert image.save(sys.argv[2])\n"
    )
    run(
        PYTHON, "-c", script, ROOT / "resources" / "workshop.svg", APPDIR / "workshop.png",
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
    )  # fmt: skip


def main():
    name = f"Workshop-{version()}-x86_64.AppImage"
    shutil.rmtree(APPDIR, ignore_errors=True)
    (APPDIR / "usr").mkdir(parents=True)
    with tarfile.open(fetch("python.tar.gz")) as archive:
        archive.extractall(APPDIR / "usr", filter="data")
    run(
        "uv", "pip", "install", "--python", PYTHON, "--break-system-packages",
        "-r", ROOT / "packaging" / "pylock.base.toml",
        env=dict(os.environ, UV_HTTP_TIMEOUT="600"),
    )  # fmt: skip
    # MuJoCo 4 support is pinned to a Git commit in requirements.txt. Bundle
    # that exact mjlab code without pulling the optional physics wheels here.
    from lock import requirements

    mjlab = next(line for package, line in requirements() if package == "mjlab")
    run("uv", "pip", "install", "--python", PYTHON, "--break-system-packages", "--no-deps", mjlab)
    bundle_xcb_cursor()
    copy_workshop()
    (APP / "VERSION").write_text(version() + "\n")
    run(
        PYTHON, ROOT / "scripts" / "fetch_materials.py",
        env=dict(os.environ, WORKSHOP_MATERIALS=str(APP / "materials")),
    )  # fmt: skip
    for path in UNUSED:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    for cache in APPDIR.rglob("__pycache__"):
        shutil.rmtree(cache)
    # The AppImage is read-only, so Python cannot cache bytecode at run time.
    run(
        PYTHON, "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash",
        "-x", r"\.tmpl\.py$", STDLIB, APP / "backend",
    )  # fmt: skip
    (APPDIR / "AppRun").write_text(APPRUN)
    (APPDIR / "AppRun").chmod(0o755)
    (APPDIR / "workshop.desktop").write_text(DESKTOP)
    shutil.copy2(ROOT / "resources" / "workshop.svg", APPDIR / "workshop.svg")
    icon()
    (APPDIR / ".DirIcon").symlink_to("workshop.png")
    DIST.mkdir(exist_ok=True)
    output = DIST / name
    tool = fetch("appimagetool")
    tool.chmod(0o755)
    run(
        tool, "--no-appstream", "--comp", "zstd", "--runtime-file", fetch("runtime-x86_64"),
        APPDIR, output,
        env=dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1"),
    )  # fmt: skip
    (DIST / f"{name}.sha256").write_text(f"{sha256(output)}  {name}\n")
    print(f"{output} ({output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
