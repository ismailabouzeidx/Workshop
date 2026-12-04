"""Build a portable Workshop ZIP with its own Windows x64 Python runtime."""

import os
import platform
import shutil
import sys
import tarfile

from build_appimage import ROOT, copy_workshop, download, run, sha256, version

BUILD = ROOT / "build" / "windows"
DIST = ROOT / "dist"
PACKAGING = ROOT / "packaging"
PYTHON_ARCHIVE = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261013/"
    "cpython-3.13.16%2B20261013-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "7aba3985d4cee1c7cacb963ca6aa08a5d3e695d7f9609d9fabc56f22ddcf5a06"


def main():
    if sys.platform != "win32" or platform.machine().lower() != "amd64":
        sys.exit("Build Workshop on Windows x64.")
    uv = shutil.which("uv.exe")
    if uv is None:
        sys.exit("Install uv and put it on PATH before building Workshop.")

    app = BUILD / "Workshop"
    shutil.rmtree(app, ignore_errors=True)
    app.mkdir(parents=True)
    archive = download("python.tar.gz", PYTHON_ARCHIVE, PYTHON_SHA256, BUILD / "downloads")
    with tarfile.open(archive) as package:
        package.extractall(app, filter="data")
    python = app / "python" / "python.exe"
    run(
        uv, "pip", "install", "--python", python, "--break-system-packages",
        "--torch-backend", "cpu", "-r", ROOT / "requirements.txt",
        "--excludes", PACKAGING / "windows-excludes.txt",
        env=dict(os.environ, UV_HTTP_TIMEOUT="600"),
    )  # fmt: skip
    run(uv, "pip", "check", "--python", python)
    copy_workshop(app)
    shutil.copy2(uv, app / "uv.exe")
    shutil.copy2(PACKAGING / "workshop-windows.cmd", app / "Workshop.cmd")
    shutil.copy2(PACKAGING / "install-windows-cuda.cmd", app / "Install-CUDA.cmd")
    shutil.copy2(PACKAGING / "windows-cuda.txt", app)
    shutil.copy2(ROOT / "docs" / "windows.md", app / "README-Windows.md")
    app_version = version()
    (app / "VERSION").write_text(app_version + "\n", encoding="utf-8")
    run(python, ROOT / "scripts" / "fetch_materials.py", "--root", app / "materials")

    DIST.mkdir(exist_ok=True)
    output = DIST / f"Workshop-{app_version}-Windows-x64.zip"
    shutil.make_archive(str(output.with_suffix("")), "zip", BUILD, app.name)
    output.with_suffix(".zip.sha256").write_text(
        f"{sha256(output)}  {output.name}\n", encoding="utf-8"
    )
    print(f"{output} ({output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
