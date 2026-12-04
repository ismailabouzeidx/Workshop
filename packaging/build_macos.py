"""Build an Apple Silicon Workshop.app and ZIP on macOS 15 or later.

Run with Python 3, uv, git, and the Xcode command line tools on PATH. The app
contains its own Python and CPU runtime. Python workers use that same interpreter.
"""

import os
import platform
import plistlib
import re
import shutil
import sys
import tarfile

from build_appimage import ROOT, copy_workshop, download, run, sha256, version

BUILD = ROOT / "build" / "macos"
DIST = ROOT / "dist"
RELEASE = "20261013"
PYTHON_ARCHIVE = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    f"{RELEASE}/cpython-3.13.16%2B{RELEASE}-aarch64-apple-darwin-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "16a5332fb0dcb77f163fc8f8cbccd95be1644cc53e68e5d2a79f50afd6680a0e"
MINIMUM_MACOS = "15.0"


def plist(app_version):
    match = re.match(r"\d+(?:\.\d+){1,2}", app_version)
    number = match.group() if match else "0.0.1"
    return {
        "CFBundleExecutable": "Workshop",
        "CFBundleIdentifier": "com.ismailabouzeidx.workshop",
        "CFBundleName": "Workshop",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": number,
        "CFBundleVersion": number,
        "LSMinimumSystemVersion": MINIMUM_MACOS,
        "NSHighResolutionCapable": True,
    }


def main():
    mac_version = platform.mac_ver()[0]
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or int(mac_version.split(".")[0]) < 15
    ):
        sys.exit("Build Workshop for Mac on macOS 15 or later with an arm64 Python.")

    app = BUILD / "Workshop.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    executables = contents / "MacOS"
    project = resources / "workshop"
    executable = executables / "Workshop"
    python = resources / "python" / "bin" / "python3"
    app_version = version()

    shutil.rmtree(app, ignore_errors=True)
    resources.mkdir(parents=True)
    executables.mkdir()
    archive = download("python.tar.gz", PYTHON_ARCHIVE, PYTHON_SHA256, BUILD / "downloads")
    with tarfile.open(archive) as package:
        package.extractall(resources, filter="data")

    # The pinned mjlab revision is a Git source dependency. uv builds its wheel.
    run(
        "uv", "pip", "install", "--python", python, "--break-system-packages",
        "-r", ROOT / "requirements.txt",
        "--overrides", ROOT / "packaging" / "macos-overrides.txt",
        env=dict(os.environ, UV_HTTP_TIMEOUT="600", MACOSX_DEPLOYMENT_TARGET=MINIMUM_MACOS),
    )  # fmt: skip
    run("uv", "pip", "check", "--python", python)
    copy_workshop(project)
    (project / "VERSION").write_text(app_version + "\n")
    run(python, ROOT / "scripts" / "fetch_materials.py", "--root", project / "materials")
    with (contents / "Info.plist").open("wb") as metadata:
        plistlib.dump(plist(app_version), metadata)

    run(
        "xcrun", "clang", "-arch", "arm64", f"-mmacosx-version-min={MINIMUM_MACOS}",
        "-Wall", "-Wextra", "-Werror", ROOT / "packaging" / "macos_launcher.c", "-o", executable,
    )  # fmt: skip
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--strict", app)
    run(executable, "--self-test", "--training")

    DIST.mkdir(exist_ok=True)
    output = DIST / f"Workshop-{app_version}-macOS-arm64.zip"
    run("ditto", "-c", "-k", "--keepParent", app, output)
    output.with_suffix(".zip.sha256").write_text(f"{sha256(output)}  {output.name}\n")
    print(f"{output} ({output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
