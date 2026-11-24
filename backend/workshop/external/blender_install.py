"""Blender for generating and importing scenes, downloaded when someone asks for it.

The AppImage cannot carry Blender, so the Environments tab offers the version Workshop
is verified with: blender.org's Linux build, pinned by size and SHA-256 and unpacked
into the data directory. WORKSHOP_BLENDER or a `blender` on PATH still come first.
"""

import shutil
import tarfile

from .. import runtime_install
from ..locations import data_root

VERSION = "5.2.1"
ARCHIVE = runtime_install.Wheel(  # Downloaded and verified exactly like a runtime wheel.
    name="blender",
    version=VERSION,
    url="https://download.blender.org/release/Blender5.2/blender-5.2.1-linux-x64.tar.xz",
    sha256="a31f524fa99a527d3d52b7f5aaa68c34e1a19d5a1c9473f79c5cc610fd5b10e9",
    size=383688088,
)
# Room for the archive and Blender unpacked from it.
NEEDED = 2_000_000_000


def folder():
    return data_root() / "blender" / ARCHIVE.filename.removesuffix(".tar.xz")


def executable():
    path = folder() / "blender"
    return path if path.is_file() else None


def install(progress=lambda done, total, phase: None, cancelled=lambda: False):
    """Download, verify and unpack Blender; returns its executable."""
    root = data_root() / "blender"
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < NEEDED:
        raise ValueError(f"Blender needs {NEEDED / 1e9:.0f} GB free in {root}.")
    done = 0

    def advance(count):
        nonlocal done
        done += count
        progress(done, ARCHIVE.size, "Downloading")

    with runtime_install.client() as session:
        archive = runtime_install.download(session, ARCHIVE, root, advance, cancelled)
    staging = root / f".{folder().name}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            for number, member in enumerate(members, 1):
                if cancelled():
                    raise runtime_install.Cancelled()
                if number % 200 == 0:
                    progress(number, len(members), "Unpacking")
                tar.extract(member, staging, filter="data")
        unpacked = staging / folder().name
        if not (unpacked / "blender").is_file():
            raise ValueError("The Blender archive did not contain its executable.")
        shutil.rmtree(folder(), ignore_errors=True)
        unpacked.rename(folder())
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    archive.unlink()
    return executable()
