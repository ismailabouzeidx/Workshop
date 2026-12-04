"""The physics runtime the AppImage downloads once: PyTorch, Warp and mjlab.

The AppImage carries the editor, Qt and the agent. The physics runtime is gigabytes, so
on first launch Workshop downloads it from pinned wheels (each URL, size and SHA-256 is
recorded by packaging/lock.py), installs it into the data directory and finds it there
on later launches. Machines without an NVIDIA GPU get the much smaller CPU build. A
source checkout installs requirements.txt itself and never uses this installer.
"""

import ctypes
import hashlib
import json
import os
import re
import shutil
import site
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from importlib import invalidate_caches
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from .locations import data_root

FLAVORS = ("cuda", "cpu")
HOSTS = {
    "files.pythonhosted.org",
    "download.pytorch.org",
    "download-r2.pytorch.org",
    "pypi.nvidia.com",
}
WHEEL_NAME = re.compile(r"[A-Za-z0-9_.+-]+\.whl")
# Installed packages take about this much more room than their wheels, for manifests
# that do not record their unpacked sizes.
UNPACKED = 1.7
# The pinned CUDA wheels target the CUDA 13 driver family.
MIN_DRIVER = 13000
# The oldest GPU generation whose kernel-parameter space fits MuJoCo Warp's kernels (Volta).
MIN_COMPUTE = (7, 0)
USER_AGENT = "Workshop runtime installer (github.com/ismailabouzeidx/Workshop)"


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Wheel:
    name: str
    version: str
    url: str
    sha256: str
    size: int
    # Bytes once installed, recorded by packaging/lock.py.
    unpacked: int = 0

    @property
    def filename(self):
        return unquote(urlparse(self.url).path.rsplit("/", 1)[-1])


@dataclass(frozen=True)
class Runtime:
    flavor: str
    digest: str
    wheels: tuple[Wheel, ...]

    @property
    def download_bytes(self):
        return sum(wheel.size for wheel in self.wheels)

    @property
    def disk_bytes(self):
        return sum(wheel.unpacked or int(wheel.size * UNPACKED) for wheel in self.wheels)

    @property
    def folder(self):
        # A new manifest installs beside the old one; the old one is removed afterwards.
        return data_root() / "runtime" / f"{self.flavor}-{self.digest[:12]}"

    @property
    def site_packages(self):
        return self.folder / "site-packages"

    @property
    def installed(self):
        return (self.folder / "installed.json").is_file()


def manifests():
    configured = os.environ.get("WORKSHOP_RUNTIME_MANIFESTS", "").strip()
    return Path(configured) if configured else None


def managed():
    """Whether this Workshop installs its own physics runtime; the AppImage does."""
    return manifests() is not None


def load(flavor):
    """The pinned runtime of one flavor, after checking every entry."""
    if flavor not in FLAVORS:
        raise ValueError(f"Unknown runtime {flavor!r}.")
    data = (manifests() / f"{flavor}.json").read_bytes()
    entries = json.loads(data)["wheels"]
    wheels = tuple(
        Wheel(
            name=str(entry["name"]),
            version=str(entry["version"]),
            url=str(entry["url"]),
            sha256=str(entry["sha256"]),
            size=int(entry["size"]),
            unpacked=int(entry.get("unpacked", 0)),
        )
        for entry in entries
    )
    for wheel in wheels:
        url = urlparse(wheel.url)
        if (
            url.scheme != "https"
            or url.hostname not in HOSTS
            or not re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)
            or wheel.size <= 0
            or not WHEEL_NAME.fullmatch(wheel.filename)
        ):
            raise ValueError(f"The {flavor} runtime manifest has an unexpected entry.")
    # The pinned files name the runtime; other manifest details can change freely.
    pins = "".join(f"{w.name} {w.version} {w.sha256}\n" for w in wheels)
    return Runtime(flavor, hashlib.sha256(pins.encode()).hexdigest(), wheels)


def active():
    """The installed runtime this Workshop uses, or None."""
    if not managed():
        return None
    try:
        runtime = load((data_root() / "runtime" / "selected").read_text().strip())
    except (OSError, ValueError, KeyError):
        return None
    return runtime if runtime.installed else None


_activated = set()


def activate():
    """Put the installed runtime on this process's path, with its .pth files.

    Workers inherit WORKSHOP_DATA and the manifests and call this themselves.
    """
    runtime = active()
    if runtime is None:
        return None
    if runtime.folder not in _activated:
        site.addsitedir(str(runtime.site_packages))
        invalidate_caches()
        _activated.add(runtime.folder)
    return runtime


@lru_cache(maxsize=1)
def nvidia_gpu():
    """The first NVIDIA GPU's name and the CUDA version its driver supports, or None."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    count, device, version = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGetCount(ctypes.byref(count))
        or count.value < 1
        or cuda.cuDeviceGet(ctypes.byref(device), 0)
        or cuda.cuDeviceGetName(name, len(name), device)
        or cuda.cuDriverGetVersion(ctypes.byref(version))
    ):
        return None
    return name.value.decode(errors="replace") or "NVIDIA GPU", version.value


def gpu_compute_capability():
    """The first NVIDIA GPU's compute capability as (major, minor), or None."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR.
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGet(ctypes.byref(device), 0)
        or cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)
        or cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)
    ):
        return None
    return major.value, minor.value


def physics_gpu():
    """Whether the first NVIDIA GPU can run MuJoCo Warp physics. Its collision and camera
    kernels need more kernel-parameter space than a GPU before Volta (compute capability 7.0)
    allows: on a Pascal GPU they fail to compile, so such a GPU runs physics on the CPU."""
    if not nvidia_gpu():
        return False
    capability = gpu_compute_capability()
    return capability is None or capability >= MIN_COMPUTE


def recommended():
    gpu = nvidia_gpu()
    return "cuda" if gpu and gpu[1] >= MIN_DRIVER else "cpu"


def default_device():
    """Where physics runs: WORKSHOP_DEVICE, else the installed runtime, else a GPU that can
    run MuJoCo Warp, else the CPU."""
    configured = os.environ.get("WORKSHOP_DEVICE", "").strip()
    if configured:
        return configured
    runtime = active()
    if runtime is not None:
        return "cuda:0" if runtime.flavor == "cuda" else "cpu"
    if os.name == "nt":
        import torch

        supported = torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= MIN_COMPUTE
        return "cuda:0" if supported else "cpu"
    return "cuda:0" if physics_gpu() else "cpu"


def missing_message():
    if managed():
        return "Physics needs Workshop's runtime: choose Set up physics… in the project menu."
    return "Physics needs mjlab and PyTorch: install requirements.txt into Workshop's Python."


def client():
    import httpx

    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(60, read=120),
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(session, wheel, folder, advance, cancelled):
    """Fetch one wheel into `folder`, resuming a partial download, and verify it."""
    target = folder / wheel.filename
    if target.is_file():
        if target.stat().st_size == wheel.size and sha256(target) == wheel.sha256:
            advance(wheel.size)
            return target
        target.unlink()
    partial = folder / f"{wheel.filename}.part"
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset >= wheel.size:
        partial.unlink()
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with session.stream("GET", wheel.url, headers=headers) as response:
        if response.status_code == 206 and offset:
            advance(offset)
            mode = "ab"
        else:
            response.raise_for_status()
            mode = "wb"
        with partial.open(mode) as stream:
            for chunk in response.iter_bytes(1 << 20):
                if cancelled():
                    raise Cancelled()
                stream.write(chunk)
                advance(len(chunk))
    if partial.stat().st_size != wheel.size or sha256(partial) != wheel.sha256:
        partial.unlink()
        raise ValueError(f"{wheel.filename} did not match its pinned checksum; try again.")
    partial.replace(target)
    return target


def unpack(path, target):
    """Install a verified wheel into `target`, as pip --target would."""
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.filename.startswith("/") or ".." in parts:
                raise ValueError(f"{path.name} contains an unsafe path.")
            if member.is_dir():
                continue
            if len(parts) > 2 and parts[0].endswith(".data"):
                # Importable files; scripts, headers and prefix data are not needed.
                if parts[1] not in ("purelib", "platlib"):
                    continue
                parts = parts[2:]
            destination = target.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, 1 << 20)
            if (member.external_attr >> 16) & 0o111:
                destination.chmod(0o755)  # Bundled tools, such as Triton's ptxas.


def install(runtime, progress=lambda done, total, phase: None, cancelled=lambda: False):
    """Download, verify and install `runtime`, then make it the one Workshop uses."""
    root = data_root() / "runtime"
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    have = sum(
        path.stat().st_size for path in downloads.iterdir() if path.is_file()
    )  # Resumed downloads need no new room.
    needed = runtime.download_bytes - have + runtime.disk_bytes
    free = shutil.disk_usage(root).free
    if free < needed:
        raise ValueError(
            f"Installing needs {needed / 1e9:.1f} GB free in {root}; {free / 1e9:.1f} GB is."
        )
    total, done = runtime.download_bytes, 0

    def advance(count):
        nonlocal done
        done += count
        progress(done, total, "Downloading")

    files = []
    with client() as session:
        for wheel in runtime.wheels:
            files.append(download(session, wheel, downloads, advance, cancelled))
    staging = root / f".{runtime.folder.name}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        for number, path in enumerate(files, 1):
            if cancelled():
                raise Cancelled()
            progress(number, len(files), "Installing")
            unpack(path, staging / "site-packages")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    record = {"flavor": runtime.flavor, "digest": runtime.digest, "wheels": len(files)}
    (staging / "installed.json").write_text(json.dumps(record))
    shutil.rmtree(runtime.folder, ignore_errors=True)
    staging.rename(runtime.folder)
    (root / "selected").write_text(runtime.flavor)
    shutil.rmtree(downloads, ignore_errors=True)
    # Older installs of this flavor are no longer used.
    for old in root.glob(f"{runtime.flavor}-*"):
        if old != runtime.folder:
            shutil.rmtree(old, ignore_errors=True)
    return runtime
