"""Pin the AppImage's bundled packages and the physics runtimes it downloads.

    .venv/bin/python packaging/lock.py   (needs uv on PATH and the packaging module)

Splits requirements.txt into what the AppImage carries (Qt, the agent, geometry) and
the physics runtime it downloads on first launch (PyTorch, Warp, mjlab), resolves both
for CPython 3.13 on x86_64 Linux with uv, and writes:

- packaging/pylock.base.toml, installed into the AppImage when it is built;
- resources/runtime/cuda.json and cpu.json: each runtime wheel's URL, size and SHA-256.

Rerun it whenever requirements.txt changes; a test checks the two still agree.
"""

import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from functools import cache
from pathlib import Path
from urllib.parse import unquote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
BASE_LOCK = ROOT / "packaging" / "pylock.base.toml"
MANIFESTS = ROOT / "resources" / "runtime"
PYTHON = "3.13"
PLATFORM = "x86_64-manylinux_2_34"
# The physics runtime; everything else in requirements.txt ships inside the AppImage.
RUNTIME = ("torch", "warp-lang", "mujoco-warp", "mjlab", "rsl-rl-lib", "tensorboard")
# The editor needs only Qt's essential modules, not the 450 MB of add-ons.
RENAMED = {"pyside6": "PySide6-Essentials"}


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements():
    """(canonical name, requirement line) for each pinned requirement."""
    pinned = []
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name = re.match(r"[A-Za-z0-9_.-]+", line).group(0)
            pinned.append((canonical(name), line))
    return pinned


def compile_lock(folder, name, inputs, *extra):
    output = folder / f"pylock.{name}.toml"
    command = [
        "uv", "pip", "compile", *map(str, inputs), "-o", str(output), "-q", "--no-header",
        "--python-version", PYTHON, "--python-platform", PLATFORM, *extra,
    ]  # fmt: skip
    subprocess.run(command, check=True)
    return tomllib.loads(output.read_text())["packages"]


def preferred(candidates):
    """The wheel pip would choose for CPython 3.13 on glibc 2.34, by tag priority."""
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename

    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(34, 16, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"]
    order = [
        *cpython_tags((3, 13), platforms=platforms),
        *compatible_tags((3, 13), "cp313", platforms),
    ]
    rank = {tag: index for index, tag in enumerate(order)}

    def priority(wheel):
        tags = parse_wheel_filename(unquote(wheel["url"].rsplit("/", 1)[-1]))[3]
        return min(rank.get(tag, len(rank)) for tag in tags)

    if not candidates:
        return None
    best = min(candidates, key=priority)
    if priority(best) == len(rank):
        return None
    return best


def wheels(packages, exclude):
    """Each package's preferred wheel for this platform, skipping names in `exclude`."""
    entries = []
    for package in packages:
        if canonical(package["name"]) in exclude:
            continue
        wheel = preferred(package.get("wheels") or [])
        if wheel is None:
            sys.exit(f"{package['name']} has no wheel for {PLATFORM}; the runtime needs one.")
        digest, size = wheel.get("hashes", {}).get("sha256"), wheel.get("size")
        if not digest or not size:
            # PyTorch's own index lists some wheels without a hash; measure them once.
            digest, size = measure(wheel["url"])
        entries.append(
            {
                "name": package["name"],
                "version": package["version"],
                "url": wheel["url"],
                "sha256": digest,
                "size": size,
                "unpacked": unpacked(wheel["url"], size),
            }
        )
    return sorted(entries, key=lambda entry: entry["name"])


class RemoteFile(io.RawIOBase):
    """A remote file read through HTTP range requests, so zipfile can list a wheel
    from its central directory without downloading it."""

    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        end = min(self.size, self.position + len(buffer)) - 1
        request = Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urlopen(request, timeout=120) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


@cache
def unpacked(url, size):
    """Bytes a wheel takes once installed: the sum of its files' uncompressed sizes."""
    remote = io.BufferedReader(RemoteFile(url, size), buffer_size=1 << 18)
    with zipfile.ZipFile(remote) as archive:
        return sum(info.file_size for info in archive.infolist())


@cache
def measure(url):
    """SHA-256 and size of a file, streamed from its URL."""
    digest, size = hashlib.sha256(), 0
    with urlopen(url, timeout=120) as response:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def main():
    pinned = requirements()
    base_lines = [
        line.replace(line.split("==")[0], RENAMED[name], 1) if name in RENAMED else line
        for name, line in pinned
        if name not in RUNTIME
    ]
    runtime_lines = [line for name, line in pinned if name in RUNTIME]
    torch = next(line for name, line in pinned if name == "torch")
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        (folder / "base.in").write_text("\n".join(base_lines) + "\n")
        (folder / "runtime.in").write_text("\n".join(runtime_lines) + "\n")
        everything = compile_lock(folder, "cuda", [folder / "base.in", folder / "runtime.in"])
        (folder / "pins.txt").write_text(
            "".join(f"{p['name']}=={p['version']}\n" for p in everything)
        )
        base = compile_lock(folder, "base", [folder / "base.in"], "-c", folder / "pins.txt")
        BASE_LOCK.write_text((folder / "pylock.base.toml").read_text())
        # mjlab is built into the image from its pinned Git revision. Its
        # dependencies still participate in both full runtime resolutions.
        names = {"mjlab", *(canonical(package["name"]) for package in base)}
        # The CPU runtime: PyTorch's CPU wheels, the same versions of everything else.
        (folder / "runtime-cpu.in").write_text(
            "\n".join(runtime_lines).replace(torch, f"{torch}+cpu") + "\n"
        )
        (folder / "base-pins.txt").write_text(
            "".join(f"{p['name']}=={p['version']}\n" for p in base)
        )
        cpu = compile_lock(
            folder,
            "cpu",
            [folder / "base.in", folder / "runtime-cpu.in"],
            "-c",
            folder / "base-pins.txt",
            "--torch-backend",
            "cpu",
        )
    digest = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for flavor, packages in (("cuda", everything), ("cpu", cpu)):
        entries = wheels(packages, names)
        if flavor == "cpu" and any(canonical(e["name"]).startswith("nvidia-") for e in entries):
            sys.exit("The CPU runtime resolved CUDA libraries; check the PyTorch CPU index.")
        manifest = {
            "flavor": flavor,
            "python": PYTHON,
            "platform": PLATFORM,
            "requirements_sha256": digest,
            "wheels": entries,
        }
        path = MANIFESTS / f"{flavor}.json"
        path.write_text(json.dumps(manifest, indent=1) + "\n")
        size = sum(entry["size"] for entry in entries)
        print(f"{flavor}: {len(entries)} wheels, {size / 1e9:.2f} GB to download")
    print(f"base: {len(base)} packages in {BASE_LOCK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
