"""External SDK adapters. Fixed executables, isolated authorship, managed output."""

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Hosts can forbid the user namespaces Bubblewrap needs (Ubuntu 24.04+ AppArmor
# restriction). Probe once per interval so the agent never gets a tool that cannot run.
_SANDBOX_PROBES: dict[str, tuple[float, tuple[bool, str]]] = {}
SANDBOX_PROBE_SECONDS = 30


def sandbox_available(bwrap):
    checked = _SANDBOX_PROBES.get(bwrap)
    if checked and time.monotonic() - checked[0] < SANDBOX_PROBE_SECONDS:
        return checked[1]
    try:
        probe = subprocess.run(
            [bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr"]
            + ["--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64"]
            + ["--proc", "/proc", "--dev", "/dev", "/usr/bin/true"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = probe.stderr.strip().splitlines() or [f"exit status {probe.returncode}"]
        error = lines[-1] if probe.returncode else ""
    except (OSError, subprocess.TimeoutExpired) as failure:
        error = str(failure)
    result = (
        (
            False,
            f"Bubblewrap cannot create its sandbox on this host ({error}). On Ubuntu 24.04+, "
            "allow user namespaces for bwrap; see docs/blender-environments.md.",
        )
        if error
        else (True, "")
    )
    _SANDBOX_PROBES[bwrap] = (time.monotonic(), result)
    return result


class ExternalProvider(Protocol):
    id: str

    def availability(self) -> tuple[bool, str]: ...

    def command(self, directory: Path, kind: str = "generate") -> list[str]: ...


def gpu_devices():
    """NVIDIA device nodes for Cycles, when WORKSHOP_BLENDER_GPU=1 opts in.

    Rendering on the GPU exposes the graphics driver to the sandboxed Blender, so it
    stays off unless enabled. CUDA and OptiX need only these nodes; their libraries
    come from the read-only /usr.
    """
    if os.environ.get("WORKSHOP_BLENDER_GPU", "").strip() != "1":
        return []
    nodes = [
        Path("/dev/nvidiactl"),
        Path("/dev/nvidia-uvm"),
        *sorted(Path("/dev").glob("nvidia[0-9]*")),
    ]
    if not all(node.exists() for node in nodes[:2]) or len(nodes) < 3:
        return []
    return [str(node) for node in nodes]


# Per job kind: trusted runner, CPU-seconds across all threads, and data memory.
# Generation and imports read whole scenes and may bake their lighting; generation's
# CPU is twice its 45 minutes of wall-clock (worker.AUTHORING_SECONDS), as Cycles
# bakes on four threads. Both bake the editor's 4096² lightmaps, and an import may open a
# scene of several gigabytes and lighten tens of millions of triangles
# (blender_scene.fit); memory is capped at half the machine's (one heavy job at a time).
RUNNERS = {
    "generate": ("blender_export.py", 5400, 16 * 1024**3),
    "import": ("blender_import.py", 7200, 16 * 1024**3),
    "render": ("blender_render.py", 3600, 8 * 1024**3),
    # A live scene runs for a whole agent run: many edits and quick looks.
    "session": ("blender_session.py", 4 * 3600, 8 * 1024**3),
}


# The largest file the sandbox may write: a heavy import's packed render copy. The job's
# whole folder has its own budget (worker.run_blender).
MAX_SANDBOX_FILE = 8 * 1024**3
# The sandbox's /tmp and HOME: a folder of the job's on disk, not memory, since Cycles
# caches the tiles of a large bake there (gigabytes for a 4096² lightmap) and the glTF
# exporter writes every image it re-encodes through it. worker.run_blender caps it and
# removes it when Blender exits.
SCRATCH = ".scratch"


def physical_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 16 * 1024**3


@dataclass(frozen=True)
class BlenderProvider:
    executable: Path | None = None
    id: str = "blender"

    @classmethod
    def from_environment(cls):
        configured = os.environ.get("WORKSHOP_BLENDER") or shutil.which("blender")
        return cls(Path(configured).expanduser().resolve() if configured else None)

    def availability(self):
        if (
            not self.executable
            or not self.executable.is_file()
            or not os.access(self.executable, os.X_OK)
        ):
            return (
                False,
                "Set WORKSHOP_BLENDER to the Blender executable, or install Blender on PATH.",
            )
        if not shutil.which("bwrap") or not shutil.which("prlimit"):
            return False, "Blender authoring requires Linux Bubblewrap and util-linux prlimit."
        sandbox, reason = sandbox_available(shutil.which("bwrap"))
        if not sandbox:
            return False, reason
        from .ktx import status as encoder_status
        from .materials import library_status

        _, library = library_status()
        encoder, reason = encoder_status()
        textures = f"KTX2 by {reason}" if encoder else f"JPEG and PNG ({reason})"
        return (
            True,
            "Blender Python authoring, Trimesh validation and CoACD collision "
            f"decomposition. Texture library: {library} Display textures: {textures}",
        )

    def command(self, directory, kind="generate"):
        available, reason = self.availability()
        if not available:
            raise ValueError(reason)
        from .materials import MANIFEST, library_root, library_status

        runner, cpu, data = RUNNERS[kind]
        scratch = Path(directory) / SCRATCH
        scratch.mkdir(exist_ok=True)
        data = max(8 * 1024**3, min(data, physical_memory() // 2))
        exporter = Path(__file__).with_name(runner).resolve()
        helper = Path(__file__).with_name("workshop_blender.py").resolve()
        pieces = Path(__file__).with_name("mesh_pieces.py").resolve()
        common = Path(__file__).with_name("blender_common.py").resolve()
        baking = Path(__file__).with_name("blender_bake.py").resolve()
        layouts = Path(__file__).with_name("uv_layouts.py").resolve()
        showing = Path(__file__).with_name("blender_display.py").resolve()
        reading = Path(__file__).with_name("blender_scene.py").resolve()
        # Mount the texture library only when it exactly matches the pinned manifest.
        library = (
            ["--ro-bind", str(library_root().resolve()), "/materials"]
            + ["--ro-bind", str(MANIFEST), "/opt/workshop/materials.json"]
            if library_status()[0]
            else []
        )
        from .polyhaven import cache_root

        # Assets an agent downloaded, for its generated scenes; never the network itself.
        assets = (
            ["--ro-bind", str(cache_root().resolve()), "/assets"]
            if kind in ("generate", "session") and cache_root().is_dir()
            else []
        )
        # Imported files and environments to render are read-only in the workspace.
        source = (
            ["--ro-bind", str(Path(directory) / "source"), "/workspace/source"]
            if kind in ("import", "render") and (Path(directory) / "source").is_dir()
            else []
        )
        gpu = [
            argument
            # Photos and lighting bakes may use the GPU; generated code never does.
            for node in (gpu_devices() if kind in ("render", "import") else [])
            for argument in ("--dev-bind", node, node)
        ]
        return [
            shutil.which("prlimit"),
            f"--data={data}",
            f"--fsize={MAX_SANDBOX_FILE}",
            # CPU-seconds across all threads and seeds, including texture baking.
            f"--cpu={cpu}",
            "--",
            shutil.which("bwrap"),
            "--unshare-all",
            "--die-with-parent",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--ro-bind-try",
            "/etc/fonts",
            "/etc/fonts",
            "--ro-bind",
            str(self.executable.parent),
            "/opt/blender",
            "--ro-bind",
            str(exporter),
            "/runner.py",
            "--ro-bind",
            str(helper),
            "/opt/workshop/workshop_blender.py",
            "--ro-bind",
            str(pieces),
            "/opt/workshop/mesh_pieces.py",
            "--ro-bind",
            str(common),
            "/opt/workshop/blender_common.py",
            "--ro-bind",
            str(baking),
            "/opt/workshop/blender_bake.py",
            "--ro-bind",
            str(layouts),
            "/opt/workshop/uv_layouts.py",
            "--ro-bind",
            str(showing),
            "/opt/workshop/blender_display.py",
            "--ro-bind",
            str(reading),
            "/opt/workshop/blender_scene.py",
            *library,
            *assets,
            "--bind",
            str(directory),
            "/workspace",
            *source,
            "--bind",
            str(scratch),
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            *gpu,
            "--chdir",
            "/workspace",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "OMP_NUM_THREADS",
            "4",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "/opt/blender/" + self.executable.name,
            "--background",
            "--factory-startup",
            "--threads",
            "4",
            "--python-exit-code",
            "1",
            "--python",
            "/runner.py",
            "--",
            "/workspace/request.json",
        ]


class ProviderRegistry:
    def __init__(self, providers=()):
        self._providers = {p.id: p for p in providers}
        if len(self._providers) != len(providers):
            raise ValueError("External provider IDs must be unique.")

    def get(self, provider_id):
        if provider_id not in self._providers:
            raise ValueError("Unknown external provider.")
        return self._providers[provider_id]

    def describe(self):
        return [
            dict(id=p.id, available=p.availability()[0], message=p.availability()[1])
            for p in self._providers.values()
        ]
