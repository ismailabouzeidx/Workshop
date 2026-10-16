"""External SDK adapters. Fixed executables, isolated authorship, managed output."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class ExternalProvider(Protocol):
    id: str

    def availability(self) -> tuple[bool, str]: ...

    def command(self, directory: Path) -> list[str]: ...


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
        return (
            True,
            "Blender Python authoring, Trimesh validation and CoACD collision decomposition.",
        )

    def command(self, directory):
        available, reason = self.availability()
        if not available:
            raise ValueError(reason)
        exporter = Path(__file__).with_name("blender_export.py").resolve()
        return [
            shutil.which("prlimit"),
            "--data=4294967296",
            "--fsize=1073741824",
            "--cpu=120",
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
            "--bind",
            str(directory),
            "/workspace",
            "--size",
            "268435456",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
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
