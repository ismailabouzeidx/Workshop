"""Photoreal stills on demand: the scene as posed now, rendered by Cycles in the sandbox.

Photos are views of the editor, not part of the simulation: they never change the
scene or physics. Each render gets its own folder with its inputs and `photo.png`.
"""

import json
import os
import shutil
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..scene import Vector3
from .providers import BlenderProvider, ProviderRegistry
from .worker import run_blender

# Blender's bundled CC0 skies (Poly Haven), lighting scenes without their own.
SKIES = ("courtyard", "forest", "city", "interior", "night", "studio", "sunrise", "sunset")
RENDER_SECONDS = 1800


class PhotoCamera(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    position: Vector3
    forward: Vector3
    fovy: float = Field(ge=5, le=150)


class PhotoRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    width: int = Field(ge=64, le=3840)
    height: int = Field(ge=64, le=2160)
    samples: int = Field(ge=1, le=4096)
    camera: PhotoCamera
    # Direction the editor's sun shines; used when the scene brings no lights.
    sun: Vector3
    sky: Literal[SKIES] = "courtyard"
    gpu: bool = False


class PhotoJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request: PhotoRequest
    status: Literal["rendering", "ready", "failed", "cancelled"] = "rendering"
    message: str = "Rendering with Cycles in isolated Blender."
    seconds: float = 0
    device: str = ""

    @property
    def active(self):
        return self.status == "rendering"


class PhotoService:
    def __init__(self, root: Path, *, registry=None):
        self.root = Path(root).resolve()
        self.registry = registry or ProviderRegistry((BlenderProvider.from_environment(),))
        self._lock = threading.Lock()
        self._jobs = {}
        self._stop = threading.Event()
        self._thread = None

    def available(self):
        return self.registry.get("blender").availability()

    def get(self, job_id) -> PhotoJob:
        with self._lock:
            return self._jobs[UUID(str(job_id))]

    def image(self, job_id) -> Path:
        job = self.get(job_id)
        if job.status != "ready":
            raise ValueError("This photo has not finished rendering.")
        return self.root / str(job.id) / "photo.png"

    def start(self, request: PhotoRequest, *, entities=None, environment=None) -> PhotoJob:
        """Render `entities` (GLB bytes) inside `environment` (a .blend), if given."""
        available, reason = self.available()
        if not available:
            raise ValueError(reason)
        with self._lock:
            if any(job.active for job in self._jobs.values()):
                raise ValueError("Wait for the current photo to finish rendering.")
            job = PhotoJob(request=request)
            self._jobs[job.id] = job
        directory = self.root / str(job.id)
        directory.mkdir(parents=True)
        payload = request.model_dump(mode="json")
        payload["environment"] = environment is not None
        (directory / "request.json").write_text(json.dumps(payload))
        if entities:
            (directory / "entities.glb").write_bytes(entities)
        if environment is not None:
            (directory / "source").mkdir()
            target = directory / "source" / "environment.blend"
            try:
                os.link(environment, target)
            except OSError:
                shutil.copyfile(environment, target)
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(job.id, directory), daemon=True, name="workshop-photo"
        )
        self._thread.start()
        return job

    def _run(self, job_id, directory):
        started = time.monotonic()
        try:
            provider = self.registry.get("blender")
            run_blender(
                directory,
                provider.command(directory, kind="render"),
                seconds=RENDER_SECONDS,
                files=64,
                size=4 * 1024**3,
                activity="render",
                stop=self._stop.is_set,
            )
            device = check_photo(directory, self.get(job_id).request)
            seconds = time.monotonic() - started
            self._finish(
                job_id,
                status="ready",
                message=f"Rendered in {seconds:.0f} s on the {device}.",
                seconds=round(seconds, 1),
                device=device,
            )
        except Exception as error:
            cancelled = self._stop.is_set()
            self._finish(
                job_id,
                status="cancelled" if cancelled else "failed",
                message="Rendering was cancelled." if cancelled else str(error)[:2000],
                seconds=round(time.monotonic() - started, 1),
            )

    def _finish(self, job_id, **update):
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].model_copy(update=update)

    def cancel(self):
        self._stop.set()

    def close(self):
        self.cancel()
        if self._thread:
            self._thread.join(timeout=10)


def check_photo(directory, request):
    """The image Blender wrote: a PNG of the requested size. Returns the device used."""
    from PIL import Image

    path = directory / "photo.png"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("Blender did not write the photo.")
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (request.width, request.height):
            raise ValueError("Blender wrote an unexpected image.")
    try:
        device = json.loads((directory / "render.json").read_text())["device"]
    except (OSError, ValueError, KeyError):
        device = "CPU"
    return "GPU" if device == "GPU" else "CPU"
