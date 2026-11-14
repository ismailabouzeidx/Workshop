"""Persistent external-job owner, separate from agent turns and the editor clock."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import UUID, uuid4

from ..assets import AssetStore, MissingAsset
from ..contracts import LoadEnvironment
from ..projects import MAX_PROJECT_BYTES, ProjectDocument
from ..training.files import write_json
from .models import (
    MAX_IMPORT_BYTES,
    EnvironmentAsset,
    EnvironmentJob,
    EnvironmentVariant,
    GenerateEnvironment,
    ImportEnvironment,
)
from .providers import BlenderProvider, ProviderRegistry
from .validation import validate_asset
from .worker import AUTHORING_SECONDS, PHOTO_SECONDS, digest

# Wall-clock budgets per job kind, including Blender, collision shapes and previews.
# Generation adds half an hour of shapes and previews to Blender's authoring and photos.
# An import: Blender's hour (importer.run) and the host's collision shapes after it.
DEADLINES = {"generate": AUTHORING_SECONDS + PHOTO_SECONDS + 1800, "import": 5400}
WORKERS = {"generate": "workshop.external.worker", "import": "workshop.external.importer"}


class EnvironmentService:
    def __init__(self, root: Path, *, registry=None, assets=None):
        self.root = Path(root).resolve()
        # The project's asset store; loaded variants copy their render files into it.
        self.assets = assets
        self.registry = registry or ProviderRegistry((BlenderProvider.from_environment(),))
        self._lock = threading.RLock()
        self._validation_lock = threading.Lock()
        self._jobs = {}
        self._process = None
        self._thread = None
        self._closed = False
        for path in self.root.glob("*/job.json"):
            try:
                job = EnvironmentJob.model_validate_json(path.read_bytes())
                if str(job.id) != path.parent.name:
                    continue
                if job.active:
                    job = job.model_copy(
                        update={
                            "status": "failed",
                            "message": "External worker was interrupted before completion.",
                        }
                    )
                self._jobs[job.id] = job
            except (ValueError, OSError):
                continue

    def available(self):
        return self.registry.get("blender").availability()

    def jobs(self):
        with self._lock:
            return tuple(self._jobs.values())

    def get(self, job_id):
        with self._lock:
            try:
                return self._jobs[UUID(str(job_id))]
            except KeyError:
                raise ValueError("Unknown environment job in this project.") from None

    def _update(self, job):
        self._jobs[job.id] = job
        write_json(self.root / str(job.id) / "job.json", job.model_dump(mode="json"))

    def open_session(self, seed=42):
        """A live Blender scene for one agent run (session.BlenderSession); Blender starts
        on its first edit."""
        from .session import BlenderSession, robot_glb

        available, reason = self.available()
        if not available:
            raise ValueError(reason)
        try:
            robot = robot_glb()
        except Exception:  # Scale is a courtesy; a session works without the Go2.
            robot = None
        return BlenderSession(
            self.root / "sessions", self.registry.get("blender"), seed=seed, robot=robot
        )

    def start(self, request: GenerateEnvironment):
        request = GenerateEnvironment.model_validate(request.model_dump())
        return self._start(
            request,
            lambda directory: (directory / "authoring.py").write_text(request.authoring_code),
        )

    def import_file(self, path, description=None, look="materials"):
        """Copy a .blend/.glb into a new job and import it; the copy is what runs.

        `look` "baked" also bakes the file's own lighting into lightmaps.
        """
        path = Path(path).expanduser()
        suffix = path.suffix.lower().removeprefix(".")
        if suffix not in ("blend", "glb") or not path.is_file():
            raise ValueError("Choose a Blender (.blend) or glTF binary (.glb) scene file.")
        size = path.stat().st_size
        if not 0 < size <= MAX_IMPORT_BYTES:
            raise ValueError("Scene files must be between 1 byte and 1 GiB.")
        available, reason = self.available()
        if not available:
            raise ValueError(reason)
        if any(job.active for job in self.jobs()):
            raise ValueError("Wait for the active environment job to finish.")
        name = f"{(path.stem.strip() or 'scene')[:120]}.{suffix}"
        name = "".join("_" if c in "/\\\x00" else c for c in name)
        # Copy and hash in one read, so the job runs exactly the bytes it records.
        staging = self.root / f".import-{uuid4().hex}"
        staging.mkdir(parents=True)
        try:
            digest_, copied = hashlib.sha256(), 0
            with path.open("rb") as source, (staging / name).open("xb") as target:
                while chunk := source.read(1024 * 1024):
                    digest_.update(chunk)
                    target.write(chunk)
                    copied += len(chunk)
                    if copied > MAX_IMPORT_BYTES:
                        raise ValueError("Scene files must be between 1 byte and 1 GiB.")
            request = ImportEnvironment(
                description=(description or path.stem)[:2000] or "Imported scene",
                source_name=name,
                format=suffix,
                source_sha256=digest_.hexdigest(),
                source_bytes=copied,
                look=look,
            )

            def stage(directory):
                (directory / "source").mkdir()
                os.replace(staging / name, directory / "source" / name)

            return self._start(request, stage)
        finally:
            for leftover in staging.glob("*"):
                leftover.unlink()
            staging.rmdir()

    def _start(self, request, prepare):
        available, reason = self.available()
        if not available:
            raise ValueError(reason)
        with self._lock:
            if self._closed or any(j.active for j in self._jobs.values()):
                raise ValueError(
                    "External service is closed or an environment job is already active."
                )
            job = EnvironmentJob(
                request=request,
                message="Preparing isolated Blender "
                + ("authoring." if request.kind == "generate" else "import."),
            )
            directory = self.root / str(job.id)
            directory.mkdir(parents=True)
            write_json(directory / "request.json", request.model_dump(mode="json"))
            prepare(directory)
            self._update(job)
            self._thread = threading.Thread(
                target=self._run, args=(job.id,), daemon=True, name="workshop-external"
            )
            self._thread.start()
            return job

    def _run(self, job_id):
        directory = self.root / str(job_id)
        try:
            with (directory / "worker.log").open("wb") as log, self._lock:
                if self.get(job_id).status == "cancelled":
                    return
                provider = self.registry.get("blender")
                environment = dict(os.environ)
                environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
                # Previews render headless with the editor's MuJoCo renderer.
                environment.setdefault("MUJOCO_GL", "egl")
                kind = self.get(job_id).request.kind
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        WORKERS[kind],
                        str(directory),
                        str(provider.executable),
                    ],
                    stdout=log,
                    stdin=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                process = self._process
            deadline = time.monotonic() + DEADLINES[kind]
            while process.poll() is None:
                with self._lock:
                    job = self.get(job_id)
                    if job.status == "cancelled" or time.monotonic() > deadline:
                        self._terminate(process)
                        if job.status != "cancelled":
                            self._update(
                                job.model_copy(
                                    update={
                                        "status": "failed",
                                        "message": f"The job exceeded its {DEADLINES[kind]}-second "
                                        "budget.",
                                    }
                                )
                            )
                        return
                    try:
                        phase = json.loads((directory / "phase.json").read_text())
                        if phase["status"] in ("generating", "processing"):
                            message = str(phase.get("message", ""))[:2000]
                            if (job.status, job.message) != (phase["status"], message):
                                self._update(
                                    job.model_copy(
                                        update={"status": phase["status"], "message": message}
                                    )
                                )
                    except (ValueError, OSError):
                        pass
                time.sleep(0.1)
            process.wait()
            with self._lock:
                job = self.get(job_id)
                if job.status == "cancelled":
                    return
                if process.returncode:
                    error = (
                        json.loads((directory / "error.json").read_text())
                        if (directory / "error.json").is_file()
                        else {"message": "External worker failed; inspect worker.log."}
                    )
                    raise RuntimeError(error["message"])
                result = json.loads((directory / "result.json").read_text())
                variants = tuple(EnvironmentVariant.model_validate(v) for v in result["variants"])
                if tuple(v.seed for v in variants) != job.request.seeds:
                    raise ValueError("Generated seeds do not match the accepted job.")
                self._update(
                    job.model_copy(
                        update={
                            "status": "ready",
                            "message": (
                                "Assets generated; validate a variant before loading."
                                if job.request.kind == "generate"
                                else "Scene imported; validate it before loading."
                            ),
                            "variants": variants,
                            "versions": result["versions"],
                        }
                    )
                )
        except Exception as error:
            with self._lock:
                job = self.get(job_id)
                if job.status != "cancelled":
                    self._update(job.model_copy(update={"status": "failed", "message": str(error)}))
        finally:
            with self._lock:
                if self._process:
                    if self._process.poll() is None:
                        self._terminate(self._process)
                    self._process.wait()
                self._process = None

    @staticmethod
    def _terminate(process):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    def cancel(self, job_id):
        with self._lock:
            job = self.get(job_id)
            if job.active:
                job = job.model_copy(
                    update={
                        "status": "cancelled",
                        "message": "Cancelled; partial artifacts retained.",
                    }
                )
                self._update(job)
                if self._process:
                    self._terminate(self._process)
            return job

    def asset(self, job_id, seed, *, require_validated=True):
        job = self.get(job_id)
        variant = next((v for v in job.variants if v.seed == seed), None)
        if job.status != "ready" or variant is None:
            raise ValueError("Choose a generated variant from a ready job.")
        if getattr(job.request, "draft", False):
            raise ValueError(
                "This job is a draft, made for looking at: generate the accepted scene again "
                "with draft=false (and look='baked'), then validate and load that."
            )
        if require_validated and (not variant.validation or not variant.validation.passed):
            raise ValueError("Validate physical spawn/support before loading this variant.")
        file = self.root / str(job.id) / "variants" / str(seed) / "asset.json"
        if file.is_symlink() or file.resolve() != file.absolute() or not file.is_file():
            raise ValueError("Invalid managed asset file.")
        if file.stat().st_size > MAX_PROJECT_BYTES:
            raise ValueError(
                f"This variant's physics data is over the {MAX_PROJECT_BYTES // 2**20} MiB a "
                "project holds: build the scene again with decor collision=False or fewer, "
                "simpler collision shapes."
            )
        contents = file.read_bytes()
        asset = EnvironmentAsset.model_validate_json(contents)
        if (
            asset.source.job_id != job.id
            or asset.source.seed != seed
            or asset.source.split != variant.split
            or asset.source.manifest_sha256 != variant.manifest_sha256
            or asset.source.content_sha256 != variant.content_sha256
            # The file as written, so older assets verify after schema additions.
            or digest(json.loads(contents)["entities"]) != variant.manifest_sha256
        ):
            raise ValueError("Managed asset provenance/geometry checksum mismatch.")
        if (
            asset.source.spawn_points != (job.request.spawn_points or variant.spawn_points)
            or asset.source.bounds != variant.bounds
            or asset.source.source_sha256 != getattr(job.request, "source_sha256", None)
        ):
            raise ValueError("Managed asset spawn/bounds/source mismatch.")
        from ..scene import SceneDefinition, drop_scene

        ProjectDocument.supported_scene(
            SceneDefinition(
                entities=(drop_scene().entities[0], *asset.entities),
                source_environment=asset.source,
            )
        )
        refs = [
            ref
            for entity in asset.entities
            if entity.mesh
            for surface in entity.mesh.surfaces
            for ref in (surface.mesh, surface.texture)
            if ref is not None
        ] + ([asset.source.sky] if asset.source.sky is not None else [])
        display = asset.source.display
        if display is not None:
            refs += [display.glb, display.side, *display.lightmaps]
            refs += [display.sky] if display.sky is not None else []
        blobs = AssetStore(self.root / str(job.id) / "blobs")
        try:
            for ref in refs:
                blobs.read(ref)  # Hash-checked; symbolic links are rejected.
                if require_validated and self.assets is not None:
                    self.assets.ingest(blobs.path(ref), ref)
        except MissingAsset as error:
            raise ValueError(f"Managed render files are incomplete: {error}") from None
        return asset

    def validate(self, job_id, seed):
        with self._validation_lock:
            asset = self.asset(job_id, seed, require_validated=False)
            report = validate_asset(asset)
            with self._lock:
                job = self.get(job_id)
                variants = tuple(
                    v.model_copy(update={"validation": report}) if v.seed == seed else v
                    for v in job.variants
                )
                self._update(job.model_copy(update={"variants": variants}))
            return report

    def preview(self, job_id, seed, view) -> bytes:
        """A variant's rendered preview, checked against its recorded hash."""
        job = self.get(job_id)
        variant = next((v for v in job.variants if v.seed == seed), None)
        preview = next((p for p in variant.previews if p.view == view), None) if variant else None
        if preview is None:
            raise ValueError(variant.preview_note if variant else "Unknown variant.")
        return self._image(self.root / str(job.id) / "previews" / preview.file, preview.sha256)

    def photo(self, job_id, seed, view) -> bytes:
        """A variant's Cycles photo, checked against its recorded hash."""
        job = self.get(job_id)
        variant = next((v for v in job.variants if v.seed == seed), None)
        photo = next((p for p in variant.photos if p.view == view), None) if variant else None
        if photo is None:
            raise ValueError(
                (variant.photo_note if variant else "")
                or "This variant has no photos; a generated job photographs its first "
                "training seed."
            )
        return self._image(self.root / str(job.id) / "photos" / photo.file, photo.sha256)

    @staticmethod
    def _image(path, sha256):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Invalid image file.")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Image does not match its recorded hash.")
        return data

    def render_source(self, source):
        """An imported environment's packed Blender scene, for photos; else None."""
        if source is None or source.origin != "imported":
            return None
        path = self.root / str(source.job_id) / "import" / "environment.blend"
        if path.is_symlink() or not path.is_file():
            return None
        return path

    def load_command(self, job_id, seed, scene_version):
        asset = self.asset(job_id, seed)
        return LoadEnvironment(
            scene_version=scene_version, source=asset.source, entities=asset.entities
        )

    def close(self):
        with self._lock:
            self._closed = True
            for job in self.jobs():
                if job.active:
                    self.cancel(job.id)
        if self._thread:
            self._thread.join(timeout=5)
