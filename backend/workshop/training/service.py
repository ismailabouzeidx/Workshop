"""Own one headless learning process; expose typed status, not shell execution."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from uuid import UUID

from ..assets import AssetStore
from ..projects import PROJECT_FILENAME
from ..scene import SceneDefinition, Snapshot
from . import bodies, objects, templates
from .compile import LEVELS, compile_task, object_definitions, standing, terrain_levels
from .files import write_json
from .models import Preflight, PreflightRequest, TrainingJob, TrainingPreview, TrainingRequest
from .video import NAME


def facing_x(quaternion):
    """`quaternion` turned about the vertical to face +x, keeping its roll and pitch."""
    import math

    w, x, y, z = quaternion
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(-yaw / 2), math.sin(-yaw / 2)
    # The yaw-undoing rotation applied first in the world frame: (c, 0, 0, s) * q.
    turned = (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w)
    norm = math.sqrt(sum(value * value for value in turned))
    return tuple(round(value / norm, 12) + 0.0 for value in turned)


def worker_environment():
    """Environment for Workshop's learning processes: this backend, headless rendering."""
    environment = dict(os.environ, MUJOCO_GL="egl", PYTHONUNBUFFERED="1")
    backend = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = backend + os.pathsep + environment.get("PYTHONPATH", "")
    return environment


def learning_progress(events):
    # A robot whose physics blew up logs NaN in that step's diagnostics before mjlab's
    # nan_detection resets it; one NaN diagnostic is no reason to stop watching a job.
    metrics = {
        tag: events.Scalars(tag)[-1].value
        for tag in events.Tags()["scalars"]
        if events.Scalars(tag) and math.isfinite(events.Scalars(tag)[-1].value)
    }
    # RSL-RL also writes /time plots whose event steps are elapsed seconds.
    # The performance series is always indexed by PPO iteration.
    iteration = events.Scalars("Perf/total_fps")[-1].step + 1 if "Perf/total_fps" in metrics else 0
    return metrics, iteration


def hurdle_ground(scene):
    """The scene's entities with a ground plane under the whole hurdle row. Hurdle bars
    stand on the plane, and MuJoCo's rays see a plane only as far as its drawn size,
    though it collides everywhere. Robots walk up to 10 m in an episode, and the scans
    reach past them, so the plane extends 12 m beyond the row on every side."""
    terrain = scene.terrain
    needed = (terrain.levels * terrain.size + 24, terrain.size + 24)
    if not any(e.shape == "plane" for e in scene.entities):
        raise ValueError("Hurdle bars stand on the ground plane; add one to the scene.")
    return tuple(
        e.model_copy(update={"size": (max(e.size[0], needed[0]), max(e.size[1], needed[1]), 0)})
        if e.shape == "plane"
        else e
        for e in scene.entities
    )


# Feet sink up to about 2 cm into the ground under a robot's weight (a Go2's sink 13 mm).
# A slab on the ground whose top is lower than this gives each foot two floors at once,
# and mujoco_warp's solver then returns NaN: a 4 mm "pitch" made 0.3% of training steps
# blow up, and the policy learned nothing.
SLAB = 0.03


def thin_slabs(scene):
    """Static boxes lying on the ground whose top a standing foot would sink past."""
    found = []
    for e in scene.entities:
        if e.shape != "box" or e.mass:
            continue
        # How far the box reaches up and down from its center: the rotation matrix's
        # bottom row (world z in box axes) weighs each half size.
        w, x, y, z = e.quaternion
        n = w * w + x * x + y * y + z * z
        upright = (2 * (x * z - w * y) / n, 2 * (y * z + w * x) / n, 1 - 2 * (x * x + y * y) / n)
        reach = sum(abs(axis) * size / 2 for axis, size in zip(upright, e.size, strict=True))
        bottom, top = e.position[2] - reach, e.position[2] + reach
        if bottom <= 0.005 and 0 < top < SLAB:
            found.append((e.id, top))
    return found


class TrainingService:
    def __init__(self, root: Path, *, python=None, environments=None):
        self.root = root.resolve()
        self.python = python or sys.executable
        self.environments = environments
        self._lock = threading.RLock()
        self._jobs = {}
        self._process = None
        self._thread = None
        self._closed = False
        if self.root.exists():
            for manifest in self.root.glob("*/job.json"):
                try:
                    job = TrainingJob.model_validate_json(manifest.read_text())
                    if Path(job.directory) != manifest.parent.resolve():
                        continue
                    if job.active:
                        job = job.model_copy(
                            update={
                                "status": "failed",
                                "message": "Previous application exited before this job finished.",
                            }
                        )
                        write_json(manifest, job.model_dump(mode="json"))
                    self._jobs[job.id] = job
                except (ValueError, OSError):
                    continue

    def jobs(self) -> tuple[TrainingJob, ...]:
        with self._lock:
            return tuple(sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True))

    def get(self, job_id: UUID | str) -> TrainingJob:
        with self._lock:
            job = self._jobs.get(UUID(str(job_id)))
            if job is None:
                raise ValueError("Unknown training job in this project.")
            return job

    def _update(self, job_id, **values):
        with self._lock:
            job = TrainingJob.model_validate({**self.get(job_id).model_dump(), **values})
            self._jobs[job.id] = job
            write_json(Path(job.directory) / "job.json", job.model_dump(mode="json"))
            return job

    def preview(self, job_id: UUID | str) -> TrainingPreview | None:
        job = self.get(job_id)
        try:
            with (Path(job.directory) / "preview.json").open("rb") as source:
                data = source.read(65537)
        except FileNotFoundError:
            return None
        if len(data) > 65536:
            raise ValueError("Training preview exceeds its viewing limit.")
        sample = TrainingPreview.model_validate_json(data)
        if sample.job_id != job.id:
            raise ValueError("Training preview belongs to another job.")
        return sample

    def start(
        self,
        request: TrainingRequest,
        snapshot: Snapshot,
        entity_id: str,
        agent_run_id: UUID,
    ) -> TrainingJob:
        request = TrainingRequest.model_validate(request.model_dump())
        scene, excluded = self.validate(request, snapshot, entity_id)
        spec = templates.for_request(request, scene)
        entity = next(e for e in scene.entities if e.id == entity_id)
        # A spec that does not fit this robot or world fails here, not in the worker.
        compile_task(
            spec,
            asset_id=entity.asset_id,
            num_envs=request.num_envs,
            seed=request.seed,
            scene=scene,
        )
        start = self._continued(request, spec, entity.asset_id)
        self._publish_looks(spec, scene)
        if (
            not snapshot.ready
            or snapshot.status != "paused"
            or (snapshot.action and snapshot.action.active)
        ):
            raise ValueError("Pause a prepared scene and finish its movement before training.")
        if not snapshot.device.startswith("cuda:"):
            raise ValueError("PPO training requires a CUDA device.")
        with self._lock:
            if self._closed:
                raise ValueError("Training service is closed.")
            # Starting again while the run's job trains returns that job; once it has
            # finished, the run may train another attempt.
            repeated = next(
                (j for j in self._jobs.values() if j.agent_run_id == agent_run_id and j.active),
                None,
            )
            if repeated:
                return repeated
            if any(j.active for j in self._jobs.values()) or (
                self._process is not None and self._process.poll() is None
            ):
                raise ValueError("A training job already owns this project's training slot.")
            job = TrainingJob(
                task=f"Workshop-{entity.asset_id.removeprefix('unitree_').capitalize()}-{request.task.capitalize()}-v1",
                asset_id=entity.asset_id,
                entity_id=entity_id,
                agent_run_id=agent_run_id,
                scene_id=snapshot.scene.id,
                scene_version=snapshot.scene.version,
                episode=snapshot.episode,
                request=request,
                spec=spec,
                spec_sha256=spec.sha256,
                training_scene=scene,
                evaluation_scene=self._evaluation_scene(scene),
                excluded_entities=excluded,
                device=snapshot.device,
                directory="pending",
                start_checkpoint=str(start[0]) if start else None,
                start_checkpoint_sha256=start[1] if start else None,
            )
            directory = self.root / str(job.id)
            directory.mkdir(parents=True)
            job = job.model_copy(update={"directory": str(directory)})
            self._jobs[job.id] = job
            self._update(job.id)
            self._thread = threading.Thread(
                target=self._launch_and_monitor,
                args=(job.id,),
                daemon=True,
                name="workshop-training",
            )
            self._thread.start()
            return job

    def _continued(self, request, spec, asset_id):
        """The checkpoint an attempt continues from, and its digest, when it continues an
        earlier job: one that has finished, trained this robot, and senses and acts as
        this task does, so its policy fits this task's networks."""
        if request.continue_from is None:
            return None
        earlier = self.get(request.continue_from)
        if earlier.active:
            raise ValueError(f"Job {earlier.id} is still training; wait for it to finish first.")
        if earlier.asset_id != asset_id or earlier.spec is None:
            raise ValueError(f"Job {earlier.id} trained another robot; train this one afresh.")
        changed = [
            f"observation group '{group}'"
            for group in sorted({*earlier.spec.observations, *spec.observations})
            if earlier.spec.observations.get(group) != spec.observations.get(group)
        ] + (["the actions"] if earlier.spec.control != spec.control else [])
        if changed:
            raise ValueError(
                f"continue_from loads job {earlier.id}'s networks, which need what it sensed and "
                f"did; this task changes {', '.join(changed)}. Keep them, or train afresh."
            )
        directory = Path(earlier.directory)
        saved = sorted(directory.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        # A finished job's final policy, or a cancelled one's last checkpoint.
        found = directory / "policy.pt" if (directory / "policy.pt").is_file() else None
        found = found or (saved[-1] if saved else None)
        if found is None:
            raise ValueError(f"Job {earlier.id} saved no checkpoint to continue from.")
        return found, hashlib.file_digest(found.open("rb"), "sha256").hexdigest()

    def _publish_looks(self, spec, scene):
        """Copy task objects' model files into the project, for the editor and videos."""
        project = self.root.parents[1]
        if not (project / PROJECT_FILENAME).is_file():
            return
        store = AssetStore(project / "assets")
        placed = object_definitions(spec, scene)
        for name, item in spec.objects.items():
            if item.model is not None:
                objects.publish(item.model, placed[name].mesh, store)

    def preflight(
        self, request: TrainingRequest, snapshot: Snapshot, entity_id: str, spec=None
    ) -> Preflight:
        """Build the task for real on a few environments in its own process and hold
        the robot's default pose briefly. Nothing is trained or saved."""
        scene, _ = self.validate(request, snapshot, entity_id)
        if not snapshot.device.startswith("cuda:"):
            raise ValueError("Preflight builds the task on a CUDA device.")
        spec = spec or templates.for_request(request, scene)
        asset_id = next(e for e in scene.entities if e.id == entity_id).asset_id
        with tempfile.TemporaryDirectory(prefix="workshop-preflight-") as directory:
            manifest, report = Path(directory) / "request.json", Path(directory) / "report.json"
            write_json(
                manifest,
                PreflightRequest(
                    spec=spec, asset_id=asset_id, scene=scene, device=snapshot.device
                ).model_dump(mode="json"),
            )
            finished = subprocess.run(
                [self.python, "-m", "workshop.training.preflight", str(manifest), str(report)],
                env=worker_environment(),
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=600,
            )
            if finished.returncode != 0 or not report.exists():
                # The last line of a Python traceback states the error itself.
                lines = finished.stderr.strip().splitlines() or ["no output"]
                raise ValueError(f"The task could not be built and stepped: {lines[-1]}")
            return Preflight.model_validate_json(report.read_text())

    @staticmethod
    def validate(request: TrainingRequest, snapshot: Snapshot, entity_id: str):
        request = TrainingRequest.model_validate(request.model_dump())
        entity = next((e for e in snapshot.scene.entities if e.id == entity_id), None)
        if entity is None or entity.shape != "robot" or snapshot.backend != "mjlab":
            raise ValueError("Training needs a selected robot on mjlab.")
        bodies.plan(entity.asset_id)  # Says why a robot cannot be trained yet.
        source = snapshot.scene.source_environment
        if source and (source.split != "train" or request.environment):
            raise ValueError(
                "Generated worlds train on their train split, without a terrain override."
            )
        terrain = request.environment or snapshot.scene.terrain
        if request.task == "stairs" and terrain.kind != "stairs":
            raise ValueError(
                "Stair training needs stairs terrain. Create it or pass environment.kind='stairs'."
            )
        if request.task == "walk" and terrain.kind == "stairs":
            raise ValueError("Use task='stairs' for the stair-climbing evaluation.")
        entities = tuple(e for e in snapshot.scene.entities if e.id == entity_id or e.mass == 0)
        if request.task == "stairs":
            start_xy = (-terrain.size / 2 - 0.6, 0)
        elif terrain.kind == "rough":
            start_xy = (-terrain.size / 2 + 0.6, 0)
        elif terrain.kind == "hurdles":
            start_xy = (0, 0)  # The rings of bars surround the patch center.
        else:
            start_xy = entity.position[:2]
        height = standing(bodies.plan(entity.asset_id))
        # Tasks measure progress along +x, where stairs and rough patches lie; a robot
        # starts facing it, whatever yaw its own model gives it.
        start = (
            {"position": entity.position}
            if source
            else {"position": (*start_xy, height), "quaternion": facing_x(entity.quaternion)}
        )
        entities = tuple(e.model_copy(update=start) if e.id == entity_id else e for e in entities)
        # Vectorized worlds clone static geometry. Other robots/movable props
        # are explicitly excluded and listed in the immutable job receipt.
        included_ids = {e.id for e in entities}
        excluded = tuple(e.id for e in snapshot.scene.entities if e.id not in included_ids) + tuple(
            c.id for c in snapshot.scene.cameras
        )
        scene = SceneDefinition(
            id=snapshot.scene.id,
            version=snapshot.scene.version,
            next_robot=snapshot.scene.next_robot,
            terrain=terrain,
            entities=entities,
            cameras=(),
            source_environment=source,
        )
        for name, top in [] if source else thin_slabs(scene):
            raise ValueError(
                f"'{name}' lies on the ground with its top {1000 * top:.0f} mm up. Feet sink "
                "up to about 2 cm into the ground, so they would stand on both at once, and "
                f"the physics then returns NaN. Make it at least {100 * SLAB:.0f} cm tall, "
                "or remove it."
            )
        world = "generated" if source else terrain.kind
        spec = templates.for_request(request, scene)
        if world not in spec.worlds:
            raise ValueError(
                f"{spec.title} trains in {' or '.join(spec.worlds)} worlds; this one is {world}."
            )
        if terrain_levels(spec) and terrain.levels < LEVELS:
            # A terrain curriculum trains on patches rising to this terrain's settings,
            # in steps small enough to learn; fewer levels would make each one a leap.
            scene = scene.model_copy(
                update={"terrain": terrain.model_copy(update={"levels": LEVELS})}
            )
        if terrain.kind == "hurdles":
            scene = scene.model_copy(update={"entities": hurdle_ground(scene)})
        return scene, excluded

    def _evaluation_scene(self, scene):
        if scene.terrain.levels > 1:
            # Evaluation holds the task at the terrain's own, hardest, settings.
            return scene.model_copy(
                update={"terrain": scene.terrain.model_copy(update={"levels": 1})}
            )
        source = scene.source_environment
        if not source or self.environments is None:
            return None
        try:
            job = self.environments.get(source.job_id)
        except ValueError:
            return None  # Portable saved scene; original external dataset is unavailable.
        heldout = next((v for v in job.variants if v.split == "evaluation"), None)
        if heldout is None:
            return None
        asset = self.environments.asset(job.id, heldout.seed)
        actor = next(e for e in scene.entities if e.shape == "robot")
        entities = tuple(e for e in scene.entities if e.shape not in ("robot", "mesh"))
        return scene.model_copy(
            update={
                "entities": (
                    *entities,
                    *asset.entities,
                    actor.model_copy(
                        update={
                            "position": asset.source.spawn_points[0],
                            "quaternion": (1, 0, 0, 0),
                        }
                    ),
                ),
                "source_environment": asset.source,
            }
        )

    def _launch_and_monitor(self, job_id):
        # Linux's parent-death signal follows the spawning thread. The durable
        # training owner must spawn/reap the worker, not a short-lived agent turn.
        with self._lock:
            job = self.get(job_id)
            if not job.active:
                return
            directory = Path(job.directory)
            try:
                environment = worker_environment()
                with (directory / "worker.log").open("w") as output:
                    self._process = subprocess.Popen(
                        [
                            self.python,
                            "-m",
                            "workshop.training.worker",
                            str(directory / "job.json"),
                        ],
                        env=environment,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
            except OSError as error:
                self._update(job.id, status="failed", message=str(error))
                return
            process = self._process
        self._monitor(job_id, process)

    def _monitor(self, job_id, process):
        job = self.get(job_id)
        directory = Path(job.directory)
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            events = EventAccumulator(str(directory), size_guidance={"scalars": 1})
            while process.poll() is None:
                values = {}
                phase = directory / "phase.json"
                if phase.exists():
                    values.update(json.loads(phase.read_text()))
                events.Reload()
                metrics, iteration = learning_progress(events)
                if metrics:
                    values["metrics"] = metrics
                    values["iteration"] = iteration
                values["message"] = (
                    "Training with mjlab / RSL-RL PPO."
                    if values.get("status") == "training"
                    else "Preparing physics or evaluating the checkpoint."
                )
                with self._lock:
                    if not self.get(job_id).active:
                        break
                    self._update(job_id, **values)
                time.sleep(1)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            with self._lock:
                if not self.get(job_id).active:
                    return
                result = directory / "result.json"
                if process.returncode == 0 and result.exists():
                    data = json.loads(result.read_text())
                    # Revalidate all worker evidence before publishing it.
                    complete = TrainingJob.model_validate(
                        {**self.get(job_id).model_dump(), **data, "status": "succeeded"}
                    )
                    self._update(
                        job_id,
                        status="succeeded",
                        iteration=job.request.iterations,
                        checkpoint=complete.checkpoint,
                        evaluation=complete.evaluation,
                        baseline=complete.baseline,
                        versions=complete.versions,
                        checkpoint_sha256=complete.checkpoint_sha256,
                        # Only the worker's own file in this job's folder is published.
                        video=complete.video
                        if complete.video == str(directory / NAME)
                        and Path(complete.video).is_file()
                        else None,
                        message="Training and evaluation finished. Task gate passed."
                        if complete.evaluation.passed
                        else "Training finished. Task gate did not pass. Inspect evaluation.",
                    )
                else:
                    self._update(
                        job_id,
                        status="failed",
                        message=f"Worker exited with code {process.returncode}. See worker.log.",
                    )
        except Exception as error:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self._update(job_id, status="failed", message=f"Training monitor failed: {error}")

    def cancel(self, job_id: UUID | str) -> TrainingJob:
        with self._lock:
            job = self.get(job_id)
            if not job.active:
                return job
            job = self._update(
                job.id,
                status="cancelled",
                message="Training cancelled; existing checkpoints and logs retained.",
            )
            process = self._process
            if process and process.poll() is None:
                process.terminate()
        # Reaping/escalation stays off the GUI thread.
        return job

    def close(self):
        with self._lock:
            self._closed = True
            for job in self.jobs():
                if job.active:
                    self.cancel(job.id)
            thread = self._thread
        if thread:
            thread.join(timeout=2)
