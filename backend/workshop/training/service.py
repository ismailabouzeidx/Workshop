"""Own one headless learning process; expose typed status, not shell execution."""

import hashlib
import json
import logging
import math
import os
import re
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
from .compile import (
    LEVELS,
    bound_objects,
    compile_task,
    fixture_point,
    object_definitions,
    reads,
    standing,
    terrain_levels,
)
from .files import write_json
from .floors import SLAB, floor_under, thin_slabs
from .models import Preflight, PreflightRequest, TrainingJob, TrainingPreview, TrainingRequest
from .video import NAME, PROGRESS, PROGRESS_CLOSE_UP, RECENT

# CPU-only training is limited to a small job that checks the whole
# loop (setup, PPO updates, the held-out evaluation against the untrained policy, the report):
# 10 iterations of 32 environments take about 2 minutes, and teach no policy.
CPU_ITERATIONS = 20
CPU_ENVIRONMENTS = 64


def policy_device_for(physics_device: str) -> str:
    if physics_device == "cpu" and sys.platform == "darwin":
        from torch.backends import mps

        if mps.is_available():
            return "mps"
    return physics_device


def cpu_limit(request: TrainingRequest, device: str) -> str | None:
    """Why `request` cannot train on `device`, or None."""
    if device == "mps" or device.startswith("cuda:"):
        return None
    if request.iterations <= CPU_ITERATIONS and request.num_envs <= CPU_ENVIRONMENTS:
        return None
    return (
        f"This machine trains on the CPU, which is limited to {CPU_ITERATIONS} iterations and "
        f"{CPU_ENVIRONMENTS} environments: enough to check the setup, the training and its "
        "evaluation, not to learn a policy. Retry with iterations and num_envs within these, "
        "or train a real policy on a CUDA GPU."
    )


def patch_start(terrain):
    """Where a robot starts on one patch, from its center: before the stairs' edge, just
    inside a rough patch's, or amid the hurdle rings. In a training grid every robot
    starts at its own patch's origin instead (terrain.py)."""
    if terrain.gridded:
        return (0.0, 0.0)
    if terrain.kind == "stairs":
        return (-terrain.size / 2 - 0.6, 0.0)
    if terrain.kind == "rough":
        return (-terrain.size / 2 + 0.6, 0.0)
    return (0.0, 0.0)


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
    gl = "glfw" if sys.platform == "darwin" else "egl"
    environment = dict(os.environ, MUJOCO_GL=gl, PYTHONUNBUFFERED="1")
    backend = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = backend + os.pathsep + environment.get("PYTHONPATH", "")
    return environment


def failure(code, log, num_envs):
    """Why a worker failed, from the error its log ends with: an agent reads the message,
    not the log."""
    try:
        lines = log.read_text(errors="replace").splitlines()[-200:]
    except OSError:
        lines = []
    error = next(
        (
            line.strip()
            for line in reversed(lines)
            if re.match(r"\s*[\w.]*(Error|Exception|Interrupt)\b", line)
        ),
        None,
    )
    message = f"Worker exited with code {code}"
    if error:
        message += f": {error[:400]}"
    if error and re.search(r"out of memory|Failed to allocate", error, re.IGNORECASE):
        message += (
            f". The GPU ran out of memory for {num_envs} environments; train fewer "
            "(memory grows with environments and with the convex pieces of task objects)"
        )
    return message.rstrip(".") + ". worker.log has the details."


def last_checkpoint(directory):
    """A job folder's latest finished checkpoint (model_<iteration>.pt), or None; one written
    in the last second may still be open."""
    found = [
        path
        for path in Path(directory).glob("model_*.pt")
        if path.stem.split("_")[1].isdigit() and time.time() - path.stat().st_mtime > 1.0
    ]
    return max(found, key=lambda path: int(path.stem.split("_")[1]), default=None)


# Meters past an arm's reach that its world keeps colliding: what it holds, or pushes off.
REACH_MARGIN = 0.4


def beyond(entity, point, reach):
    """A static entity without the collision shapes lying farther than `reach` from `point`,
    still drawn; heightfield ground stays as it is. A group keeps the copies within reach
    whole; with none, it keeps none of its shapes."""
    import numpy as np

    from ..scene import copies_of
    from ..worlds.compose import quaternion_matrix

    if entity.mass or entity.mesh is None or not entity.mesh.colliders:
        return entity

    def near(placed, mesh):
        rotation = quaternion_matrix(placed.quaternion)
        points = np.asarray(mesh.vertices, float) @ rotation.T + placed.position
        nearest = np.clip(point, points.min(axis=0), points.max(axis=0))
        return np.linalg.norm(nearest - np.asarray(point, float)) <= reach

    if entity.copies:
        kept = tuple(
            copy
            for copy, placed in zip(entity.copies, copies_of(entity), strict=True)
            if any(near(placed, mesh) for mesh in entity.mesh.colliders)
        )
        if kept:
            return entity.model_copy(update={"copies": kept})
        return entity.model_copy(update={"mesh": entity.mesh.model_copy(update={"colliders": ()})})
    kept = [mesh for mesh in entity.mesh.colliders if near(entity, mesh)]
    if len(kept) == len(entity.mesh.colliders):
        return entity
    return entity.model_copy(
        update={"mesh": entity.mesh.model_copy(update={"colliders": tuple(kept)})}
    )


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
    """The scene's entities with a ground plane under the whole grid of patches. Hurdle
    bars and the strips before stairs and rough patches stand on the plane, and MuJoCo's
    rays see a plane only as far as its drawn size, though it collides everywhere.
    Robots walk up to 10 m in an episode, and the scans reach past them, so the plane
    extends 12 m beyond the grid on every side."""
    terrain = scene.terrain
    needed = (terrain.levels * terrain.size + 24, terrain.patches * terrain.size + 24)
    if not any(e.shape == "plane" for e in scene.entities):
        raise ValueError("Terrain patches stand on the ground plane; add one to the scene.")
    return tuple(
        e.model_copy(update={"size": (max(e.size[0], needed[0]), max(e.size[1], needed[1]), 0)})
        if e.shape == "plane"
        else e
        for e in scene.entities
    )


def busy_message(job: TrainingJob | None) -> str:
    """Why another job cannot start, and what to do instead."""
    if job is None:
        return "A training job already owns this project's training slot."
    return (
        f"Training job {job.id} is already running in this project (started by an earlier "
        "request); one job trains at a time. Follow it with training_report or "
        "wait_for_training, or cancel_training it before starting another."
    )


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

    def _running(self) -> TrainingJob | None:
        return next((job for job in self._jobs.values() if job.active), None)

    def running(self) -> TrainingJob | None:
        """The job training in this project's one slot, if any."""
        with self._lock:
            return self._running()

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

    def progress_frames(self, job_id: UUID | str):
        """Pictures of a running job's robot, as (JPEG, close-up JPEG or None, iteration):
        frames of training environment 0's recent motion and of its latest one-second
        burst, drawn in a headless process as the evaluation video is. None until it has
        published motion, or when drawing fails."""
        job = self.get(job_id)
        directory = Path(job.directory)
        recent, sheet, close = (
            directory / RECENT,
            directory / PROGRESS,
            directory / PROGRESS_CLOSE_UP,
        )
        if job.status != "training" or not recent.exists():
            return None
        sheet.unlink(missing_ok=True)
        close.unlink(missing_ok=True)
        try:
            finished = subprocess.run(
                [self.python, "-m", "workshop.training.video", str(directory / "job.json")],
                env=worker_environment(),
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired):
            logging.exception("Training progress frames could not be drawn.")
            return None
        if finished.returncode != 0 or not sheet.exists():
            logging.warning("Training progress frames could not be drawn: %s", finished.stderr)
            return None
        samples = json.loads(recent.read_text())["samples"]
        closeup = close.read_bytes() if close.exists() else None
        return sheet.read_bytes(), closeup, samples[-1]["iteration"]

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
        variants = self.variant_scenes(request, scene, self.environments)
        spec = templates.for_request(request, scene)
        entity = next(e for e in scene.entities if e.id == entity_id)
        # A spec that does not fit this robot or world fails here, not in the worker.
        compile_task(
            spec,
            asset_id=entity.asset_id,
            num_envs=request.num_envs,
            seed=request.seed,
            scene=scene,
            variants=variants,
        )
        start = self._continued(request, spec, entity.asset_id)
        self._publish_looks(spec, scene)
        if (
            not snapshot.ready
            or snapshot.status != "paused"
            or (snapshot.action and snapshot.action.active)
        ):
            raise ValueError("Pause a prepared scene and finish its movement before training.")
        policy_device = policy_device_for(snapshot.device)
        if problem := cpu_limit(request, policy_device):
            raise ValueError(problem)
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
            running = self._running()
            if running is not None or (self._process is not None and self._process.poll() is None):
                raise ValueError(busy_message(running))
            # Named after the task actually trained: a custom spec's own id, not the
            # request's default task.
            evaluation_scene = self._evaluation_scene(scene)
            # A named fixture can differ between generated seeds. Resolve held-out
            # targets before starting PPO, including evaluation-specific overrides.
            commands = {**spec.commands, **spec.evaluation.commands}
            for command in commands.values():
                anchor = getattr(command, "scene_target", None)
                if anchor is not None:
                    fixture_point(anchor, evaluation_scene or scene)
            job = TrainingJob(
                task=f"Workshop-{entity.asset_id.removeprefix('unitree_').capitalize()}-{spec.id.capitalize()}-v1",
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
                evaluation_scene=evaluation_scene,
                variant_scenes=variants,
                excluded_entities=excluded,
                device=snapshot.device,
                policy_device="mps" if policy_device == "mps" else None,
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
        observed = {
            sensor
            for task in (earlier.spec, spec)
            for group in task.observations.values()
            for term in group.terms.values()
            for sensor in reads(term, task.sensors)
        }
        changed.extend(
            f"observed sensor '{name}'"
            for name in sorted(observed)
            if earlier.spec.sensors.get(name) != spec.sensors.get(name)
        )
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
            if name not in spec.scene_objects and item.model is not None:
                objects.publish(item.model, placed[name].mesh, store)

    def preflight(
        self, request: TrainingRequest, snapshot: Snapshot, entity_id: str, spec=None
    ) -> Preflight:
        """Build the task for real on a few environments in its own process and hold
        the robot's default pose briefly. Nothing is trained or saved."""
        scene, _ = self.validate(request, snapshot, entity_id)
        variants = self.variant_scenes(request, scene, self.environments)
        spec = spec or templates.for_request(request, scene)
        asset_id = next(e for e in scene.entities if e.id == entity_id).asset_id
        with tempfile.TemporaryDirectory(prefix="workshop-preflight-") as directory:
            manifest, report = Path(directory) / "request.json", Path(directory) / "report.json"
            write_json(
                manifest,
                PreflightRequest(
                    spec=spec,
                    asset_id=asset_id,
                    scene=scene,
                    variants=variants,
                    device=snapshot.device,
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
        plan = bodies.plan(entity.asset_id)  # Says why a robot cannot be trained yet.
        source = snapshot.scene.source_environment
        if source and (source.split != "train" or request.environment):
            raise ValueError(
                "Generated worlds train on their train split, without a terrain override."
            )
        terrain = request.environment or snapshot.scene.terrain
        if request.spec is None and request.task == "stairs" and terrain.kind != "stairs":
            raise ValueError(
                "Stair training needs stairs terrain. Create it or pass environment.kind='stairs'."
            )
        walking = request.task == "walk" or (request.task is None and "quadruped" in plan.kinds)
        if request.spec is None and walking and terrain.kind == "stairs":
            raise ValueError("Use task='stairs' for the stair-climbing evaluation.")
        effective = snapshot.scene.model_copy(update={"terrain": terrain})
        spec = templates.for_request(request, effective, entity.asset_id)
        bound_objects(spec, effective)
        retained = {entity_id, *spec.scene_objects.values()}
        entities = tuple(e for e in snapshot.scene.entities if e.id in retained or e.mass == 0)
        if terrain_levels(spec) and terrain.levels < LEVELS:
            # A terrain curriculum trains on patches rising to this terrain's settings,
            # in steps small enough to learn; fewer levels would make each one a leap.
            terrain = terrain.model_copy(update={"levels": LEVELS})
        from ..robots import robot_asset

        fixed = robot_asset(entity.asset_id).fixed
        # Source-controlled mechanisms start in the room at their authored mount,
        # heading or flight altitude. Locomotion recipes face the route along +x.
        if not (fixed or source or (plan.actuators == "native" and terrain.kind == "flat")):
            start_xy = entity.position[:2] if terrain.kind == "flat" else patch_start(terrain)
            height = floor_under(snapshot.scene, *start_xy) + standing(plan)
            start = {"position": (*start_xy, height), "quaternion": facing_x(entity.quaternion)}
            entities = tuple(
                e.model_copy(update=start) if e.id == entity_id else e for e in entities
            )
        if fixed:
            # An arm never touches what lies beyond its reach: that stays drawn but drops its
            # collision shapes, which every training copy of a staged kitchen would hold.
            reach = bodies.reach(entity.asset_id) + REACH_MARGIN
            entities = tuple(
                beyond(e, entity.position, reach) if e.id != entity_id else e for e in entities
            )
        # The receipt identifies everything outside this task's physical scene.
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
            # Training never reads it; videos and replays draw the world as the editor does.
            look=snapshot.scene.look,
        )
        for name, base, thickness in [] if source else thin_slabs(scene):
            raise ValueError(
                f"'{name}' lies on {base} and is only {1000 * thickness:.0f} mm thick. Feet "
                "sink up to about 2 cm into what they stand on, so they would stand on both "
                f"at once, and the physics then returns NaN. Make it at least "
                f"{100 * SLAB:.0f} cm thick, or remove it."
            )
        world = "generated" if source else terrain.kind
        spec = templates.for_request(request, scene)
        if world not in spec.worlds:
            raise ValueError(
                f"{spec.title} trains in {' or '.join(spec.worlds)} worlds; this one is {world}."
            )
        if terrain.kind == "hurdles" or terrain.gridded:
            scene = scene.model_copy(update={"entities": hurdle_ground(scene)})
        return scene, excluded

    @staticmethod
    def variant_scenes(request, scene, environments):
        """The generated world's other training variants a request trains across, each
        as a scene of its static parts with the robot at its spawn point."""
        if request.world_variants == 1:
            return ()
        source = scene.source_environment
        if source is None:
            raise ValueError(
                "world_variants trains across a generated world's variants; for terrain, "
                "ask for patches and ranges in environment instead."
            )
        if environments is None:
            raise ValueError("This project has no generated worlds to train across.")
        job = environments.get(source.job_id)
        seeds = [v.seed for v in job.variants if v.split == "train" and v.seed != source.seed]
        if len(seeds) + 1 < request.world_variants:
            raise ValueError(
                f"This world has {len(seeds) + 1} training variants; ask for at most that "
                "many, or generate it with more train_seeds."
            )
        original = environments.asset(job.id, source.seed)
        scenes = []
        for seed in seeds[: request.world_variants - 1]:
            try:
                asset = environments.asset(job.id, seed)
            except ValueError as error:
                raise ValueError(
                    f"Validate variant {seed} of job {job.id} before training on it: {error}"
                ) from None
            scenes.append(TrainingService._replace_layout(scene, original, asset))
        return tuple(scenes)

    def _evaluation_scene(self, scene):
        if scene.terrain.gridded:
            # Evaluation holds the task at the terrain's own settings, on one patch,
            # starting where a single patch starts its robot.
            terrain = scene.terrain.held()
            x, y = patch_start(terrain)
            entities = tuple(
                e.model_copy(update={"position": (x, y, floor_under(scene, x, y) + e.position[2])})
                if e.shape == "robot"
                else e
                for e in scene.entities
            )
            return scene.model_copy(update={"terrain": terrain, "entities": entities})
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
        original = self.environments.asset(job.id, source.seed)
        return self._replace_layout(scene, original, asset)

    @staticmethod
    def _replace_layout(scene, original, asset):
        """Carry editor-staged props and fixed mounts into other training and evaluation seeds."""
        from ..engine import fixed_base

        actor = next(e for e in scene.entities if e.shape == "robot")
        replaced = {e.id for e in original.entities}
        staged = tuple(e for e in scene.entities if e.id not in replaced and e.id != actor.id)
        bound = {e.id for e in scene.entities if e.mass and e.id in replaced and e.id != actor.id}
        available = {e.id for e in asset.entities if e.mass and e.shape != "robot"}
        if missing := bound - available:
            raise ValueError(
                f"Layout seed {asset.source.seed} lacks bound movable props {sorted(missing)}."
            )
        layout = tuple(e for e in asset.entities if not e.mass or e.id in bound)
        if {e.id for e in staged} & {e.id for e in layout}:
            raise ValueError(f"A staged object shares an ID with layout seed {asset.source.seed}.")
        if fixed_base(actor):
            from .floors import support_under

            x, y, z = actor.position
            held = scene.model_copy(update={"entities": (*staged, *layout)})
            if abs(support_under(held, x, y, below=z + 0.05) - z) > 0.05:
                raise ValueError(
                    f"Layout seed {asset.source.seed} needs a supporting surface at the arm mount."
                )
            reach = bodies.reach(actor.asset_id) + REACH_MARGIN
            layout = tuple(beyond(e, actor.position, reach) for e in layout)
        else:
            start = {"position": asset.source.spawn_points[0]}
            if asset.source.split == "evaluation":
                start["quaternion"] = (1, 0, 0, 0)
            actor = actor.model_copy(update=start)
        return scene.model_copy(
            update={
                "entities": (*staged, *layout, actor),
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
                        message=failure(
                            process.returncode,
                            directory / "worker.log",
                            job.request.num_envs,
                        ),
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
            saved = last_checkpoint(job.directory)
            job = self._update(
                job.id,
                status="cancelled",
                message="Training cancelled; existing checkpoints and logs retained."
                + (f" The last checkpoint is {saved.name}." if saved else ""),
                **(
                    {
                        "checkpoint": str(saved),
                        "checkpoint_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
                    }
                    if saved
                    else {}
                ),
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
