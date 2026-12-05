"""One simulation owner, validated operations, and immutable published state."""

import gc
import queue
import threading
import time
from concurrent.futures import Future
from enum import Enum, auto
from functools import partial

from pydantic import ValidationError

from .actions import ActionRejected, CancelAction, MoveJoints
from .collection.models import CollectionReport, ExportDataset, StartRecording, StopRecording
from .collection.recorder import Recorder
from .contracts import (
    COLLECTION_COMMANDS,
    SCENE_EDITS,
    AddCamera,
    AddObject,
    CameraFrame,
    CaptureCamera,
    Command,
    ComposeWorld,
    CreateEnvironment,
    EngineFactory,
    LoadEnvironment,
    Operation,
    PhysicsEngine,
    RemoveCamera,
    RemoveObject,
    RemoveRobot,
    SceneEdit,
    SpawnRobot,
    UpdateObject,
)
from .engine import MjlabEngine
from .execution import ActionRunner
from .locations import data_root
from .robots import check_camera_mount, robot_asset, robot_definition
from .scene import COPY, EntityDefinition, SceneDefinition, Snapshot, TerrainDefinition, drop_scene
from .walking import StopWalk, WalkGo2

# Separated spawn bays avoid the primitive drop test and one another.
SPAWN_BAYS = ((-1.25, 1.5, 0.55), (1.25, 1.5, 0.55), (-1.25, 3.5, 0.55), (1.25, 3.5, 0.55))


class _InternalCommand(Enum):
    TICK = auto()
    CLOSE = auto()


class SimulationSession:
    def __init__(
        self,
        device: str = "cuda:0",
        engine_factory: EngineFactory | None = None,
        *,
        scene: SceneDefinition | None = None,
        assets=None,
        dataset_root=None,
    ):
        # The project's asset store reaches the real engine so robot cameras
        # see stored textures. Injected engine factories keep their signature.
        self.assets = assets
        storage = assets.root.parent / ".workshop" if assets is not None else data_root()
        self._recorder = Recorder(dataset_root or storage / "datasets")
        # A project's movements are logged beside its run records.
        self._action_log = storage / "actions.jsonl" if assets is not None else None
        self._factory = engine_factory or partial(MjlabEngine, assets=assets)
        scene = scene if scene is not None else drop_scene()
        self._snapshot = Snapshot(device=device, scene=scene, entities=scene.initial_states())
        self._lock = threading.Lock()
        self._commands: queue.Queue[
            tuple[Operation | _InternalCommand, Future[Snapshot] | None]
        ] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="workshop-physics", daemon=True)
        self._closed = False
        self._thread.start()

    @property
    def dataset_root(self):
        return self._recorder.root

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    @property
    def closed(self) -> bool:
        """True once the owner has finished releasing its physical world."""
        return self._closed and not self._thread.is_alive()

    def submit(
        self, operation: Operation | str
    ) -> Future[Snapshot | CameraFrame | CollectionReport]:
        future: Future[Snapshot | CameraFrame | CollectionReport] = Future()
        try:
            validated = (
                type(operation).model_validate(operation.model_dump())
                if isinstance(
                    operation,
                    (
                        *SCENE_EDITS,
                        *COLLECTION_COMMANDS,
                        CaptureCamera,
                        WalkGo2,
                        StopWalk,
                        MoveJoints,
                        CancelAction,
                    ),
                )
                else Command(operation)
            )
        except ValidationError as error:
            future.set_exception(ValueError(error.errors()[0]["msg"]))
            return future
        except (ValueError, TypeError):
            future.set_exception(ValueError(f"Unknown simulation command: {operation}"))
            return future
        with self._lock:
            if self._closed:
                future.set_exception(RuntimeError("Simulation session is closed."))
            else:
                self._commands.put((validated, future))
        return future

    def _publish(self, **changes) -> Snapshot:
        with self._lock:
            self._snapshot = self._snapshot.model_copy(
                update={**changes, "revision": self._snapshot.revision + 1}
            )
            return self._snapshot

    def _edited_scene(self, operation: SceneEdit, running: bool) -> SceneDefinition:
        scene = self._snapshot.scene
        if running:
            raise ValueError("Pause the simulation before changing the scene.")
        if operation.scene_version != scene.version:
            raise ValueError(
                f"Scene version changed: the current scene_version is {scene.version}, "
                f"not {operation.scene_version}. Use {scene.version} for this edit."
            )
        if isinstance(operation, CreateEnvironment) and operation.terrain == scene.terrain:
            # A no-op rebuild would still reset every object to its saved pose.
            raise ValueError("The scene already uses this terrain; nothing to change.")
        if isinstance(operation, SpawnRobot):
            asset = robot_asset(operation.asset_id)
            occupied = {entity.position[:2] for entity in scene.entities if entity.shape == "robot"}
            edge = scene.terrain.size / 2 + 0.6
            bays = (
                scene.source_environment.spawn_points
                if scene.source_environment
                else tuple((-edge, y, 0.55) for y in (0, 1.5, -1.5, 3))
                if scene.terrain.kind == "stairs"
                # The first robot in the middle of the hurdle rings, others outside them.
                else ((0.0, 0.0, 0.55), *((-edge, y, 0.55) for y in (0, 1.5, -1.5)))
                if scene.terrain.kind == "hurdles"
                else SPAWN_BAYS
            )
            bay = operation.position or next((p for p in bays if p[:2] not in occupied), None)
            if bay is None:
                raise ValueError(f"This scene supports at most {len(SPAWN_BAYS)} robots.")
            if sum(e.shape == "robot" for e in scene.entities) >= 4:
                raise ValueError("This scene supports at most four robots.")
            if operation.position is None:
                bay = (*bay[:2], bay[2] + asset.spawn_height - 0.55)
            prefix = (
                operation.asset_id.removeprefix("unitree_")
                if operation.asset_id in ("unitree_go1", "unitree_go2")
                else "robot"
            )
            entity = robot_definition(operation.asset_id, f"{prefix}_{scene.next_robot}", bay)
            entities = (*scene.entities, entity)
        elif isinstance(operation, LoadEnvironment):
            robots = [e for e in scene.entities if e.shape == "robot"]
            if len(robots) > len(operation.source.spawn_points):
                raise ValueError("The environment needs a validated spawn point for each robot.")
            entities = (
                *(e for e in scene.entities if e.shape == "plane"),
                *operation.entities,
                *(
                    e.model_copy(
                        update={
                            "position": (
                                *operation.source.spawn_points[i][:2],
                                operation.source.spawn_points[i][2]
                                + robot_asset(e.asset_id).spawn_height
                                - 0.55,
                            ),
                            "quaternion": robot_asset(e.asset_id).home_quaternion,
                        }
                    )
                    for i, e in enumerate(robots)
                ),
            )
        elif isinstance(operation, RemoveObject) and COPY in operation.entity_id:
            entities = edited_copies(scene.entities, operation.entity_id)
        elif isinstance(operation, (RemoveRobot, RemoveObject)):
            entity = next((item for item in scene.entities if item.id == operation.entity_id), None)
            if (
                entity is None
                or entity.shape == "plane"
                or (isinstance(operation, RemoveRobot) and entity.shape != "robot")
            ):
                raise ValueError("Select an existing object or robot; ground cannot be removed.")
            entities = tuple(item for item in scene.entities if item.id != entity.id)
        elif isinstance(operation, AddObject):
            existing = [e.id for e in scene.entities]
            if operation.id in existing:
                raise ValueError(
                    f"Entity ID '{operation.id}' already exists. Choose an unused ID; "
                    f"existing IDs: {', '.join(existing)}."
                )
            entity = EntityDefinition.model_validate(
                {
                    **operation.model_dump(exclude={"scene_version"}),
                    "name": operation.id,
                    "label": operation.label or {"sphere": "ball"}.get(operation.shape, "box"),
                }
            )
            entities = (*scene.entities, entity)
        elif isinstance(operation, ComposeWorld):
            entities = composed(scene.entities, operation)
        elif isinstance(operation, UpdateObject) and COPY in operation.entity_id:
            entities = edited_copies(
                scene.entities, operation.entity_id, operation.position, operation.quaternion
            )
        elif isinstance(operation, UpdateObject):
            entity = next((e for e in scene.entities if e.id == operation.entity_id), None)
            if entity is None or entity.shape == "plane":
                raise ValueError("Select an existing object or robot to reposition.")
            entities = tuple(
                e.model_copy(
                    update={"position": operation.position, "quaternion": operation.quaternion}
                )
                if e.id == entity.id
                else e
                for e in scene.entities
            )
        else:
            entities = scene.entities
        if isinstance(operation, CreateEnvironment) and operation.terrain.kind == "stairs":
            robot_ids = [e.id for e in entities if e.shape == "robot"]
            entities = tuple(
                e.model_copy(
                    update={
                        "position": (
                            -operation.terrain.size / 2 - 0.6,
                            1.5 * robot_ids.index(e.id) - 0.75 * (len(robot_ids) - 1),
                            robot_asset(e.asset_id).spawn_height,
                        )
                    }
                )
                if e.shape == "robot"
                else e
                for e in entities
            )
        cameras = tuple(
            c for c in scene.cameras if c.entity_id in {e.id for e in entities} or not c.entity_id
        )
        if isinstance(operation, AddCamera):
            camera = operation.camera
            mount = next((e for e in entities if e.id == camera.entity_id and e.asset_id), None)
            if mount is not None and camera.body in robot_asset(mount.asset_id).body_names:
                check_camera_mount(mount, camera)
            cameras = (*cameras, camera)
        if isinstance(operation, RemoveCamera):
            if not any(c.id == operation.camera_id for c in cameras):
                raise ValueError("Unknown scene camera.")
            cameras = tuple(c for c in cameras if c.id != operation.camera_id)
        candidate = scene.model_copy(
            update={
                "version": scene.version + 1,
                "entities": entities,
                "next_robot": scene.next_robot + isinstance(operation, SpawnRobot),
                "cameras": cameras,
                "terrain": operation.terrain
                if isinstance(operation, CreateEnvironment)
                else scene.terrain,
                "source_environment": operation.source
                if isinstance(operation, LoadEnvironment)
                else scene.source_environment,
                "look": operation.look
                if isinstance(operation, ComposeWorld) and operation.look is not None
                else scene.look,
            }
        )
        if isinstance(operation, LoadEnvironment):
            candidate = candidate.model_copy(update={"terrain": TerrainDefinition()})
        from .projects import ProjectDocument

        return ProjectDocument.supported_scene(
            SceneDefinition.model_validate(candidate.model_dump())
        )

    def _run(self) -> None:
        engine: PhysicsEngine | None = None
        running = False
        faulted = False
        actions = ActionRunner(log=self._action_log)
        walker = None
        walk_status = None
        steps = 0
        dt = self._snapshot.timestep
        deadline = time.monotonic()
        next_frame = deadline

        def publish(status="paused", error=None):
            return self._publish(
                status=status,
                ready=engine is not None,
                preparation=None,
                action=actions.record,
                walk=walker.status if walker else walk_status,
                error=error,
                steps=steps,
                time=steps * dt,
                entities=engine.snapshot() if engine else self._snapshot.scene.initial_states(),
                contacts=engine.contacts() if engine else 0,
                recording_dataset=recorder.request.dataset if recorder.writer else None,
            )

        recorder = self._recorder

        def end_walk(reason=None):
            nonlocal walker, walk_status, running
            if walker is not None:
                if reason:
                    walker.stop("interrupted", reason)
                walk_status = walker.status
                walker = None
                running = False

        def step():
            nonlocal steps
            if walker is not None:
                walker.update((steps - walker.status.start_step) * dt)
                if walker.status.status != "walking":
                    end_walk()
                    publish()
                    return
            actions.before_step(engine, steps + 1, dt)
            robot = recorder.request.robot_id if recorder.writer else None
            image = state = None
            if robot:
                try:
                    if recorder.sample_due(steps):
                        image = recorder.image(engine)
                    state = engine.recording_state(robot)
                except Exception as error:
                    recorder.interrupt(str(error), steps)
                    robot = None
            # Control references above belong to the following physical integration.
            controls = engine.step(record_controls=robot) if robot else engine.step()
            steps += 1
            actions.after_step(engine, steps, dt)
            if recorder.writer and (robot or recorder.sample_due(steps)):
                try:
                    at = steps - 1 if robot else steps
                    row = {"step": at, "time": at * dt}
                    if robot:
                        next_state = engine.recording_state(robot)
                        row.update(
                            **state,
                            controls=controls,
                            next_position=next_state["position"],
                            next_velocity=next_state["velocity"],
                            contacts_after=engine.contacts(),
                        )
                        action = actions.record
                        if (
                            action
                            and action.request.entity_id == robot
                            and (action.finished_step is None or action.finished_step >= at)
                        ):
                            recorder.execution(action)
                            row.update(execution_id=str(action.id), execution_status=action.status)
                    else:
                        image = recorder.image(engine)
                    recorder.writer.put(row, image)
                except Exception as error:
                    recorder.interrupt(str(error), steps)

        def build(scene):
            self._publish(status="initializing", ready=False, preparation="building", error=None)
            replacement = self._factory(scene, self._snapshot.device, dt)
            try:
                if self._closed:
                    raise RuntimeError("Simulation session is closed.")
                self._publish(preparation="warming")
                replacement.warmup()
                # Validate the restored starting state before installing a world.
                states, contacts = replacement.snapshot(), replacement.contacts()
                return replacement, states, contacts
            except Exception:
                replacement.close()
                raise

        try:
            while True:
                future = None
                try:
                    timeout = max(0, deadline - time.monotonic()) if running else None
                    try:
                        command, future = self._commands.get(timeout=timeout)
                    except queue.Empty:
                        command = _InternalCommand.TICK
                    if command == _InternalCommand.CLOSE:
                        actions.finish("cancelled", steps, "Simulation closed.")
                        end_walk("Simulation closed.")
                        self._publish(action=actions.record, walk=walk_status)
                        break
                    if future is not None and not future.set_running_or_notify_cancel():
                        continue
                    # Invalid requests never enter the engine-failure path.
                    if command == Command.STEP and running:
                        future.set_exception(ValueError("Pause the simulation before stepping."))
                        continue
                    if command == Command.PREPARE and engine is not None:
                        # Preparation never resets, pauses or advances an existing world.
                        future.set_result(self._snapshot)
                        continue
                    if isinstance(command, COLLECTION_COMMANDS):
                        try:
                            if recorder.writer and recorder.writer.failure:
                                recorder.interrupt(recorder.writer.failure, steps)
                            if isinstance(command, StartRecording):
                                recorder.start(command, self._snapshot, engine, steps)
                            elif isinstance(command, StopRecording):
                                if (
                                    not recorder.writer
                                    or recorder.writer.id != command.recording_id
                                ):
                                    raise ValueError("That recording is no longer active.")
                                recorder.stop(command.outcome, steps)
                            elif isinstance(command, ExportDataset):
                                recorder.start_export(command)
                            result = recorder.report()
                        except Exception as error:
                            future.set_exception(error)
                        finally:
                            dataset = recorder.request.dataset if recorder.writer else None
                            if self._snapshot.recording_dataset != dataset:
                                self._publish(recording_dataset=dataset)
                        if not future.done():
                            future.set_result(result)
                        continue
                    if recorder.writer and (
                        command == Command.RESET or isinstance(command, SCENE_EDITS)
                    ):
                        future.set_exception(
                            ValueError("Finish recording before resetting or editing the scene.")
                        )
                        continue
                    if faulted and command != Command.RESET:
                        if future:
                            future.set_exception(
                                ValueError("Reset after a physics fault before continuing.")
                            )
                        continue
                    if isinstance(command, StopWalk):
                        if walker is not None and walker.status.id == command.walk_id:
                            end_walk("Walk cancelled.")
                            publish()
                        future.set_result(self._snapshot)
                        continue
                    if isinstance(command, WalkGo2):
                        try:
                            scene = self._snapshot.scene
                            if (command.scene_id, command.scene_version, command.episode) != (
                                scene.id,
                                scene.version,
                                self._snapshot.episode,
                            ):
                                raise ValueError(
                                    "Scene or episode changed. Observe before walking."
                                )
                            robot = next(
                                (e for e in scene.entities if e.id == command.entity_id), None
                            )
                            if (
                                not robot
                                or robot.asset_id != "unitree_go2"
                                or robot.controller != "home_hold"
                            ):
                                raise ValueError(
                                    "Select the Unitree Go2 for the default walking policy."
                                )
                            if engine is None or running or actions.active:
                                raise ValueError("Walking requires a prepared, paused, idle scene.")
                            walker = engine.start_walk(command, steps)
                            running = True
                            deadline = time.monotonic() + dt
                            future.set_result(publish("running"))
                        except Exception as error:
                            future.set_exception(error)
                        continue
                    if isinstance(command, (MoveJoints, CancelAction)):
                        if walker is not None:
                            future.set_exception(
                                ValueError("Pause walking before commanding the joints.")
                            )
                            continue
                        try:
                            if engine is None:
                                raise ActionRejected(
                                    "Prepare the simulation before commanding a robot."
                                )
                            if isinstance(command, MoveJoints):
                                actions.start(command, self._snapshot, engine.snapshot(), steps)
                                engine.start_joint_action(
                                    command.entity_id,
                                    tuple(target.name for target in command.targets),
                                )
                            else:
                                actions.cancel(command, engine, steps, dt)
                            recorder.execution(actions.record)
                        except ActionRejected as error:
                            future.set_exception(error)
                            continue
                        future.set_result(publish("running" if running else "paused"))
                        continue
                    if isinstance(command, CaptureCamera):
                        try:
                            if not engine or running or actions.active:
                                raise ValueError(
                                    "Prepare and pause the world before camera capture."
                                )
                            if command.scene_version != self._snapshot.scene.version:
                                raise ValueError(
                                    "Scene version changed: the current scene_version is "
                                    f"{self._snapshot.scene.version}. Use it for this capture."
                                )
                            frame = CameraFrame(
                                **engine.capture_camera(command.camera_id),
                                scene_id=self._snapshot.scene.id,
                                scene_version=self._snapshot.scene.version,
                                episode=self._snapshot.episode,
                                step=steps,
                                time=steps * dt,
                            )
                            future.set_result(frame)
                        except Exception as error:
                            future.set_exception(error)
                        continue
                    if isinstance(command, SCENE_EDITS):
                        try:
                            if actions.active:
                                raise ValueError("Cancel robot movement before changing the scene.")
                            candidate = self._edited_scene(command, running)
                        except ValueError as error:
                            future.set_exception(error)
                            continue
                        previous = self._snapshot
                        try:
                            replacement, states, contacts = build(candidate)
                        except Exception as error:
                            # Keep the old engine, scene, clock and evidence intact.
                            self._publish(
                                status=previous.status,
                                ready=previous.ready,
                                preparation=previous.preparation,
                                error=previous.error,
                            )
                            future.set_exception(RuntimeError(f"Scene rebuild failed: {error}"))
                            continue
                        old_engine, engine = engine, replacement
                        if old_engine:
                            old_engine.close()
                            # The old world sits in reference cycles (mjlab's configs hold
                            # callbacks); collected now, an edit's memory is reused at once.
                            del old_engine
                            gc.collect()
                        steps = 0
                        walk_status = None
                        snapshot = self._publish(
                            walk=None,
                            scene=candidate,
                            entities=states,
                            contacts=contacts,
                            status="paused",
                            ready=True,
                            preparation=None,
                            error=None,
                            steps=0,
                            time=0,
                            episode=previous.episode + 1,
                        )
                        future.set_result(snapshot)
                        continue
                    if command in (Command.PREPARE, Command.PLAY, Command.STEP) and engine is None:
                        engine, _, _ = build(self._snapshot.scene)
                    if command == Command.PLAY:
                        running = True
                        deadline = time.monotonic() + dt
                    elif command == Command.PAUSE:
                        end_walk("Playback paused.")
                        running = False
                    elif command == Command.RESET:
                        end_walk("Simulation reset.")
                        walk_status = None
                        running = False
                        actions.finish("cancelled", steps, "Simulation reset.")
                        steps = 0
                        if engine:
                            engine.reset()
                        faulted = False
                        self._publish(episode=self._snapshot.episode + 1)
                    elif command == Command.STEP:
                        step()
                    elif command == _InternalCommand.TICK:
                        step()
                        deadline += dt
                        if time.monotonic() - deadline > 8 * dt:
                            deadline = time.monotonic() + dt
                    now = time.monotonic()
                    if future or now >= next_frame:
                        snapshot = publish("running" if running else "paused")
                        next_frame = now + 1 / 30
                        if future:
                            future.set_result(snapshot)
                except Exception as error:
                    running = False
                    if walker is not None:
                        walk_status = walker.status.model_copy(
                            update={"status": "failed", "message": str(error)}
                        )
                        walker = None
                    recorder.interrupt(str(error), steps)
                    actions.finish("failed", self._snapshot.steps, str(error))
                    if engine:
                        faulted = True
                        engine.close()
                        engine = None
                    # Preserve the last published physical state and clock on fault.
                    snapshot = self._publish(
                        status="error",
                        recording_dataset=None,
                        walk=walk_status,
                        ready=False,
                        preparation=None,
                        error=str(error),
                        action=actions.record,
                    )
                    if future and not future.done():
                        future.set_exception(RuntimeError(snapshot.error))
        finally:
            recorder.interrupt("Simulation closed.", steps)
            if engine:
                engine.close()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._commands.put((_InternalCommand.CLOSE, None))
        if wait:
            self._thread.join(timeout=15)


def edited_copies(entities, object_id, position=None, quaternion=None):
    """The entities with one copy of a group moved to a world pose (turned about z only),
    or removed without `position`; numbers stay, and a group losing its last copy goes."""
    import math

    from .scene import CopyPose, group_of, rotated

    group = next((e for e in entities if e.id == group_of(object_id)), None)
    number = object_id.split(COPY, 1)[1]
    copy = next((c for c in group.copies if str(c.number) == number), None) if group else None
    if copy is None:
        raise ValueError(f"There is no object {object_id}.")
    copies = [c for c in group.copies if c is not copy]
    if position is not None:
        w, x, y, z = group.quaternion
        inverse = (w, -x, -y, -z)
        offset = rotated(inverse, tuple(p - a for p, a in zip(position, group.position)))
        # The copy's own turn relative to the group's, as a yaw.
        qw, qx, qy, qz = quaternion
        rw = w * qw + x * qx + y * qy + z * qz
        rz = w * qz - x * qy + y * qx - z * qw
        yaw = math.degrees(2 * math.atan2(rz, rw))
        copies.append(CopyPose(number=copy.number, position=offset, yaw=yaw))
        copies.sort(key=lambda c: c.number)
    if not copies:
        return tuple(e for e in entities if e.id != group.id)
    kept = group.model_copy(update={"copies": tuple(copies)})
    return tuple(kept if e is group else e for e in entities)


def composed(entities, operation: ComposeWorld):
    """The scene's entities after a world tool's edit: removals, replacements in place and
    additions, with robots and the ground left to their own tools."""
    existing = {e.id: e for e in entities}
    for entity_id in operation.remove:
        entity = existing.get(entity_id)
        if entity is None:
            raise ValueError(f"There is no entity '{entity_id}' to remove.")
        if entity.shape in ("robot", "plane"):
            raise ValueError(f"'{entity_id}' is a {entity.shape}; remove it with its own tool.")
    replaced = {e.id: e for e in operation.replace}
    for entity_id, entity in replaced.items():
        old = existing.get(entity_id)
        if old is None:
            raise ValueError(f"There is no entity '{entity_id}' to change.")
        if old.shape != entity.shape or entity.shape == "robot":
            raise ValueError(f"'{entity_id}' keeps its kind; a robot is changed by its own tools.")
    taken = set(existing) - set(operation.remove)
    for entity in operation.add:
        if entity.id in taken:
            raise ValueError(
                f"Entity ID '{entity.id}' already exists. Choose an unused ID; existing IDs: "
                f"{', '.join(sorted(taken))}."
            )
        if entity.shape in ("robot", "plane"):
            raise ValueError("World tools add objects and structures, not robots or ground.")
        taken.add(entity.id)
    kept = tuple(replaced.get(e.id, e) for e in entities if e.id not in set(operation.remove))
    return (*kept, *operation.add)
