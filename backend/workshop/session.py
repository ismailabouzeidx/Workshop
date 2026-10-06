"""One simulation owner, validated operations, and immutable published state."""

import queue
import threading
import time
from concurrent.futures import Future
from enum import Enum, auto

from pydantic import ValidationError

from .actions import ActionRejected, CancelAction, MoveJoints
from .contracts import Command, EngineFactory, Operation, PhysicsEngine, RemoveRobot, SpawnRobot
from .engine import MjlabEngine
from .execution import ActionRunner
from .robots import robot_definition
from .scene import SceneDefinition, Snapshot, drop_scene

# Separated spawn bays avoid the primitive drop test and one another.
SPAWN_BAYS = ((-1.25, 1.5, 0.55), (1.25, 1.5, 0.55), (-1.25, 3.5, 0.55), (1.25, 3.5, 0.55))


class _InternalCommand(Enum):
    TICK = auto()
    CLOSE = auto()


class SimulationSession:
    def __init__(
        self,
        device: str = "cuda:0",
        engine_factory: EngineFactory = MjlabEngine,
        *,
        scene: SceneDefinition | None = None,
    ):
        self._factory = engine_factory
        scene = scene if scene is not None else drop_scene()
        self._snapshot = Snapshot(device=device, scene=scene, entities=scene.initial_states())
        self._lock = threading.Lock()
        self._commands: queue.Queue[
            tuple[Operation | _InternalCommand, Future[Snapshot] | None]
        ] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="workshop-physics", daemon=True)
        self._closed = False
        self._thread.start()

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    @property
    def closed(self) -> bool:
        """True once the owner has finished releasing its physical world."""
        return self._closed and not self._thread.is_alive()

    def submit(self, operation: Operation | str) -> Future[Snapshot]:
        future: Future[Snapshot] = Future()
        try:
            validated = (
                type(operation).model_validate(operation.model_dump())
                if isinstance(operation, (SpawnRobot, RemoveRobot, MoveJoints, CancelAction))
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

    def _edited_scene(self, operation: SpawnRobot | RemoveRobot, running: bool) -> SceneDefinition:
        scene = self._snapshot.scene
        if running:
            raise ValueError("Pause the simulation before changing the scene.")
        if operation.scene_version != scene.version:
            raise ValueError("Scene version changed. Refresh before editing.")
        if isinstance(operation, SpawnRobot):
            occupied = {entity.position for entity in scene.entities if entity.shape == "robot"}
            bay = next((position for position in SPAWN_BAYS if position not in occupied), None)
            if bay is None:
                raise ValueError(f"This scene supports at most {len(SPAWN_BAYS)} robots.")
            entity = robot_definition(operation.asset_id, f"go2_{scene.next_robot}", bay)
            entities = (*scene.entities, entity)
        else:
            entity = next((item for item in scene.entities if item.id == operation.entity_id), None)
            if entity is None or entity.shape != "robot":
                raise ValueError("Select an existing robot to remove.")
            entities = tuple(item for item in scene.entities if item.id != entity.id)
        return scene.model_copy(
            update={
                "version": scene.version + 1,
                "entities": entities,
                "next_robot": scene.next_robot + isinstance(operation, SpawnRobot),
            }
        )

    def _run(self) -> None:
        engine: PhysicsEngine | None = None
        running = False
        faulted = False
        actions = ActionRunner()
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
                error=error,
                steps=steps,
                time=steps * dt,
                entities=engine.snapshot() if engine else self._snapshot.scene.initial_states(),
                contacts=engine.contacts() if engine else 0,
            )

        def step():
            nonlocal steps
            actions.before_step(engine, steps + 1, dt)
            engine.step()
            steps += 1
            actions.after_step(engine, steps, dt)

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
                        self._publish(action=actions.record)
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
                    if faulted and command != Command.RESET:
                        if future:
                            future.set_exception(
                                ValueError("Reset after a physics fault before continuing.")
                            )
                        continue
                    if isinstance(command, (MoveJoints, CancelAction)):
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
                        except ActionRejected as error:
                            future.set_exception(error)
                            continue
                        future.set_result(publish("running" if running else "paused"))
                        continue
                    if isinstance(command, (SpawnRobot, RemoveRobot)):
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
                        steps = 0
                        snapshot = self._publish(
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
                        running = False
                    elif command == Command.RESET:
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
                    actions.finish("failed", self._snapshot.steps, str(error))
                    if engine:
                        faulted = True
                        engine.close()
                        engine = None
                    # Preserve the last published physical state and clock on fault.
                    snapshot = self._publish(
                        status="error",
                        ready=False,
                        preparation=None,
                        error=str(error),
                        action=actions.record,
                    )
                    if future and not future.done():
                        future.set_exception(RuntimeError(snapshot.error))
        finally:
            if engine:
                engine.close()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._commands.put((_InternalCommand.CLOSE, None))
        if wait:
            self._thread.join(timeout=15)
