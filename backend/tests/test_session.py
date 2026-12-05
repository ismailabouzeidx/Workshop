import threading
import time

import pytest
from fastapi.testclient import TestClient
from workshop.app import create_app
from workshop.contracts import RemoveRobot, SpawnRobot
from workshop.scene import JointPose
from workshop.session import SimulationSession


class TestEngine:
    """Test-only physics double; production always instantiates MjlabEngine."""

    __test__ = False

    def __init__(self, scene, device, timestep):
        self.initial = scene.initial_states()
        self.entities = self.initial
        self.dynamic_ids = {entity.id for entity in scene.entities if entity.mass}
        self.dt = timestep

    def step(self):
        self.entities = tuple(
            entity.model_copy(
                update={
                    "position": (
                        entity.position[0],
                        entity.position[1],
                        entity.position[2] - self.dt,
                    ),
                    "joints": tuple(
                        joint.model_copy(update={"velocity": 0}) for joint in entity.targets
                    )
                    if entity.targets
                    else entity.joints,
                }
            )
            if entity.id in self.dynamic_ids
            else entity
            for entity in self.entities
        )

    def warmup(self):
        self.step()
        self.reset()

    def reset(self):
        self.entities = self.initial

    def set_joint_targets(self, entity_id, names, positions, velocities):
        targets = dict(zip(names, zip(positions, velocities, strict=True), strict=True))
        self.entities = tuple(
            entity.model_copy(
                update={
                    "targets": tuple(
                        JointPose(
                            name=joint.name,
                            position=targets[joint.name][0],
                            velocity=targets[joint.name][1],
                        )
                        for joint in entity.targets
                    )
                }
            )
            if entity.id == entity_id
            else entity
            for entity in self.entities
        )

    def start_joint_action(self, entity_id, joint_names):
        pass

    def snapshot(self):
        return self.entities

    def contacts(self):
        return 0

    def close(self):
        pass


@pytest.fixture
def session():
    session = SimulationSession(device="cpu", engine_factory=TestEngine)
    yield session
    session.close()


def control(session, command):
    return session.submit(command).result(timeout=5)


def test_preparation_warms_on_owner_without_advancing_or_rebuilding():
    entered, release = threading.Event(), threading.Event()
    engines = []

    class WarmEngine(TestEngine):
        def __init__(self, *args):
            super().__init__(*args)
            self.warmups = 0
            engines.append(self)

        def warmup(self):
            assert threading.current_thread().name == "workshop-physics"
            self.warmups += 1
            self.step()
            entered.set()
            assert release.wait(timeout=5)
            self.reset()

    session = SimulationSession(engine_factory=WarmEngine)
    initial = session.snapshot()
    try:
        preparing = session.submit("prepare")
        assert entered.wait(timeout=5)
        busy = session.snapshot()
        assert busy.status == "initializing" and busy.preparation == "warming"
        assert not busy.ready and busy.entities == initial.entities and busy.steps == 0
        release.set()
        ready = preparing.result(timeout=5)
        assert ready.ready and ready.status == "paused" and ready.preparation is None
        assert ready.entities == initial.entities and ready.scene == initial.scene
        assert ready.time == ready.steps == ready.episode == 0
        assert control(session, "prepare") == ready
        assert control(session, "play").status == "running"
        control(session, "prepare")  # An already prepared, running world stays running.
        assert session.snapshot().status == "running"
        control(session, "pause")
        assert len(engines) == engines[0].warmups == 1
    finally:
        release.set()
        session.close()


def test_failed_warmup_is_retryable_and_rebuild_preserves_prepared_world():
    closed = []

    class BrokenWarmup(TestEngine):
        def warmup(self):
            self.step()
            raise RuntimeError("Playback preparation failed")

        def close(self):
            closed.append(self)

    session = SimulationSession(engine_factory=BrokenWarmup)
    initial = session.snapshot()
    try:
        with pytest.raises(RuntimeError, match="Playback preparation failed"):
            control(session, "prepare")
        failed = session.snapshot()
        assert failed.status == "error" and not failed.ready and failed.preparation is None
        assert failed.entities == initial.entities and failed.time == failed.episode == 0
        assert len(closed) == 1
        session._factory = TestEngine
        assert control(session, "prepare").ready
        before = control(session, "step")
        session._factory = BrokenWarmup
        with pytest.raises(RuntimeError, match="Scene rebuild failed"):
            control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
        after = session.snapshot()
        assert after.model_copy(update={"revision": before.revision}) == before
        assert len(closed) == 2
        assert control(session, "step").steps == 2
    finally:
        session.close()


def test_pause_freezes_time_and_resume_preserves_state(session):
    control(session, "play")
    time.sleep(0.05)
    paused = control(session, "pause")
    assert paused.steps > 0
    time.sleep(0.04)
    assert session.snapshot() == paused
    resumed = control(session, "play")
    assert resumed.steps == paused.steps
    assert resumed.entities == paused.entities


def test_step_advances_exactly_once_and_reset_restores_scene(session):
    initial = session.snapshot()
    stepped = control(session, "step")
    assert stepped.steps == 1
    assert stepped.time == initial.timestep
    assert stepped.status == "paused"
    assert stepped.entities[1].position[2] < initial.entities[1].position[2]
    reset = control(session, "reset")
    assert reset.entities == initial.entities
    assert reset.time == 0


def test_stepping_running_session_is_rejected_without_destroying_it(session):
    control(session, "play")
    with pytest.raises(ValueError, match="Pause"):
        control(session, "step")
    assert session.snapshot().status == "running"


def test_direct_clients_cannot_submit_unknown_or_internal_commands(session):
    initial = session.snapshot()
    for command in ("spawn", "tick", "close"):
        with pytest.raises(ValueError, match="Unknown simulation command"):
            control(session, command)
    assert session.snapshot() == initial
    assert control(session, "step").steps == 1


def test_cancelled_queued_command_does_not_reset_physics():
    initializing = threading.Event()
    release = threading.Event()

    def factory(entities, device, timestep):
        initializing.set()
        assert release.wait(timeout=5)
        return TestEngine(entities, device, timestep)

    session = SimulationSession(engine_factory=factory)
    try:
        first = session.submit("step")
        assert initializing.wait(timeout=5)
        cancelled = session.submit("reset")
        assert cancelled.cancel()
        # The in-flight command has an owner and cannot be cancelled halfway through.
        assert not first.cancel()
        release.set()
        assert first.result(timeout=5).steps == 1
        after = control(session, "pause")
        assert after.status == "paused"
        assert after.steps == 1
        assert after.error is None
    finally:
        release.set()
        session.close()


def test_initialization_failure_is_visible_and_can_be_retried():
    def unavailable(*args):
        raise RuntimeError("CUDA unavailable")

    session = SimulationSession(engine_factory=unavailable)
    try:
        with pytest.raises(RuntimeError, match="CUDA unavailable"):
            control(session, "play")
        assert session.snapshot().status == "error"
        assert session.snapshot().error == "CUDA unavailable"
        session._factory = TestEngine
        assert control(session, "play").status == "running"
    finally:
        session.close()
    with pytest.raises(RuntimeError, match="closed"):
        control(session, "play")


def test_scene_edits_have_stable_identity_version_and_episode(session):
    initial = session.snapshot()
    spawned = control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    robot = spawned.scene.entities[-1]
    assert robot.shape == "robot" and len(robot.initial_joints) == 12
    assert spawned.scene.id == initial.scene.id
    assert spawned.scene.version == 1 and spawned.episode == 1
    assert spawned.steps == 0 and spawned.status == "paused"
    with pytest.raises(ValueError, match="version"):
        control(session, RemoveRobot(entity_id=robot.id, scene_version=0))
    control(session, "play")
    with pytest.raises(ValueError, match="Pause"):
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=1))
    control(session, "pause")
    removed = control(session, RemoveRobot(entity_id=robot.id, scene_version=1))
    assert removed.scene.entities == initial.scene.entities
    assert removed.scene.version == 2 and removed.episode == 2
    respawned = control(session, SpawnRobot(asset_id="unitree_go2", scene_version=2))
    assert respawned.scene.entities[-1].id != robot.id


def test_saved_scene_restores_initial_poses_and_robot_id_allocator(session):
    spawned = control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    removed = control(session, RemoveRobot(entity_id="go2_1", scene_version=1))
    scene = removed.scene
    restored = SimulationSession(device="cpu", engine_factory=TestEngine, scene=scene)
    try:
        assert restored.snapshot().scene == scene
        assert restored.snapshot().entities == scene.initial_states()
        assert restored.snapshot().steps == 0
        respawned = control(restored, SpawnRobot(asset_id="unitree_go2", scene_version=2))
        assert respawned.scene.entities[-1].id == "go2_2"
        assert respawned.scene.next_robot == 3
        assert spawned.scene.entities[-1].id != respawned.scene.entities[-1].id
    finally:
        restored.close()


def test_rejected_edits_and_failed_rebuild_preserve_the_old_world(session):
    before = control(session, "step")
    for operation in (
        SpawnRobot(asset_id="unknown", scene_version=0),
        RemoveRobot(entity_id="cube", scene_version=0),
        SpawnRobot(asset_id="unitree_go2", scene_version=99),
    ):
        with pytest.raises(ValueError):
            control(session, operation)
        assert session.snapshot() == before

    def unavailable(*args):
        raise RuntimeError("GPU allocation failed")

    session._factory = unavailable
    with pytest.raises(RuntimeError, match="Scene rebuild failed"):
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    after = session.snapshot()
    assert after.scene == before.scene and after.entities == before.entities
    assert after.steps == before.steps and after.time == before.time
    assert after.status == "paused" and after.error is None
    assert control(session, "step").steps == 2  # The original engine survived.


def test_robot_capacity_is_bounded_and_removal_releases_a_bay(session):
    for version in range(4):
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=version))
    before = session.snapshot()
    with pytest.raises(ValueError, match="at most 4"):
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=4))
    assert session.snapshot() == before
    first_robot = before.scene.entities[3]
    control(session, RemoveRobot(entity_id=first_robot.id, scene_version=4))
    after = control(session, SpawnRobot(asset_id="unitree_go2", scene_version=5))
    assert after.scene.entities[-1].position == first_robot.position


def test_runtime_fault_preserves_evidence_and_requires_reset():
    class FaultEngine(TestEngine):
        def step(self):
            if self.entities != self.initial:
                raise RuntimeError("Physical state became invalid")
            super().step()

    session = SimulationSession(engine_factory=FaultEngine)
    try:
        before = control(session, "step")
        with pytest.raises(RuntimeError, match="Physical state"):
            control(session, "step")
        failed = session.snapshot()
        assert failed.status == "error" and failed.steps == before.steps
        assert failed.time == before.time and failed.entities == before.entities
        with pytest.raises(ValueError, match="Reset after"):
            control(session, "play")
        assert session.snapshot() == failed
        reset = control(session, "reset")
        assert reset.steps == 0 and reset.episode == 1
        assert reset.entities == reset.scene.initial_states()
        assert control(session, "step").steps == 1
    finally:
        session.close()


def test_http_controls_and_websocket_share_authoritative_state():
    def factory(device):
        return SimulationSession(device=device, engine_factory=TestEngine)

    with TestClient(create_app(factory)) as client:
        assert client.get("/api/simulation").json()["status"] == "paused"
        assert client.post("/api/simulation/control", json={"command": "spawn"}).status_code == 422
        assert (
            client.post(
                "/api/simulation/control",
                json={"command": "step", "force": True},
            ).status_code
            == 422
        )
        with client.websocket_connect("/api/simulation/stream") as websocket:
            assert websocket.receive_json()["steps"] == 0
            response = client.post("/api/simulation/control", json={"command": "step"})
            assert response.status_code == 200
            while True:
                frame = websocket.receive_json()
                if frame.get("steps") == 1:
                    break
            assert frame == response.json()


def test_http_robot_operations_use_the_same_validated_scene_boundary():
    def factory(device):
        return SimulationSession(device=device, engine_factory=TestEngine)

    with TestClient(create_app(factory)) as client:
        assert client.get("/api/robots").json()[0]["id"] == "unitree_go2"
        payload = {"asset_id": "unitree_go2", "scene_version": 0}
        assert client.post("/api/scene/spawn", json={**payload, "force": True}).status_code == 422
        response = client.post("/api/scene/spawn", json=payload)
        assert response.status_code == 200
        assert response.json() == client.get("/api/simulation").json()
        entity_id = response.json()["scene"]["entities"][-1]["id"]
        assert client.post("/api/scene/spawn", json=payload).status_code == 400
        removed = client.post(
            "/api/scene/remove", json={"entity_id": entity_id, "scene_version": 1}
        )
        assert removed.status_code == 200
        assert len(removed.json()["scene"]["entities"]) == 3


def test_cancel_only_the_requested_go2_walk_and_preserve_playback():
    from uuid import uuid4

    from workshop.walking import StopWalk, WalkGo2, WalkStatus

    class Walker:
        def __init__(self, request, step):
            self.status = WalkStatus(
                entity_id=request.entity_id, start_step=step, start_xy=(0, 0), xy=(0, 0), yaw=0
            )

        def update(self, elapsed):
            self.status = self.status.model_copy(update={"elapsed": elapsed})

        def stop(self, state, reason):
            self.status = self.status.model_copy(update={"status": state, "message": reason})

    class WalkingEngine(TestEngine):
        def start_walk(self, request, step):
            return Walker(request, step)

    session = SimulationSession(engine_factory=WalkingEngine)
    try:
        initial = control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
        robot = next(e for e in initial.scene.entities if e.asset_id == "unitree_go2")
        command = WalkGo2(
            scene_id=initial.scene.id,
            scene_version=initial.scene.version,
            episode=initial.episode,
            entity_id=robot.id,
            motion={"kind": "velocity", "forward_m_s": 0.5, "seconds": 10},
        )
        started = control(session, command)
        assert started.status == "running" and started.walk.status == "walking"
        assert control(session, StopWalk(walk_id=uuid4())).status == "running"
        paused = control(session, "pause")
        assert paused.status == "paused" and paused.walk.status == "interrupted"
        following = control(session, command)
        assert following.walk.id != started.walk.id
        assert control(session, StopWalk(walk_id=started.walk.id)).status == "running"
        assert control(session, StopWalk(walk_id=following.walk.id)).status == "paused"
        reset = control(session, "reset")
        assert reset.walk is None
        with pytest.raises(ValueError, match="episode changed"):
            control(session, command)
    finally:
        session.close()
