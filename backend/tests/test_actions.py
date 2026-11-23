"""Joint action boundaries, library adapters, and execution evidence."""

import os
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_session import TestEngine, control
from workshop.actions import CancelAction, JointTarget, MoveJoints
from workshop.app import create_app
from workshop.contracts import RemoveRobot, SpawnRobot
from workshop.session import SimulationSession


def request(snapshot, position=0.08, **kwargs):
    return MoveJoints(
        entity_id="go2_1",
        scene_id=snapshot.scene.id,
        scene_version=snapshot.scene.version,
        episode=snapshot.episode,
        targets=(JointTarget(name="FR_hip_joint", position=position),),
        **kwargs,
    )


@pytest.fixture
def robot_session():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


def test_joint_action_follows_physics_clock_and_requires_measured_completion(robot_session):
    before = robot_session.snapshot()
    queued = control(robot_session, request(before))
    assert queued.action.status == "queued" and queued.status == "paused"
    assert queued.steps == before.steps and queued.entities == before.entities
    assert queued.action.started_step == before.steps
    time.sleep(0.03)
    assert robot_session.snapshot() == queued
    running = control(robot_session, "step")
    assert running.action.status == "running" and running.action.id == queued.action.id
    while robot_session.snapshot().action.active:
        assert robot_session.snapshot().steps < 500
        control(robot_session, "step")
    completed = robot_session.snapshot()
    assert completed.action.status == "succeeded"
    assert completed.action.finished_step == completed.steps
    assert completed.scene == before.scene and completed.episode == before.episode
    actual = next(joint for joint in completed.entities[-1].joints if joint.name == "FR_hip_joint")
    assert actual.position == pytest.approx(0.08)
    reset = control(robot_session, "reset")
    assert reset.steps == 0 and reset.entities == reset.scene.initial_states()
    with pytest.raises(ValueError, match="episode"):
        control(robot_session, request(before))


def test_invalid_and_conflicting_actions_preserve_the_world(robot_session):
    before = robot_session.snapshot()
    for invalid in (
        request(before, position=100),
        request(before).model_copy(update={"scene_version": 0}),
        request(before).model_copy(update={"scene_id": uuid4()}),
        request(before).model_copy(update={"episode": 0}),
        request(before).model_copy(update={"expected_step": before.steps + 1}),
        request(before).model_copy(update={"entity_id": "cube"}),
        request(before).model_copy(update={"targets": (JointTarget(name="root", position=0),)}),
        request(before, position=0.5, minimum_duration=0.1, timeout=0.5),
        request(before).model_copy(update={"timeout": float("nan")}),
    ):
        with pytest.raises(ValueError):
            control(robot_session, invalid)
        assert robot_session.snapshot() == before
    queued = control(robot_session, request(before))
    for invalid in (
        request(before),
        CancelAction(action_id=uuid4()),
        RemoveRobot(entity_id="go2_1", scene_version=1),
    ):
        with pytest.raises(ValueError):
            control(robot_session, invalid)
        assert robot_session.snapshot() == queued
    for _ in range(40):
        control(robot_session, "step")
    active = robot_session.snapshot()
    cancelled = control(robot_session, CancelAction(action_id=queued.action.id))
    assert cancelled.action.status == "cancelled" and cancelled.steps == active.steps
    held = cancelled.entities[-1].targets
    assert all(joint.velocity == 0 for joint in held)
    for _ in range(10):
        control(robot_session, "step")
    assert robot_session.snapshot().entities[-1].targets == held


def test_action_timeout_reports_failure_without_faulting_physics():
    class StuckEngine(TestEngine):
        def step(self):
            super().step()
            self.entities = tuple(
                entity.model_copy(update={"joints": initial.joints})
                for entity, initial in zip(self.entities, self.initial, strict=True)
            )

    session = SimulationSession(engine_factory=StuckEngine)
    try:
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
        queued = control(session, request(session.snapshot(), minimum_duration=0.5, timeout=1.5))
        for _ in range(360):
            control(session, "step")
        failed = session.snapshot()
        assert failed.action.id == queued.action.id and failed.action.status == "failed"
        assert failed.action.finished_step == 360 and "timeout" in failed.action.message
        assert failed.ready and failed.error is None and failed.status == "paused"
        assert control(session, "step").steps == 361
    finally:
        session.close()


def test_reset_and_owner_shutdown_cancel_active_movements(robot_session):
    queued = control(robot_session, request(robot_session.snapshot()))
    reset = control(robot_session, "reset")
    assert reset.action.id == queued.action.id and reset.action.status == "cancelled"
    assert reset.entities == reset.scene.initial_states()
    queued = control(robot_session, request(reset))
    robot_session.close()
    assert robot_session.snapshot().action.id == queued.action.id
    assert robot_session.snapshot().action.status == "cancelled"


def test_physics_fault_marks_action_failed_and_preserves_last_observation():
    class FaultEngine(TestEngine):
        def step(self):
            if self.entities != self.initial:
                raise RuntimeError("Physics fault during movement")
            super().step()

    session = SimulationSession(engine_factory=FaultEngine)
    try:
        control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
        queued = control(session, request(session.snapshot()))
        with pytest.raises(RuntimeError, match="Physics fault"):
            control(session, "step")
        failed = session.snapshot()
        assert failed.action.status == "failed" and failed.action.id == queued.action.id
        assert failed.steps == queued.steps and failed.entities == queued.entities
        assert failed.status == "error" and not failed.ready
        reset = control(session, "reset")
        assert reset.entities == reset.scene.initial_states() and reset.error is None
    finally:
        session.close()


def test_action_http_and_stream_use_the_same_execution_record():
    with TestClient(
        create_app(lambda device: SimulationSession(device=device, engine_factory=TestEngine))
    ) as client:
        spawned = client.post(
            "/api/scene/spawn", json={"asset_id": "unitree_go2", "scene_version": 0}
        ).json()
        payload = {
            "entity_id": "go2_1",
            "scene_id": spawned["scene"]["id"],
            "scene_version": 1,
            "episode": spawned["episode"],
            "targets": [{"name": "FR_hip_joint", "position": 0.08}],
        }
        assert (
            client.post("/api/actions/joints", json={**payload, "force": True}).status_code == 422
        )
        with client.websocket_connect("/api/simulation/stream") as websocket:
            queued = client.post("/api/actions/joints", json=payload)
            assert queued.status_code == 200 and queued.json()["action"]["status"] == "queued"
            while True:
                frame = websocket.receive_json()
                if frame.get("action"):
                    break
            assert frame == queued.json()
            action_id = frame["action"]["id"]
            cancelled = client.post("/api/actions/cancel", json={"action_id": action_id})
            assert cancelled.json()["action"]["status"] == "cancelled"
            assert client.get("/api/simulation").json() == cancelled.json()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Real mjlab required")
def test_library_joint_action_moves_real_go2_and_preserves_limits():
    import numpy as np

    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))

    def wait_for(predicate):
        deadline = time.monotonic() + 60
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.005)

    try:
        session.submit(SpawnRobot(asset_id="unitree_go2", scene_version=0)).result(timeout=120)
        session.submit("play").result(timeout=5)
        wait_for(lambda: session.snapshot().steps >= 480)
        before = session.submit("pause").result(timeout=5)
        queued = session.submit(request(before)).result(timeout=5)
        assert queued.action.status == "queued" and queued.time == before.time
        session.submit("play").result(timeout=5)
        wait_for(lambda: not session.snapshot().action.active)
        completed = session.submit("pause").result(timeout=5)
        assert completed.action.status == "succeeded", completed.action.message
        actual = next(j for j in completed.entities[-1].joints if j.name == "FR_hip_joint")
        original = next(j for j in before.entities[-1].joints if j.name == actual.name)
        assert actual.position > original.position + 0.04
        assert actual.position == pytest.approx(0.08, abs=0.03) and abs(actual.velocity) <= 0.1
        assert completed.contacts >= 4 and completed.scene == before.scene
        reset = session.submit("reset").result(timeout=5)
        np.testing.assert_allclose(
            [joint.position for joint in reset.entities[-1].joints],
            [joint.position for joint in reset.scene.entities[-1].initial_joints],
            atol=1e-6,
        )
        # Reset also restores the library gains, so the same physical movement
        # must succeed again in the new episode with a fresh execution ID.
        session.submit("play").result(timeout=5)
        wait_for(lambda: session.snapshot().steps >= 480)
        restarted = session.submit("pause").result(timeout=5)
        repeated = session.submit(request(restarted)).result(timeout=5)
        assert repeated.action.id != queued.action.id
        session.submit("play").result(timeout=5)
        wait_for(lambda: not session.snapshot().action.active)
        repeated = session.submit("pause").result(timeout=5)
        assert repeated.action.status == "succeeded", repeated.action.message
        measured = next(j for j in repeated.entities[-1].joints if j.name == actual.name)
        assert measured.position == pytest.approx(actual.position, abs=0.01)
    finally:
        session.close()
