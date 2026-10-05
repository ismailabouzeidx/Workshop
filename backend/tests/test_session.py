import threading
import time

import pytest
from fastapi.testclient import TestClient
from workshop.app import create_app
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
                }
            )
            if entity.id in self.dynamic_ids
            else entity
            for entity in self.entities
        )

    def reset(self):
        self.entities = self.initial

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
