"""Real graph orchestration, tool identity, cancellation, and physics evidence."""

import threading
import time

import pytest
from test_session import TestEngine, control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import RunRequest
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession


def wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Agent did not finish"
        time.sleep(0.01)


def request(session):
    snapshot = session.snapshot()
    return RunRequest(
        scene_id=snapshot.scene.id,
        scene_version=snapshot.scene.version,
        episode=snapshot.episode,
        entity_id="go2_1",
    )


@pytest.fixture
def environment():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    env = SessionEnvironment(session)
    runtime = AgentRuntime(env)
    yield session, runtime
    runtime.close()
    session.close()


def test_graph_reaches_returns_and_records_measured_tools_in_same_session(environment):
    session, runtime = environment
    before = session.snapshot()
    assert runtime.environment.session is session
    runtime.start(request(session))
    with pytest.raises(ValueError, match="already"):
        runtime.start(request(session))
    wait_for(lambda: not runtime.working)
    record = runtime.snapshot()
    assert record.status == "succeeded", record.message
    assert all(s.status == "succeeded" for s in record.stages)
    reach, returned = record.stages[2:4]
    assert reach.action.id != returned.action.id
    for stage, target in ((reach, 0.08), (returned, 0)):
        joint = next(j for j in stage.observation.robot.joints if j.name == "FR_hip_joint")
        assert joint.position == pytest.approx(target)
        assert stage.action.status == "succeeded"
        assert stage.observation.step >= stage.action.finished_step
    after = session.snapshot()
    assert after.status == "paused" and after.scene == before.scene
    assert after.steps > 480 and after.episode == before.episode
    assert record.model_dump(mode="json")["request"]["entity_id"] == "go2_1"
    runtime.start(request(session))
    wait_for(lambda: not runtime.working)
    assert runtime.snapshot().status == "succeeded"
    assert runtime.snapshot().id != record.id


def test_stopping_run_cancels_only_its_action_and_pauses_without_reset(environment):
    session, runtime = environment
    before = session.snapshot()
    runtime.start(request(session))
    wait_for(lambda: session.snapshot().action is not None and session.snapshot().action.active)
    action_id = session.snapshot().action.id
    wait_for(lambda: getattr(runtime.snapshot().stages[2].action, "status", None) == "running")
    runtime.cancel()
    wait_for(lambda: not runtime.working)
    stopped = session.snapshot()
    assert runtime.snapshot().status == "cancelled"
    assert stopped.action.id == action_id and stopped.action.status == "cancelled"
    assert runtime.snapshot().stages[2].action.status == "cancelled"
    assert stopped.status == "paused" and stopped.steps > 480
    assert stopped.episode == before.episode and stopped.scene == before.scene


def test_changed_episode_fails_run_and_leaves_reset_world(environment):
    session, runtime = environment
    runtime.start(request(session))
    wait_for(lambda: session.snapshot().status == "running")
    reset = control(session, "reset")
    wait_for(lambda: not runtime.working)
    assert runtime.snapshot().status == "failed"
    assert "changed" in runtime.snapshot().message
    assert session.snapshot().episode == reset.episode
    assert session.snapshot().steps == 0 and session.snapshot().status == "paused"
    with pytest.raises(ValueError, match="changed"):
        runtime.start(runtime.snapshot().request)


def test_missing_capability_rejects_before_any_physical_command(environment):
    session, _ = environment

    class ObserveOnly(SessionEnvironment):
        def capabilities(self, entity_id):
            return super().capabilities(entity_id).model_copy(update={"tools": ("observe",)})

    before = session.snapshot()
    runtime = AgentRuntime(ObserveOnly(session))
    with pytest.raises(ValueError, match="support"):
        runtime.start(request(session))
    assert runtime.snapshot() is None and session.snapshot() == before


def test_tool_failure_is_visible_and_never_continues_to_return(environment):
    session, _ = environment

    class Failing(SessionEnvironment):
        def submit(self, operation):
            from concurrent.futures import Future

            from workshop.actions import MoveJoints

            if isinstance(operation, MoveJoints):
                future = Future()
                future.set_exception(ValueError("Injected tool failure"))
                return future
            return super().submit(operation)

    runtime = AgentRuntime(Failing(session))
    try:
        runtime.start(request(session))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed" and "Injected" in record.message
        assert record.stages[2].status == "failed"
        assert record.stages[3].status == "pending" and session.snapshot().status == "paused"
    finally:
        runtime.close()


def test_close_stops_worker_before_session_is_released(environment):
    session, runtime = environment
    runtime.start(request(session))
    wait_for(lambda: session.snapshot().status == "running")
    runtime.close()
    assert not runtime.working and runtime.snapshot().status == "cancelled"
    assert session.snapshot().status == "paused"
    assert all(t.name != "workshop-agent" for t in threading.enumerate())
    with pytest.raises(ValueError, match="closed"):
        runtime.start(request(session))
