"""Every finished run leaves a complete, typed record: request, model calls, tool calls,
timing, usage, cost and the world it left."""

import time

import pytest
from langchain_core.messages import AIMessage
from test_agent import request as reference_request
from test_agent import wait_for
from test_language_agent import (
    ToolModel,
    call,
    language_request,
    movement,
    ollama_transport_model,
    reach_return_model,
)
from test_session import TestEngine, control
from workshop.agents import acceptance
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import RunRecord
from workshop.agents.provider import ModelConnection
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession

USAGE = {
    "input_tokens": 100,
    "output_tokens": 10,
    "total_tokens": 110,
    "input_token_details": {"cache_read": 40},
    "output_token_details": {"reasoning": 3},
}


@pytest.fixture
def world():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


def billed(message):
    """A reply as OpenRouter reports it: LangChain usage plus the provider's cost."""
    return message.model_copy(
        update={
            "usage_metadata": USAGE,
            "response_metadata": {"cost": 0.001, "finish_reason": "stop"},
        }
    )


def saved(runtime) -> RunRecord:
    record = runtime.snapshot()
    path = runtime.records / f"{record.id}.json"
    assert path.is_file(), runtime.record_error
    return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.mark.failure("F5")
def test_language_run_saves_model_calls_tool_timing_usage_and_final_state(world, tmp_path):
    model = reach_return_model(world)
    model.responses = [billed(m) for m in model.responses]
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.records = tmp_path / "runs"
    earlier = ({"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi."})
    runtime.conversation = earlier
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working, timeout=20)
        record = saved(runtime)
        run = record.run
        assert run == runtime.snapshot() and run.status == "completed", run.message
        # The earlier conversation the model was given is part of the record.
        assert run.context == earlier and model.inputs[0][1].content == "Hello"
        assert run.request.prompt.startswith("Move the front-right hip")
        # One entry per model reply, with the tools each one chose, in order.
        assert len(run.model_calls) == len(model.responses) == 8
        assert [c.tool_calls for c in run.model_calls] == [
            ("discover_tools",),
            ("observe",),
            ("simulate",),
            ("move_joints",),
            ("observe",),
            ("move_joints",),
            ("observe",),
            (),
        ]
        assert sum(c.input_tokens for c in run.model_calls) == 800
        assert sum(c.output_tokens for c in run.model_calls) == 80
        assert {(c.cached_tokens, c.reasoning_tokens) for c in run.model_calls} == {(40, 3)}
        assert sum(c.cost_usd for c in run.model_calls) == pytest.approx(run.spent_usd)
        assert run.spent_usd == pytest.approx(0.008)
        assert not any(c.retry or c.error for c in run.model_calls)
        # Model calls and tool calls interleave on one clock inside the run.
        assert run.created_at <= run.model_calls[0].started_at
        for model_call in run.model_calls:
            assert model_call.started_at <= model_call.finished_at <= run.finished_at
        for stage in run.stages:
            assert stage.status == "succeeded"
            assert run.created_at <= stage.started_at <= stage.finished_at <= run.finished_at
        assert run.model_calls[0].finished_at <= run.stages[0].started_at
        assert run.stages[0].finished_at <= run.model_calls[1].started_at
        wall = (run.finished_at - run.created_at).total_seconds()
        # Rounded to the millisecond, so allow that much clock and rounding slack.
        assert 0 < run.working_seconds <= wall + 0.01
        # The world the run left, for checkers that judge the task, not the joint.
        assert record.final_state == world.snapshot()
        assert record.final_state.status == "paused"
        assert any(e.id == "go2_1" for e in record.final_state.entities)
        # The run moved the robot, so the line under the answer says whether to accept it,
        # judged from the saved measurements alone.
        assert run.acceptance == acceptance.judge(run, record.final_state)
        assert run.acceptance.movements == 2
        assert run.message.endswith(run.acceptance.line)
    finally:
        runtime.close()


def test_rejected_call_and_retried_reply_are_in_the_record(world, tmp_path):
    model = ToolModel(
        responses=[
            AIMessage(content=""),
            call("discover_tools"),
            call("move_joints", movement(world, 0.08, entity_id="another_robot")),
            AIMessage(content="The movement was rejected, so nothing moved."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.records = tmp_path / "runs"
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        run = saved(runtime).run
        assert run.status == "completed", run.message
        assert [c.retry for c in run.model_calls] == [False, True, False, False]
        rejected = run.stages[-1]
        assert rejected.title == "move_joints" and rejected.status == "rejected"
        assert rejected.arguments["entity_id"] == "another_robot"
        assert rejected.started_at <= rejected.finished_at
        assert rejected.message
    finally:
        runtime.close()


def test_failed_model_request_is_recorded_with_its_error(world, tmp_path):
    model, _ = ollama_transport_model(world, error=True)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.connection = ModelConnection(model="test", provider="ollama")
    runtime.records = tmp_path / "runs"
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        run = saved(runtime).run
        assert run.status == "failed"
        assert len(run.model_calls) == 1
        assert "not found" in run.model_calls[0].error
        assert run.model_calls[0].tool_calls == ()
    finally:
        runtime.close()


def test_reference_run_is_saved_and_timed_from_its_own_start(world, tmp_path):
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.records = tmp_path / "runs"
    # Idle time before the run must not count as the run's working time.
    time.sleep(0.5)
    try:
        runtime.start(reference_request(world))
        wait_for(lambda: not runtime.working)
        run = saved(runtime).run
        assert run.profile == "go2_joint_check" and run.status == "succeeded", run.message
        assert run.model_calls == ()
        assert all(s.started_at <= s.finished_at for s in run.stages)
        wall = (run.finished_at - run.created_at).total_seconds()
        # Rounded to the millisecond, so allow that much clock and rounding slack.
        assert 0 < run.working_seconds <= wall + 0.01
    finally:
        runtime.close()


def test_run_without_a_records_folder_writes_nothing(world, tmp_path):
    runtime = AgentRuntime(SessionEnvironment(world))
    try:
        runtime.start(reference_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().finished_at is not None
        assert runtime.record_error == "" and list(tmp_path.iterdir()) == []
    finally:
        runtime.close()


def test_unwritable_records_folder_keeps_the_run_and_reports_why(world, tmp_path):
    blocked = tmp_path / "runs"
    blocked.write_text("a file where the folder should be")
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.records = blocked
    try:
        runtime.start(reference_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "succeeded"
        assert runtime.record_error.startswith("Could not save the run record")
    finally:
        runtime.close()
