"""Real LangChain tool selection with explicit test model responses, never an LLM emulator."""

import asyncio
import json
import time
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field
from test_agent import wait_for
from test_session import TestEngine, control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import MODEL_CALLS
from workshop.agents.models import LanguageRequest
from workshop.agents.provider import ModelConnection
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession


class ToolModel(FakeMessagesListChatModel):
    """Test double at the model boundary; the framework and environment execute for real."""

    bindings: list = Field(default_factory=list)
    settings: list = Field(default_factory=list)
    inputs: list = Field(default_factory=list)
    delay: float = 0

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(tuple(t.name for t in tools))
        self.settings.append(kwargs)
        return self

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.inputs.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        # Framework message reducers identify turns by ID. A reused fake response
        # must represent a new turn, as a provider's response would.
        for generation in result.generations:
            generation.message = generation.message.model_copy(update={"id": str(uuid4())})
        return result


def call(name, args=None):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {}, "id": f"call-{name}-{time.monotonic_ns()}"}],
    )


def language_request(session, prompt="Move the front-right hip to 0.08 rad then return."):
    snapshot = session.snapshot()
    return LanguageRequest(
        scene_id=snapshot.scene.id,
        scene_version=snapshot.scene.version,
        episode=snapshot.episode,
        entity_id="go2_1",
        prompt=prompt,
    )


def movement(session, target, **changes):
    request = language_request(session)
    return {
        **request.model_dump(mode="json", exclude={"prompt", "training_hours", "budget_usd"}),
        "targets": [{"name": "FR_hip_joint", "position": target}],
        **changes,
    }


def reach_return_model(session):
    return ToolModel(
        responses=[
            call("discover_tools"),
            call("observe"),
            call("simulate", {"seconds": 2}),
            call("move_joints", movement(session, 0.08)),
            call("observe"),
            call("move_joints", movement(session, 0)),
            call("observe"),
            AIMessage(
                content="The hip reached the target and returned. Measurements are in the trace."
            ),
        ]
    )


def ollama_transport_model(session, *, error=False):
    """Native Ollama SDK against HTTP fixtures; this is not live model verification."""
    import httpx
    from langchain_ollama import ChatOllama

    responses = reach_return_model(session).responses
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if error:
            return httpx.Response(404, json={"error": "test model not found"})
        response = responses[len(requests) - 1]
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {"function": {"name": c["name"], "arguments": c["args"]}}
                        for c in response.tool_calls
                    ],
                },
            },
        )

    return ChatOllama(
        model="test-model",
        base_url="http://127.0.0.1:11434",
        reasoning=False,
        client_kwargs={"transport": httpx.MockTransport(respond), "trust_env": False},
    ), requests


@pytest.fixture
def world():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


@pytest.mark.failure("F1")
def test_language_model_discovers_selects_tools_and_receives_measured_feedback(world):
    model = reach_return_model(world)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        request = language_request(world)
        runtime.start(request)
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert record.profile == "language" and record.request == request
        assert model.bindings[0] == ("discover_tools", "ask_user")
        assert set(model.bindings[1]) == {
            "discover_tools",
            "ask_user",
            "observe",
            "simulate",
            "move_joints",
            "cancel_action",
            "recall_runs",
        }
        assert request.prompt in model.inputs[0][-1].content
        assert [s.title for s in record.stages] == [
            "discover_tools",
            "observe",
            "simulate",
            "move_joints",
            "observe",
            "move_joints",
            "observe",
        ]
        assert len(record.stages[0].result["capabilities"]["joints"]) == 12
        for stage, target in ((record.stages[3], 0.08), (record.stages[5], 0)):
            assert stage.status == "succeeded" and stage.action.status == "succeeded"
            joint = next(j for j in stage.observation.robot.joints if j.name == "FR_hip_joint")
            assert joint.position == pytest.approx(target)
        # The model received the measured result of its move in the call after it. Older results
        # may leave its context later, once the context grows; the record keeps them all.
        received = [
            json.loads(m.content)
            for inputs in model.inputs
            for m in inputs
            if isinstance(m, ToolMessage) and '"action": {' in m.content
        ]
        assert any(
            r["action"]["id"] == str(record.stages[3].action.id)
            and r["action"]["status"] == "succeeded"
            for r in received
        )
        assert "2 movements reached their joint targets" in record.message
        assert record.model_response.startswith("The hip")
        assert world.snapshot().status == "paused" and world.snapshot().scene == before.scene
        assert world.snapshot().episode == before.episode
    finally:
        runtime.close()


def test_missing_configuration_does_not_start_or_change_physics(world, monkeypatch):
    monkeypatch.delenv("WORKSHOP_AGENT_MODEL", raising=False)
    runtime = AgentRuntime(SessionEnvironment(world))
    before = world.snapshot()
    with pytest.raises(ValueError, match="WORKSHOP_AGENT_MODEL"):
        runtime.start(language_request(world))
    assert runtime.snapshot() is None and world.snapshot() == before
    ModelConnection(model="test", base_url="http://localhost:11434", provider="ollama").validate()


@pytest.mark.parametrize(
    "arguments,reason",
    [
        ({"entity_id": "another_robot"}, "selected robot"),
        ({"episode": 100}, "does not match the world"),
        ({"targets": [{"name": "FR_hip_joint", "position": 99}]}, "limit"),
        ({"extra_argument": "invalid"}, "extra_argument: not an argument of this tool"),
    ],
)
def test_invalid_model_tool_arguments_are_returned_and_preserve_world(world, arguments, reason):
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("move_joints", movement(world, 0.08, **arguments)),
            AIMessage(content="The movement was rejected, so nothing moved."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        rejection = model.inputs[-1][-1]
        assert isinstance(rejection, ToolMessage) and rejection.status == "error"
        assert rejection.content.startswith("Rejected:")
        assert reason.lower() in rejection.content.lower()
        assert "https://errors.pydantic.dev" not in rejection.content
        assert record.stages[-1].status == "rejected" and "1 rejected" in record.message
        assert world.snapshot() == before
    finally:
        runtime.close()


def test_repeated_rejections_end_the_run(world):
    bad = movement(world, 0.08, entity_id="another_robot")
    # The model rediscovers its tools between attempts, which is no progress.
    model = ToolModel(responses=[call("discover_tools"), call("move_joints", bad)])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed"
        assert "Stopped after 5 rejected tool calls without progress" in record.message
        assert sum(s.status == "rejected" for s in record.stages) == 5
        assert world.snapshot() == before
    finally:
        runtime.close()


def test_rejections_the_model_recovers_from_do_not_end_a_long_run(world):
    bad = movement(world, 0.08, entity_id="another_robot")

    def recovering():
        return [
            call("move_joints", bad),
            call("move_joints", bad),
            call("simulate", {"seconds": 0.1}),
        ]

    # Six rejected calls in all, but a successful step after every two.
    model = ToolModel(
        responses=[
            call("discover_tools"),
            *recovering(),
            *recovering(),
            *recovering(),
            AIMessage(content="Simulated instead; that robot is not mine to move."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert sum(s.status == "rejected" for s in record.stages) == 6
    finally:
        runtime.close()


def test_conversation_without_tools_leaves_world_untouched(world):
    model = ToolModel(responses=[AIMessage(content="Hi! What should we build?")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world, prompt="hi"))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed" and record.message == "Replied without tools."
        assert record.model_response == "Hi! What should we build?" and not record.stages
        assert world.snapshot() == before
    finally:
        runtime.close()


def test_undiscovered_tool_is_rejected_with_its_group(world):
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("list_robots"),
            AIMessage(content="I need the robots group first."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "completed", runtime.snapshot().message
        rejection = model.inputs[-1][-1]
        assert "discover_tools(group='robots')" in rejection.content
        assert runtime.snapshot().stages[-1].status == "rejected"
    finally:
        runtime.close()


def test_unadvertised_model_calls_never_execute(world):
    class ObserveOnly(SessionEnvironment):
        def capabilities(self, entity_id):
            return super().capabilities(entity_id).model_copy(update={"tools": ("observe",)})

    model = ToolModel(
        responses=[call("discover_tools"), call("move_joints", movement(world, 0.08))]
    )
    runtime = AgentRuntime(ObserveOnly(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "failed"
        assert "unsupported" in runtime.snapshot().message
        assert {s.status for s in runtime.snapshot().stages if s.title == "move_joints"} == {
            "rejected"
        }
        assert "move_joints" not in model.bindings[-1]
        assert world.snapshot() == before
    finally:
        runtime.close()


def test_extra_model_arguments_cannot_redirect_an_observation_to_physics(world):
    model = ToolModel(
        responses=[call("discover_tools"), call("observe", {"_name": "simulate", "seconds": 0.1})]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed" and "_name: not an argument of this tool" in record.message
        assert record.stages[-1].title == "observe" and world.snapshot() == before
    finally:
        runtime.close()


def test_parallel_model_calls_never_execute(world):
    before = world.snapshot()
    parallel = AIMessage(
        content="",
        tool_calls=[
            {"name": "discover_tools", "args": {}, "id": "one"},
            {"name": "simulate", "args": {"seconds": 0.1}, "id": "two"},
        ],
    )
    runtime = AgentRuntime(
        SessionEnvironment(world), model_factory=lambda: ToolModel(responses=[parallel])
    )
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "failed" and "parallel" in runtime.snapshot().message
        assert all(s.status == "rejected" for s in runtime.snapshot().stages)
        assert world.snapshot() == before
    finally:
        runtime.close()


def test_lookups_that_change_nothing_run_side_by_side(world):
    lookups = AIMessage(
        content="",
        tool_calls=[
            {"name": "observe", "args": {}, "id": "one"},
            {"name": "list_robots", "args": {}, "id": "two"},
        ],
    )
    first = call("discover_tools", {"group": "robots"})
    runtime = AgentRuntime(
        SessionEnvironment(world),
        model_factory=lambda: ToolModel(responses=[first, lookups]),
    )
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        stages = runtime.snapshot().stages
        assert [s.status for s in stages][:3] == ["succeeded"] * 3, stages
    finally:
        runtime.close()


@pytest.mark.failure("F24")
def test_two_tool_groups_loaded_in_one_turn_are_refused_so_none_is_silently_unbound(world):
    """In held-out v2 a model loaded the training and core groups in one turn; core replaced
    training without saying so, validate_training was never available, and the run looped."""
    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "discover_tools", "args": {"group": "training"}, "id": "one"},
            {"name": "discover_tools", "args": {}, "id": "two"},
        ],
    )
    model = ToolModel(
        responses=[both, call("discover_tools", {"group": "training"}), AIMessage(content="Ok.")]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world, "Check a training setup."))
        wait_for(lambda: not runtime.working)
        stages = runtime.snapshot().stages
        assert [s.status for s in stages] == ["rejected", "rejected", "succeeded"], stages
        assert "One tool group is bound at a time" in stages[0].message
        assert "training, core" in stages[0].message
        # The group loaded alone stays bound: its tools reach the model's next call.
        assert "validate_training" in model.bindings[-1]
    finally:
        runtime.close()


@pytest.mark.failure("F13")
def test_a_simple_object_edit_binds_only_the_objects_group(world):
    """Loaded to place one box, the world group bound all 19 world tools to every later call
    (about 17,000 tokens) and its discovery answer listed them again. The objects group binds
    the few an object edit needs, with simulate, so settling needs no second load."""
    version = world.snapshot().scene.version
    box = {
        "scene_version": version, "id": "box", "shape": "box", "size": [0.3, 0.3, 0.3],
        "position": [1.0, 0.0, 0.15], "mass": 1.0,
    }  # fmt: skip
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "objects"}),
            call("add_object", box),
            call(
                "update_object",
                {"scene_version": version + 1, "entity_id": "box", "position": [1.1, 0.0, 0.15]},
            ),
            call("simulate", {"seconds": 0.2}),
            call("look", {"views": ["overview"]}),
            AIMessage(content="The box stands about a metre in front of the Go2."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world, "Put a box about one metre in front of the Go2."))
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        objects = {"add_object", "update_object", "remove_object", "list_objects", "simulate"}
        assert set(model.bindings[1]) == {"discover_tools", "observe", "ask_user", *objects}
        # The discovery answer lists the same few tools, and names the group among the others.
        discovery = record.stages[0].result
        assert {t["name"] for t in discovery["tools"]} == set(model.bindings[1])
        assert "objects" in discovery["groups"] and "world" in discovery["groups"]
        assert [s.status for s in record.stages] == ["succeeded"] * 4 + ["rejected"]
        # A world tool outside the group is refused, naming the group that has it.
        assert "Call discover_tools(group='world') first" in record.stages[-1].message
        (placed,) = [e for e in world.snapshot().scene.entities if e.id == "box"]
        assert placed.position[0] == pytest.approx(1.1)
    finally:
        runtime.close()


def test_a_tool_in_two_groups_is_offered_in_both_the_smaller_first(world):
    from workshop.agents.language import LanguageTools
    from workshop.agents.tools import ALL_TOOL_CONTRACTS, TOOL_GROUPS

    # The objects group is part of world, so a scene build never switches groups to refine
    # it, and no tool is bound to the model twice.
    assert set(TOOL_GROUPS["objects"]) < set(TOOL_GROUPS["world"])
    names = [c.name for c in ALL_TOOL_CONTRACTS]
    assert len(names) == len(set(names))
    runtime = AgentRuntime(SessionEnvironment(world))
    try:
        tools = LanguageTools(runtime)
        assert tools.unavailable("add_object") == (
            "add_object is not loaded. Call discover_tools(group='objects') or "
            "discover_tools(group='world') first."
        )
        assert tools.unavailable("place_model") == (
            "place_model is not loaded. Call discover_tools(group='world') first."
        )
        assert tools.unavailable("simulate").endswith("Call discover_tools({}) first.")
    finally:
        runtime.close()


@pytest.mark.failure("F13")
def test_the_groups_the_guide_names_are_the_groups_discovery_loads():
    import re
    from typing import get_args

    from workshop.agents.language import DISCOVERY_RULES
    from workshop.agents.models import DiscoverRequest
    from workshop.agents.tools import LANGUAGE_CONTRACTS, TOOL_GROUPS

    groups = set(get_args(DiscoverRequest.model_fields["group"].annotation))
    assert groups == {"core", *TOOL_GROUPS}
    description = next(c for c in LANGUAGE_CONTRACTS if c.name == "discover_tools").description
    for text in (DISCOVERY_RULES, description):
        offered = re.search(r"group='[^.]*'", text).group(0)
        assert set(re.findall(r"'(\w+)'", offered)) == groups - {"core"}, text
        assert "objects: add a box or ball" in text or "Load 'objects' to add a box" in text
    assert "Load 'world' for terrain, structures, surfaces, lights, sky, catalog" in (
        DISCOVERY_RULES
    )


def test_stop_interrupts_model_request_and_changed_episode_stops_policy(world):
    model = ToolModel(responses=[call("discover_tools")], delay=30)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: bool(model.inputs))
        runtime.cancel()
        wait_for(lambda: not runtime.working, timeout=2)
        assert runtime.snapshot().status == "cancelled" and world.snapshot().steps == 0
        model.inputs.clear()
        runtime.start(language_request(world))
        wait_for(lambda: bool(model.inputs))
        reset = control(world, "reset")
        wait_for(lambda: not runtime.working, timeout=2)
        assert runtime.snapshot().status == "failed" and "changed" in runtime.snapshot().message
        assert world.snapshot() == reset
    finally:
        runtime.close()


def test_framework_call_limit_ends_run_without_marking_task_success(world):
    # Calls that alternate, since an identical call right after the same one is refused (F31).
    model = ToolModel(responses=[call("discover_tools"), call("observe")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed" and "model call limits" in record.message.lower()
        assert len(model.inputs) == MODEL_CALLS and len(record.stages) == MODEL_CALLS
        assert world.snapshot().steps == 0
    finally:
        runtime.close()


def test_physical_timeout_is_returned_to_model_with_failed_action_evidence():
    class StuckEngine(TestEngine):
        def step(self):
            pass

    session = SimulationSession(engine_factory=StuckEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("move_joints", movement(session, 0.08, minimum_duration=0.1, timeout=1.5)),
            AIMessage(content="The movement timed out; I cannot report success."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(language_request(session))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        result = json.loads(model.inputs[-1][-1].content)
        assert result["action"]["status"] == "failed" and result["status"] == "paused"
        # The model reads the measured shortfall instead of guessing at a cause.
        assert "FR_hip_joint at 0.0000 (target 0.0800, error 0.0800" in result["action"]["message"]
        assert record.stages[-1].status == "failed" and record.stages[-1].observation
        assert "0 movements reached their joint targets" in record.message
        assert "1 movement did not succeed" in record.message
        assert "timed out" in record.model_response
    finally:
        runtime.close()
        session.close()


@pytest.mark.parametrize("error", [False, True])
def test_native_ollama_adapter_serializes_tools_and_surfaces_server_failure(world, error):
    model, requests = ollama_transport_model(world, error=error)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.connection = ModelConnection(model="test", provider="ollama")
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert [t["function"]["name"] for t in requests[0]["tools"]] == [
            "discover_tools",
            "ask_user",
        ]
        if error:
            assert record.status == "failed" and "Ollama" in record.message
            assert world.snapshot() == before
        else:
            assert record.status == "completed", record.message
            assert "2 movements reached their joint targets" in record.message
            assert len(requests) == 8 and world.snapshot().status == "paused"
            assert requests[-1]["messages"][-1]["role"] == "tool"
    finally:
        runtime.close()


@pytest.mark.parametrize("status", [200, 401, 500])
def test_openrouter_sdk_tool_roundtrip_and_failure(world, monkeypatch, status):
    """Actual provider SDK and agent loop against HTTP fixtures, with no paid requests."""
    import httpx
    import openrouter
    from workshop.agents import language

    sdk = openrouter.OpenRouter
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-secret"
        if status != 200:
            return httpx.Response(status, json={"error": {"code": status, "message": "fixture"}})
        message = {"role": "assistant", "content": "Tools inspected."}
        if len(requests) == 1:
            message.update(
                content=None,
                tool_calls=[
                    {
                        "id": "discovery-1",
                        "type": "function",
                        "function": {"name": "discover_tools", "arguments": "{}"},
                    }
                ],
            )
        return httpx.Response(
            200,
            json={
                "id": "fixture-response",
                "object": "chat.completion",
                "system_fingerprint": None,
                "created": 1,
                "model": "test/model",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if len(requests) == 1 else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    def client(**kwargs):
        assert kwargs["retry_config"] is None
        assert kwargs["timeout_ms"] == 600_000
        return sdk(
            **kwargs,
            async_client=httpx.AsyncClient(
                transport=httpx.MockTransport(respond),
                trust_env=False,
            ),
        )

    monkeypatch.setattr(openrouter, "OpenRouter", client)
    monkeypatch.setattr(language, "RETRY_DELAY", 0.01)
    connection = ModelConnection(model="test/model", provider="openrouter", api_key="test-secret")
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.connection = connection
    before = world.snapshot()
    try:
        runtime.start(language_request(world, "Inspect the available tools."))
        wait_for(lambda: not runtime.working, timeout=20)
        record = runtime.snapshot()
        assert world.snapshot() == before
        assert "test-secret" not in record.model_dump_json()
        assert "test-secret" not in repr(connection)
        assert requests[0]["tools"][0]["function"]["name"] == "discover_tools"
        if status == 200:
            assert record.status == "completed", record.message
            assert len(requests) == 2
            assert any(m["role"] == "tool" for m in requests[1]["messages"])
        elif status == 500:
            # The provider's own error, through the real SDK, is sent again, then explained.
            assert record.status == "failed"
            assert f"did not answer after {language.RETRIES + 1} attempts" in record.message
            assert len(requests) == language.RETRIES + 1
        else:
            assert record.status == "failed"
            assert f"OpenRouter request failed (HTTP {status})" in record.message
            assert len(requests) == 1
    finally:
        runtime.close()


def test_empty_model_reply_is_asked_again_once(world):
    model = ToolModel(
        responses=[AIMessage(content=""), call("discover_tools"), AIMessage(content="Ready.")]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert "previous reply was empty" in model.inputs[1][-1].content
        assert "discover_tools" in model.inputs[1][-1].content
        assert [s.title for s in record.stages] == ["discover_tools"]
    finally:
        runtime.close()


def test_repeated_empty_model_reply_fails_instead_of_completing(world):
    model = ToolModel(responses=[AIMessage(content="")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed" and "no usable reply" in record.message
        assert len(model.inputs) == 2 and world.snapshot() == before
    finally:
        runtime.close()


def test_tool_call_written_as_text_is_asked_again(world):
    text_call = AIMessage(content='{"name": "discover_tools", "arguments": {"group": "world"}}')
    model = ToolModel(responses=[text_call, call("discover_tools"), AIMessage(content="Ready.")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert "tool call written as text" in model.inputs[1][-1].content
        assert [s.title for s in record.stages] == ["discover_tools"]
        assert record.model_response == "Ready."
    finally:
        runtime.close()


def test_followup_uses_prose_history_and_fresh_identity_without_replaying_actions(world):
    model = ToolModel(responses=[AIMessage(content="Your earlier goal was walking.")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.conversation = (
        {"role": "user", "content": "My goal is walking."},
        {"role": "assistant", "content": "Recorded that goal."},
    )
    before = world.snapshot()
    try:
        runtime.start(language_request(world, "What was my goal?"))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "completed"
        messages = model.inputs[0]
        assert any(message.content == "My goal is walking." for message in messages)
        assert "What was my goal?" in messages[-1].content
        assert str(runtime.selected_id) in messages[-1].content
        assert world.snapshot() == before
        assert not runtime.snapshot().stages
    finally:
        runtime.close()


@pytest.mark.failure("F11")
def test_a_reply_that_only_announces_the_next_step_is_asked_to_make_the_call(world):
    model = ToolModel(
        responses=[
            call("discover_tools"),
            AIMessage(content="Now I'll observe the robot to read its joints."),
            call("observe"),
            AIMessage(content="The robot stands at rest."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.title for s in record.stages] == ["discover_tools", "observe"]
        nudge = model.inputs[2][-1]
        assert "announced a next step" in nudge.content
        assert model.inputs[2][-2].content == "Now I'll observe the robot to read its joints."
    finally:
        runtime.close()


def test_spend_budget_is_metered_and_ends_the_run_in_text(world):
    """A first call that alone passes the budget cannot be foreseen: the next call binds no
    tools and asks for the account in text."""
    responses = [call("discover_tools"), AIMessage(content="Done, over budget.")]
    responses[0].response_metadata = {"cost": 0.6}
    responses[1].response_metadata = {"cost": 0.1}
    model = ToolModel(responses=responses)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    with pytest.raises(ValueError):
        LanguageRequest(**{**language_request(world).model_dump(), "budget_usd": 0})
    request = language_request(world).model_copy(update={"budget_usd": 0.5})
    runtime.start(request)
    wait_for(lambda: not runtime.working, timeout=20)
    record = runtime.snapshot()
    assert record.status == "completed", record.message
    assert record.spent_usd == pytest.approx(0.7)
    assert [s.title for s in record.stages] == ["discover_tools"]
    discovered = next(m for m in model.inputs[-1] if isinstance(m, ToolMessage))
    assert '"left_usd": 0.0' in discovered.content
    assert "budget is used up ($0.60 of $0.50)" in model.inputs[-1][-1].content
    assert "Spend budget" in model.inputs[0][0].content and "$0.50" in model.inputs[0][0].content


@pytest.mark.failure("F13")
def test_the_run_closes_while_the_budget_still_covers_the_final_answer(world):
    """Before each call, the next call is assumed to cost what the last one did. When another
    tool round and the final answer would not both fit, this call is the final answer."""
    responses = [
        call("discover_tools"),
        call("observe"),
        call("simulate", {"seconds": 0.1}),
        AIMessage(content="Closed within the budget."),
    ]
    for response in responses:
        response.response_metadata = {"cost": 0.2}
    model = ToolModel(responses=responses)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    request = language_request(world).model_copy(update={"budget_usd": 0.9})
    runtime.start(request)
    wait_for(lambda: not runtime.working, timeout=20)
    record = runtime.snapshot()
    assert record.status == "completed", record.message
    assert [s.title for s in record.stages] == ["discover_tools", "observe", "simulate"]
    # Before the fourth call: $0.60 spent, and two more calls at $0.20 would reach $1.00.
    assert "room for this answer only ($0.60 of $0.90 spent)" in model.inputs[3][-1].content
    assert record.spent_usd == pytest.approx(0.8) and record.spent_usd <= 0.9


def metered_prices():
    """The provider MeteredModel reports, "Metered": $1 per million uncached input tokens,
    $0.10 cached, $2 output. "Premium", listed for the same model, charges 40 times that."""
    from workshop.agents.provider import PriceList, Rates

    metered = Rates(input=1e-6, cached=1e-7, output=2e-6)
    premium = Rates(input=4e-5, cached=4e-6, output=8e-5)
    return PriceList((("Metered", ((0, metered),)), ("Premium", ((0, premium),))))


class MeteredModel(ToolModel):
    """A scripted model that reports usage and cost as a provider would: the prompt counted
    as LangChain approximates it, the last prompt read from the cache while the bound tools
    stay the same, at metered_prices(). The replies stay scripted."""

    tools_now: list = Field(default_factory=list)
    last: tuple = (0, ())
    provider: str = "Metered"

    def bind_tools(self, tools, **kwargs):
        self.tools_now = list(tools)
        return super().bind_tools(tools, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages.utils import count_tokens_approximately

        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        # A call without tools binds none, so the last binding must not carry over.
        bound, self.tools_now = self.tools_now, []
        tools = tuple(t.name for t in bound)
        prompt = count_tokens_approximately(messages, tools=bound or None)
        cached = min(self.last[0], prompt) if tools == self.last[1] else 0
        self.last = (prompt, tools)
        output = 50
        cost = (prompt - cached) * 1e-6 + cached * 1e-7 + output * 2e-6
        for generation in result.generations:
            generation.message.usage_metadata = {
                "input_tokens": prompt,
                "output_tokens": output,
                "total_tokens": prompt + output,
                "input_token_details": {"cache_read": cached},
            }
            generation.message.response_metadata = {"cost": cost, "provider": self.provider}
        return result


@pytest.mark.failure("F13")
def test_the_budget_guard_foresees_a_call_that_a_tool_group_makes_much_larger(world):
    """Loading the world group binds its tool schemas and returns them as a result, so the
    next call reads about six times the tokens of the last. The old rule, which assumed the
    next call costs what the last did, let that call pass the budget; the guard now prices
    the call it is about to send and stops before it."""
    prompt = "Put a box about one metre in front of the Go2, then let the robot settle."

    def run(prices, responses):
        model = MeteredModel(responses=responses)
        runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
        runtime.prices = prices
        try:
            runtime.start(language_request(world, prompt).model_copy(update={"budget_usd": 0.04}))
            wait_for(lambda: not runtime.working, timeout=30)
            return model, runtime.snapshot()
        finally:
            runtime.close()

    world_load = [call("discover_tools", {"group": "world"}), call("observe")]
    # Without listed prices the old rule applies: the call after the group load goes ahead.
    model, before = run(None, [*world_load, AIMessage(content="Observed; out of budget.")])
    first, second = before.model_calls[:2]
    assert second.input_tokens > 5 * first.input_tokens
    assert before.spent_usd > 0.04  # It passed the $0.04 budget by that one call.
    # With prices, the guard predicts that call before sending it, and closes instead.
    model, after = run(metered_prices(), [world_load[0], AIMessage(content="Closed in budget.")])
    assert after.status == "completed", after.message
    assert [s.title for s in after.stages] == ["discover_tools"]
    assert "room for this answer only" in model.inputs[1][-1].content
    assert len(model.bindings) == 1  # The closing call bound no tools.
    # The closing answer binds no tools, so it reads the 19,000-token group listing
    # uncached: it costs more than a cached answer, but the run stays inside the budget.
    assert after.spent_usd <= 0.04 < before.spent_usd
    guarded = after.model_calls[1]  # Priced at the provider that served the first call.
    assert guarded.estimated_tokens and guarded.predicted_usd is not None


def guarded_reach_return(world, budget, provider="Metered"):
    model = MeteredModel(responses=reach_return_model(world).responses, provider=provider)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.prices = metered_prices()
    try:
        runtime.start(language_request(world).model_copy(update={"budget_usd": budget}))
        wait_for(lambda: not runtime.working, timeout=30)
        return model, runtime.snapshot()
    finally:
        runtime.close()


@pytest.mark.failure("F13")
def test_the_budget_guard_never_stops_a_run_that_its_budget_covers(world):
    """Seven tool calls and the answer cost about $0.03 here; a budget of $0.10 covers each
    call and a final answer, so nothing is held back."""
    model, record = guarded_reach_return(world, 0.10)
    assert record.status == "completed", record.message
    assert len(record.stages) == 7 and record.spent_usd < 0.10
    assert not any("spend budget" in str(m.content).lower() for m in model.inputs[-1][1:])
    # Each call after the first was priced at the provider that served the one before it,
    # and no prediction fell short of what the call cost.
    assert record.model_calls[0].predicted_usd is None
    for made in record.model_calls[1:]:
        assert made.provider == "Metered" and made.predicted_usd is not None
        assert made.predicted_usd >= made.cost_usd * 0.95, made


@pytest.mark.failure("F13")
def test_a_run_on_a_cheap_provider_is_not_priced_at_the_dearest_listed_one(world):
    """The first guard priced every call at the dearest endpoint listed for the model and, at
    $0.005, closed every run before its first tool. Priced at the provider that serves the
    run, a budget that covers the run lets it finish, although the listing also holds one
    forty times dearer."""
    model, record = guarded_reach_return(world, 0.05)
    assert record.status == "completed", record.message
    assert len(record.stages) == 7 and record.spent_usd < 0.05
    assert not any("spend budget" in str(m.content).lower() for m in model.inputs[-1][1:])
    # At the Premium provider's rates the second call alone would pass this budget.
    second = record.model_calls[1]
    premium = metered_prices().rates(second.input_tokens, "Premium")
    assert premium.input * second.input_tokens > 0.05


@pytest.mark.failure("F13")
def test_the_first_call_and_an_unlisted_provider_fall_back_to_the_last_calls_cost(world):
    """Before any reply nothing says which provider serves the run, so the first call goes
    ahead as before, even when alone it passes the budget; the run then ends in text. A
    provider the listing does not name is guarded by the last call's cost too."""
    model = MeteredModel(responses=[call("discover_tools"), AIMessage(content="Over budget.")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.prices = metered_prices()
    try:
        # About 7,000 tokens at $1 per million: $0.007, more than this budget.
        runtime.start(language_request(world).model_copy(update={"budget_usd": 0.005}))
        wait_for(lambda: not runtime.working, timeout=30)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.title for s in record.stages] == ["discover_tools"]
        assert "spend budget" not in str(model.inputs[0][-1].content).lower()
        assert record.model_calls[0].predicted_usd is None
        assert "budget is used up" in model.inputs[1][-1].content
    finally:
        runtime.close()
    model, record = guarded_reach_return(world, 0.10, provider="Unlisted")
    assert record.status == "completed" and len(record.stages) == 7
    assert all(made.predicted_usd is None for made in record.model_calls)


def test_listed_prices_are_read_per_provider_with_the_long_prompt_tier():
    from workshop.agents.provider import PriceList

    haiku = {
        "prompt": "0.0000001",
        "completion": "0.0000005",
        "input_cache_read": "0.00000001",
        "input_cache_write": "0.000000125",
        "input_cache_write_1h": "0.0000002",
        "overrides": [{"min_prompt_tokens": 100000, "prompt": "0.0000005",
                       "input_cache_write_1h": "0.000001"}],
    }  # fmt: skip
    cheap = {"prompt": "0.00000002", "completion": "0.0000009", "request": "0.001"}
    dear = {"prompt": "0.0000006", "completion": "0.0000024"}
    prices = PriceList.from_listing(
        {
            "endpoints": [
                {"provider_name": "Anthropic", "pricing": haiku},
                {"provider_name": "Fireworks", "pricing": cheap},
                {"provider_name": "Fireworks", "pricing": dear},
            ]
        }
    )
    # New input costs the hour-long cache write, and more from 100,000 prompt tokens.
    anthropic = prices.rates(50_000, "Anthropic")
    assert anthropic.input == pytest.approx(2e-7) and anthropic.cached == pytest.approx(1e-8)
    assert prices.rates(120_000, "anthropic").input == pytest.approx(1e-6)
    # A provider with several endpoints is priced at its dearest; one with no cache price
    # reads cached input at the full input price.
    fireworks = prices.rates(50_000, "Fireworks")
    assert fireworks.input == pytest.approx(6e-7) and fireworks.cached == pytest.approx(6e-7)
    assert fireworks.call == pytest.approx(0.001)
    assert prices.rates(50_000, "Elsewhere") is None and prices.rates(50_000, None) is None


def test_a_run_out_of_working_time_is_warned_then_ends_in_text(world, monkeypatch):
    from workshop.agents import language

    monkeypatch.setattr(language, "RUN_SECONDS", 1200)
    model = ToolModel(
        responses=[call("discover_tools"), call("observe"), AIMessage(content="Observed it.")]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    # The run's clock as each model call starts: fresh, five minutes left, then out.
    runtime.working_seconds = lambda: (0, 900, 1200)[min(len(model.inputs), 2)]
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.title for s in record.stages] == ["discover_tools", "observe"]
        assert "About 5 minutes" in model.inputs[1][-1].content
        assert "20 minutes of working time are up" in model.inputs[2][-1].content
        assert len(model.bindings) == 2  # The third call bound no tools.
        assert "limited working time" in model.inputs[0][0].content
    finally:
        runtime.close()


@pytest.mark.failure("F13")
def test_a_reply_that_only_thought_is_retried_with_its_thinking_capped(world):
    from workshop.agents.provider import ModelConnection

    thought = AIMessage(content="", response_metadata={"finish_reason": "length"})
    model = ToolModel(responses=[thought, AIMessage(content="The robot stands at rest.")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.connection = ModelConnection(model="deepseek/deepseek-v4.1-flash-1017")
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        # The first reply spent the whole limit thinking; the retry may think 16,000 tokens.
        assert "reasoning" not in model.settings[0]
        assert model.settings[1]["reasoning"] == {"max_tokens": 16000}
    finally:
        runtime.close()


def test_a_wait_stops_the_working_time_while_it_lasts(world):
    runtime = AgentRuntime(SessionEnvironment(world))
    try:
        runtime._started = time.monotonic() - 100
        with runtime.waiting():
            time.sleep(0.3)
            # A long build or training wait stops the clock as it starts, not as it ends,
            # so the run is not cut off in the middle of one.
            assert runtime.working_seconds() == pytest.approx(100, abs=0.1)
        time.sleep(0.2)
        assert runtime.working_seconds() == pytest.approx(100.2, abs=0.1)
    finally:
        runtime.close()


def test_a_report_long_past_the_working_time_is_cut_off(world):
    from workshop.agents import language

    model = ToolModel(responses=[AIMessage(content="Too late.")], delay=2)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.working_seconds = lambda: language.RUN_SECONDS + language.CLOSING_SECONDS
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "failed" and "wall-clock limit" in record.message
    finally:
        runtime.close()


def test_generation_adapts_to_the_spend_left(world):
    from workshop.agents import asset_tools
    from workshop.external.models import EnvironmentJob

    class Service:
        def __init__(self):
            self.jobs = {}

        def start(self, request):
            job = EnvironmentJob(request=request, status="ready", message="Ready.")
            self.jobs[job.id] = job
            return job

        def get(self, job_id):
            return self.jobs[job_id]

    runtime = AgentRuntime(SessionEnvironment(world), environments=Service())
    runtime.host(language_request(world).model_copy(update={"budget_usd": 1.0}), client="test")
    runtime._vision = False  # The stub has no pictures to queue.
    scene = {
        "description": "A room",
        "authoring_code": "import bpy\nbpy.ops.mesh.primitive_cube_add()",
    }

    def generate(draft, spent):
        runtime._spent = spent
        return asset_tools.invoke_assets(
            runtime, "generate_environment", {**scene, "draft": draft, "look": "baked"}
        )

    first = generate(True, 0.3)  # Planning cost 0.30; 0.70 left covers two such cycles.
    assert first["status"] == "ready" and "advice" not in first
    with pytest.raises(ValueError, match="make it draft=false"):
        generate(True, 0.6)  # The look and revision cost 0.30; 0.40 left covers one cycle.
    final = generate(False, 0.6)
    assert "about one more generation" in final["advice"]
    with pytest.raises(ValueError, match="does not cover another generation"):
        generate(False, 0.95)
    assert runtime._generations == 2 and runtime._cycle_marks == [0.3, 0.6]


def test_last_call_is_reserved_for_reporting_the_built_scene(world, monkeypatch):
    from workshop.agents import language

    monkeypatch.setattr(language, "MODEL_CALLS", 2)
    model = ToolModel(responses=[call("discover_tools"), AIMessage(content="The scene is ready.")])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "completed"
        assert any("final model call" in str(m.content) for m in model.inputs[-1])
    finally:
        runtime.close()


@pytest.mark.failure("F2", "F9", "F13", "F17")
def test_every_agent_is_told_to_keep_the_default_tolerance_and_not_to_guess_causes():
    from workshop.actions import MoveJoints
    from workshop.agents.language import DOMAIN_GUIDE, SYSTEM_PROMPT

    tolerance = MoveJoints.model_json_schema()["properties"]["tolerance"]
    assert tolerance["default"] == 0.03 and "Keep the default unless" in tolerance["description"]
    # The built-in agent and outside agents over MCP share the same conduct guide.
    for guide in (SYSTEM_PROMPT, "".join(DOMAIN_GUIDE)):
        assert "Name a cause\nonly when a tool result shows it" in guide
        assert "keep its default tolerance unless the user asks for a\nprecision" in guide
        assert "report the measured position\nand carry on with the task" in guide
        assert 'never open with "Done" unless every step succeeded' in guide


@pytest.mark.failure("F24", "F29")
def test_every_agent_is_told_to_load_one_group_and_not_to_substitute_an_alternative():
    """Held-out v3: a target outside the joint's limits was refused, and the agent moved the
    joint to its limit instead; the robot fell (F29). The guide also told agents that
    discover_tools may run side by side, which the runtime refuses since F24."""
    from workshop.agents.language import DOMAIN_GUIDE, SYSTEM_PROMPT

    for guide in (SYSTEM_PROMPT, "".join(DOMAIN_GUIDE)):
        assert "do not do the alternative unless\nthe person agrees" in guide
        assert "discover_tools binds one tool group at a time, so call it alone" in guide
        assert "(discover_tools," not in guide


def test_old_tool_results_leave_the_models_context_but_stay_in_the_record(world, monkeypatch):
    from workshop.agents import language

    monkeypatch.setattr(language, "CONTEXT_TRIGGER", 200)
    monkeypatch.setattr(language, "CONTEXT_KEEP", 1)
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("observe"),
            call("simulate", {"seconds": 0.1}),
            AIMessage(content="Observed."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world, "Look at the scene."))
        wait_for(lambda: not runtime.working)
        results = [m for m in model.inputs[-1] if isinstance(m, ToolMessage)]
        assert [m.content == language.CLEARED for m in results] == [True, True, False]
        # The saved record keeps every result in full.
        record = runtime.snapshot()
        assert record.status == "completed" and record.stages[0].result["scene_id"]
    finally:
        runtime.close()


@pytest.mark.failure("F28")
@pytest.mark.parametrize("second_reply_floods", [False, True])
def test_a_reply_with_too_many_calls_runs_none_and_says_so(world, second_reply_floods):
    from workshop.agents.language import CALLS_PER_REPLY

    flood = AIMessage(
        content="",
        tool_calls=[
            {"name": "simulate", "args": {"seconds": 0.1}, "id": f"flood-{i}"}
            for i in range(CALLS_PER_REPLY + 28)
        ],
    )
    model = ToolModel(
        responses=[flood, flood if second_reply_floods else AIMessage(content="Nothing ran.")]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.stages == () and world.snapshot() == before
        if second_reply_floods:
            assert record.status == "failed"
            assert record.message.startswith("The model asked for 40, then 40 tool calls")
        else:
            assert record.status == "completed"
            assert "asked for 40 tool calls at once, so none ran" in model.inputs[-1][-1].text
    finally:
        runtime.close()


@pytest.mark.failure("F24")
def test_the_tools_the_guide_lets_run_side_by_side_are_the_ones_the_runtime_lets_run():
    """The guide once told every agent that discover_tools may run side by side, which the
    runtime refuses (F24): 36 of 48 refused calls in held-out v3 came from it."""
    import re

    from workshop.agents.language import CONDUCT_GUIDE, READ_ONLY

    listed = re.search(r"lookups that change nothing in the scene \(([^)]*)\)", CONDUCT_GUIDE)
    names = [name.strip() for name in re.split(r",|\band\b", listed.group(1))]
    concrete = [name for name in names if name and "*" not in name and "the like" not in name]
    assert concrete and set(concrete) <= READ_ONLY - {"discover_tools"}, concrete
    prefixes = [name.rstrip("*") for name in names if name.endswith("*")]
    assert all(any(tool.startswith(p) for tool in READ_ONLY) for p in prefixes), prefixes


@pytest.mark.failure("F31")
def test_loading_the_loaded_group_again_at_once_is_refused(world):
    """Without memory, a model once loaded the core group 47 times in a row, until the call
    limit; an identical load right after the same one now changes nothing and is refused."""
    model = ToolModel(
        responses=[call("discover_tools"), call("discover_tools"), AIMessage(content="Ok.")]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        first, again = runtime.snapshot().stages
        assert first.status == "succeeded"
        assert again.status == "rejected" and "just gave this answer" in again.message
    finally:
        runtime.close()


@pytest.mark.failure("F31")
def test_a_run_without_memory_is_neither_told_of_it_nor_shown_it(world):
    """The rerun on the first fix found a second path: discovery still listed recall_runs, and
    a run alternated group loads with other reads until the call limit."""
    from workshop.agents.language import MEMORY_RULE

    for memory in (True, False):
        model = ToolModel(responses=[call("discover_tools"), AIMessage(content="Hello.")])
        runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda m=model: m)
        runtime.memory = memory
        try:
            runtime.start(language_request(world, "Hello"))
            wait_for(lambda r=runtime: not r.working)
            assert (MEMORY_RULE in model.inputs[0][0].content) == memory
            (discovery,) = runtime.snapshot().stages
            listed = {tool["name"] for tool in discovery.result["tools"]}
            assert ("recall_runs" in listed) == memory
            assert listed <= set(model.bindings[-1])  # Everything listed can be called.
        finally:
            runtime.close()


@pytest.mark.failure("F11")
@pytest.mark.parametrize(
    ("reply", "announces"),
    [
        # Seen in a benchmark run: the run ended here and the robot never moved.
        ("Robot is at z=0.55, in the air. Let it settle: simulate a few seconds.", True),
        ("Now I'll observe the robot to read its joints.", True),
        ("The hip reached 0.0612 and returned to 0.0011.\nAssumptions:\n- tolerance 0.03", False),
        ("I could not observe the training data from here.", False),
        ("Done. The movement failed: FR_hip_joint stopped 0.0156 short.", False),
    ],
)
def test_announce_only_replies_are_recognized_by_sentence_and_tool_name(reply, announces):
    from workshop.agents.language import CapabilityGate

    tools = {"discover_tools", "observe", "simulate", "move_joints", "ask_user"}
    assert CapabilityGate._announces_action(AIMessage(content=reply), tools) is announces


@pytest.mark.failure("F11")
def test_a_reply_naming_its_next_tool_is_asked_to_make_the_call(world):
    model = ToolModel(
        responses=[
            call("discover_tools"),
            AIMessage(content="Robot is at z=0.55, in the air. Let it settle: simulate 2 seconds."),
            call("simulate", {"seconds": 2}),
            AIMessage(content="Settled on four feet."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.title for s in record.stages] == ["discover_tools", "simulate"]
        assert "announced a next step" in model.inputs[2][-1].content
        assert [c.retry for c in record.model_calls] == [False, False, True, False]
    finally:
        runtime.close()
