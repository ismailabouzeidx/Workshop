"""Provider and network failures: what is retried, what the person is told, what stays put."""

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage
from openrouter.errors import NoResponseError, OpenRouterError
from pydantic import Field
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request, world  # noqa: F401
from test_training import slow_worker
from workshop.agents import language
from workshop.agents.approval import APPROVE
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import transient
from workshop.agents.runtime import AgentRuntime
from workshop.training.service import TrainingService

URL = "https://openrouter.ai/api/v1/chat/completions"


def http_error(status):
    """An OpenRouter SDK error as the provider returns it, with its HTTP status."""
    request = httpx.Request("POST", URL)
    return OpenRouterError(f"HTTP {status}", httpx.Response(status, request=request, text="{}"))


def network_down():
    return httpx.ConnectError("Connection refused", request=httpx.Request("POST", URL))


class FlakyModel(ToolModel):
    """Raises each queued error on successive requests (None lets one through), then
    answers like ToolModel."""

    errors: list = Field(default_factory=list)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.errors and (error := self.errors.pop(0)) is not None:
            raise error
        return await super()._agenerate(messages, stop, run_manager, **kwargs)


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(language, "RETRY_DELAY", 0.01)


def run(session, model, prompt="Look at the scene."):
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(language_request(session, prompt))
        wait_for(lambda: not runtime.working, timeout=30)
        return runtime.snapshot()
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("error", "retried"),
    [
        (http_error(429), True),
        (http_error(503), True),
        (http_error(502), True),
        (network_down(), True),
        (httpx.ReadTimeout("slow", request=httpx.Request("POST", URL)), True),
        (NoResponseError(), True),
        (http_error(401), False),
        (http_error(400), False),
        (http_error(402), False),
        (RuntimeError("Model call limits exceeded: run limit (48/48)."), False),
        (ValueError("bad arguments"), False),
    ],
)
def test_only_the_providers_and_the_networks_failures_are_retried(error, retried):
    assert transient(error) == retried


def test_a_rate_limited_request_is_sent_again_and_both_attempts_are_traced(world):  # noqa: F811
    model = FlakyModel(
        responses=[call("discover_tools"), call("observe"), AIMessage(content="Observed.")],
        errors=[http_error(429)],
    )
    record = run(world, model)
    assert record.status == "completed", record.message
    first, second, *rest = record.model_calls
    assert "429" in first.error and not first.retry
    assert second.error is None and second.retry
    assert [c.tool_calls for c in (second, *rest)] == [("discover_tools",), ("observe",), ()]
    assert [s.title for s in record.stages] == ["discover_tools", "observe"]


def test_a_provider_that_stays_down_ends_the_run_with_what_to_do(world):  # noqa: F811
    before = world.snapshot().scene
    model = FlakyModel(
        responses=[call("discover_tools"), AIMessage(content="Done.")],
        errors=[network_down() for _ in range(language.RETRIES + 1)],
    )
    record = run(world, model)
    assert record.status == "failed"
    assert f"did not answer after {language.RETRIES + 1} attempts" in record.message
    assert "send the request again" in record.message
    assert len(record.model_calls) == language.RETRIES + 1
    assert all(call.error for call in record.model_calls)
    assert record.stages == () and world.snapshot().scene == before


def test_a_rejected_key_is_not_retried(world):  # noqa: F811
    model = FlakyModel(responses=[AIMessage(content="Done.")], errors=[http_error(401)])
    record = run(world, model)
    assert record.status == "failed" and "Check the API key" in record.message
    assert len(record.model_calls) == 1


def test_a_failure_after_tools_ran_keeps_their_record_and_names_the_outage(world):  # noqa: F811
    model = FlakyModel(
        responses=[call("discover_tools"), call("observe"), AIMessage(content="Done.")],
        errors=[None, *(http_error(503) for _ in range(language.RETRIES + 1))],
    )
    record = run(world, model)
    assert record.status == "failed" and "did not answer" in record.message
    assert [(s.title, s.status) for s in record.stages] == [("discover_tools", "succeeded")]


@pytest.mark.failure("F25")
def test_a_question_nobody_answers_lets_the_run_go_on_with_assumptions(world, monkeypatch):  # noqa: F811
    from workshop.agents import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "ANSWER_SECONDS", 0.3)
    model = ToolModel(
        responses=[
            call("ask_user", {"question": "Where should the camera go?", "options": ["Head"]}),
            AIMessage(content="No answer came, so I assumed the head.\n\nAssumptions:\n- head"),
        ]
    )
    record = run(world, model, "Add a camera.")
    assert record.status == "completed" and record.question is None
    (stage,) = record.stages
    assert stage.title == "ask_user" and stage.message == "No answer"
    assert "No answer came" in stage.result["answer"]
    # No answer is not consent: assumptions may fill in details the request left open, but
    # not replace what was asked (in held-out v2, the agent moved a hip to its limit in place
    # of an impossible target after an unanswered question, and the robot fell).
    assert "Do not do something other than what was asked" in stage.result["answer"]


def test_asking_again_after_a_dropped_connection_never_starts_a_second_job(world, tmp_path):  # noqa: F811
    """Claude Code starts training, its connection drops, and the person asks again: the
    job that is training is named, and the person is not asked to approve a second one."""
    import mcp.types as types
    from mcp import Client
    from workshop.agents.mcp_server import build_server

    service = TrainingService(tmp_path / "runs", python=slow_worker(tmp_path, 20))
    runtime = AgentRuntime(SessionEnvironment(world), training=service)
    server = build_server(runtime)
    arguments = {"iterations": 10, "num_envs": 32}

    async def approve(context, params):
        return types.ElicitResult(action="accept", content={"answer": APPROVE})

    async def first():
        async with Client(server, mode="legacy", elicitation_callback=approve) as connected:
            return await connected.call_tool("start_training", arguments)

    async def again():
        # No elicitation: had it reached the approval question, the call would fail asking.
        async with Client(server, mode="legacy") as connected:
            return await connected.call_tool("start_training", arguments)

    try:
        started = asyncio.run(first())
        assert not started.is_error, started.content[0].text
        (job,) = service.jobs()
        assert job.active
        repeated = asyncio.run(again())
        assert repeated.is_error
        text = repeated.content[0].text
        assert str(job.id) in text and "already running" in text
        assert "cannot ask its user" not in text
        assert service.jobs() == (service.get(job.id),)
    finally:
        runtime.close()
        service.close()
