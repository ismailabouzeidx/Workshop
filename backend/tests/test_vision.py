"""Image-capable models see rendered previews once and may revise ready environments."""

import base64
import hashlib
import io
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from PIL import Image
from pydantic import Field
from test_agent import wait_for
from test_external import managed_asset
from test_language_agent import ToolModel, call
from test_polyhaven import haven  # noqa: F401
from test_session import TestEngine
from workshop.agents import asset_tools, provider
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import preview_message, shorten_earlier_code
from workshop.agents.models import LanguageRequest
from workshop.agents.provider import ModelConnection
from workshop.agents.runtime import AgentRuntime
from workshop.external.models import EnvironmentJob, Preview
from workshop.external.previews import PREVIEW_VIEWS
from workshop.session import SimulationSession


def jpeg(size, color=(200, 120, 40)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def job_with_previews(tmp_path):
    service, job, _ = managed_asset(tmp_path)
    directory = service.root / str(job.id) / "previews"
    directory.mkdir()
    refs = []
    for view, size in PREVIEW_VIEWS.items():
        data = jpeg(size)
        (directory / f"42-{view}.jpg").write_bytes(data)
        refs.append(
            Preview(
                view=view,
                file=f"42-{view}.jpg",
                sha256=hashlib.sha256(data).hexdigest(),
                width=size[0],
                height=size[1],
            )
        )
    variant = job.variants[0].model_copy(update={"previews": tuple(refs)})
    job = job.model_copy(update={"variants": (variant,)})
    service._update(job)
    return service, job


def run(service, model, vision):
    session = SimulationSession(engine_factory=TestEngine)
    initial = session.submit("prepare").result(5)
    runtime = AgentRuntime(
        SessionEnvironment(session), model_factory=lambda: model, environments=service
    )
    runtime.vision = vision
    runtime.start(
        LanguageRequest(
            scene_id=initial.scene.id,
            scene_version=0,
            episode=0,
            entity_id="world",
            prompt="Check the generated environment.",
        )
    )
    wait_for(lambda: not runtime.working, timeout=30)
    return runtime, session


def images_in(messages):
    return [
        block
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
        if isinstance(block, dict) and block.get("type") == "image_url"
    ]


def test_previews_reach_image_models_once(tmp_path):
    service, job = job_with_previews(tmp_path)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call("preview_environment", {"job_id": str(job.id), "seed": 42}),
            call("list_environments"),
            AIMessage(content="The layout matches the request."),
        ]
    )
    runtime, session = run(service, model, vision=True)
    try:
        assert runtime.snapshot().status == "completed", runtime.snapshot().message
        assert "preview_environment" in model.bindings[1]
        shown = model.inputs[2]
        assert isinstance(shown[-1], HumanMessage) and len(images_in(shown)) == 2
        assert isinstance(shown[-2], ToolMessage)  # Images follow the tool result.
        url = images_in(shown)[0]["image_url"]["url"]
        data = base64.b64decode(url.removeprefix("data:image/jpeg;base64,"))
        assert data == service.preview(job.id, 42, "overview")
        assert images_in(model.inputs[3]) == []  # Not resent on later calls.
        assert job.id in runtime._previews_shown
    finally:
        runtime.close()
        session.close()
        service.close()


def test_captured_images_reach_image_models(tmp_path):
    from workshop.agents.language import LanguageTools

    path = tmp_path / "rgb.png"
    Image.new("RGB", (8, 6), (200, 40, 10)).save(path)
    toolkit = LanguageTools(SimpleNamespace(_vision=True))
    metadata = {"camera_id": "head_cam", "width": 8, "height": 6, "step": 0}
    result = {"rgb_path": str(path), "metadata": metadata}
    toolkit.queue_capture(result)
    message, previewed = toolkit.pending_message
    assert previewed is None and result["image"].startswith("The RGB image follows")
    (image,) = images_in([message])
    data = base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,"))
    assert data == path.read_bytes() and "head_cam" in message.content[0]["text"]
    gone = {"rgb_path": str(tmp_path / "gone.png"), "metadata": metadata}
    toolkit.pending_message = None
    toolkit.queue_capture(gone)
    assert gone["image"].startswith("Image unavailable") and toolkit.pending_message is None


def test_text_models_never_get_the_preview_tool(tmp_path):
    service, job = job_with_previews(tmp_path)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call("preview_environment", {"job_id": str(job.id), "seed": 42}),
            AIMessage(content="No images."),
        ]
    )
    runtime, session = run(service, model, vision=False)
    try:
        assert "preview_environment" not in model.bindings[1]
        assert runtime.snapshot().stages[-1].status == "rejected"
        assert all(images_in(inputs) == [] for inputs in model.inputs)
    finally:
        runtime.close()
        session.close()
        service.close()


class Jobs:
    """Generation service double: every job finishes ready immediately."""

    def __init__(self):
        self.jobs = {}

    def start(self, request):
        job = EnvironmentJob(request=request, status="ready")
        self.jobs[job.id] = job
        return job

    def get(self, job_id):
        return self.jobs[job_id]


def generation_runtime(vision):
    return SimpleNamespace(
        environments=Jobs(),
        _owned_environment=None,
        _generations=0,
        _revisions=0,
        _previews_shown=set(),
        _vision=vision,
        _cancel=threading.Event(),
        _observe=lambda: None,
        _lock=threading.Lock(),
        waiting=nullcontext,
        # No spend budget: generation plans by attempts alone.
        generation_fits=lambda **kwargs: None,
        mark_generation=lambda: None,
        budget=lambda: None,
        charge=lambda reply: 0.0,
    )


REQUEST = {"description": "Yard", "authoring_code": "pass"}


def test_revisions_require_seen_photos_and_stay_bounded():
    runtime = generation_runtime(vision=True)
    first = asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    with pytest.raises(ValueError, match="photos"):
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    for _ in range(asset_tools.MAX_REVISIONS):
        runtime._previews_shown.add(runtime._owned_environment)
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    assert (runtime._generations, runtime._revisions) == (7, 6)
    runtime._previews_shown.add(runtime._owned_environment)
    with pytest.raises(ValueError, match="6 revisions"):
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    assert first["status"] == "ready"


def test_text_models_revise_from_the_layout_report():
    runtime = generation_runtime(vision=False)
    asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)  # No look needed.
    assert (runtime._generations, runtime._revisions) == (2, 1)
    runtime._generations = asset_tools.MAX_GENERATIONS
    with pytest.raises(ValueError, match="8 generation attempts"):
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)


def test_only_the_newest_authoring_code_is_kept_in_full():
    def attempt(code):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "generate_environment",
                    "args": {**REQUEST, "authoring_code": code},
                    "id": str(uuid4()),
                }
            ],
        )

    history = [HumanMessage("Build"), attempt("a" * 5000), attempt("b" * 300)]
    shortened = shorten_earlier_code(history)
    assert shortened[1].tool_calls[0]["args"]["authoring_code"].startswith("<5000 characters")
    assert shortened[2].tool_calls[0]["args"]["authoring_code"] == "b" * 300
    assert history[1].tool_calls[0]["args"]["authoring_code"] == "a" * 5000  # Unchanged.


def test_providers_receive_preview_images():
    import openrouter
    from langchain_ollama import ChatOllama
    from langchain_openrouter import ChatOpenRouter

    message = preview_message(str(uuid4()), 42, "editor", [("overview", jpeg((32, 18)))])
    bodies = []

    def ollama(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"model": "m", "done": True, "message": {"role": "assistant", "content": "ok"}},
        )

    ChatOllama(
        model="m",
        base_url="http://127.0.0.1:11434",
        client_kwargs={"transport": httpx.MockTransport(ollama), "trust_env": False},
    ).invoke([message])
    assert bodies[0]["messages"][-1]["images"]

    def router(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "r",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "system_fingerprint": None,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = openrouter.OpenRouter(
        api_key="k",
        server_url="https://openrouter.ai/api/v1",
        client=httpx.Client(transport=httpx.MockTransport(router), trust_env=False),
    )
    ChatOpenRouter(
        model="m", api_key="k", base_url="https://openrouter.ai/api/v1", client=client
    ).invoke([message])
    content = bodies[1]["messages"][-1]["content"]
    assert any(part.get("type") == "image_url" for part in content)


def test_capability_probes_and_override(monkeypatch):
    responses = {
        "get": {"data": {"architecture": {"input_modalities": ["text", "image"]}}},
        "post": {"capabilities": ["completion", "tools"]},
    }

    def fake(kind):
        def request(url, **kwargs):
            return httpx.Response(200, json=responses[kind], request=httpx.Request("GET", url))

        return request

    monkeypatch.setattr(httpx, "get", fake("get"))
    monkeypatch.setattr(httpx, "post", fake("post"))
    assert provider.probe_vision("openrouter", "anthropic/claude", "")
    assert not provider.probe_vision("ollama", "qwen3:1.7b", "http://127.0.0.1:11434")
    monkeypatch.delenv("WORKSHOP_AGENT_VISION")
    provider._VISION.clear()

    def unreachable(url, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", unreachable)
    connection = ModelConnection(model="a/b", provider="openrouter", api_key="k")
    assert not connection.vision() and not provider._VISION  # Failures are not cached.
    monkeypatch.setenv("WORKSHOP_AGENT_VISION", "1")
    assert connection.vision()


class CriticModel(ToolModel):
    """Records the critic's own (tool-less, synchronous) call separately."""

    critic_inputs: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if "art director" in getattr(messages[0], "content", ""):
            self.critic_inputs.append(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_a_blind_critic_scores_a_variant_against_the_request(tmp_path):
    service, job = job_with_previews(tmp_path)
    verdict = {
        "score": 6.4,  # Rounded.
        "verdict": "accept",  # Contradicts the score; the score decides.
        "missing": ["the workbench"] + [f"prop {n}" for n in range(14)],  # Keeps a dozen.
        "problems": ["the shelf floats"],
        "fixes": ["Add a workbench along the north wall", "Drop the shelf to the floor"],
        "summary": "Sparse and bare.",
    }
    model = CriticModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            call("critique_environment", {"job_id": str(job.id), "seed": 42}),
            AIMessage(content="Here is my verdict:\n" + json.dumps(verdict)),
            call("critique_environment", {"job_id": str(job.id), "seed": 42}),
            AIMessage(content="Revising."),
        ]
    )
    runtime, session = run(service, model, vision=True)
    try:
        assert runtime.snapshot().status == "completed", runtime.snapshot().message
        assert "critique_environment" in model.bindings[1]
        (critic_call,) = model.critic_inputs
        system, human = critic_call
        assert "art director" in system.content and "JSON" in system.content
        assert "Check the generated environment" in human.content[0]["text"]  # The request.
        assert "Test floor" in human.content[0]["text"]  # The author's brief.
        assert len(images_in([human])) == 2 and "editor's own renders" in human.content[0]["text"]
        first, second = runtime.snapshot().stages[1], runtime.snapshot().stages[2]
        assert first.status == "succeeded" and first.result["score"] == 6
        assert first.result["verdict"] == "revise" and first.result["look"] == "editor"
        assert first.result["fixes"][0] == "Add a workbench along the north wall"
        assert len(first.result["missing"]) == 12 and first.result["missing"][0] == "the workbench"
        assert second.status == "rejected" and "already has its verdict" in second.message
    finally:
        runtime.close()
        session.close()
        service.close()


def test_lookups_may_run_side_by_side_but_not_world_changes(tmp_path, haven):  # noqa: F811
    service, job = job_with_previews(tmp_path)
    lookups = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_assets", "args": {"query": "crate"}, "id": "one"},
            {"name": "browse_assets", "args": {}, "id": "two"},
        ],
    )
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "assets"}),
            lookups,
            AIMessage(content="Found crates."),
        ]
    )
    runtime, session = run(service, model, vision=False)
    try:
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.status for s in record.stages] == ["succeeded"] * 3
        results = {s.title: s.result for s in record.stages}
        assert results["search_assets"]["assets"][0]["id"] == "fake_crate"
        assert results["browse_assets"]["sections"]
    finally:
        runtime.close()
        session.close()
        service.close()


def test_each_generation_allows_more_calls():
    from workshop.agents.language import CALLS_PER_GENERATION, MODEL_CALLS, CapabilityGate

    runtime = SimpleNamespace(_trained={}, _generations=3, _looks=2)
    gate = CapabilityGate(SimpleNamespace(runtime=runtime))
    from workshop.agents.language import CALLS_PER_LOOK

    assert gate.allowance(MODEL_CALLS) == (
        MODEL_CALLS + 3 * CALLS_PER_GENERATION + 2 * CALLS_PER_LOOK
    )
