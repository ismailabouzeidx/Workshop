"""Image-capable models see camera captures and training pictures; generation revisions
stay bounded and follow the layout report."""

import base64
import io
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image
from test_agent import wait_for
from test_external import managed_asset
from test_language_agent import ToolModel, call
from test_polyhaven import haven  # noqa: F401
from test_session import TestEngine
from workshop.agents import asset_tools, provider
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import capture_message, shorten_earlier_code
from workshop.agents.models import LanguageRequest
from workshop.agents.provider import ModelConnection
from workshop.agents.runtime import AgentRuntime
from workshop.external.models import EnvironmentJob
from workshop.session import SimulationSession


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


def test_captured_images_reach_image_models(tmp_path):
    from workshop.agents.language import LanguageTools

    path = tmp_path / "rgb.png"
    Image.new("RGB", (8, 6), (200, 40, 10)).save(path)
    toolkit = LanguageTools(SimpleNamespace(_vision=True))
    metadata = {"camera_id": "head_cam", "width": 8, "height": 6, "step": 0}
    result = {"rgb_path": str(path), "metadata": metadata}
    toolkit.queue_capture(result)
    message = toolkit.pending_message
    assert result["image"].startswith("The RGB image follows")
    (image,) = images_in([message])
    data = base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,"))
    assert data == path.read_bytes() and "head_cam" in message.content[0]["text"]
    gone = {"rgb_path": str(tmp_path / "gone.png"), "metadata": metadata}
    toolkit.pending_message = None
    toolkit.queue_capture(gone)
    assert gone["image"].startswith("Image unavailable") and toolkit.pending_message is None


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


def generation_runtime():
    return SimpleNamespace(
        environments=Jobs(),
        _owned_environment=None,
        _generations=0,
        _revisions=0,
        _cancel=threading.Event(),
        _observe=lambda: None,
        _lock=threading.Lock(),
        waiting=nullcontext,
        # No spend budget: generation plans by attempts alone.
        generation_fits=lambda **kwargs: None,
        mark_generation=lambda: None,
        budget=lambda: None,
        charge=lambda reply, **call: 0.0,
    )


REQUEST = {"description": "Yard", "authoring_code": "pass"}


def test_revisions_stay_bounded():
    runtime = generation_runtime()
    first = asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    for _ in range(asset_tools.MAX_REVISIONS):
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    assert (runtime._generations, runtime._revisions) == (7, 6)
    with pytest.raises(ValueError, match="6 revisions"):
        asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    assert first["status"] == "ready"


def test_drafts_are_revised_from_the_layout_report():
    runtime = generation_runtime()
    asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)
    asset_tools.invoke_assets(runtime, "generate_environment", REQUEST)  # Nothing to look at first.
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


def test_providers_receive_images():
    import openrouter
    from langchain_ollama import ChatOllama
    from langchain_openrouter import ChatOpenRouter

    png = io.BytesIO()
    Image.new("RGB", (32, 18), (200, 120, 40)).save(png, format="PNG")
    metadata = {"camera_id": "head_cam", "width": 32, "height": 18, "step": 0}
    message = capture_message(metadata, png.getvalue())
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


def test_lookups_may_run_side_by_side_but_not_world_changes(tmp_path, haven):  # noqa: F811
    service, _, _ = managed_asset(tmp_path)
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

    runtime = SimpleNamespace(_trained={}, _generations=3)
    gate = CapabilityGate(SimpleNamespace(runtime=runtime))
    assert gate.allowance(MODEL_CALLS) == MODEL_CALLS + 3 * CALLS_PER_GENERATION


def test_reference_is_seen_by_author_and_can_be_read_alone_by_mcp(tmp_path):
    from workshop.assets import AssetStore, reference_jpeg
    from workshop.scene import SceneReference
    from workshop.worlds.tools import LookRequest, look

    path = tmp_path / "bench.png"
    Image.new("RGBA", (1800, 900), (30, 200, 90, 255)).save(path)
    data = reference_jpeg(path)
    store = AssetStore(tmp_path / "assets")
    reference = SceneReference(**store.add(data, "image/jpeg").model_dump(), filename=path.name)
    session = SimulationSession(engine_factory=TestEngine, assets=store)
    first = session.submit("prepare").result(5)
    model = ToolModel(responses=[AIMessage(content="The provided reference is green.")])
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    runtime.vision = True
    try:
        runtime.start(
            LanguageRequest(
                scene_id=first.scene.id,
                scene_version=first.scene.version,
                episode=first.episode,
                entity_id="world",
                prompt="Inspect the reference.",
                reference=reference,
            )
        )
        wait_for(lambda: not runtime.working, timeout=20)
        assert runtime.snapshot().status == "completed", runtime.snapshot().message
        (block,) = images_in(model.inputs[0])
        assert base64.b64decode(block["image_url"]["url"].split(",")[1]) == data
        _, pictures = look(runtime, LookRequest(views=[], include_reference=True))
        assert pictures == [("User reference", data)]
    finally:
        runtime.close()
        session.close()


def test_critic_compares_the_labeled_input_and_simulated_views():
    from workshop.worlds.critic import critique

    seen = []
    model = SimpleNamespace(
        invoke=lambda messages: (
            seen.extend(messages) or AIMessage(content='{"score": 6, "verdict": "revise"}')
        )
    )
    runtime = SimpleNamespace(
        hosted=False, _model_factory=lambda: model, charge=lambda reply, **call: None
    )
    result = critique(runtime, "Match the photo", [("User reference", b"input"), ("Work", b"view")])
    assert result["verdict"] == "revise"
    blocks = seen[-1].content
    assert [b["text"] for b in blocks if b["type"] == "text"][1:] == ["User reference", "Work"]
    assert [
        base64.b64decode(b["image_url"]["url"].split(",")[1])
        for b in blocks
        if b["type"] == "image_url"
    ] == [b"input", b"view"]
