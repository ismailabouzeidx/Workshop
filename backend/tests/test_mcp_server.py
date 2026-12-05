"""The MCP server lists the agent's tool contracts and runs them through its runtime."""

import asyncio
import json
import time

import pytest
from test_session import TestEngine, control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import LanguageTools
from workshop.agents.mcp_server import (
    HIDDEN,
    build_server,
    keep_turn,
    open_or_create,
    saving,
    tool_definitions,
)
from workshop.agents.runtime import AgentRuntime
from workshop.agents.tools import ALL_TOOL_CONTRACTS
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession


@pytest.fixture
def world():
    session = SimulationSession(device="cpu", engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


def drive(runtime, steps, **options):
    """Run `steps(client)` against an in-memory client connected to the server."""
    from mcp import Client

    async def go():
        async with Client(build_server(runtime, **options)) as client:
            return await steps(client)

    return asyncio.run(go())


def test_every_contract_is_a_tool_with_its_schema_rules_and_hints():
    tools = {tool.name: tool for tool in tool_definitions()}
    assert set(tools) == {c.name for c in ALL_TOOL_CONTRACTS} - HIDDEN | {"tell_user"}
    # Claude Code lists this one in full from the start instead of behind its tool search.
    assert tools["tell_user"].meta == {"anthropic/alwaysLoad": True}
    assert tools["tell_user"].annotations.read_only_hint is True
    spawn = tools["spawn_robot"]
    assert spawn.input_schema["required"] == ["scene_version", "asset_id"]
    assert "Rules:" in spawn.description
    assert spawn.annotations.read_only_hint is False
    assert tools["observe"].annotations.read_only_hint is True
    assert tools["remove_object"].annotations.destructive_hint is True
    assert tools["search_assets"].annotations.open_world_hint is True


def test_calls_run_through_the_runtime_and_leave_a_record(world):
    runtime = AgentRuntime(SessionEnvironment(world))
    closed = []

    async def steps(client):
        listed = await client.list_tools()
        seen = await client.call_tool("observe", {})
        version = seen.structured_content["scene_version"]
        spawned = await client.call_tool(
            "spawn_robot", {"scene_version": version, "asset_id": "unitree_go2"}
        )
        return listed, seen, spawned, runtime.snapshot()

    listed, seen, spawned, during = drive(
        runtime, steps, client="test agent", on_close=lambda: closed.append(True)
    )
    assert {t.name for t in listed.tools} >= {"observe", "spawn_robot", "generate_environment"}
    assert not seen.is_error and seen.structured_content["scene_version"] == 1
    assert not spawned.is_error
    # The new robot in full, every object in a line.
    (robot,) = spawned.structured_content["changed"]
    robots = [line for line in spawned.structured_content["objects"] if line.endswith(": robot")]
    assert len(robots) == 2 and spawned.structured_content["scene_version"] == 2
    assert during.active and during.model == "test agent" and during.profile == "language"
    record = runtime.snapshot()
    assert [s.title for s in record.stages] == ["observe", "spawn_robot"]
    assert all(s.status == "succeeded" for s in record.stages)
    assert record.status == "completed" and "disconnected" in record.message
    assert record.current_identity.entity_id == robot["id"]
    assert world.snapshot().status == "paused" and closed == [True]


def test_the_agent_shows_the_person_its_request_and_progress(world):
    runtime = AgentRuntime(SessionEnvironment(world))
    with pytest.raises(ValueError, match="No outside agent"):
        runtime.relay(message="Nobody is connected.")

    async def steps(client):
        opened = runtime.snapshot()
        told = await client.call_tool(
            "tell_user",
            {"request": "Add a Go2 by the door", "message": "Looking at the scene first."},
        )
        relayed = runtime.snapshot()
        await client.call_tool("observe", {})
        await client.call_tool("tell_user", {"message": "The scene has one robot."})
        await client.call_tool("tell_user", {"request": "Add a Go2 by the door"})
        first = runtime.snapshot()
        await client.call_tool(
            "tell_user", {"request": "Now light it for evening", "message": "Lights next."}
        )
        empty = await client.call_tool("tell_user", {})
        return opened, told, relayed, first, runtime.snapshot(), empty

    opened, told, relayed, first, second, empty = drive(runtime, steps, client="Claude Code")
    # Before the agent says what it was asked, the run only notes that it connected.
    assert opened.client == "Claude Code" and not opened.prompt_known
    assert opened.request.prompt == "Claude Code connected over MCP."
    assert not told.is_error and told.structured_content == {"shown": True}
    assert relayed.id == opened.id and relayed.prompt_known
    assert relayed.request.prompt == "Add a Go2 by the door"
    # The same request again is the same turn; notes gather in its reply; no stage records them.
    assert first.id == opened.id and [s.title for s in first.stages] == ["observe"]
    assert first.model_response == "Looking at the scene first.\n\nThe scene has one robot."
    # A different request closes that turn and opens the next with the person's words.
    assert second.id != first.id and second.request.prompt == "Now light it for evening"
    assert second.prompt_known and second.model_response == "Lights next." and not second.stages
    ended = next(run for run in runtime.ended() if run.id == first.id)
    assert ended.status == "completed"
    assert ended.message == "Claude Code moved on to the next request after 1 tool call: observe."
    assert empty.is_error and "request, message or both" in empty.content[0].text
    assert runtime.snapshot().id == second.id and not runtime.snapshot().active


def test_terminal_hooks_save_each_prompt_and_final_reply_even_if_the_prompt_repeats(world):
    runtime = AgentRuntime(SessionEnvironment(world))
    prompt = "Build a reading café"
    reply = "The café is ready.\n\nThe Go2 is by the entrance."

    async def steps(client):
        for _ in range(2):
            for args in (
                {"request": prompt, "new_turn": True},
                {"message": "Checking the scene."},
                {"message": reply, "end_turn": True},
            ):
                result = await client.call_tool("tell_user", args)
                assert not result.is_error, result.content[0].text

    drive(runtime, steps, client="Claude Code")
    turns = (*runtime.ended(), runtime.snapshot())
    assert len(turns) == 2 and turns[0].id != turns[1].id
    for turn in turns:
        assert (turn.request.prompt, turn.model_response) == (prompt, reply)
        assert turn.client == "Claude Code" and not turn.active


def test_claude_hook_turns_save_replies_and_share_playback(world, tmp_path):
    from workshop.agents.mcp_server import ToolHost, keep_turn
    from workshop.desktop.conversation import Conversation
    from workshop.projects import create_project

    project = create_project(tmp_path, "Hook chat")
    transcript_path = project.file.parent / ".workshop" / "conversation.json"
    runtime = AgentRuntime(SessionEnvironment(world))
    host = ToolHost(runtime, client="Claude Code", on_turn=lambda run: keep_turn(project, run))

    async def steps(client):
        async def call(name, arguments):
            result = await client.call_tool(name, arguments)
            assert not result.is_error, result.content
            return result.structured_content

        await call("tell_user", {"request": "Control playback", "new_turn": True})
        assert (await call("set_playback", {"playing": True}))["status"] == "running"
        keep_turn(project, runtime.snapshot())
        assert not transcript_path.exists()
        await call("tell_user", {"message": "Playing.", "end_turn": True})
        assert world.snapshot().status == "running"
        assert not runtime.hosted

        await call("tell_user", {"request": "Control playback", "new_turn": True})
        assert (await call("observe", {}))["status"] == "running"
        assert (await call("set_playback", {"playing": False}))["status"] == "paused"
        await call("tell_user", {"message": "Paused.", "end_turn": True})

    drive(runtime, steps, host=host)
    keep_turn(project, runtime.snapshot())
    transcript = Conversation(transcript_path).data
    assert [turn.prompt for turn in transcript.turns] == ["Control playback"] * 2
    assert [turn.response for turn in transcript.turns] == ["Playing.", "Paused."]
    assert all(turn.client == "Claude Code" for turn in transcript.turns)
    assert "Simulation paused." in transcript.turns[-1].summary


def test_missing_camera_hidden_unknown_and_stale_calls_are_error_results(world):
    runtime = AgentRuntime(SessionEnvironment(world))

    async def steps(client):
        return [
            await client.call_tool(name, arguments)
            for name, arguments in (
                ("capture_camera", {"camera_id": "cam"}),
                ("ask_user", {"question": "Which?"}),
                ("nope", {}),
                ("spawn_robot", {"scene_version": 99, "asset_id": "unitree_go2"}),
            )
        ]

    missing_camera, hidden, unknown, stale = drive(runtime, steps)
    assert missing_camera.is_error and "No scene camera named" in missing_camera.content[0].text
    assert hidden.is_error and "own user" in hidden.content[0].text
    assert unknown.is_error and "no tool named nope" in unknown.content[0].text
    assert stale.is_error
    stages = runtime.snapshot().stages
    assert [s.title for s in stages] == ["capture_camera", "spawn_robot"]
    assert all(s.status in ("rejected", "failed") for s in stages)
    assert world.snapshot().scene.version == 1  # Nothing changed the world.


def test_a_tool_in_two_groups_runs_under_a_group_that_holds_it(world):
    """add_object, update_object, remove_object and list_objects are in world and in the
    small objects group; over MCP each still runs under world, the first that lists it."""
    from workshop.agents.mcp_server import GROUP_OF
    from workshop.agents.tools import TOOL_GROUPS

    assert all(name in {c.name for c in TOOL_GROUPS[g]} for name, g in GROUP_OF.items())
    assert {GROUP_OF[c.name] for c in TOOL_GROUPS["objects"]} == {"world"}
    runtime = AgentRuntime(SessionEnvironment(world))

    async def steps(client):
        version = (await client.call_tool("observe", {})).structured_content["scene_version"]
        box = {"id": "box", "shape": "box", "size": [0.3, 0.3, 0.3], "position": [1, 0, 0.15]}
        added = await client.call_tool("add_object", {"scene_version": version, **box})
        moved = await client.call_tool(
            "update_object",
            {"scene_version": version + 1, "entity_id": "box", "position": [1.2, 0, 0.15]},
        )
        return added, moved, await client.call_tool("list_objects", {})

    for result in drive(runtime, steps):
        assert not result.is_error, result.content[0].text
    (box,) = [e for e in world.snapshot().scene.entities if e.id == "box"]
    assert box.position[0] == pytest.approx(1.2)


def test_a_second_agent_cannot_take_over_a_connected_runtime(world):
    runtime = AgentRuntime(SessionEnvironment(world))

    async def steps(client):
        from mcp import Client

        with pytest.raises(Exception, match="connected"):
            async with Client(build_server(runtime)):
                pass
        return await client.call_tool("observe", {})

    assert not drive(runtime, steps).is_error
    assert runtime.snapshot().status == "completed"


def test_the_stdio_server_saves_its_project_after_each_call_that_changes_the_scene(world, tmp_path):
    project = open_or_create(tmp_path / "demo")
    keep = saving(project, lambda: world)
    keep()  # The world's scene is not the new project's yet.
    assert load_scene(project) == (world.snapshot().scene.id, 1)
    written = project.file.stat().st_mtime_ns
    keep()  # Nothing changed: nothing is written.
    assert project.file.stat().st_mtime_ns == written
    spawn = SpawnRobot(scene_version=1, asset_id="unitree_go2")
    world.submit(spawn).result(timeout=120)
    keep()
    assert load_scene(project) == (world.snapshot().scene.id, 2)


def load_scene(project):
    scene = json.loads(project.file.read_text())["scene"]
    return scene["id"], scene["version"]


def test_the_stdio_server_keeps_a_finished_run_in_the_project_conversation(world, tmp_path):
    """No Agent panel saves the turn over stdio, so the server does: the editor then opens
    the project on what the outside agent did."""
    from workshop.desktop.conversation import Conversation

    project = open_or_create(tmp_path / "demo")
    file = project.file.parent / ".workshop" / "conversation.json"
    runtime = AgentRuntime(SessionEnvironment(world))

    async def steps(client):
        result = await client.call_tool("observe", {})
        keep_turn(project, runtime.snapshot())  # Still running: nothing to keep yet.
        return result

    assert not drive(runtime, steps).is_error
    assert not file.exists()
    keep_turn(project, runtime.snapshot())
    keep_turn(project, runtime.snapshot())  # The same run is kept once.
    (turn,) = Conversation(file).data.turns
    assert turn.prompt == "" and turn.client == "MCP client"
    assert turn.status == "completed"
    assert turn.summary.endswith("after 1 tool call: observe.")


def test_open_or_create_makes_a_project_folder(tmp_path):
    project = open_or_create(tmp_path / "demo")
    assert project.file == tmp_path / "demo" / "project.workshop"
    assert open_or_create(tmp_path / "demo").document.name == project.document.name
    with pytest.raises(ValueError, match="does not exist"):
        open_or_create(tmp_path / "missing.workshop")


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "The condition did not come true in time"
        time.sleep(0.02)


async def settle(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    return predicate()


def test_loopback_server_hosts_a_handshake_client_on_127_0_0_1_only(world):
    import socket

    import httpx
    from mcp import Client
    from mcp.types import Implementation
    from workshop.agents.mcp_server import LoopbackServer

    runtime = AgentRuntime(SessionEnvironment(world))
    server = LoopbackServer(runtime)
    port = server.start()
    try:
        assert server.running and server.address == ("127.0.0.1", port)
        assert server.url == f"http://127.0.0.1:{port}/mcp"
        # The SDK's transport security turns away the requests a web page could forge.
        initialize = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "probe", "version": "0"},
            },
        }
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        with httpx.Client() as http:
            foreign = http.post(
                server.url, json=initialize, headers={**headers, "Host": f"evil.example:{port}"}
            )
            assert foreign.status_code == 421
            cross = http.post(
                server.url, json=initialize, headers={**headers, "Origin": "http://evil.example"}
            )
            assert cross.status_code == 403
        assert not runtime.hosted and server.client is None
        # The message the user sent from the editor is the run's request.
        server.host.prompt = "Build a kitchen."
        seen = []

        async def go():
            agent = Implementation(name="claude-code", version="2.0")
            async with Client(server.url, client_info=agent, mode="legacy") as client:
                # The handshake opened the run: the editor shows the client before any call.
                assert await settle(lambda: runtime.hosted)
                record = runtime.snapshot()
                seen.append((server.client, record.model, record.request.prompt))
                listed = await client.list_tools()
                result = await client.call_tool("observe", {})
                return listed, result

        listed, result = asyncio.run(go())
        assert {t.name for t in listed.tools} >= {"observe", "spawn_robot"}
        assert not result.is_error and result.structured_content["scene_version"] == 1
        assert seen == [("Claude Code", "Claude Code", "Build a kitchen.")]
        assert server.host.prompt is None
        # The client's DELETE ended its session, and with it the hosted run.
        wait_until(lambda: not runtime.hosted)
        record = runtime.snapshot()
        assert record.status == "completed" and server.client is None
        assert record.message == "Claude Code disconnected after 1 tool call: observe."
        assert [s.title for s in record.stages] == ["observe"]
    finally:
        server.stop()
    assert not server.running
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_a_session_less_client_holds_the_run_by_its_calls_until_it_goes_quiet(world, monkeypatch):
    from mcp import Client
    from mcp.types import Implementation
    from workshop.agents import mcp_server
    from workshop.agents.mcp_server import LoopbackServer

    monkeypatch.setattr(mcp_server, "IDLE_SECONDS", 1)
    runtime = AgentRuntime(SessionEnvironment(world))
    server = LoopbackServer(runtime)
    server.start()
    try:

        async def go():
            one = Implementation(name="claude-code", version="2.0")
            two = Implementation(name="other-agent", version="1.0")
            # The SDK's default mode speaks 2026-07-28: no handshake, no session.
            async with Client(server.url, client_info=one) as first:
                listed = await first.list_tools()
                before = runtime.hosted
                await first.call_tool("observe", {})
                during = (runtime.hosted, server.client)
                async with Client(server.url, client_info=two) as second:
                    refused = await second.call_tool("observe", {})
                again = await first.call_tool("observe", {})
            return listed, before, during, refused, again

        listed, before, during, refused, again = asyncio.run(go())
        assert len(listed.tools) > 10 and before is False and during == (True, "Claude Code")
        assert refused.is_error and "Claude Code is connected" in refused.content[0].text
        assert not again.is_error and runtime.hosted
        # Nothing but silence ends a session-less client's hold on the scene.
        wait_until(lambda: not runtime.hosted)
        record = runtime.snapshot()
        assert record.status == "completed"
        assert record.message == "Claude Code went idle after 2 tool calls: observe."
        assert [s.title for s in record.stages] == ["observe", "observe"]
    finally:
        server.stop()


def test_loopback_server_prefers_its_remembered_port(world):
    from workshop.agents.mcp_server import LoopbackServer

    runtime = AgentRuntime(SessionEnvironment(world))
    first = LoopbackServer(runtime)
    port = first.start()
    # Another editor asking for the same remembered port gets a free one instead.
    other = LoopbackServer(runtime, port=port)
    try:
        assert other.start() != port
    finally:
        other.stop()
    # The remembered port itself serves again once it is free.
    first.stop()
    first = LoopbackServer(runtime, port=port)
    try:
        assert first.start() == port
    finally:
        first.stop()
    assert not first.running and runtime.snapshot() is None


def test_queued_pictures_are_returned_over_mcp_once(world):
    from langchain_core.messages import HumanMessage
    from workshop.agents.language import LanguageTools
    from workshop.agents.mcp_server import ToolHost

    runtime = AgentRuntime(SessionEnvironment(world))
    host = ToolHost(runtime)
    host.tools = LanguageTools(runtime)
    host.tools.pending_message = HumanMessage(
        content=[
            {"type": "text", "text": "The robot in training."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        ]
    )
    pictures = host._pictures()
    assert [block.type for block in pictures] == ["text", "image"]
    assert pictures[1].mime_type == "image/jpeg" and pictures[1].data == "AAAA"
    assert host.tools.pending_message is None and host._pictures() == []


def test_a_tools_question_goes_to_the_connected_clients_user(world, monkeypatch):
    """Over stdio no Agent panel shows download_robot's question, so it goes to the
    client's user by elicitation; a client that cannot ask is refused at once."""
    from types import SimpleNamespace

    import mcp.types as types
    from mcp import Client
    from workshop import robot_library

    monkeypatch.setattr(
        robot_library, "description", lambda key: SimpleNamespace(maker="Maker", robot=key)
    )
    installed = []

    def download(name, cancel):
        installed.append(name)
        return SimpleNamespace(
            asset_id=f"menagerie_{name}", description_id=name, commit="c", license="MIT"
        )

    monkeypatch.setattr(robot_library, "download", download)
    asked = []

    async def elicit(context, params):
        asked.append(params)
        return types.ElicitResult(action="accept", content={"answer": "Maker b"})

    async def go(**client):
        # A handshake client, as over stdio: a session-less one has no channel back.
        runtime = AgentRuntime(SessionEnvironment(world))
        async with Client(build_server(runtime), mode="legacy", **client) as connected:
            return await connected.call_tool("download_robot", {"candidates": ["a", "b"]})

    chosen = asyncio.run(go(elicitation_callback=elicit))
    assert not chosen.is_error and chosen.structured_content["status"] == "installed"
    assert installed == ["b"]
    options = asked[0].requested_schema["properties"]["answer"]["enum"]
    assert options == ["Maker a", "Maker b"]  # Cancel is the client's own decline.
    started = time.monotonic()
    refused = asyncio.run(go())
    assert refused.is_error and "cannot ask its user" in refused.content[0].text
    assert time.monotonic() - started < 10 and installed == ["b"]


def test_a_long_call_reports_progress_so_clients_do_not_abort_it(world, monkeypatch):
    from workshop.agents import mcp_server

    monkeypatch.setattr(mcp_server, "PROGRESS_SECONDS", 0.05)
    runtime = AgentRuntime(SessionEnvironment(world))
    observe = LanguageTools.invoke

    async def slow(self, name, arguments):
        await asyncio.sleep(0.3)  # A Blender build or training wait, shortened.
        return await observe(self, name, arguments)

    monkeypatch.setattr(LanguageTools, "invoke", slow)
    reported = []

    async def progress(value, total, message):
        reported.append((value, message))

    async def steps(client):
        return await client.call_tool("observe", {}, progress_callback=progress)

    result = drive(runtime, steps)
    assert not result.is_error and len(reported) >= 2
    assert [v for v, _ in reported] == sorted(v for v, _ in reported)
    assert reported[0][1].startswith("observe is still working after")
    # Over the editor's HTTP server too, as Claude Code calls it.
    from mcp import Client
    from workshop.agents.mcp_server import LoopbackServer

    reported.clear()
    server = LoopbackServer(AgentRuntime(SessionEnvironment(world)))
    server.start()

    async def over_http():
        async with Client(server.url, mode="legacy") as client:
            return await client.call_tool("observe", {}, progress_callback=progress)

    try:
        assert not asyncio.run(over_http()).is_error and len(reported) >= 2
    finally:
        server.stop()
