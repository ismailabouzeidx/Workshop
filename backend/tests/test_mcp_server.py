"""The MCP server lists the agent's tool contracts and runs them through its runtime."""

import asyncio

import pytest
from test_session import TestEngine, control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.mcp_server import HIDDEN, build_server, open_or_create, tool_definitions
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
    assert set(tools) == {c.name for c in ALL_TOOL_CONTRACTS} - HIDDEN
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
    robots = [e for e in spawned.structured_content["scene"]["entities"] if e["shape"] == "robot"]
    assert len(robots) == 2 and spawned.structured_content["scene_version"] == 2
    assert during.active and during.model == "test agent" and during.profile == "language"
    record = runtime.snapshot()
    assert [s.title for s in record.stages] == ["observe", "spawn_robot"]
    assert all(s.status == "succeeded" for s in record.stages)
    assert record.status == "completed" and "disconnected" in record.message
    assert record.current_identity.entity_id == robots[-1]["id"]
    assert world.snapshot().status == "paused" and closed == [True]


def test_unsupported_hidden_unknown_and_stale_calls_are_error_results(world):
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

    unsupported, hidden, unknown, stale = drive(runtime, steps)
    assert unsupported.is_error and "unsupported" in unsupported.content[0].text
    assert hidden.is_error and "own user" in hidden.content[0].text
    assert unknown.is_error and "no tool named nope" in unknown.content[0].text
    assert stale.is_error
    stages = runtime.snapshot().stages
    assert [s.title for s in stages] == ["capture_camera", "spawn_robot"]
    assert all(s.status in ("rejected", "failed") for s in stages)
    assert world.snapshot().scene.version == 1  # Nothing changed the world.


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


def test_open_or_create_makes_a_project_folder(tmp_path):
    project = open_or_create(tmp_path / "demo")
    assert project.file == tmp_path / "demo" / "project.workshop"
    assert open_or_create(tmp_path / "demo").document.name == project.document.name
    with pytest.raises(ValueError, match="does not exist"):
        open_or_create(tmp_path / "missing.workshop")
