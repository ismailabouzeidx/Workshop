"""Claude Code and Codex as agents on the user's own plan: what they are told, how they open."""

import asyncio
import json
import shlex

import pytest
from test_session import TestEngine, control
from workshop.agents import mcp_clients
from workshop.agents.language import DOMAIN_GUIDE, LOOP_RULES, SYSTEM_PROMPT
from workshop.agents.mcp_clients import (
    CLIENTS,
    agent_guide,
    command,
    project_notes,
    terminal_command,
    write_context,
)
from workshop.agents.mcp_server import INSTRUCTIONS
from workshop.agents.provider import ModelConnection
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession

URL = "http://127.0.0.1:5/mcp"


@pytest.fixture
def world():
    session = SimulationSession(device="cpu", engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


def test_the_guide_is_the_loop_method_without_the_loop_mechanics():
    guide = agent_guide()
    assert guide.startswith(INSTRUCTIONS)
    # The built-in prompt is the loop's rules around the same shared method.
    assert SYSTEM_PROMPT.startswith(LOOP_RULES)
    assert all(part in SYSTEM_PROMPT for part in DOMAIN_GUIDE)
    for phrase in (
        "place_model",
        "wait_for_training",
        "spawn_robot selects the new robot",
        "check_world",
    ):
        assert phrase in guide
    assert "Before using other tools, call discover_tools" not in guide
    assert "Assumptions:" not in guide
    assert len(guide.encode()) < 32 * 1024  # Codex stops reading project notes at 32 KiB.


def test_context_folder_tells_the_agent_about_the_project_and_registers_the_server(tmp_path, world):
    notes = project_notes(
        "claude-code", "Demo", tmp_path / "demo", world.snapshot(), (False, "no Blender")
    )
    folder = write_context(tmp_path / "agent", URL, notes)
    claude = (folder / "CLAUDE.md").read_text()
    assert claude == (folder / "AGENTS.md").read_text()
    assert claude.startswith("# Demo\n") and "go2_1 (unitree_go2)" in claude
    assert "not available: no Blender" in claude and "physics on cpu" in claude
    assert "Call observe first" in claude and "place_model" in claude
    assert json.loads((folder / "mcp.json").read_text()) == {
        "mcpServers": {"workshop": {"type": "http", "url": URL}}
    }


def test_command_lines_put_the_prompt_where_each_agent_reads_it(tmp_path, monkeypatch):
    monkeypatch.setattr(
        mcp_clients,
        "which",
        lambda name: f"/fake/bin/{name}" if name in ("claude", "codex") else None,
    )
    folder = tmp_path / "agent"
    # Claude Code's --mcp-config takes every argument after it, so the prompt comes first.
    assert command("claude-code", folder, URL, "Build a kitchen") == [
        "/fake/bin/claude",
        "Build a kitchen",
        "--allowedTools",
        "mcp__workshop",
        "--settings",
        str(folder / "claude-hooks.json"),
        "--mcp-config",
        str(folder / "mcp.json"),
    ]
    assert command("claude-code", folder, URL) == [
        "/fake/bin/claude",
        "--allowedTools",
        "mcp__workshop",
        "--settings",
        str(folder / "claude-hooks.json"),
        "--mcp-config",
        str(folder / "mcp.json"),
    ]
    assert command("codex", folder, URL, "Build a kitchen") == [
        "/fake/bin/codex",
        "--cd",
        str(folder),
        "-c",
        f'mcp_servers.workshop.url="{URL}"',
        "Build a kitchen",
    ]
    assert CLIENTS["claude-code"].register_line(URL) == (
        f"claude mcp add --transport http workshop {URL}"
    )
    assert CLIENTS["codex"].register_line(URL) == f"codex mcp add workshop --url {URL}"
    monkeypatch.setattr(mcp_clients, "which", lambda name: None)
    with pytest.raises(ValueError, match="Codex is not installed"):
        command("codex", folder, URL)


def test_terminal_wrapping_per_platform(tmp_path, monkeypatch):
    argv = ["/fake/bin/claude", "--mcp-config", "x.json"]
    installed = {"gnome-terminal": "/usr/bin/gnome-terminal", "kitty": "/usr/bin/kitty"}
    monkeypatch.setattr(mcp_clients, "which", installed.get)
    assert terminal_command(argv, tmp_path, platform="linux", environ={}) == [
        "/usr/bin/gnome-terminal",
        f"--working-directory={tmp_path}",
        "--",
        *argv,
    ]
    assert terminal_command(argv, tmp_path, platform="linux", environ={"TERMINAL": "kitty"}) == [
        "/usr/bin/kitty",
        "--directory",
        str(tmp_path),
        *argv,
    ]
    opened = terminal_command(argv, tmp_path, platform="darwin", environ={})
    assert opened[:3] == ["open", "-a", "Terminal"]
    script = (tmp_path / "open-agent.command").read_text()
    assert f"cd {shlex.quote(str(tmp_path))}" in script
    assert "exec /fake/bin/claude --mcp-config x.json" in script
    assert terminal_command(argv, tmp_path, platform="win32", environ={}) == [
        "cmd",
        "/c",
        "start",
        "",
        "/D",
        str(tmp_path),
        *argv,
    ]
    monkeypatch.setattr(mcp_clients, "which", lambda name: None)
    with pytest.raises(ValueError, match="No terminal emulator"):
        terminal_command(argv, tmp_path, platform="linux", environ={})


def test_a_cli_agent_connection_needs_the_executable_and_has_no_model(monkeypatch):
    connection = ModelConnection(provider="claude-code", model="")
    assert connection.label == "Claude Code" and connection.hosts_agent
    monkeypatch.setattr(mcp_clients, "which", lambda name: None)
    with pytest.raises(ValueError, match="Claude Code is not installed"):
        connection.validate()
    monkeypatch.setattr(mcp_clients, "which", lambda name: "/fake/bin/claude")
    connection.validate()
    with pytest.raises(ValueError, match="no model to call"):
        connection.build()
    assert not ModelConnection(provider="ollama", model="x").hosts_agent
    assert ModelConnection(provider="codex", model="").label == "Codex"


def test_hosted_runs_carry_the_remembered_training_budget(world):
    from mcp import Client
    from mcp.types import Implementation
    from workshop.agents.environment import SessionEnvironment
    from workshop.agents.mcp_server import LoopbackServer
    from workshop.agents.runtime import AgentRuntime

    runtime = AgentRuntime(SessionEnvironment(world))
    server = LoopbackServer(runtime, training_hours=5.5)
    server.start()
    try:

        async def go():
            agent = Implementation(name="claude-code", version="1")
            async with Client(server.url, client_info=agent, mode="legacy") as client:
                await client.call_tool("observe", {})
                return runtime.snapshot().request.training_hours, client.instructions

        hours, instructions = asyncio.run(go())
        assert hours == 5.5
        assert "place_model" in instructions  # The server tells any client the method.
    finally:
        server.stop()
