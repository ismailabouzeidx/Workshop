"""The running editor hosts the MCP server; a connected agent drives the scene on screen."""

import asyncio
import os
import threading

import pytest
from test_desktop import wait_for

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Enable native desktop checks"
)


def test_connected_agent_drives_the_open_scene_while_the_prompt_waits(
    qt_app, tmp_path, monkeypatch
):
    from mcp import Client
    from mcp.types import Implementation
    from PySide6.QtCore import Qt, QUrl
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from test_session import TestEngine
    from workshop.desktop.model_connection import ModelConnectionDialog
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    project = create_project(tmp_path, "Shared scene", "go2_check")
    session = SimulationSession(scene=project.document.scene, engine_factory=TestEngine)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    panel = editor.agent
    done = threading.Event()
    results = {}

    def drive(url):
        async def go():
            agent = Implementation(name="claude-code", version="2.0")
            # The handshake protocol, as Claude Code speaks it: a session the client ends.
            async with Client(url, client_info=agent, mode="legacy") as client:
                results["observe"] = await client.call_tool("observe", {})
                results["told"] = await client.call_tool(
                    "tell_user", {"request": "Add a second Go2", "message": "Spawning it now."}
                )
                version = results["observe"].structured_content["scene_version"]
                results["spawn"] = await client.call_tool(
                    "spawn_robot", {"scene_version": version, "asset_id": "unitree_go2"}
                )
                # Stay connected until the editor has been looked at.
                await asyncio.to_thread(done.wait, 30)
                results["playing"] = await client.call_tool("observe", {})
                results["paused"] = await client.call_tool("set_playback", {"playing": False})
                # The person asks for something else: a new turn, opened within this call.
                results["next"] = await client.call_tool(
                    "tell_user", {"request": "That is all for now", "message": "Done."}
                )

        asyncio.run(go())

    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=60,
        )
        assert not panel.hosting.enabled and panel.prompt.isEnabled()
        dialog = ModelConnectionDialog(
            panel.runtime.connection, editor, preferences=panel.preferences, hosting=panel.hosting
        )
        dialog.show()
        qt_app.processEvents()
        assert dialog.share.isVisible() and not dialog.command.isVisible()
        dialog.share.setChecked(True)
        assert panel.hosting.enabled and panel.preferences.mcp_hosting()
        port = panel.hosting.server.port
        assert panel.preferences.mcp_port() == port
        command = f"claude mcp add --transport http workshop http://127.0.0.1:{port}/mcp"
        assert dialog.command.isVisible() and dialog.command.text() == command
        assert "127.0.0.1" in dialog.share_status.text()
        QTest.mouseClick(dialog.copy, Qt.MouseButton.LeftButton)
        assert QApplication.clipboard().text() == command and dialog.copy.text() == "Copied"

        agent = threading.Thread(target=drive, args=(panel.hosting.url,), daemon=True)
        agent.start()
        wait_for(lambda: panel.runtime.hosted)
        wait_for(lambda: panel.summary.text().startswith("Claude Code is connected"))
        assert not panel.prompt.isEnabled() and not panel.run_button.isEnabled()
        assert panel.model_button.isEnabled()  # The switch stays reachable.
        assert not editor.actions["spawn"].isEnabled()
        wait_for(lambda: "spawn" in results, timeout=30)
        assert not results["spawn"].is_error, results["spawn"].content[0].text
        assert not results["told"].is_error, results["told"].content[0].text
        # The conversation shows the request the agent relayed and its note, under its name.
        wait_for(lambda: "▸ Thinking" in panel.reply.toPlainText())
        assert "spawn_robot" not in panel.reply.toPlainText()
        panel.reply.anchorClicked.emit(QUrl(f"thinking:{panel.runtime.snapshot().id}"))
        wait_for(lambda: "spawn_robot" in panel.reply.toPlainText())
        shown = panel.reply.toPlainText()
        assert "Add a second Go2" in shown and "Spawning it now." in shown
        assert "Claude Code" in shown and "connected over MCP" not in shown
        wait_for(
            lambda: (
                panel.execution.topLevelItemCount() == 2
                and panel.execution.topLevelItem(1).text(1) == "Succeeded"
            )
        )
        assert panel.execution.topLevelItem(1).text(0).endswith("spawn_robot")
        # The scene changed under the project: the title shows it and closing asks to save.
        wait_for(lambda: editor.project_dirty and editor.isWindowModified())
        assert sum(e.shape == "robot" for e in editor.snapshot.scene.entities) == 2
        wait_for(lambda: editor.actions["play"].isEnabled())
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "running")
        dialog._refresh_share()
        assert dialog.share_status.text().startswith("Claude Code is connected")

        done.set()
        agent.join(10)
        wait_for(lambda: not panel.runtime.hosted)
        wait_for(lambda: panel.prompt.isEnabled())
        assert results["playing"].structured_content["status"] == "running"
        assert results["paused"].structured_content["status"] == "paused"
        assert editor.snapshot.status == "paused"
        assert not results["next"].is_error, results["next"].content[0].text
        record = panel.runtime.snapshot()
        assert record.status == "completed"
        assert record.message == "Claude Code disconnected without calling a tool."
        assert record.outcome == "unchecked"
        wait_for(
            lambda: panel.summary.text().startswith(
                "Completed · not checked · Claude Code disconnected"
            )
        )
        # Each relayed request is its own saved turn, though the next replaced it at once.
        wait_for(lambda: len(panel.conversation.data.turns) == 2)
        first, last = panel.conversation.data.turns
        assert (first.prompt, first.client, first.response) == (
            "Add a second Go2",
            "Claude Code",
            "Spawning it now.",
        )
        assert first.summary.startswith(
            "Claude Code moved on to the next request after 4 tool calls: "
            "observe, spawn_robot, set_playback."
        )
        assert (last.prompt, last.response) == ("That is all for now", "Done.")
        dialog.share.setChecked(False)
        assert not panel.hosting.enabled and not panel.preferences.mcp_hosting()
        assert not dialog.command.isVisible() and dialog.share_status.text().startswith("Off")
        dialog.close()
    finally:
        done.set()
        editor.close()
        assert session.closed and not panel.hosting.enabled


def test_sending_to_claude_code_opens_it_beside_the_scene_with_the_project_served(
    qt_app, tmp_path, monkeypatch
):
    import json

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from test_conversation import record
    from test_session import TestEngine
    from workshop.agents import mcp_clients
    from workshop.desktop.conversation import Conversation
    from workshop.desktop.model_connection import ModelConnectionDialog
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    installed = {"claude": "/fake/bin/claude", "gnome-terminal": "/fake/bin/gnome-terminal"}
    monkeypatch.setattr(mcp_clients, "which", installed.get)
    monkeypatch.delenv("TERMINAL", raising=False)
    project = create_project(tmp_path, "Shared scene", "go2_check")
    session = SimulationSession(scene=project.document.scene, engine_factory=TestEngine)
    saved = Conversation(project.file.parent / ".workshop" / "conversation.json")
    saved.complete(record(prompt="Name the bench", response="Call it Meridian."))
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    panel = editor.agent
    opened = []
    panel.hosting.starter = lambda program, args, cwd: opened.append((program, args, cwd)) or True
    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=60,
        )
        dialog = ModelConnectionDialog(
            panel.runtime.connection, editor, preferences=panel.preferences, hosting=panel.hosting
        )
        dialog.show()
        qt_app.processEvents()
        dialog.provider.setCurrentIndex(dialog.provider.findData("claude-code"))
        assert not dialog.model.isVisible() and not dialog.api_key.isVisible()
        assert dialog.agent_status.isVisible() and "/fake/bin/claude" in dialog.agent_status.text()
        assert dialog.open_agent.isVisible()
        assert dialog.open_agent.text() == "Open Claude Code beside the scene"
        dialog.provider.setCurrentIndex(dialog.provider.findData("codex"))
        assert dialog.agent_status.text().startswith("Not installed")
        dialog.provider.setCurrentIndex(dialog.provider.findData("claude-code"))
        dialog._accept()
        assert dialog.result() and dialog.connection.provider == "claude-code"
        assert panel.preferences.load().provider == "claude-code"
        panel.runtime.connection = dialog.connection
        panel._mode_changed()
        assert panel.model_button.text() == "Claude Code"
        assert panel.run_button.toolTip() == "Open Claude Code with this message"
        panel.prompt.setPlainText("Spawn a second Go2 next to the first.")
        assert panel.run_button.isEnabled()
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        assert panel.hosting.enabled and panel.prompt.toPlainText() == ""
        assert panel.hosting.server.host.prompt == "Spawn a second Go2 next to the first."
        folder = project.file.parent / ".workshop" / "agent"
        context = folder / "recent-conversation.json"
        assert json.loads(context.read_text()) == list(saved.context())
        program, args, cwd = opened[-1]
        assert program == "/fake/bin/gnome-terminal" and cwd == str(folder)
        assert args == [
            f"--working-directory={folder}",
            "--",
            "/fake/bin/claude",
            "Spawn a second Go2 next to the first.",
            "--allowedTools",
            "mcp__workshop",
            "--settings",
            str(folder / "claude-hooks.json"),
            "--mcp-config",
            str(folder / "mcp.json"),
        ]
        notes = (folder / "CLAUDE.md").read_text()
        assert notes.startswith("# Shared scene\n") and "go2_1 (unitree_go2)" in notes
        assert "place_model" in notes and "two quiet minutes" in notes
        registered = json.loads((folder / "mcp.json").read_text())
        assert registered["mcpServers"]["workshop"]["url"] == panel.hosting.url
        hooks = json.loads((folder / "claude-hooks.json").read_text())["hooks"]
        assert hooks["UserPromptSubmit"][0]["hooks"][0]["input"] == {
            "request": "${prompt}",
            "new_turn": True,
        }
        assert hooks["Stop"][0]["hooks"][0]["input"] == {
            "message": "${last_assistant_message}",
            "end_turn": True,
        }
        # A finished terminal turn reaches the project and an already-open terminal.
        reply = record(
            prompt="Where is the bench?", response="By the window.", client="Claude Code"
        )
        reply.profile, reply.active = "language", False
        panel._keep_turn(reply)
        expected = list(panel.conversation.context())
        assert expected[-2]["content"] == "Where is the bench?"
        assert "By the window." in expected[-1]["content"]
        assert json.loads(context.read_text()) == expected
        # Open without Send after a saved turn. Neither this file nor runtime state is the source.
        context.unlink()
        panel.runtime.conversation = ()
        dialog._open_agent()
        assert json.loads(context.read_text()) == expected
        assert panel.hosting.server.host.prompt is None
        assert opened[-1][1][-2:] == ["--mcp-config", str(folder / "mcp.json")]
        assert "/fake/bin/claude" == opened[-1][1][2] and len(opened[-1][1]) == 9
        dialog.close()
    finally:
        editor.close()
        assert session.closed and not panel.hosting.enabled
