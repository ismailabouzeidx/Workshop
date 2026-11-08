"""Native prompt, real GPU physics, and the Ollama adapter with explicit HTTP fixtures."""

import os
from pathlib import Path

import pytest
from test_desktop import wait_for

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1" or os.getenv("WORKSHOP_TEST_PHYSICS") != "1",
    reason="Enable desktop and physics checks with a working NVIDIA desktop",
)


def test_native_language_prompt_tool_feedback_stop_and_model_setup(qt_app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_language_agent import ToolModel, call, ollama_transport_model, reach_return_model
    from workshop.agents.provider import ModelConnection
    from workshop.desktop.model_connection import ModelConnectionDialog
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    project = create_project(tmp_path, "Language workflow", "go2_check")
    saved = project.file.read_bytes()
    session = SimulationSession(scene=project.document.scene)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=120,
        )
        panel = editor.agent
        assert panel.mode.currentIndex() == 0 and panel.prompt.isVisible()
        assert not panel.target.isVisible() and not panel.run_button.isEnabled()
        panel.budget.setValue(2.5)
        assert panel.preferences.budget_usd() == 2.5
        panel.prompt.setPlainText(
            "Let the Go2 settle, move its front-right hip to 0.08 radians, "
            "then return it to the starting target and report the measured results."
        )
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.time >= 2 and editor.snapshot.contacts >= 4)
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "paused" and not editor.bridge.busy)
        editor.actions["focus"].trigger()
        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        QTest.qWait(100)
        assert editor.grab().save(str(output / "workshop-language.png"))
        dialog = ModelConnectionDialog(ModelConnection(model="", provider="ollama"), editor)
        dialog._accept()
        assert not dialog.result() and "WORKSHOP_AGENT_MODEL" in dialog.error.text()
        dialog.model.setText("test-model")
        dialog._accept()
        assert dialog.result() and dialog.connection.model == "test-model"

        model, requests = ollama_transport_model(session)
        panel.runtime._model_factory = lambda: model
        assert panel.run_button.isEnabled()
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: panel.runtime.working)
        assert not editor.actions["reset"].isEnabled() and not panel.model_button.isEnabled()
        wait_for(lambda: not panel.runtime.working, timeout=60)
        panel.refresh()
        editor.bridge.refresh()
        record = panel.runtime.snapshot()
        assert record.status == "completed", record.message
        assert record.request.budget_usd == 2.5 and record.spent_usd == 0
        assert record.request.prompt in requests[0]["messages"][-1]["content"]
        assert panel.execution.topLevelItemCount() == panel.trace.topLevelItemCount() == 7
        assert panel.reply.isVisible() and record.model_response in panel.reply.toPlainText()
        assert panel.reply.assumed == ()  # The fixture's answer assumed nothing.
        for stage, target in ((record.stages[3], 0.08), (record.stages[5], 0)):
            joint = next(j for j in stage.observation.robot.joints if j.name == "FR_hip_joint")
            assert stage.action.status == "succeeded"
            assert joint.position == pytest.approx(target, abs=0.03) and abs(joint.velocity) <= 0.1
        assert editor.snapshot.status == "paused" and editor.snapshot.contacts >= 4
        assert 0.23 < editor.snapshot.entities[-1].position[2] < 0.32
        assert len(editor.snapshot.entities[-1].bodies) == 13
        assert project.file.read_bytes() == saved and not editor.project_dirty
        (output / "language-transport-fixture-run.json").write_text(
            record.model_dump_json(indent=2)
        )
        editor.actions["focus"].trigger()
        # This screenshot is a UI/physics check; its provider response is a test fixture.
        QTest.qWait(100)
        assert editor.grab().save(str(output / "workshop-language-fixture.png"))
        editor.resize(1000, 680)
        wait_for(lambda: editor.view.width() >= 350)
        QTest.qWait(100)
        assert editor.grab().save(str(output / "workshop-language-compact.png"))
        editor.resize(1440, 900)

        panel.runtime._model_factory = lambda: reach_return_model(session)
        panel.prompt.setPlainText("Move the hip and return, then stop when requested.")
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: editor.snapshot.action is not None and editor.snapshot.action.active)
        action_id = editor.snapshot.action.id
        run_id = panel.runtime.snapshot().id
        QTest.mouseClick(editor.workspace_buttons["scene"], Qt.MouseButton.LeftButton)
        QTest.mouseClick(editor.workspace_buttons["agent"], Qt.MouseButton.LeftButton)
        assert editor.bridge.session is session
        assert panel.runtime.snapshot().id == run_id
        assert editor.snapshot.action.id == action_id
        assert not editor.actions["reset"].isEnabled()
        QTest.mouseClick(panel.stop_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: not panel.runtime.working)
        editor.bridge.refresh()
        assert panel.runtime.snapshot().status == "cancelled"
        assert (
            editor.snapshot.action.id == action_id and editor.snapshot.action.status == "cancelled"
        )
        assert editor.snapshot.status == "paused" and editor.snapshot.episode == 0

        panel.runtime._model_factory = lambda: ToolModel(
            responses=[call("discover_tools")], delay=30
        )
        panel.prompt.setPlainText("Inspect the current scene.")
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: panel.runtime.working)
        QTest.mouseClick(panel.stop_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: not panel.runtime.working, timeout=2)
        assert panel.runtime.snapshot().status == "cancelled"
    finally:
        editor.close()
        assert session.closed and not editor.agent.runtime.working
