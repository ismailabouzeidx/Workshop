"""Opt-in complete task through the native controls and real mjlab world."""

import os
from pathlib import Path

import pytest
from test_desktop import wait_for

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1" or os.getenv("WORKSHOP_TEST_PHYSICS") != "1",
    reason="Enable desktop and physics checks with a working NVIDIA desktop",
)


def test_native_agent_workflow_repeats_and_stops_real_go2(qt_app, tmp_path, monkeypatch):
    import json

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    project = create_project(tmp_path, "Go2 joint check", "go2_check")
    original = project.file.read_bytes()
    session = SimulationSession(scene=project.document.scene)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
    output.mkdir(parents=True, exist_ok=True)
    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=120,
        )
        editor.agent.mode.setCurrentIndex(1)
        assert editor.selected_id == "go2_1" and editor.agent.run_button.isEnabled()
        editor.actions["focus"].trigger()
        for attempt in range(2):
            QTest.mouseClick(editor.agent.run_button, Qt.MouseButton.LeftButton)
            wait_for(lambda: editor.agent.runtime.working)
            assert not editor.actions["reset"].isEnabled()
            assert not editor.actions["play"].isEnabled()
            assert not editor.actions["spawn"].isEnabled()
            wait_for(lambda: not editor.agent.runtime.working, timeout=60)
            wait_for(lambda: editor.agent._record is not None and not editor.agent._record.active)
            editor.bridge.refresh()
            record = editor.agent.runtime.snapshot()
            assert record.status == "succeeded", record.message
            assert all(s.status == "succeeded" for s in record.stages)
            assert editor.snapshot.status == "paused" and editor.snapshot.contacts >= 4
            assert 0.23 < editor.snapshot.entities[-1].position[2] < 0.32
            assert len(editor.snapshot.entities[-1].bodies) == 13
            for stage, target in ((record.stages[2], 0.08), (record.stages[3], 0)):
                joint = next(j for j in stage.observation.robot.joints if j.name == "FR_hip_joint")
                assert joint.position == pytest.approx(target, abs=0.03)
                assert abs(joint.velocity) <= 0.1 and stage.action.status == "succeeded"
            assert editor.agent.trace.topLevelItemCount() == 5
            assert project.file.read_bytes() == original and not editor.project_dirty
            if attempt == 0:
                assert editor.agent.export.isEnabled()
                exported = tmp_path / "run.json"
                monkeypatch.setattr(
                    QFileDialog, "getSaveFileName", lambda *args: (str(exported), "")
                )
                QTest.mouseClick(editor.agent.export, Qt.MouseButton.LeftButton)
                saved = json.loads(exported.read_text())
                assert saved["id"] == str(record.id) and saved["status"] == "succeeded"
                assert saved["backend"] == "mjlab" and saved["timestep"] == pytest.approx(1 / 240)
                editor.actions["focus"].trigger()
                QTest.qWait(80)
                assert editor.grab().save(str(output / "workshop-agent.png"))
                (output / "workshop-agent-run.json").write_text(record.model_dump_json(indent=2))
                (output / "workshop-agent-state.json").write_text(
                    editor.snapshot.model_dump_json(indent=2)
                )
                editor.resize(1000, 680)
                QTest.qWait(80)
                assert editor.view.width() >= 350
                assert editor.grab().save(str(output / "workshop-agent-compact.png"))
                editor.resize(1440, 900)
        QTest.mouseClick(editor.agent.run_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: editor.snapshot.action is not None and editor.snapshot.action.active)
        before = editor.snapshot.steps
        QTest.mouseClick(editor.agent.stop_button, Qt.MouseButton.LeftButton)
        wait_for(lambda: not editor.agent.runtime.working)
        editor.bridge.refresh()
        assert editor.agent.runtime.snapshot().status == "cancelled"
        assert editor.snapshot.status == "paused" and editor.snapshot.steps >= before
        assert editor.snapshot.action.status == "cancelled"
        assert editor.snapshot.episode == 0
        editor.actions["reset"].trigger()
        wait_for(lambda: editor.snapshot.episode == 1 and not editor.bridge.busy)
        assert "Previous episode" in editor.agent.summary.text()
    finally:
        editor.close()
        assert session.closed and not editor.agent.runtime.working
