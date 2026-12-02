"""Native training tools, progress, cancellation, and measured rollout replay."""

import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from langchain_core.messages import AIMessage
from test_desktop import approve_in_panel, wait_for
from test_language_agent import ToolModel, call

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1"
    or os.getenv("WORKSHOP_TEST_PHYSICS") != "1"
    or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires native NVIDIA desktop and real training",
)


def test_native_training_job_and_evaluation_replay(qt_app, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession
    from workshop.training.models import TrainingRequest

    project = create_project(tmp_path, "Go2 learning", "go2_check")
    session = SimulationSession(scene=project.document.scene)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    output = Path("artifacts/training-desktop")
    output.mkdir(exist_ok=True)
    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=120,
        )
        panel = editor.agent
        before = session.snapshot()
        panel.prompt.setPlainText(
            "Train a policy to teach the Go2 to walk, using 30 iterations "
            "and 32 environments for a smoke check."
        )
        panel.runtime._model_factory = lambda: ToolModel(
            responses=[
                call("discover_tools"),
                call("observe"),
                call("start_training", {"iterations": 30, "num_envs": 32}),
                AIMessage(content="Training started. The Training tab will report evaluation."),
            ]
        )
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        approve_in_panel(panel)  # The person approves the GPU time.
        wait_for(
            lambda: not panel.runtime.working and panel.runtime.snapshot() is not None, timeout=30
        )
        assert panel.runtime.snapshot().status == "completed"
        training = panel.training_panel
        panel.tabs.setCurrentWidget(training)
        training.refresh()
        assert training.jobs.count() == 1 and training.cancel.isEnabled()
        assert training.watch.isEnabled()
        QTest.mouseClick(training.watch, Qt.MouseButton.LeftButton)
        watch = training._watch
        wait_for(lambda: watch.view.isValid() and watch.sample is not None, timeout=120)
        assert panel.runtime.training.get(watch.job_id).active
        first_step = watch.sample.step
        wait_for(lambda: watch.sample.step > first_step)
        assert len(watch.view.states[-1].joints) == 12
        assert len(watch.view.states[-1].bodies) == 13
        # MuJoCo's render kinematics must agree with mjlab's measured link poses.
        for body in watch.sample.bodies:
            rendered = watch.view.data.body(f"go2_1/{body.name}")
            np.testing.assert_allclose(rendered.xpos, body.position, atol=2e-5)
        watch._toggle()
        frozen_step = watch.sample.step
        wait_for(lambda: panel.runtime.training.preview(watch.job_id).step > frozen_step)
        assert watch.sample.step == frozen_step
        assert "job continues" in watch.status.text()
        watch._toggle()
        assert watch.sample.step > frozen_step
        QTest.qWait(100)
        assert watch.grab().save(str(output / "live-training.png"))
        watch.close()
        wait_for(lambda: training._watch is None)
        assert panel.runtime.training.get(training.jobs.currentData()).active
        panel._inspect_tools()
        inspector = panel.tool_inspector
        from workshop.agents.tools import ALL_TOOL_CONTRACTS

        assert inspector.tools.topLevelItemCount() == len(ALL_TOOL_CONTRACTS)
        assert inspector._items["start_training"].text(1) == "Busy"
        inspector.tools.setCurrentItem(inspector._items["start_training"])
        QTest.qWait(100)
        assert inspector.grab().save(str(output / "training-tools.png"))
        inspector.close()
        job_id = training.jobs.currentData()
        wait_for(lambda: not panel.runtime.training.get(job_id).active, timeout=240)
        job = panel.runtime.training.get(job_id)
        assert job.status == "succeeded", job.message
        training.refresh()
        assert training.progress.value() == 30 and training.replay.isEnabled()
        assert not training.cancel.isEnabled() and "did not pass" in training.summary.text()
        # The task's own measures, each beside the untrained policy's.
        evidence = training.evidence.toPlainText()
        assert "Task evaluation · Did not pass" in evidence and "Requirements" in evidence
        assert "Velocity error:" in evidence and "untrained" in evidence and "✗" in evidence
        # The evaluation video exports wherever the person chooses.
        from PySide6.QtWidgets import QFileDialog

        exported = tmp_path / "walk.mp4"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(exported), "")
        )
        assert training.export.isEnabled()
        QTest.mouseClick(training.export, Qt.MouseButton.LeftButton)
        assert exported.read_bytes() == Path(job.video).read_bytes()
        assert "Exported the evaluation video" in training.summary.text()
        assert (
            session.snapshot().steps == before.steps
            and session.snapshot().episode == before.episode
        )
        QTest.mouseClick(training.replay, Qt.MouseButton.LeftButton)
        replay = training._replay
        wait_for(lambda: replay and replay.view.isValid() and not replay.view.loading)
        wait_for(lambda: replay.index > 10)
        assert len(replay.view.states[-1].joints) == 12
        assert len(replay.view.states[-1].bodies) == 13
        replay._toggle()
        QTest.qWait(100)
        assert replay.grab().save(str(output / "evaluation-replay.png"))
        replay.close()
        QTest.qWait(100)
        assert editor.grab().save(str(output / "training-workspace.png"))
        assert (project.file.parent / ".workshop" / "training" / str(job_id) / "job.json").is_file()
        # Saved previews reopen without another physics owner. Switching jobs
        # replaces the dialog safely even when Qt defers deletion of the old one.
        QTest.mouseClick(training.watch, Qt.MouseButton.LeftButton)
        saved_view = training._watch
        wait_for(lambda: saved_view.sample is not None and saved_view.view.isValid())
        assert "Finished" in saved_view.status.text() and not saved_view.timer.isActive()
        next_job = panel.runtime.training.start(
            TrainingRequest(iterations=100, num_envs=32), before, "go2_1", uuid4()
        )
        training.refresh()
        training.jobs.setCurrentIndex(training.jobs.findData(next_job.id))
        QTest.mouseClick(training.watch, Qt.MouseButton.LeftButton)
        next_view = training._watch
        wait_for(lambda: next_view.view.isValid())
        assert training._watch is next_view and next_view.job_id == next_job.id
        assert next_view.sample is None
        QTest.mouseClick(training.cancel, Qt.MouseButton.LeftButton)
        wait_for(lambda: "Cancelled" in next_view.status.text())
        assert not next_view.timer.isActive()
        assert session.snapshot().steps == before.steps
    finally:
        editor.close()
        qt_app.processEvents()
        session.close()
