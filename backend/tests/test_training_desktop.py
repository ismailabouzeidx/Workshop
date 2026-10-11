"""Native training tools, progress, cancellation, and measured rollout replay."""

import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from test_desktop import wait_for
from test_language_agent import ToolModel, call

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1"
    or os.getenv("WORKSHOP_TEST_PHYSICS") != "1"
    or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires native NVIDIA desktop and real training",
)


def test_native_training_job_and_evaluation_replay(qt_app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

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
            "Train a policy to teach the Go2 to walk, using 10 iterations "
            "and 32 environments for a smoke check."
        )
        panel.runtime._model_factory = lambda: ToolModel(
            responses=[
                call("discover_tools"),
                call("observe"),
                call("start_training", {"iterations": 10, "num_envs": 32}),
                AIMessage(content="Training started. The Training tab will report evaluation."),
            ]
        )
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        wait_for(
            lambda: not panel.runtime.working and panel.runtime.snapshot() is not None, timeout=30
        )
        assert panel.runtime.snapshot().status == "completed"
        training = panel.training_panel
        panel.tabs.setCurrentWidget(training)
        training.refresh()
        assert training.jobs.count() == 1 and training.cancel.isEnabled()
        panel._inspect_tools()
        inspector = panel.tool_inspector
        assert inspector.tools.topLevelItemCount() == 9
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
        assert training.progress.value() == 10 and training.replay.isEnabled()
        assert not training.cancel.isEnabled() and "did not pass" in training.summary.text()
        assert (
            session.snapshot().steps == before.steps
            and session.snapshot().episode == before.episode
        )
        QTest.mouseClick(training.replay, Qt.MouseButton.LeftButton)
        replay = training._replay
        wait_for(lambda: replay and replay.view.context() and not replay.view.loading)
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
    finally:
        editor.close()
        qt_app.processEvents()
        session.close()
