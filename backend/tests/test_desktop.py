"""Opt-in checks of the real native window and its simulation boundary.

Run on an X11/Wayland desktop (or Xvfb): WORKSHOP_TEST_DESKTOP=1 make test.
Add WORKSHOP_TEST_PHYSICS=1 for controls driving the actual mjlab GPU engine.
"""

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1",
    reason="Set WORKSHOP_TEST_DESKTOP=1 with a working desktop OpenGL context",
)


def wait_for(predicate, timeout=30):
    from PySide6.QtCore import QCoreApplication

    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Desktop condition did not complete"
        QCoreApplication.processEvents()
        # QtTest's C++ wait holds the GIL on some bindings. Yield to the real
        # Python physics owner as the normal QApplication event loop does.
        time.sleep(0.005)


def approve_in_panel(panel, timeout=60):
    """Click Approve on the Agent panel's approval question, as the person would."""
    from workshop.agents.approval import APPROVE

    wait_for(
        lambda: (record := panel.runtime.snapshot()) is not None and record.question is not None,
        timeout=timeout,
    )
    panel.refresh()
    buttons = [
        panel.question_options.itemAt(i).widget()
        for i in range(panel.question_options.count())
        if panel.question_options.itemAt(i).widget()
    ]
    next(button for button in buttons if button.text() == APPROVE).click()


def test_editor_stays_responsive_during_engine_initialization(qt_app):
    from PySide6.QtTest import QTest
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    entered = threading.Event()
    release = threading.Event()

    def factory(entities, device, timestep):
        entered.set()
        assert release.wait(timeout=10)
        return TestEngine(entities, device, timestep)

    session = SimulationSession(engine_factory=factory)
    window = WorkshopWindow(session, remember_layout=False)
    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        window.actions["step"].trigger()
        wait_for(entered.is_set)
        wait_for(lambda: window.snapshot.status == "initializing")
        assert window.bridge.busy
        assert not window.actions["play"].isEnabled()
        # A selection still travels through Qt while the physics owner is busy.
        window.outliner.select_entity("sphere")
        assert window.view.selected_id == "sphere"
        assert window.properties.name.text() == "Sphere"
        release.set()
        wait_for(lambda: window.snapshot.steps == 1 and not window.bridge.busy)
        paused = session.snapshot()
        QTest.qWait(100)
        assert session.snapshot() == paused
        for entity in paused.entities:
            if entity.id != "ground":
                body_id = window.view.model.body(f"{entity.id}/body").id
                assert window.view.data.xpos[body_id] == pytest.approx(entity.position)
        assert window.view.isValid() and not window.view._failed
    finally:
        release.set()
        window.close()
        assert not session._thread.is_alive()


def test_failed_viewport_rebuild_can_be_retried_without_replacing_physics(qt_app, monkeypatch):
    from test_session import TestEngine
    from workshop.desktop import scene_view
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    compile_model = scene_view.compile_render_model
    failed_once = False

    def transient_failure(definition, assets=None, **options):
        nonlocal failed_once
        if definition.version == 1 and not failed_once:
            failed_once = True
            raise RuntimeError("Render model temporarily unavailable")
        return compile_model(definition, assets, **options)

    monkeypatch.setattr(scene_view, "compile_render_model", transient_failure)
    session = SimulationSession(engine_factory=TestEngine)
    window = WorkshopWindow(session, remember_layout=False)
    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        window.actions["spawn"].trigger()
        wait_for(lambda: window.view._failed and not window.bridge.busy)
        before = session.snapshot()
        assert before.scene.version == 1 and before.status == "paused"
        assert "Home" in window.viewport_message.text()
        window.actions["camera"].trigger()
        wait_for(lambda: not window.view.loading and not window.view._failed)
        assert session.snapshot() == before
        assert window.actions["play"].isEnabled()
        assert "unavailable" not in window.viewport_message.text()
        assert window.view.isValid() and not window.view.loading
    finally:
        window.close()


def test_save_image_draws_the_view_wider_with_its_own_renderer(qt_app, monkeypatch, tmp_path):
    from PIL import Image
    from PySide6.QtWidgets import QFileDialog
    from test_session import TestEngine
    from workshop.desktop.window import IMAGE_WIDTH, WorkshopWindow
    from workshop.session import SimulationSession

    target = tmp_path / "still.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), ""))
    window = WorkshopWindow(SimulationSession(engine_factory=TestEngine), remember_layout=False)
    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        window.actions["photo"].trigger()
        with Image.open(target) as image:
            assert image.format == "PNG" and image.width == IMAGE_WIDTH
            shape = window.view.width() / window.view.height()
            assert image.width / image.height == pytest.approx(shape, rel=0.01)
            pixels = np.asarray(image.convert("RGB"), dtype=float)
        assert pixels.std() > 5  # The scene, not an empty frame.
        assert str(target) in window.statusBar().currentMessage()
        # The view goes back to drawing at its own size.
        wait_for(lambda: window.view.frame().shape[1] < IMAGE_WIDTH)
    finally:
        window.close()


def test_the_editor_outlines_nothing_until_something_is_picked(qt_app):
    import mujoco
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    window = WorkshopWindow(SimulationSession(engine_factory=TestEngine), remember_layout=False)

    def outlined():
        boxes = [g for g in window.view._decorations() if g.type == mujoco.mjtGeom.mjGEOM_LINEBOX]
        return bool(boxes) or window.view.perturb.select != 0

    try:
        window.show()
        wait_for(lambda: window.view.isValid() and window.view.frame() is not None)
        assert window.selected_id == "cube" and not outlined()
        window.outliner.select_entity("sphere")
        wait_for(lambda: not window.view._dirty)
        assert window.view.selected_id == "sphere" and outlined()
    finally:
        window.close()


def test_a_followed_robot_is_not_outlined(qt_app):
    from workshop.desktop.scene_view import SceneView
    from workshop.robots import robot_definition
    from workshop.scene import Snapshot, drop_scene

    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (0, 0, 0.4))
    scene = base.model_copy(update={"entities": (*base.entities, robot), "next_robot": 2})
    view = SceneView(
        Snapshot(device="cpu", scene=scene, entities=scene.initial_states(), ready=True)
    )
    try:
        view.resize(480, 320)
        view.show()
        # As the training and replay views follow their robot.
        view.set_selection("go2_1", highlight=False)
        view.follow((0, 0, 0.4))
        wait_for(lambda: view.frame() is not None and not view._dirty)
        assert view.perturb.select == 0
        view.set_selection("go2_1")
        wait_for(lambda: not view._dirty)
        assert view.perturb.select != 0  # Picked in the editor, it is outlined.
    finally:
        view.release()
        view.close()


def test_scene_workspace_and_floating_controls_resize(qt_app, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDockWidget, QToolButton
    from test_session import TestEngine
    from workshop.desktop import window as desktop
    from workshop.session import SimulationSession

    settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(desktop, "QSettings", lambda *args: settings)
    # The previous dock layout is ignored by the new scene workspace.
    settings.setValue("docks", b"old-editor-layout")
    window = desktop.WorkshopWindow(SimulationSession(engine_factory=TestEngine))
    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        assert not window.findChildren(QDockWidget)
        assert window.workspace_mode == "agent"
        assert window.splitter.widget(0) is window.agent
        assert window.agent.hero.isVisible() and not window.agent.activity.isVisible()
        before = window.bridge.session.snapshot()
        QTest.mouseClick(window.agent.starter_buttons[0], Qt.MouseButton.LeftButton)
        assert "walking policy" in window.agent.prompt.toPlainText()
        assert window.agent.runtime.snapshot() is None
        assert window.bridge.session.snapshot() == before
        window.agent.prompt.clear()
        QTest.keyClicks(window.agent.prompt, "Train a robot. Run it for a while.")
        assert window.agent.prompt.toPlainText() == "Train a robot. Run it for a while."
        assert window.bridge.session.snapshot() == before
        QTest.mouseClick(window.workspace_buttons["scene"], Qt.MouseButton.LeftButton)
        assert window.splitter.widget(2) is window.agent
        assert window.entity_rail.isVisible()
        assert window.bridge.session.snapshot() == before
        assert not window.inspector.isVisible()
        assert window.playback.parentWidget() is window.view
        assert not window.agent.run_button.isEnabled()
        buttons = {
            key: next(
                button
                for button in window.playback.findChildren(QToolButton)
                if button.defaultAction() is window.actions[key]
            )
            for key in ("play", "step", "reset")
        }
        QTest.mouseClick(buttons["play"], Qt.MouseButton.LeftButton)
        wait_for(lambda: window.snapshot.status == "running" and not window.bridge.busy)
        QTest.mouseClick(buttons["play"], Qt.MouseButton.LeftButton)
        wait_for(lambda: window.snapshot.status == "paused" and not window.bridge.busy)
        paused_steps = window.snapshot.steps
        QTest.mouseClick(buttons["step"], Qt.MouseButton.LeftButton)
        wait_for(lambda: window.snapshot.steps == paused_steps + 1 and not window.bridge.busy)
        QTest.mouseClick(buttons["reset"], Qt.MouseButton.LeftButton)
        wait_for(lambda: window.snapshot.steps == 0 and not window.bridge.busy)
        for size in ((1000, 680), (1440, 900)):
            window.resize(*size)
            QTest.qWait(50)
            assert window.view.rect().contains(window.playback.geometry())
            assert (
                abs(window.playback.geometry().center().x() - window.view.rect().center().x()) <= 1
            )
        window.splitter.setSizes([210, 720, 510])
        expected = window.splitter.sizes()
    finally:
        window.close()
    restored = desktop.WorkshopWindow(SimulationSession(engine_factory=TestEngine))
    try:
        restored.show()
        QTest.qWait(50)
        assert restored.workspace_mode == "agent"
        restored.set_workspace_mode("scene")
        assert restored.splitter.sizes() == pytest.approx(expected, abs=3)
        restored.actions["layout"].trigger()
        assert restored.splitter.sizes()[0] == pytest.approx(195, abs=2)
    finally:
        restored.close()


def test_chat_landing_creates_saves_and_reopens_projects(qt_app, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings, Qt, QTimer
    from PySide6.QtTest import QTest
    from test_session import TestEngine
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.welcome import NewProjectDialog
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import open_project
    from workshop.session import SimulationSession

    sessions = []

    def factory(**kwargs):
        session = SimulationSession(engine_factory=TestEngine, **kwargs)
        sessions.append(session)
        return session

    preferences = QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat)
    recent = RecentProjects(preferences)
    workspace = DesktopWorkspace(
        qt_app, session_factory=factory, recent=recent, remember_layout=False
    )
    workspace.show()
    try:
        assert workspace.welcome.isVisible()
        assert not sessions  # Browsing projects must not allocate a physical world.
        assert workspace.welcome.prompt.isVisible()

        def fill_dialog():
            dialog = qt_app.activeModalWidget()
            assert isinstance(dialog, NewProjectDialog)
            dialog.name.setText("Native project")
            dialog.location.setText(str(tmp_path))
            dialog.template.setCurrentIndex(1)
            QTest.mouseClick(dialog.create_button, Qt.MouseButton.LeftButton)

        QTimer.singleShot(0, fill_dialog)
        workspace.new_project()
        editor = workspace.editor
        assert editor is not None and not workspace.welcome.isVisible()
        wait_for(lambda: editor.view.isValid())
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy)
        assert editor.selected_id == "ground" and not editor.project_dirty
        editor.actions["step"].trigger()
        wait_for(lambda: editor.snapshot.steps == 1 and not editor.bridge.busy)
        assert not editor.project_dirty  # Playing/stepping is not a saved scene edit.
        editor.actions["spawn"].trigger()
        wait_for(
            lambda: (
                editor.snapshot.scene.version == 1
                and not editor.bridge.busy
                and not editor.view.loading
            )
        )
        assert editor.project_dirty and editor.isWindowModified()
        editor.actions["save_project"].trigger()
        file = editor.project.file
        assert not editor.project_dirty and not editor.isWindowModified()
        assert open_project(file).document.scene == editor.snapshot.scene
        editor.actions["close_project"].trigger()
        assert workspace.editor is None and sessions[0].closed
        assert workspace.welcome.isVisible()
        # The saved scene is available through Open even without a conversation.
        assert workspace.welcome.sidebar.projects.count() == 0
        workspace.open_project(str(file))
        reopened = workspace.editor
        wait_for(lambda: reopened.snapshot.ready and not reopened.bridge.busy)
        assert reopened is not None and reopened.snapshot.steps == 0
        assert reopened.snapshot.scene == open_project(file).document.scene
        assert reopened.snapshot.entities == reopened.snapshot.scene.initial_states()
        assert not recent.entries()
        reopened.actions["close_project"].trigger()
        assert all(session.closed for session in sessions)
        assert RecentProjects(preferences).entries() == recent.entries()

        # Cancelling a picker preserves the welcome screen and does not make a world.
        monkeypatch.setattr(
            "workshop.desktop.workspace.QFileDialog.getOpenFileName", lambda *args: ("", "")
        )
        QTest.mouseClick(workspace.welcome.sidebar.open_button, Qt.MouseButton.LeftButton)
        assert workspace.editor is None and len(sessions) == 2
    finally:
        workspace.close()
        workspace.welcome.close()


def test_project_close_cancellation_save_failure_and_invalid_open(qt_app, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    from test_session import TestEngine
    from workshop import projects
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.session import SimulationSession

    project = projects.create_project(tmp_path, "Unsaved")
    initial_file = project.file.read_bytes()
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    workspace = DesktopWorkspace(
        qt_app,
        recent=recent,
        remember_layout=False,
        session_factory=lambda **kwargs: SimulationSession(engine_factory=TestEngine, **kwargs),
    )
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    workspace.show()
    workspace.open_project(str(project.file))
    editor = workspace.editor
    try:
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy)
        editor.actions["spawn"].trigger()
        wait_for(
            lambda: editor.project_dirty and not editor.bridge.busy and not editor.view.loading
        )
        session = editor.bridge.session
        monkeypatch.setattr(
            QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel
        )
        assert not editor.close()
        assert workspace.editor is editor and not session.closed
        assert project.file.read_bytes() == initial_file
        workspace.open_project(str(tmp_path / "missing.workshop"))
        assert errors and workspace.editor is editor
        assert not recent.entries()

        def disk_failure(*args):
            raise OSError("Disk unavailable")

        monkeypatch.setattr(projects.os, "replace", disk_failure)
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
        assert not editor.close()
        assert editor.project_dirty and project.file.read_bytes() == initial_file
        assert errors[-1] == "Disk unavailable"
        monkeypatch.setattr(
            QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard
        )
        assert editor.close()
        assert workspace.editor is None and session.closed
        assert project.file.read_bytes() == initial_file
        recent.remove(str(project.file))
        assert not recent.entries() and project.file.exists()
    finally:
        workspace.close()
        workspace.welcome.close()


def test_project_prepares_in_background_and_closes_without_waiting(qt_app, tmp_path):
    from PySide6.QtCore import QSettings
    from test_session import TestEngine
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    entered, release = threading.Event(), threading.Event()
    sessions, engines = [], []

    def engine_factory(*args):
        if not engines:
            entered.set()
            assert release.wait(10)
        engine = TestEngine(*args)
        engines.append(engine)
        return engine

    def session_factory(**kwargs):
        assert all(session.closed for session in sessions)
        session = SimulationSession(engine_factory=engine_factory, **kwargs)
        sessions.append(session)
        return session

    project = create_project(tmp_path, "Preparing")
    next_project = create_project(tmp_path, "Next")
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    workspace = DesktopWorkspace(
        qt_app, session_factory=session_factory, recent=recent, remember_layout=False
    )
    workspace.show()
    try:
        workspace.open_project(str(project.file))
        editor = workspace.editor
        wait_for(entered.is_set)
        wait_for(lambda: editor.snapshot.status == "initializing" and editor.view.isValid())
        assert editor.bridge.preparing and not editor.actions["play"].isEnabled()
        assert editor.preparation_progress.isVisible()
        assert "Preparing simulation" in editor.viewport_message.text()
        assert editor.snapshot.steps == editor.snapshot.time == 0 and not editor.project_dirty
        editor.outliner.select_entity("sphere")
        assert editor.properties.name.text() == "Sphere"
        assert editor.actions["close_project"].isEnabled()
        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        editor.grab().save(str(output / "workshop-preparing.png"))
        started = time.monotonic()
        assert editor.close()
        assert time.monotonic() - started < 1
        assert workspace.editor is None and workspace.welcome.isVisible()
        assert not sessions[0].closed
        workspace.open_project(str(next_project.file))
        assert len(sessions) == 1 and workspace.editor is None
        release.set()
        wait_for(lambda: workspace.editor is not None)
        next_editor = workspace.editor
        wait_for(lambda: next_editor.snapshot.ready and not next_editor.bridge.busy)
        assert len(sessions) == 2 and sessions[0].closed
        assert next_editor.project.name == "Next" and next_editor.snapshot.steps == 0
        assert next_editor.actions["play"].text() == "Play"
        assert not next_editor.preparation_progress.isVisible()
        assert next_editor.close()
    finally:
        release.set()
        workspace.close()
        workspace.welcome.close()


def test_project_preparation_failure_offers_retry_without_playing(qt_app, tmp_path):
    from PySide6.QtCore import QSettings
    from test_session import TestEngine
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    def unavailable(*args):
        raise RuntimeError("Physics unavailable")

    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    workspace = DesktopWorkspace(
        qt_app,
        recent=recent,
        remember_layout=False,
        session_factory=lambda **kwargs: SimulationSession(engine_factory=unavailable, **kwargs),
    )
    project = create_project(tmp_path, "Retry")
    workspace.show()
    try:
        workspace.open_project(str(project.file))
        editor = workspace.editor
        wait_for(lambda: editor.snapshot.status == "error" and not editor.bridge.busy)
        wait_for(lambda: not editor.view.loading)
        assert editor.actions["play"].text() == "Retry"
        assert not editor.actions["step"].isEnabled()
        assert "Physics unavailable" in editor.viewport_message.text()
        assert not editor.preparation_progress.isVisible() and not editor.project_dirty
        editor.bridge.session._factory = TestEngine
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy)
        assert editor.snapshot.status == "paused" and editor.snapshot.time == 0
        assert editor.actions["play"].text() == "Play"
        editor.actions["step"].trigger()
        wait_for(lambda: editor.snapshot.steps == 1 and not editor.bridge.busy)
        assert editor.close()
    finally:
        workspace.close()
        workspace.welcome.close()


def test_busy_project_cannot_close_before_scene_edit_finishes(qt_app, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    entered, release = threading.Event(), threading.Event()

    def factory(scene, device, timestep):
        entered.set()
        assert release.wait(5)
        return TestEngine(scene, device, timestep)

    project = create_project(tmp_path, "Pending")
    session = SimulationSession(scene=project.document.scene, engine_factory=factory)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
    try:
        editor.show()
        editor.actions["spawn"].trigger()
        wait_for(entered.is_set)
        assert not editor.close() and not session.closed
        release.set()
        wait_for(
            lambda: editor.project_dirty and not editor.bridge.busy and not editor.view.loading
        )
        assert editor.close() and session.closed
    finally:
        release.set()
        editor.close()


def test_welcome_and_creation_dialog_render(qt_app, tmp_path):
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.welcome import NewProjectDialog, WelcomeWindow
    from workshop.projects import create_project

    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    window = WelcomeWindow(recent)
    dialog = NewProjectDialog(tmp_path, window)
    output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
    output.mkdir(parents=True, exist_ok=True)
    try:
        window.show()
        QTest.qWait(50)
        assert window.grab().save(str(output / "workshop-welcome-empty.png"))
        for name, template in (("Go2 playground", "playground"), ("Motion studies", "empty")):
            project = create_project(tmp_path, name, template)
            recent.opened(project)
        window.refresh()
        QTest.qWait(50)
        assert window.grab().save(str(output / "workshop-projects.png"))
        window.resize(1440, 900)
        QTest.qWait(30)
        assert window.sidebar.x() == 0
        composer = window.prompt.parentWidget()
        assert composer.width() == 720 and composer.height() < 180
        window.resize(840, 520)
        QTest.qWait(50)
        assert window.grab().save(str(output / "workshop-projects-compact.png"))
        # Fill the narrow sidebar and verify its last row remains readable and clickable.
        for index in range(24):
            chat = create_project(tmp_path, f"Conversation {index:02}", "empty")
            recent.opened(chat, title=f"Long conversation title about the robot and scene {index}")
        options = window.sidebar.projects
        font = options.font()
        font.setPointSize(17)
        options.setFont(font)
        window.refresh()
        options.scrollToBottom()
        qt_app.processEvents()
        assert options.verticalScrollBar().maximum() > 0
        last = options.item(options.count() - 1)
        previous = options.item(options.count() - 2)
        row = options.visualItemRect(last)
        assert row.top() > options.visualItemRect(previous).bottom()
        assert row.height() >= options.fontMetrics().height() + 8
        opened = []
        window.project_requested.connect(opened.append)
        QTest.mouseClick(options.viewport(), Qt.MouseButton.LeftButton, pos=row.center())
        assert opened == [last.data(Qt.ItemDataRole.UserRole)]
        dialog.show()
        QTest.qWait(50)
        assert dialog.grab().save(str(output / "workshop-new-project.png"))
    finally:
        dialog.close()
        window.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for mjlab"
)
def test_saved_go2_project_opens_into_real_native_physics(qt_app, tmp_path):
    from PySide6.QtCore import QSettings
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import create_project, open_project, save_project
    from workshop.robots import robot_definition
    from workshop.session import SPAWN_BAYS

    project = create_project(tmp_path, "Go2 physics", "empty")
    robot = robot_definition("unitree_go2", "go2_1", SPAWN_BAYS[0])
    scene = project.document.scene.model_copy(
        update={
            "version": 1,
            "next_robot": 2,
            "entities": (*project.document.scene.entities, robot),
        }
    )
    project = save_project(project, scene)
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    workspace = DesktopWorkspace(qt_app, recent=recent, remember_layout=False)
    workspace.show()
    try:
        workspace.open_project(str(project.file))
        editor = workspace.editor
        wait_for(lambda: editor.view.isValid())
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy, timeout=120)
        assert editor.snapshot.scene == scene
        assert editor.snapshot.steps == editor.snapshot.time == editor.snapshot.episode == 0
        assert editor.snapshot.entities[-1].position == pytest.approx(SPAWN_BAYS[0])
        editor.outliner.select_entity("go2_1")
        editor.actions["focus"].trigger()
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "running" and not editor.bridge.busy, timeout=2)
        wait_for(lambda: editor.snapshot.steps >= 480, timeout=120)
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "paused" and not editor.bridge.busy)
        live = editor.snapshot.entities[-1]
        assert 0.23 < live.position[2] < 0.32
        assert np.linalg.norm(live.velocity) < 0.02
        assert editor.snapshot.contacts >= 4
        assert len(live.bodies) == 13 and len(live.joints) == 12
        assert not editor.project_dirty
        editor.actions["save_project"].trigger()
        assert open_project(project.file).document.scene.entities[-1].position == SPAWN_BAYS[0]
        session = editor.bridge.session
        editor.actions["close_project"].trigger()
        assert session.closed and workspace.welcome.isVisible()
        workspace.open_project(str(project.file))
        restored = workspace.editor
        wait_for(lambda: restored.snapshot.ready and not restored.bridge.busy, timeout=120)
        assert restored.snapshot.steps == 0 and restored.snapshot.scene == scene
        assert restored.snapshot.entities[-1].position == pytest.approx(SPAWN_BAYS[0])
        restored.actions["step"].trigger()
        wait_for(lambda: restored.snapshot.steps == 1 and not restored.bridge.busy, timeout=120)
        for pose in restored.snapshot.entities[-1].bodies:
            body = restored.view.model.body(f"go2_1/{pose.name}").id
            np.testing.assert_allclose(restored.view.data.xpos[body], pose.position, atol=3e-5)
        assert not restored.view._failed
        restored.actions["close_project"].trigger()
    finally:
        workspace.close()
        workspace.welcome.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for mjlab"
)
def test_native_joint_controls_move_cancel_and_reset_real_go2(qt_app, tmp_path):
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import create_project, save_project
    from workshop.robots import robot_definition
    from workshop.session import SPAWN_BAYS

    project = create_project(tmp_path, "Joint control", "empty")
    scene = project.document.scene.model_copy(
        update={
            "version": 1,
            "next_robot": 2,
            "entities": (
                *project.document.scene.entities,
                robot_definition("unitree_go2", "go2_1", SPAWN_BAYS[0]),
            ),
        }
    )
    project = save_project(project, scene)
    original_file = project.file.read_bytes()
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    workspace = DesktopWorkspace(qt_app, recent=recent, remember_layout=False)
    try:
        workspace.open_project(str(project.file))
        editor = workspace.editor
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy, timeout=120)
        editor.outliner.select_entity("go2_1")
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.steps >= 480, timeout=120)
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "paused" and not editor.bridge.busy)
        editor.inspector.show()
        panel = editor.properties.control
        assert panel.isVisible() and panel.joint.count() == 12
        panel.joint.setCurrentIndex(panel.joint.findText("FR_hip_joint"))
        panel.target.setValue(0.08)
        panel.duration.setValue(1)
        panel.timeout.setValue(0.5)
        QTest.mouseClick(panel.apply, Qt.MouseButton.LeftButton)
        assert "Timeout" in panel.status.text() and editor.snapshot.action is None
        panel.timeout.setValue(5)
        paused_steps = editor.snapshot.steps
        QTest.mouseClick(panel.apply, Qt.MouseButton.LeftButton)
        wait_for(lambda: editor.snapshot.action is not None and not editor.bridge.busy)
        assert editor.snapshot.action.status == "queued" and editor.snapshot.steps == paused_steps
        assert not panel.apply.isEnabled() and panel.cancel.isEnabled()
        assert not editor.actions["spawn"].isEnabled() and not editor.project_dirty
        editor.actions["play"].trigger()
        wait_for(lambda: not editor.snapshot.action.active, timeout=120)
        editor.actions["play"].trigger()
        wait_for(lambda: editor.snapshot.status == "paused" and not editor.bridge.busy)
        assert editor.snapshot.action.status == "succeeded", editor.snapshot.action.message
        actual = next(
            joint for joint in editor.snapshot.entities[-1].joints if joint.name == "FR_hip_joint"
        )
        assert actual.position == pytest.approx(0.08, abs=0.03)
        assert editor.snapshot.contacts >= 4 and not editor.project_dirty
        assert project.file.read_bytes() == original_file
        assert "rad" in panel.actual.text()
        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        editor.actions["focus"].trigger()
        editor.properties.verticalScrollBar().setValue(0)
        QTest.qWait(60)
        assert (
            editor.screen()
            .grabWindow(editor.winId())
            .save(str(output / "workshop-joint-control.png"))
        )
        panel.target.setValue(0)
        QTest.mouseClick(panel.apply, Qt.MouseButton.LeftButton)
        wait_for(lambda: editor.snapshot.action.active and not editor.bridge.busy)
        QTest.mouseClick(panel.cancel, Qt.MouseButton.LeftButton)
        wait_for(lambda: editor.snapshot.action.status == "cancelled" and not editor.bridge.busy)
        editor.actions["reset"].trigger()
        wait_for(lambda: editor.snapshot.steps == 0 and not editor.bridge.busy)
        assert panel.target.value() == pytest.approx(0)
        assert all(target.velocity == 0 for target in editor.snapshot.entities[-1].targets)
        assert editor.actions["close_project"].isEnabled() and editor.close()
    finally:
        workspace.close()
        workspace.welcome.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for mjlab"
)
def test_native_controls_drive_mjlab_and_capture_the_window(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolButton
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))
    window = WorkshopWindow(session, remember_layout=False)

    def click(key):
        button = next(
            button
            for button in window.findChildren(QToolButton)
            if button.defaultAction() is window.actions[key]
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        initial = session.snapshot()
        # Check the actual shortcut when focus is inside the native GL widget.
        QTest.keyClick(window.view, Qt.Key.Key_Space)
        wait_for(lambda: window.snapshot.status == "running" and window.snapshot.steps >= 240)
        assert window.snapshot.entities[1].position[2] < initial.entities[1].position[2] - 0.2
        click("play")
        wait_for(lambda: window.snapshot.status == "paused" and not window.bridge.busy)
        paused = session.snapshot()
        QTest.qWait(150)
        assert session.snapshot() == paused
        click("step")
        wait_for(lambda: window.snapshot.steps == paused.steps + 1 and not window.bridge.busy)
        click("reset")
        wait_for(lambda: window.snapshot.steps == 0 and not window.bridge.busy)
        for expected, actual in zip(initial.entities, window.snapshot.entities, strict=True):
            assert actual.position == pytest.approx(expected.position)
        assert window.view._frames is not None
        assert not window.view._failed
        wait_for(lambda: window.view.frame() is not None)
        assert window.view.frame().std() > 10  # A rendered scene, not an empty frame.
        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        QTest.qWait(100)
        assert window.screen().grabWindow(window.winId()).save(str(output / "native-preview.png"))
    finally:
        window.close()
        assert not session._thread.is_alive()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for mjlab"
)
def test_native_spawn_articulation_contacts_and_remove(qt_app):
    import mujoco
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolButton
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))
    window = WorkshopWindow(session, remember_layout=False)

    def click(key):
        button = next(
            button
            for button in window.findChildren(QToolButton)
            if button.defaultAction() is window.actions[key]
        )
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def assert_articulation_matches():
        robot = window.snapshot.entities[-1]
        assert len(robot.bodies) == 13 and len(robot.joints) == 12
        for pose in robot.bodies:
            body_id = window.view.model.body(f"{robot.id}/{pose.name}").id
            np.testing.assert_allclose(window.view.data.xpos[body_id], pose.position, atol=3e-5)
            np.testing.assert_allclose(window.view.data.xquat[body_id], pose.quaternion, atol=3e-5)

    def click_visible_body(part):
        view = window.view
        point = np.zeros(3)
        geom, flex, skin = (np.array([-1], dtype=np.int32) for _ in range(3))
        mujoco.mjv_updateCamera(view.model, view.data, view.camera, view.scene)
        for y in range(view.height() // 4, view.height() * 3 // 4, 8):
            for x in range(view.width() // 4, view.width() * 3 // 4, 8):
                body = mujoco.mjv_select(
                    view.model,
                    view.data,
                    view.options,
                    view.width() / view.height(),
                    x / view.width(),
                    1 - y / view.height(),
                    view.scene,
                    point,
                    geom,
                    flex,
                    skin,
                )
                if body >= 0 and view.model.body(body).name.endswith(part):
                    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(x, y))
                    assert window.selected_id == view.selected_id == "go2_1"
                    assert (
                        window.outliner.currentItem().data(0, Qt.ItemDataRole.UserRole) == "go2_1"
                    )
                    assert window.properties.joints.topLevelItemCount() == 12
                    return
        pytest.fail(f"No visible Go2 {part} was pickable")

    def outline_pixels():
        # MuJoCo outlines the selected robot's body in yellow.
        QTest.qWait(80)
        pixels = window.view.frame().reshape(-1, 3).astype(int)
        return np.count_nonzero((pixels[:, 0] > 180) & (pixels[:, 1] > 180) & (pixels[:, 2] < 120))

    try:
        window.show()
        shown = time.monotonic()
        wait_for(lambda: window.view.isValid())
        assert window.robot_choice.currentData() == "unitree_go2"
        click("spawn")
        wait_for(
            lambda: (
                window.snapshot.scene.version == 1
                and not window.bridge.busy
                and not window.view.loading
            ),
            timeout=120,
        )
        assert window.selected_id == "go2_1"
        assert window.properties.joints.topLevelItemCount() == 12
        assert window.view.options.geomgroup[3] == 0
        assert_articulation_matches()
        click("play")
        wait_for(lambda: window.snapshot.steps >= 480, timeout=120)
        assert not window.actions["spawn"].isEnabled()
        assert not window.actions["remove"].isEnabled()
        click("play")
        wait_for(lambda: window.snapshot.status == "paused" and not window.bridge.busy)
        assert_articulation_matches()
        state = window.snapshot.entities[-1]
        assert 0.23 < state.position[2] < 0.32
        assert np.linalg.norm(state.velocity) < 0.02
        assert window.snapshot.contacts >= 4
        window.actions["focus"].trigger()
        window.view.camera.azimuth = -45
        window.view.camera.elevation = -18
        window.view.set_selection(window.selected_id)
        wait_for(lambda: time.monotonic() - shown > 8.5, timeout=10)
        QTest.qWait(150)
        window.outliner.select_entity("ground")
        assert outline_pixels() == 0
        click_visible_body("/base")
        assert outline_pixels() > 100  # A visible outline, not just Outliner selection.
        window.outliner.select_entity("ground")
        click_visible_body("_calf")  # A leg selects the whole articulated instance too.
        assert outline_pixels() > 100
        assert not window.view._failed
        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        assert window.screen().grabWindow(window.winId()).save(str(output / "workshop-go2.png"))
        # Keep the screenshot's exact physics evidence alongside test artifacts.
        (output / "workshop-go2-state.json").write_text(window.snapshot.model_dump_json(indent=2))
        click("remove")
        wait_for(
            lambda: (
                window.snapshot.scene.version == 2
                and not window.bridge.busy
                and not window.view.loading
            ),
            timeout=120,
        )
        assert len(window.snapshot.scene.entities) == 3
        assert window.selected_id == "cube" and window.snapshot.steps == 0
        assert not window.view._failed
    finally:
        window.close()
        assert not session._thread.is_alive()


def test_view_draws_sun_shadows_with_mujocos_renderer(qt_app):
    from workshop.desktop.scene_view import SceneView
    from workshop.robots import robot_definition
    from workshop.scene import Snapshot, drop_scene

    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (-1.25, 1.5, 0.55))
    scene = base.model_copy(update={"entities": (*base.entities, robot), "next_robot": 2})
    view = SceneView(
        Snapshot(device="cpu", scene=scene, entities=scene.initial_states(), ready=True)
    )
    view.resize(640, 360)

    def frame():
        view._image = None
        view._dirty = True
        wait_for(lambda: view.frame() is not None)
        return view.frame().astype(int)

    try:
        view.show()
        view.camera.lookat[:] = (-1.25, 1.5, 0.3)
        view.camera.distance, view.camera.azimuth, view.camera.elevation = 2.2, 135, -18
        lit = frame()
        assert view.isValid() and lit.std() > 10
        view.set_shadows(False)
        unshadowed = frame()
        # The Go2's shadow darkens a patch of floor only while shadows are on.
        darker = (unshadowed - lit).sum(axis=2) > 45
        assert darker.sum() > 500
        assert not view._failed
    finally:
        view.release()
        view.close()


def test_view_draws_where_each_scene_camera_looks(qt_app):
    from workshop.desktop.scene_view import SceneView
    from workshop.robots import robot_definition
    from workshop.scene import CameraDefinition, Snapshot, drop_scene

    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (0, 0, 0.55))
    cameras = (
        CameraDefinition(id="head", entity_id="go2_1", body="base", position=(0.35, 0, 0.05)),
        CameraDefinition(id="overhead", position=(0, 0, 3), quaternion=(1, 0, 0, 0), fovy=90),
    )
    scene = base.model_copy(
        update={"entities": (base.entities[0], robot), "next_robot": 2, "cameras": cameras}
    )
    view = SceneView(
        Snapshot(device="cpu", scene=scene, entities=scene.initial_states(), ready=True)
    )
    try:
        lines = [
            g
            for g in view._decorations()
            if g.type == 103  # mjGEOM_LINE
            and np.allclose(g.rgba[:3], (0.45, 0.85, 0.5))
        ]
        assert len(lines) == 2 * 9  # Four edges, the image frame and an "up" tick each.
        # The overhead camera looks straight down: its frustum ends below it.
        overhead = [g for g in lines if g.pos[2] > 2]
        assert all(g.pos[2] <= 3.0001 for g in overhead)
        assert sum(g.pos[2] < 2.8 for g in overhead) == 5  # The image frame and tick.
        # The head camera looks along +X from in front of the Go2's face.
        head = [g for g in lines if g.pos[2] < 2]
        assert head and min(g.pos[0] for g in head) > 0.3
    finally:
        view.release()


def test_viewport_frames_and_follows_a_robot_from_where_no_wall_hides_it(qt_app):
    from workshop.desktop.framing import clearance, forward
    from workshop.desktop.scene_view import SceneView
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition, Snapshot, drop_scene

    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (0, 0, 0.3))
    wall = EntityDefinition(
        id="wall",
        name="Wall",
        shape="box",
        size=(0.2, 6, 3),
        position=(-1.2, 0, 1.5),
        color="#888888",
    )
    scene = base.model_copy(update={"entities": (base.entities[0], robot, wall), "next_robot": 2})
    view = SceneView(
        Snapshot(device="cpu", scene=scene, entities=scene.initial_states(), ready=True)
    )
    camera = view.camera

    def in_sight():
        way = -forward(camera.azimuth, camera.elevation)
        root = view._built.roots["go2_1"]
        seen = clearance(view.model, view.data, root, robot.size, camera.lookat, [way], 10)
        return seen[0] >= camera.distance

    try:
        view.set_selection("go2_1")
        # Looking along +X puts the camera behind the wall.
        camera.azimuth, camera.elevation = 0, -20
        view.frame_selection()
        assert in_sight()
        framed = (camera.azimuth, camera.elevation, camera.distance)
        view.follow((0, 0, 0.3))
        assert (camera.azimuth, camera.elevation, camera.distance) == framed
        camera.azimuth, camera.elevation = 0, -20
        view.follow((0, 0, 0.3))
        assert in_sight()
    finally:
        view.close()


def test_sidebar_switch_retires_owner_and_restores_project_conversation(qt_app, tmp_path):
    from types import SimpleNamespace
    from uuid import uuid4

    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from test_session import TestEngine
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    sessions = []

    def factory(**kwargs):
        session = SimulationSession(engine_factory=TestEngine, **kwargs)
        sessions.append(session)
        return session

    first = create_project(tmp_path, "First project", "empty")
    second = create_project(tmp_path, "Second project", "empty")
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat))
    recent.opened(second)
    recent.opened(first)
    workspace = DesktopWorkspace(
        qt_app, session_factory=factory, recent=recent, remember_layout=False
    )
    try:
        workspace.open_project(str(first.file))
        editor = workspace.editor
        wait_for(lambda: editor.snapshot.ready and not editor.bridge.busy)
        editor.agent.conversation.complete(
            SimpleNamespace(
                id=uuid4(),
                request=SimpleNamespace(prompt="Keep this conversation"),
                model_response="Project-specific answer.",
                status="completed",
                message="Policy ended.",
            )
        )
        editor.agent.prompt.setPlainText("My unfinished prompt")
        current = next(
            editor.sidebar.projects.item(i)
            for i in range(editor.sidebar.projects.count())
            if editor.sidebar.projects.item(i).data(Qt.ItemDataRole.UserRole) == str(first.file)
        )
        QTest.mouseClick(
            editor.sidebar.projects.viewport(),
            Qt.MouseButton.LeftButton,
            pos=editor.sidebar.projects.visualItemRect(current).center(),
        )
        assert workspace.editor is editor and not sessions[0].closed
        other = next(
            editor.sidebar.projects.item(i)
            for i in range(editor.sidebar.projects.count())
            if editor.sidebar.projects.item(i).data(Qt.ItemDataRole.UserRole) == str(second.file)
        )
        QTest.mouseClick(
            editor.sidebar.projects.viewport(),
            Qt.MouseButton.LeftButton,
            pos=editor.sidebar.projects.visualItemRect(other).center(),
        )
        wait_for(
            lambda: workspace.editor is not None and workspace.editor.project.file == second.file
        )
        assert sessions[0].closed and len(sessions) == 2
        assert not workspace.editor.agent.conversation.data.turns
        workspace.open_project(str(first.file))
        wait_for(
            lambda: workspace.editor is not None and workspace.editor.project.file == first.file
        )
        restored = workspace.editor
        assert sessions[1].closed
        assert restored.agent.prompt.toPlainText() == "My unfinished prompt"
        assert "Project-specific answer." in restored.agent.reply.toPlainText()
        assert not restored.view.show_grid and not restored.actions["grid"].isChecked()
        assert not restored.agent.robot.isVisible()
        assert restored.agent.runtime.snapshot() is None
    finally:
        workspace.close()
        if workspace.editor:
            workspace.editor.close()
        workspace.welcome.close()


def test_new_chat_first_send_rename_and_delete(qt_app, tmp_path, monkeypatch):
    from PIL import Image
    from PySide6.QtCore import QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog
    from test_session import TestEngine
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace
    from workshop.session import SimulationSession

    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue("project_location", str(tmp_path / "projects"))
    recent = RecentProjects(settings)

    def launch():
        return DesktopWorkspace(
            qt_app,
            recent=RecentProjects(QSettings(settings.fileName(), QSettings.Format.IniFormat)),
            remember_layout=False,
            session_factory=lambda **kw: SimulationSession(engine_factory=TestEngine, **kw),
        )

    workspace = launch()
    # Exercise the normal Send button without sending a prompt to an external provider.
    from workshop.desktop.agent_panel import AgentPanel

    sent = []

    def receive(panel):
        sent.append(panel.prompt.toPlainText())
        panel.message_submitted.emit(sent[-1])

    monkeypatch.setattr(AgentPanel, "_start", receive)
    try:
        workspace.show()
        QTest.keyClicks(workspace.welcome.prompt, "Unused")
        workspace.welcome.close()
        assert not recent.entries() and not (tmp_path / "projects").exists()
        workspace.close()
        workspace = launch()
        workspace.show()
        assert workspace.welcome.prompt.toPlainText() == ""
        assert workspace.welcome.sidebar.projects.count() == 0
        photo = tmp_path / "layout.png"
        Image.new("RGB", (30, 20), "green").save(photo)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(photo), ""))
        workspace.welcome.reference.click()
        QTest.keyClicks(workspace.welcome.prompt, "Build a room")
        workspace.welcome.send.click()
        wait_for(lambda: bool(sent))
        assert sent == ["Build a room"]
        assert workspace.editor.agent.reference.attachment[0] == "layout.png"
        project = workspace.editor.project
        path = str(project.file)
        assert [i.name for i in recent.entries()] == ["Build a room"]
        from PySide6.QtWidgets import QInputDialog, QMenu, QMessageBox

        def menu_for(action):
            sidebar = workspace.editor.sidebar
            qt_app.processEvents()
            item = sidebar.projects.item(0)
            row = sidebar.projects.visualItemRect(item)
            assert sidebar.projects.itemAt(row.center()) == item, (row, sidebar.projects.geometry())
            sidebar.projects.customContextMenuRequested.emit(row.center())
            menu = qt_app.activePopupWidget()
            assert isinstance(menu, QMenu)
            choice = next(a for a in menu.actions() if a.text().startswith(action))
            menu.close()
            choice.trigger()

        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("Reading room", True))
        menu_for("Rename")
        assert recent.entries()[0].name == workspace.editor.project_button.text() == "Reading room"
        assert workspace.editor.close()
        workspace.welcome.close()
        workspace.close()
        workspace = launch()
        workspace.open_project(path)
        assert workspace.editor.agent.reference.attachment[0] == "layout.png"
        workspace.editor.agent.reference.click()
        assert workspace.editor.agent.reference.attachment is None
        assert workspace.editor.sidebar.projects.item(0).text() == "Reading room"
        transcript = project.file.parent / ".workshop" / "conversation.json"
        assert transcript.is_file()
        monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
        menu_for("Delete")
        assert project.file.is_file() and not transcript.exists()
        assert workspace.editor is None and workspace.welcome.prompt.isVisible()
        assert not RecentProjects(settings).entries()
    finally:
        workspace.close()
        workspace.welcome.close()


def test_can_select_two_copies_independently_after_reopen(qt_app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_groups import group, world_with
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.filament import free_camera
    from workshop.projects import create_project, open_project, save_project
    from workshop.scene import CopyPose, drop_scene
    from workshop.session import SimulationSession

    seats = group(
        [CopyPose(number=1, position=(-1, 0, 0)), CopyPose(number=2, position=(1, 0, 0))],
        id="chairs",
        name="Chair",
    )
    table = drop_scene().entities[1].model_copy(update={"id": "table", "name": "Table"})
    project = create_project(tmp_path, "Chairs")
    save_project(project, world_with(seats, table))
    scene = open_project(project.file).document.scene
    editor = WorkshopWindow(
        SimulationSession(scene=scene, engine_factory=TestEngine), remember_layout=False
    )
    try:
        editor.show()
        wait_for(lambda: editor.view.isValid() and not editor.view.loading)
        for number, x in ((1, -1), (2, 1)):
            identifier = f"chairs#{number}"
            geom = editor.view.model.geom(f"{identifier}_collision_1")
            assert editor.view._built.geom_entities[geom.id] == identifier
            editor.view.camera = free_camera((x, -1.5, 1.0), (x, 0, 0.2))
            QTest.mouseClick(
                editor.view, Qt.MouseButton.LeftButton, pos=editor.view.rect().center()
            )
            assert editor.view.selected_id == identifier
            definition, state = editor.view.object_state(editor.snapshot, identifier)
            center, half_size = editor.view._object_bounds(definition, state)
            assert center == pytest.approx((x, 0, 0.2), abs=1e-5)
            assert half_size == pytest.approx((0.2, 0.2, 0.2), abs=1e-5)
            assert editor.outliner.currentItem().text(0) == f"Chair #{number}"
            assert editor.properties.fields["x"].text() == f"{x:.3f}"
            assert editor.view.highlight and editor.view.selected_id == identifier
        editor.outliner.select_entity("table")
        assert editor.properties.name.text() == "Table" and editor.view.selected_id == "table"
    finally:
        editor.close()


@pytest.mark.failure("F19")
def test_inspect_opens_joint_control_from_the_chat_layout(qt_app, tmp_path):
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project
    from workshop.session import SimulationSession

    scene = create_project(tmp_path, "inspect", "go2_check").document.scene
    window = WorkshopWindow(
        SimulationSession(engine_factory=TestEngine, scene=scene), remember_layout=False
    )
    try:
        window.show()
        # The chat layout hides the Entities rail and its Inspect selected button.
        assert window.workspace_mode == "agent" and not window.entity_rail.isVisible()
        inspect = window.actions["inspect"]
        assert inspect.shortcut().toString() == "Ctrl+I"
        inspect.trigger()
        wait_for(lambda: window.inspector.isVisible())
        panel = window.properties.control
        assert window.selected_id == "go2_1" and panel.isVisible() and panel.joint.count() == 12
    finally:
        window.close()
