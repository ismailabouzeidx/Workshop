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


@pytest.fixture(scope="module")
def qt_app():
    from workshop.desktop.application import create_application

    return create_application([])


def wait_for(predicate, timeout=30):
    from PySide6.QtCore import QCoreApplication

    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Desktop condition did not complete"
        QCoreApplication.processEvents()
        # QtTest's C++ wait holds the GIL on some bindings. Yield to the real
        # Python physics owner as the normal QApplication event loop does.
        time.sleep(0.005)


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
        assert window.view._renderer is not None
        assert not window.view._failed
    finally:
        release.set()
        window.close()
        assert not session._thread.is_alive()


def test_failed_viewport_rebuild_can_be_retried_without_replacing_physics(qt_app, monkeypatch):
    from test_session import TestEngine
    from workshop.desktop import viewport
    from workshop.desktop.window import WorkshopWindow
    from workshop.session import SimulationSession

    compile_model = viewport.compile_render_model
    failed_once = False

    def transient_failure(definition):
        nonlocal failed_once
        if definition.version == 1 and not failed_once:
            failed_once = True
            raise RuntimeError("Render model temporarily unavailable")
        return compile_model(definition)

    monkeypatch.setattr(viewport, "compile_render_model", transient_failure)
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
        assert window.view._renderer is not None
    finally:
        window.close()


def test_floating_controls_and_left_layout_migrate_and_resize(qt_app, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolButton
    from test_session import TestEngine
    from workshop.desktop import window as desktop
    from workshop.session import SimulationSession

    settings = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(desktop, "QSettings", lambda *args: settings)

    # A layout from the previous release should not hide the new left-side default.
    old = desktop.WorkshopWindow(
        SimulationSession(engine_factory=TestEngine), remember_layout=False
    )
    old.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, old.outliner_dock)
    old.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, old.properties_dock)
    settings.setValue("docks", old.saveState())
    old.close()

    window = desktop.WorkshopWindow(SimulationSession(engine_factory=TestEngine))
    try:
        window.show()
        wait_for(lambda: window.view.isValid())
        for dock in (window.outliner_dock, window.properties_dock):
            assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.LeftDockWidgetArea
        assert window.playback.parentWidget() is window.view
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
        for size in ((800, 550), (1360, 860)):
            window.resize(*size)
            QTest.qWait(50)
            assert window.view.rect().contains(window.playback.geometry())
            assert (
                abs(window.playback.geometry().center().x() - window.view.rect().center().x()) <= 1
            )
        # Later custom layouts still persist; Reset Editor Layout returns panels left.
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, window.properties_dock)
    finally:
        window.close()
    restored = desktop.WorkshopWindow(SimulationSession(engine_factory=TestEngine))
    try:
        assert (
            restored.dockWidgetArea(restored.properties_dock)
            == Qt.DockWidgetArea.RightDockWidgetArea
        )
        restored.actions["layout"].trigger()
        assert (
            restored.dockWidgetArea(restored.properties_dock)
            == Qt.DockWidgetArea.LeftDockWidgetArea
        )
    finally:
        restored.close()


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
        assert window.view._renderer is not None
        assert not window.view._failed
        framebuffer = window.view.grabFramebuffer()
        assert not framebuffer.isNull()
        pixels = np.frombuffer(framebuffer.constBits(), dtype=np.uint8)
        assert pixels.std() > 10  # A rendered scene, not an empty framebuffer.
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
    from PySide6.QtGui import QImage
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

    def orange_pixels():
        QTest.qWait(50)
        image = window.view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGB888)
        rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), -1)
        pixels = rows[:, : image.width() * 3].reshape(-1, 3)
        return np.count_nonzero(
            (pixels[:, 0] > 220) & (pixels[:, 1] > 100) & (pixels[:, 1] < 170) & (pixels[:, 2] < 90)
        )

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
        window.view.update()
        wait_for(lambda: time.monotonic() - shown > 8.5, timeout=10)
        QTest.qWait(150)
        window.outliner.select_entity("ground")
        assert orange_pixels() == 0
        click_visible_body("/base")
        assert orange_pixels() > 100  # A visible mesh border, not just Outliner selection.
        window.outliner.select_entity("ground")
        click_visible_body("_calf")  # A leg selects the whole articulated instance too.
        assert orange_pixels() > 100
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
