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
        # Check the actual shortcut when focus is inside the native GL window.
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
