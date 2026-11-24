"""Browse the Menagerie from a draft and use the same library in the scene editor."""

import os
from pathlib import Path

import pytest
from test_desktop import wait_for

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Native robot browser"
)


def open_browser(window):
    from workshop.desktop.menagerie import MenagerieDialog

    window.sidebar.menagerie_button.click()
    dialog = window.findChild(MenagerieDialog)
    wait_for(dialog.isVisible)
    return dialog


def test_browse_filter_and_cancel_installation(qt_app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from workshop import robot_library
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.welcome import WelcomeWindow

    attempted = []

    def install(name, cancel):
        attempted.append(name)
        assert cancel.wait(10)
        raise InterruptedError("Robot download cancelled.")

    monkeypatch.setattr(robot_library, "download", install)
    welcome = WelcomeWindow(
        RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.IniFormat))
    )
    welcome.show()
    try:
        dialog = open_browser(welcome)
        dialog.search.setText("aloha")
        assert dialog.robots.currentItem().text(2) == "Spawn and train"
        assert dialog.action.isVisible() and dialog.action.text() == "Install robot"
        dialog.search.setText("no such robot")
        assert dialog.robots.currentItem() is None and not dialog.action.isVisible()
        dialog.scope.setCurrentText("Training supported")
        dialog.search.setText("sawyer")
        assert dialog.robots.currentItem().text(2) == "Spawn and train"
        dialog.search.setText("franka panda")
        assert dialog.robots.currentItem().text(0) == "Panda"
        assert not attempted and not robot_library.library_root().exists()
        dialog.action.click()
        wait_for(lambda: attempted == ["panda_mj_description"])
        assert not dialog.robots.isEnabled()
        dialog.action.click()
        wait_for(lambda: dialog.robots.isEnabled())
        assert "cancelled" in dialog.detail.text() and dialog.action.text() == "Install robot"
        dialog.scope.setCurrentText("Installed")
        dialog.search.setText("Go2")
        assert dialog.robots.currentItem().text(3) == "Installed"
        assert not dialog.action.isVisible()
        assert not welcome.recent.entries()
        dialog.reject()
    finally:
        welcome.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_ROBOT_LIBRARY") != "1", reason="Real SDK install and GPU spawn"
)
@pytest.mark.parametrize("robot", ["panda", "aloha"])
def test_install_in_draft_then_spawn_in_project(qt_app, tmp_path, robot):
    from PySide6.QtCore import QSettings
    from workshop import robot_library
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.welcome import WelcomeWindow
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project, open_project
    from workshop.session import SimulationSession

    # Reuse the pinned download; the test owns its own installs and SDK lock.
    source = Path(os.environ["WORKSHOP_ROBOT_TEST_CACHE"]) / "downloads"
    snapshot = "mujoco_menagerie-" + robot_library.revision()
    downloads = robot_library.library_root() / "downloads"
    downloads.mkdir(parents=True)
    (downloads / snapshot).symlink_to(source / snapshot, target_is_directory=True)
    recent = RecentProjects(QSettings(str(tmp_path / "recent.ini"), QSettings.IniFormat))
    welcome = WelcomeWindow(recent)
    welcome.show()
    try:
        dialog = open_browser(welcome)
        dialog.search.setText(robot)
        assert dialog.action.text() == "Install robot"
        dialog.action.click()
        wait_for(lambda: dialog.install is None, timeout=180)
        assert dialog.robots.currentItem().text(3) == "Installed", dialog.detail.text()
        assert not recent.entries()
        dialog.reject()
    finally:
        welcome.close()

    project = create_project(tmp_path, "Arm workspace", "empty")
    session = SimulationSession(
        device=os.getenv("WORKSHOP_DEVICE", "cuda:0"),
        scene=project.document.scene,
        assets=project.assets(),
    )
    editor = WorkshopWindow(session, project=project, remember_layout=False, recent=recent)
    try:
        editor.show()
        wait_for(lambda: not editor.view.loading)
        dialog = open_browser(editor)
        dialog.scope.setCurrentText("Installed")
        dialog.search.setText(robot)
        assert dialog.action.text() == "Spawn robot"
        before = session.snapshot().scene
        dialog.action.click()
        wait_for(
            lambda: editor.snapshot.scene.version == before.version + 1 and not editor.bridge.busy,
            timeout=180,
        )
        spawned = editor.snapshot.scene.entities[-1]
        assert spawned.asset_id == robot_library.asset_id(f"{robot}_mj_description")
        assert editor.selected_id == spawned.id
        assert editor.robot_choice.currentData() == spawned.asset_id
        assert (
            editor.save_project()
            and open_project(project.file).document.scene.entities[-1] == spawned
        )
    finally:
        if editor.project_dirty:
            editor.save_project()
        editor.close()
