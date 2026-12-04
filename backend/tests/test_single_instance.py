"""One editor per user: a later launch hands its project to the running editor and exits.

Each launch is its own process, as two clicks on the launcher are. The guard's name and lock
folder are the test's own, so an editor open on this computer is never asked anything.
"""

import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("PySide6", reason="the editor's guard needs Qt")
BACKEND = Path(__file__).resolve().parents[1]
# A launch as __main__ makes it, without the editor: it says whether it became the editor,
# and the editor then reports the first request a later launch hands it.
LAUNCH = """
import sys
from PySide6.QtCore import QCoreApplication, QTimer
from workshop.desktop.single_instance import SingleInstance

app = QCoreApplication([])
instance = SingleInstance(sys.argv[1], sys.argv[2])
if not instance.claim(sys.argv[3]):
    print("handed over", flush=True)
    raise SystemExit(0)
print("editor", flush=True)


def asked(request):
    print("asked for", repr(request), flush=True)
    app.quit()


instance.requested.connect(asked)
QTimer.singleShot(30000, app.quit)
app.exec()
"""


def launch(guard, request=""):
    env = {**os.environ, "PYTHONPATH": str(BACKEND), "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.Popen(
        [sys.executable, "-c", LAUNCH, *guard, request],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )


@pytest.fixture
def guard(tmp_path):
    return f"workshop-test-{uuid4().hex[:12]}", str(tmp_path)


def test_a_second_launch_hands_its_project_to_the_running_editor(guard):
    editor = launch(guard)
    try:
        assert editor.stdout.readline() == "editor\n"
        second = launch(guard, "/projects/demo/project.workshop")
        assert second.stdout.readline() == "handed over\n"
        assert second.wait(timeout=60) == 0
        assert editor.stdout.readline() == "asked for '/projects/demo/project.workshop'\n"
        assert editor.wait(timeout=60) == 0
    finally:
        editor.kill()


def test_a_launch_with_no_project_asks_the_editor_to_come_forward(guard):
    editor = launch(guard)
    try:
        assert editor.stdout.readline() == "editor\n"
        assert launch(guard).wait(timeout=60) == 0
        assert editor.stdout.readline() == "asked for ''\n"
    finally:
        editor.kill()


def test_a_launch_after_the_editor_crashed_becomes_the_editor(guard):
    crashed = launch(guard)
    assert crashed.stdout.readline() == "editor\n"
    crashed.kill()  # No clean exit: its lock file and socket stay behind.
    crashed.wait(timeout=60)
    again = launch(guard)
    try:
        assert again.stdout.readline() == "editor\n"
    finally:
        again.kill()
