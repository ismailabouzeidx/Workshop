"""Native libraries that must load in a set order, each checked in a fresh process: a wrong
order is a segmentation fault, which would take this test process down with it."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]


def run(code: str, **env) -> subprocess.CompletedProcess:
    # Only Workshop's own path: a host PYTHONPATH (ROS, say) must not change what loads.
    env = {**os.environ, "PYTHONPATH": str(BACKEND), "QT_QPA_PLATFORM": "offscreen", **env}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )


@pytest.mark.failure("F33")
@pytest.mark.parametrize(
    "first",
    [
        "workshop.external.colliders",
        # The headless MCP server's own order: its module, then physics, which loads torch.
        "workshop.agents.mcp_server; import workshop.engine",
    ],
)
def test_torch_runs_after_the_modules_that_load_coacd(first):
    result = run(
        f"import {first}; from workshop.external.colliders import load_coacd; "
        "load_coacd(); import torch; print(float(torch.ones(2).sum()))"
    )
    assert result.returncode == 0 and result.stdout.strip() == "2.0", (
        f"exit {result.returncode}\n{result.stderr[-1500:]}"
    )


# The editor's own start, with a window that makes an OpenGL context and then does what
# training's imports do (tensordict brings in triton). Only a Mesa driver loads the system
# LLVM, so elsewhere this passes either way.
EDITOR = """
import sys
from PySide6.QtCore import QTimer
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
from workshop.desktop import __main__ as editor

class Workspace:
    def __init__(self, app):
        self.app = app
    def show(self):
        self.context, self.surface = QOpenGLContext(), QOffscreenSurface()
        assert self.context.create()
        self.surface.create()
        assert self.context.makeCurrent(self.surface)
        import tensordict  # noqa: F401
        print("training imports loaded", flush=True)
        QTimer.singleShot(0, self.app.quit)
    def close(self):
        pass

editor.DesktopWorkspace = Workspace
sys.argv = sys.argv[:1]
sys.exit(editor.main())
"""


@pytest.mark.failure("F34")
@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Needs a display with a real OpenGL driver"
)
def test_the_editor_loads_triton_before_its_first_opengl_context():
    result = run(EDITOR, QT_QPA_PLATFORM=os.environ.get("QT_QPA_PLATFORM", "xcb"))
    assert result.returncode == 0 and "training imports loaded" in result.stdout, (
        f"exit {result.returncode}\n{result.stderr[-1500:]}"
    )
