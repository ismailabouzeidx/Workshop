"""Verify a bundled Workshop build with `--self-test`.

Imports the bundled packages, verifies the texture library and the runtime manifests,
without a display, network or GPU. Use --desktop to also draw a stepped CPU scene.
"""

import argparse
import importlib
import sys

from . import runtime_install
from .external.materials import library_status
from .locations import ROOT

MODULES = (
    "PySide6.QtWidgets",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtSvg",
    "mujoco",
    "numpy",
    "scipy.spatial",
    "trimesh",
    "coacd",
    "rtree",
    "langchain",
    "langgraph",
    "keyring",
    "httpx",
    "PIL.Image",
    "workshop.desktop.window",
)
FILES = (
    "resources/fonts/InterVariable.ttf",
    "resources/workshop.svg",
    "assets/menagerie/unitree_go2/go2.xml",
    "assets/menagerie/unitree_go1/go1.xml",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--desktop", action="store_true", help="open a Qt project and step CPU physics"
    )
    parser.add_argument("--physics", action="store_true", help="step CPU physics without a window")
    args = parser.parse_args()
    for name in MODULES:
        importlib.import_module(name)
    for name in FILES:
        if not (ROOT / name).is_file():
            sys.exit(f"Missing {name}.")
    available, message = library_status()
    if not available:
        sys.exit(f"Texture library: {message}")
    sizes = []
    if runtime_install.managed():
        for flavor in runtime_install.FLAVORS:
            runtime = runtime_install.load(flavor)
            sizes.append(f"{flavor} runtime {runtime.download_bytes / 1e9:.1f} GB")
    version = (ROOT / "VERSION").read_text().strip() if (ROOT / "VERSION").is_file() else "source"
    print(
        f"Workshop {version}: {len(MODULES)} modules, textures and robots OK; " + ", ".join(sizes)
    )
    if args.desktop:
        check_desktop()
    if args.physics:
        check_physics()
    return 0


def check_physics():
    """Step the same Go2 on the CPU without a graphics context."""
    import tempfile
    from pathlib import Path

    from .contracts import Command
    from .projects import create_project
    from .session import SimulationSession

    with tempfile.TemporaryDirectory(prefix="workshop-physics-test-") as folder:
        project = create_project(Path(folder), "Go2 physics test", "go2_check")
        session = SimulationSession("cpu", scene=project.document.scene, assets=project.assets())
        try:
            result = session.submit(Command.STEP).result(timeout=180)
            if not result.ready or result.steps != 1 or len(result.entities[-1].joints) != 12:
                raise RuntimeError(result.error or "The Go2 physics self-test did not step.")
            print("CPU physics self-test passed: Go2 stepped through the simulation owner.")
        finally:
            session.close()


def check_desktop():
    """Open the bundled editor, step a Go2 on the CPU, and draw the physical state."""
    import faulthandler
    import tempfile
    import time
    from pathlib import Path

    from PySide6.QtCore import QSettings

    from .contracts import Command
    from .desktop.application import create_application
    from .desktop.recent import RecentProjects
    from .desktop.workspace import DesktopWorkspace
    from .projects import create_project

    app = create_application(["Workshop self-test"])
    failures = []

    def wait_for(predicate):
        end = time.monotonic() + 120
        while time.monotonic() < end:
            app.processEvents()
            if failures:
                raise RuntimeError(failures[0])
            if predicate():
                return
            time.sleep(0.02)
        raise RuntimeError("The Workshop desktop self-test timed out.")

    with tempfile.TemporaryDirectory(prefix="workshop-self-test-") as folder:
        root = Path(folder)
        recent = RecentProjects(QSettings(str(root / "recent.ini"), QSettings.Format.IniFormat))
        workspace = DesktopWorkspace(app, recent=recent, remember_layout=False)
        project = create_project(root, "Go2 smoke test", "go2_check")
        faulthandler.dump_traceback_later(90)
        try:
            workspace.show()
            workspace.open_project(str(project.file))
            editor = workspace.editor
            if editor is None:
                raise RuntimeError("The Workshop desktop could not open the Go2 project.")
            editor.view.render_failed.connect(failures.append)
            wait_for(
                lambda: editor.snapshot.ready and not editor.bridge.busy and editor.view.isValid()
            )
            editor.bridge.submit(Command.STEP)
            wait_for(lambda: editor.snapshot.steps == 1 and not editor.bridge.busy)
            image = editor.view.grab().toImage()
            if (
                editor.snapshot.device != "cpu"
                or len(editor.snapshot.entities[-1].joints) != 12
                or editor.view._failed
                or image.isNull()
            ):
                raise RuntimeError("The Workshop desktop did not render a stepped CPU Go2.")
            print("Desktop self-test passed: Go2 opened, stepped on CPU, and rendered.")
        finally:
            workspace.close()
            workspace.welcome.close()
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    raise SystemExit(main())
