"""Verify a Workshop build and optionally exercise its simulator or PPO worker.

Imports the bundled packages, verifies the texture library and the runtime manifests,
without a display, network or GPU. Use --desktop to also draw a stepped CPU scene.
"""

import argparse
import importlib
import sys

from . import runtime_install
from .external.colliders import load_coacd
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
    parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--desktop", action="store_true", help="open a Qt project and step CPU physics"
    )
    parser.add_argument("--screenshot", metavar="PNG", help="save the stepped desktop viewport")
    parser.add_argument("--physics", action="store_true", help="step CPU physics without a window")
    parser.add_argument(
        "--training",
        nargs="?",
        const="auto",
        choices=("auto", "metal"),
        help="run a short Go2 PPO job and verify its checkpoint; 'metal' requires an Apple GPU",
    )
    parser.add_argument("--device", default="cpu", help="training physics device, such as cuda:0")
    args = parser.parse_args()
    for name in MODULES:
        importlib.import_module(name)
    load_coacd()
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
        f"Workshop {version}: {len(MODULES) + 1} modules, textures and robots OK; "
        f"{', '.join(sizes)}"
    )
    if args.desktop or args.screenshot:
        check_desktop(args.screenshot)
    if args.physics:
        check_physics()
    if args.training:
        check_training(args.device, require_metal=args.training == "metal")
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


def check_desktop(screenshot=None):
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
    from .filament import Frames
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
            if screenshot:
                editor.resize(1280, 800)
                editor.set_workspace_mode("scene")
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
            if screenshot:
                editor.view.set_selection("go2_1", highlight=False)
                editor.view.frame_selection()
                wait_for(lambda: not editor.view._dirty)
                frame = editor.view.frame()
                if frame is None or not (frame != frame[0, 0]).any():
                    raise RuntimeError("The desktop viewport rendered a flat color.")
                path = Path(screenshot)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not editor.view.grab().save(str(path), "PNG"):
                    raise RuntimeError(f"Could not save the viewport screenshot to {path}.")
                print(f"Saved the {Frames.__name__} viewport to {path}.")
            print(
                f"Desktop self-test passed: Go2 stepped on CPU and rendered with {Frames.__name__}."
            )
        finally:
            workspace.close()
            workspace.welcome.close()
            faulthandler.cancel_dump_traceback_later()


def check_training(device="cpu", *, require_metal=False):
    """Run the normal learning service and verify the checkpoint's device and weight update."""
    import tempfile
    import time
    from pathlib import Path
    from uuid import uuid4

    import torch

    from .contracts import Command
    from .projects import create_project
    from .session import SimulationSession
    from .training.models import TrainingRequest
    from .training.service import TrainingService, policy_device_for

    policy_device = policy_device_for(device)
    if require_metal and policy_device != "mps":
        raise RuntimeError("Metal training self-test requires a visible Apple GPU (PyTorch MPS).")
    if torch.device(policy_device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA training self-test requires a visible NVIDIA GPU and CUDA PyTorch."
        )

    with tempfile.TemporaryDirectory(prefix="workshop-training-test-") as folder:
        root = Path(folder)
        project = create_project(root, "Go2 training test", "go2_check")
        session = SimulationSession(device, scene=project.document.scene, assets=project.assets())
        service = TrainingService(root / "runs")
        try:
            snapshot = session.submit(Command.PREPARE).result(timeout=180)
            job = service.start(
                TrainingRequest(
                    iterations=10,
                    num_envs=32,
                    rollout_steps=8,
                    spec={
                        "extends": "walk",
                        "evaluation": {"environments": 2, "seconds": 1, "warmup_seconds": 0},
                    },
                ),
                snapshot,
                "go2_1",
                uuid4(),
            )
            deadline = time.monotonic() + 480
            while job.active and time.monotonic() < deadline:
                time.sleep(0.5)
                job = service.get(job.id)
            directory = Path(job.directory)
            if job.status != "succeeded" or not job.evaluation or not job.checkpoint:
                log = directory / "worker.log"
                if log.is_file():
                    print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
                raise RuntimeError(f"Go2 training self-test ended in {job.status}: {job.message}")

            locations = set()

            def record_location(storage, location):
                locations.add(location.split(":", 1)[0] if policy_device == "mps" else location)
                return storage  # Read the tensors on CPU for comparison.

            before = torch.load(directory / "initial.pt", map_location="cpu", weights_only=True)
            after = torch.load(job.checkpoint, map_location=record_location, weights_only=True)
            weights_changed = any(
                name.endswith(".weight")
                and not torch.equal(weight, before["actor_state_dict"][name])
                for name, weight in after["actor_state_dict"].items()
            )
            if (
                job.device != device
                or job.learning_device != policy_device
                or policy_device not in locations
                or not weights_changed
            ):
                raise RuntimeError(f"The Go2 policy did not update its weights on {policy_device}.")
            print(
                f"Go2 PPO self-test passed on {policy_device}, including held-out evaluation "
                f"on {device}."
            )
        finally:
            service.close()
            session.close()


if __name__ == "__main__":
    raise SystemExit(main())
