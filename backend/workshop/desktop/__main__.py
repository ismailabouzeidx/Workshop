"""Start the native editor: python -m workshop.desktop."""

import sys

from .. import runtime_install
from .application import create_application
from .workspace import DesktopWorkspace


def load_triton_before_opengl() -> None:
    """Load triton before any window makes an OpenGL context. Mesa's drivers (an Intel GPU
    showing the desktop of a laptop that computes on NVIDIA, say) load the system LLVM, and
    triton, which training's imports bring in later, carries its own: loaded after the
    system's, it crashes the editor with a segmentation fault. Loaded first, both work."""
    try:
        import triton  # noqa: F401
    except ImportError:  # No physics runtime yet, or a torch build without triton.
        pass


def main() -> int:
    app = create_application(sys.argv)
    if runtime_install.managed() and runtime_install.activate() is None:
        from .runtime_dialog import RuntimeDialog

        # Skipping leaves the editor usable; physics asks again from the project menu.
        RuntimeDialog().exec()
    # After the runtime is active (it provides torch and triton), before the first window.
    load_triton_before_opengl()
    workspace = DesktopWorkspace(app)
    try:
        workspace.show()
        if len(sys.argv) > 1:
            workspace.open_project(sys.argv[1])
        return app.exec()
    finally:
        workspace.close()


if __name__ == "__main__":
    raise SystemExit(main())
