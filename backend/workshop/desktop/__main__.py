"""Start the native editor: python -m workshop.desktop."""

import sys

from .. import runtime_install
from .application import create_application
from .workspace import DesktopWorkspace


def main() -> int:
    app = create_application(sys.argv)
    if runtime_install.managed() and runtime_install.activate() is None:
        from .runtime_dialog import RuntimeDialog

        # Skipping leaves the editor usable; physics asks again from the project menu.
        RuntimeDialog().exec()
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
