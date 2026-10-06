"""Start the native editor: python -m workshop.desktop."""

import sys

from .application import create_application
from .workspace import DesktopWorkspace


def main() -> int:
    app = create_application(sys.argv)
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
