"""Start the native editor: python -m workshop.desktop."""

import os
import sys

from ..session import SimulationSession
from .application import create_application
from .window import WorkshopWindow


def main() -> int:
    app = create_application(sys.argv)
    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))
    try:
        window = WorkshopWindow(session)
        window.show()
        return app.exec()
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
