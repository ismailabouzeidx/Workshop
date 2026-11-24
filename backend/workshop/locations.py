"""Where Workshop writes its data, and where its own read-only files are.

A source checkout keeps everything it writes under its artifacts/ folder. The AppImage
is read-only, so its launcher points WORKSHOP_DATA at the user's data directory.
"""

import os
from pathlib import Path

# The checkout, or the folder inside the AppImage that carries Workshop.
ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    configured = os.environ.get("WORKSHOP_DATA", "").strip()
    return Path(configured).expanduser() if configured else ROOT / "artifacts"
