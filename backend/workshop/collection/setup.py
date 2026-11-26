"""Install or repair the optional CPU-only export runtime with uv."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from filelock import FileLock

from ..locations import data_root

PACKAGES = ("lerobot[dataset]==0.7.0", "pycocotools==2.0.11")


def tools_python():
    return Path(
        os.environ.get("WORKSHOP_DATASET_PYTHON") or data_root() / "dataset-tools/bin/python"
    )


def _run(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "Export tools setup failed.")[-1500:])


def prepare_tools(*, repair=False):
    """Prepare the fixed exporter once across projects, away from the simulation thread."""
    python = tools_python()
    if os.environ.get("WORKSHOP_DATASET_PYTHON"):
        if not python.is_file():
            raise RuntimeError(f"The configured export interpreter does not exist: {python}")
        return python
    folder = python.parent.parent
    folder.parent.mkdir(parents=True, exist_ok=True)
    receipt = folder / ".workshop-packages"
    pinned = "\n".join(PACKAGES)
    with FileLock(folder.parent / ".dataset-tools.lock"):
        if not repair and python.is_file() and receipt.is_file() and receipt.read_text() == pinned:
            return python
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("Install uv from docs.astral.sh/uv, then retry the dataset export.")
        if not python.is_file():
            _run([uv, "venv", "--python", "3.13", str(folder)])
        _run([uv, "pip", "install", "--python", str(python), "--torch-backend", "cpu", *PACKAGES])
        _run(
            [
                str(python),
                "-I",
                "-c",
                "from lerobot.datasets.lerobot_dataset import LeRobotDataset; "
                "from pycocotools.mask import encode",
            ]
        )
        receipt.write_text(pinned)
    return python


if __name__ == "__main__":
    try:
        prepare_tools(repair=True)
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
