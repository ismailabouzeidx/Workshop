"""Check that a build carries everything it should: `Workshop.AppImage --self-test`.

Imports the bundled packages, verifies the texture library and the runtime manifests,
and needs no display, network or GPU, so release builds can run it in CI.
"""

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
