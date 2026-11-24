"""The pinned CC0 texture library that Blender authoring can draw on.

`resources/materials/manifest.json` (in git) pins each Poly Haven texture by URL
and sha256. `scripts/fetch_materials.py` downloads them once to the library
folder. The sandbox sees that folder read-only, and only when it matches the
manifest exactly; textures always come from here, never from sandbox output.
"""

import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..locations import ROOT as REPOSITORY
from ..locations import data_root

MANIFEST = REPOSITORY / "resources" / "materials" / "manifest.json"


class Material(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    name: str
    tile_m: float = Field(gt=0, le=20)
    color: str = Field(pattern=r"^#[0-9a-f]{6}$")
    tags: tuple[str, ...]
    url: str = Field(pattern=r"^(https://dl\.polyhaven\.org/|file://)")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(gt=0, le=8 * 1024 * 1024)
    # Poly Haven's "1K" files are not always exactly 1024 pixels on a side.
    width: int = Field(ge=1, le=2048)
    height: int = Field(ge=1, le=2048)


class MaterialManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: str
    homepage: str
    license: str
    attribution: str
    materials: tuple[Material, ...]

    def get(self, material_id: str) -> Material:
        material = next((m for m in self.materials if m.id == material_id), None)
        if material is None:
            raise ValueError(f"Unknown library material {material_id!r}; call list_materials.")
        return material


@lru_cache(maxsize=4)
def load_manifest(path: Path = MANIFEST) -> MaterialManifest:
    return MaterialManifest.model_validate_json(Path(path).read_bytes())


def manifest_sha256(path: Path = MANIFEST) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_root() -> Path:
    configured = os.environ.get("WORKSHOP_MATERIALS", "").strip()
    return Path(configured).expanduser() if configured else data_root() / "materials"


_verified: dict[Path, tuple[int, int, int]] = {}
_lock = threading.Lock()


def library_status(root: Path | None = None, manifest: MaterialManifest | None = None):
    """(True, "") only when the folder holds exactly the manifest's verified files."""
    root = Path(root or library_root())
    manifest = manifest or load_manifest()
    expected = {f"{m.id}.jpg": m for m in manifest.materials}
    if not root.is_dir() or root.is_symlink():
        return False, "Texture library not installed; run scripts/fetch_materials.py."
    present = {entry.name for entry in root.iterdir()}
    if present != set(expected):
        return False, "Texture library folder differs from the manifest; rerun fetch_materials.py."
    for name, material in expected.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            return False, f"Texture library file {name} is invalid; rerun fetch_materials.py."
        state = path.stat()
        key = (state.st_ino, state.st_mtime_ns, state.st_size)
        with _lock:
            if _verified.get(path) == key:
                continue
        if state.st_size != material.bytes or file_digest(path) != material.sha256:
            return False, f"Texture library file {name} does not match its pinned hash."
        with _lock:
            _verified[path] = key
    return True, f"{len(expected)} CC0 textures from {manifest.source}."


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def catalogue(manifest: MaterialManifest | None = None) -> list[dict]:
    """What authoring code may request: IDs, real tile sizes and descriptive tags."""
    manifest = manifest or load_manifest()
    return [
        {"id": m.id, "name": m.name, "tile_m": m.tile_m, "color": m.color, "tags": list(m.tags)}
        for m in manifest.materials
    ]


def manifest_json() -> bytes:
    """The authoring-side view of the library, mounted for the Blender helper."""
    manifest = load_manifest()
    return json.dumps(
        {"attribution": manifest.attribution, "materials": catalogue(manifest)}
    ).encode()
