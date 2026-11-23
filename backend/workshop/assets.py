"""Content-addressed project files (render meshes and textures) referenced by scenes.

Files are named by their sha256 in one folder. Scenes keep only references, so
project JSON, snapshots and model prompts stay small. Reads verify each file's
hash once per on-disk state; a missing or altered file raises `MissingAsset`,
and renderers fall back to the inline physics geometry.
"""

import hashlib
import os
import shutil
import threading
from pathlib import Path

from .scene import AssetRef

SUFFIXES = {
    "model/obj": ".obj",
    "image/png": ".png",
    "image/jpeg": ".jpg",
}


class MissingAsset(Exception):
    """A referenced file is absent or does not match its recorded hash."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_jpeg(path):
    """Decode a reference once, respecting camera orientation and bounding model input size."""
    import io

    from PIL import Image, ImageOps

    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as original:
        if original.width * original.height > 40_000_000:
            raise ValueError("Choose a reference under 40 megapixels.")
        image = ImageOps.exif_transpose(original)
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.convert("RGB").save(output, "JPEG", quality=88)
        return output.getvalue()


class AssetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._verified: dict[str, tuple[int, int, int]] = {}
        # Physics, render-worker and GUI threads all read through one store.
        self._lock = threading.Lock()

    def path(self, ref: AssetRef) -> Path:
        return self.root / f"{ref.sha256}{SUFFIXES[ref.media_type]}"

    def ingest(self, source: Path, ref: AssetRef) -> Path:
        """Add a file once. Identical content is shared; nothing is overwritten in place."""
        source, target = Path(source), self.path(ref)
        if (
            source.is_symlink()
            or not source.is_file()
            or source.stat().st_size != ref.size
            or file_sha256(source) != ref.sha256
        ):
            raise ValueError(f"{source.name} does not match its asset reference.")
        try:
            self.read(ref)
            return target
        except MissingAsset:
            pass
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / f".{ref.sha256}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def add(self, data: bytes, media_type: str, **texture) -> AssetRef:
        """Store `data` under its hash and return its reference; `texture` (width, height,
        source, license) makes it a TextureRef."""
        from .scene import TextureRef

        sha = hashlib.sha256(data).hexdigest()
        cls = TextureRef if texture else AssetRef
        ref = cls(sha256=sha, size=len(data), media_type=media_type, **texture)
        target = self.path(ref)
        if not target.is_file():
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.root / f".{sha}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                temporary.write_bytes(data)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        return ref

    def read(self, ref: AssetRef) -> bytes:
        path = self.path(ref)
        try:
            if path.is_symlink():
                raise MissingAsset(f"Asset {path.name} is a symbolic link.")
            state = path.stat()
            data = path.read_bytes()
        except OSError as error:
            raise MissingAsset(f"Asset {path.name} is missing.") from error
        key = (state.st_ino, state.st_mtime_ns, state.st_size)
        with self._lock:
            known = self._verified.get(ref.sha256) == key
        if not known:
            if len(data) != ref.size or hashlib.sha256(data).hexdigest() != ref.sha256:
                raise MissingAsset(f"Asset {path.name} does not match its recorded hash.")
            with self._lock:
                self._verified[ref.sha256] = key
        return data
