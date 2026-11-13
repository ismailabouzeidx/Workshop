"""GPU-compressed display textures: the editor's display glTF with its images as KTX2.

The editor's three.js view decodes JPEG and PNG textures to raw RGBA on the GPU. KTX2
textures (UASTC, Basis Universal) are transcoded to the GPU's own block format instead:
measured on a castle on an RTX 3060, 758 MiB of textures took 201 MiB as BC7, with no
visible difference (41-43 dB against the original) and the same load time. KTX-Software's
`ktx` tool encodes them. It is pinned to 4.4.2 and its files are checked by SHA-256 before
use; `scripts/fetch_ktx.py` installs it. Without it the display file keeps its JPEG and
PNG textures, and the editor draws them as before.
"""

import hashlib
import io
import json
import math
import os
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "4.4.2"
ARCHIVE = f"KTX-Software-{VERSION}-Linux-x86_64.tar.bz2"
URL = f"https://github.com/KhronosGroup/KTX-Software/releases/download/v{VERSION}/{ARCHIVE}"
# Khronos publishes the archive's SHA-1; the SHA-256s were taken from that verified copy.
ARCHIVE_SHA1 = "c6b08c817f8c8dd299deccae4f2fbb8d55e9acd2"
ARCHIVE_SHA256 = "a8781bad05f9624edbf910b7f258cd0a4ba7d3e63b49ecc0a0ab440bf6a0a245"
FOLDER = f"KTX-Software-{VERSION}-Linux-x86_64"
FILES = {
    "bin/ktx": "2028e023a18e827e66362a9e184052f40192566b10f92655a337e2eb8ea0829b",
    "lib/libktx.so.4.4.2": "0792dd32ce7d2a101d614a3d1dc1f2b4297869d9cab5d7f0bb4fee304c4c9bcc",
}
REPOSITORY = Path(__file__).resolve().parents[3]
# Material slots whose images hold colour (sRGB); every other image holds data (linear).
COLOUR = {"baseColorTexture", "emissiveTexture", "sheenColorTexture", "specularColorTexture"}
KTX2 = b"\xabKTX 20\xbb\r\n\x1a\n"
# UASTC at quality 2 with zstd: near-lossless, and no larger than the JPEGs it replaces.
ENCODE = ("--encode", "uastc", "--uastc-quality", "2", "--zstd", "18", "--generate-mipmap")
SECONDS = 300  # Per image.
MAX_SIDE = 2048

_verified: dict[Path, tuple] = {}


def tool_root() -> Path:
    configured = os.environ.get("WORKSHOP_KTX", "").strip()
    root = Path(configured).expanduser() if configured else REPOSITORY / "artifacts" / "tools"
    return root / FOLDER


def status():
    """(the `ktx` executable or None, why): None unless every pinned file matches."""
    root = tool_root()
    for relative, digest in FILES.items():
        path = root / relative
        try:
            state = path.stat()
        except OSError:
            return None, f"KTX-Software {VERSION} is not installed; run scripts/fetch_ktx.py."
        key = (state.st_ino, state.st_mtime_ns, state.st_size)
        if _verified.get(path) != key:
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                return None, f"{relative} does not match KTX-Software {VERSION}; fetch it again."
            _verified[path] = key
    return root / "bin" / "ktx", f"KTX-Software {VERSION}"


def colour_images(document) -> set[int]:
    """The images some material shows as colour, by the slots that use them."""
    textures = document.get("textures", [])
    found = set()

    def visit(value, slot=None):
        if isinstance(value, dict):
            if slot in COLOUR and isinstance(value.get("index"), int):
                texture = textures[value["index"]] if value["index"] < len(textures) else {}
                if isinstance(texture.get("source"), int):
                    found.add(texture["source"])
            for key, inner in value.items():
                visit(inner, key)
        elif isinstance(value, list):
            for inner in value:
                visit(inner, slot)

    visit(document.get("materials", []))
    return found


def encode_image(ktx, data: bytes, colour: bool) -> bytes:
    """One image as UASTC KTX2 with mipmaps. Block-compressed GPU formats need every
    mip level's sides in multiples of four: the image is resized to powers of two first
    (a 2048 x 2075 texture otherwise never reached the GPU and drew grey)."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as picture:
        alpha = picture.mode in ("RGBA", "LA") or "transparency" in picture.info
        plain = picture.convert("RGBA" if alpha else "RGB")
    plain.info.pop("icc_profile", None)  # Its material slot says which space it is.
    # At most MAX_SIDE across: ABO's furniture comes with 4K maps, and the editor shows
    # no difference past 2K at room scale while the GPU holds four times as much.
    shrink = max(1.0, max(plain.size) / MAX_SIDE)
    size = tuple(2 ** max(0, round(math.log2(side / shrink))) for side in plain.size)
    if size != plain.size:
        plain = plain.resize(size, Image.Resampling.LANCZOS)
    space = "SRGB" if colour else "UNORM"
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "image.png", Path(folder) / "image.ktx2"
        plain.save(source)
        command = [
            str(ktx),
            "create",
            "--format",
            f"R8G8B8A8_{space}" if alpha else f"R8G8B8_{space}",
            "--assign-tf",
            "srgb" if colour else "linear",
            *ENCODE,
            str(source),
            str(target),
        ]
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=SECONDS,
            env={
                "PATH": os.environ.get("PATH", ""),
                "LD_LIBRARY_PATH": str(ktx.parent.parent / "lib"),
            },
        )
        if done.returncode or not target.is_file():
            raise ValueError(f"ktx could not encode an image: {done.stderr.strip()[-300:]}")
        return target.read_bytes()


def encode_glb(data: bytes, ktx, workers=None) -> bytes:
    """A checked display GLB (display.check_glb) with every image re-encoded as KTX2
    under KHR_texture_basisu, its binary chunk repacked around the new images."""
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    images = document.get("images", [])
    if not images:
        return data
    offset = 20 + length
    binary = data[offset + 8 : offset + 8 + struct.unpack_from("<I", data, offset)[0]]
    views = document["bufferViews"]

    def view_bytes(index):
        start = views[index].get("byteOffset", 0)
        return binary[start : start + views[index]["byteLength"]]

    colour = colour_images(document)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        encoded = list(
            pool.map(
                lambda i: encode_image(ktx, view_bytes(images[i]["bufferView"]), i in colour),
                range(len(images)),
            )
        )
    replaced = {image["bufferView"]: blob for image, blob in zip(images, encoded, strict=True)}
    for image in images:
        image["mimeType"] = "image/ktx2"
    for texture in document.get("textures", []):
        if "source" in texture:
            extensions = texture.setdefault("extensions", {})
            extensions["KHR_texture_basisu"] = {"source": texture.pop("source")}
    for key in ("extensionsUsed", "extensionsRequired"):
        document[key] = sorted(set(document.get(key, [])) | {"KHR_texture_basisu"})
    packed = bytearray()
    for index, view in enumerate(views):
        blob = replaced.get(index, view_bytes(index))
        view["byteOffset"] = len(packed)
        view["byteLength"] = len(blob)
        packed += blob + b"\0" * (-len(blob) % 4)
    document["buffers"][0]["byteLength"] = len(packed)
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 28 + len(text) + len(packed)
    return b"".join(
        (
            b"glTF",
            struct.pack("<II", 2, total),
            struct.pack("<I", len(text)) + b"JSON" + text,
            struct.pack("<I", len(packed)) + b"BIN\0" + bytes(packed),
        )
    )


def whole_ktx2(data: bytes) -> bool:
    """A KTX2 file whose mip levels all lie within it."""
    if not data.startswith(KTX2) or len(data) < 80:
        return False
    levels = max(1, struct.unpack_from("<I", data, 40)[0])
    if len(data) < 80 + 24 * levels:
        return False
    for level in range(levels):
        start, size, _ = struct.unpack_from("<QQQ", data, 80 + 24 * level)
        if start + size > len(data):
            return False
    return True
