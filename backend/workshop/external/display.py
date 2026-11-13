"""Checks and stores the sandbox's display files (blender_display.py) for the editor.

The glTF comes from sandboxed authoring code, so it is treated as untrusted: one GLB with
its own buffer, no file or network references, known extensions only; lightmaps and the
sky are checked by their headers; and the sidecar is rebuilt from validated fields with
every file named by its content hash.
"""

import hashlib
import json
import math
import struct
import subprocess

from pydantic import BaseModel, ConfigDict, Field

from ..assets import SUFFIXES
from ..scene import MAX_DISPLAY_BYTES, DisplayFile, EnvironmentDisplay

MAX_SIDE_BYTES = 256 * 1024
MAX_LIGHTMAP_BYTES = 256 * 1024 * 1024
MAX_SKY_BYTES = 256 * 1024 * 1024
EXR_MAGIC = b"\x76\x2f\x31\x01"
PNG, PNG_END = b"\x89PNG\r\n\x1a\n", b"IEND\xaeB`\x82"
JPEG, JPEG_END = b"\xff\xd8\xff", b"\xff\xd9"
# What Blender's exporter writes for Workshop's scenes; anything else is refused.
EXTENSIONS = {
    "KHR_lights_punctual",
    "KHR_materials_emissive_strength",
    "KHR_materials_transmission",
    "KHR_materials_ior",
    "KHR_materials_volume",
    "KHR_materials_specular",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_unlit",
    "KHR_texture_transform",
    "KHR_texture_basisu",
    "KHR_mesh_quantization",
    "EXT_mesh_gpu_instancing",
}


class _Sky(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    file: str = Field(pattern=r"^display-sky\.(hdr|exr)$")
    strength: float = Field(ge=0, le=100)
    rotation_z: float = Field(ge=-100, le=100)


class _AreaLight(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    power: float = Field(ge=0, le=1e6)
    color: tuple[float, float, float]
    size: tuple[float, float]
    matrix: tuple[tuple[float, float, float, float], ...] = Field(min_length=4, max_length=4)


class _Lightmap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uv: int = Field(ge=0, le=7)
    file: str = Field(pattern=r"^display-light-[0-9]{3}\.exr$")
    # The alpha holds the suns' own light (blender_display.bake_sun); older bakes' is 1.
    sun: bool = False


class _Side(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sky: _Sky | None = None
    exposure: float = Field(default=0.0, ge=-10, le=10)
    view_transform: str = Field(default="AgX", max_length=40)
    area_lights: tuple[_AreaLight, ...] = Field(default=(), max_length=16)
    lightmaps: dict[str, _Lightmap] = Field(default_factory=dict, max_length=4)


def _read(directory, name, limit):
    path = directory / name
    if (
        path.is_symlink()
        or path.parent != directory
        or not path.is_file()
        or path.stat().st_size > limit
    ):
        raise ValueError(f"Invalid or oversized display file {name}.")
    return path.read_bytes()


def _whole_image(data: bytes) -> bool:
    """A PNG or JPEG that runs to its end marker: the exporter writes what it re-encodes
    through a temporary file, and a full disk cuts that file short without an error. Or a
    KTX2 image (ktx.encode_glb's) whose levels all lie within it."""
    from .ktx import whole_ktx2

    if data.startswith(PNG):
        return data.endswith(PNG_END)
    if data.startswith(JPEG):
        return data.rstrip(b"\x00").endswith(JPEG_END)
    return whole_ktx2(data)


def _check_images(data: bytes, document: dict, offset: int) -> None:
    images = document.get("images", [])
    if not images:
        return
    if offset + 8 > len(data):
        raise ValueError("The display glTF has images but no binary chunk.")
    size, kind = struct.unpack_from("<I4s", data, offset)
    binary = data[offset + 8 : offset + 8 + size]
    if kind != b"BIN\x00" or len(binary) != size:
        raise ValueError("The display glTF's binary chunk is malformed.")
    views = document.get("bufferViews", [])
    for index, image in enumerate(images):
        view = image.get("bufferView")
        if not isinstance(view, int) or not 0 <= view < len(views):
            raise ValueError(f"The display glTF's image {index} has no data.")
        start = views[view].get("byteOffset", 0)
        length = views[view].get("byteLength", 0)
        if not (isinstance(start, int) and isinstance(length, int) and 0 <= start <= size - length):
            raise ValueError(f"The display glTF's image {index} lies outside its data.")
        if not _whole_image(binary[start : start + length]):
            name = str(image.get("name", index))[:64]
            raise ValueError(
                f"The display glTF's image {name} is cut short or not a PNG, JPEG or KTX2."
            )


def check_glb(data: bytes) -> dict:
    """The GLB's JSON after checking its framing, that it refers to nothing outside and
    that its images are whole."""
    if len(data) < 20:
        raise ValueError("The display glTF is truncated.")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("The display file is not a glTF 2.0 binary.")
    size, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON" or 20 + size > len(data):
        raise ValueError("The display glTF's JSON chunk is malformed.")
    document = json.loads(data[20 : 20 + size])
    if document.get("asset", {}).get("version") != "2.0":
        raise ValueError("The display glTF is not version 2.0.")
    if (
        any("uri" in buffer for buffer in document.get("buffers", []))
        or len(document.get("buffers", [])) > 1
    ):
        raise ValueError("The display glTF must keep its data in its own binary chunk.")
    if any("uri" in image for image in document.get("images", [])):
        raise ValueError("The display glTF's images must be embedded.")
    unknown = set(document.get("extensionsUsed", [])) - EXTENSIONS
    if unknown:
        raise ValueError(
            f"The display glTF uses unsupported extensions: {', '.join(sorted(unknown))}."
        )
    _check_images(data, document, 20 + size)
    return document


def check_exr(data: bytes) -> None:
    if data[:4] != EXR_MAGIC:
        raise ValueError("A display lightmap is not an OpenEXR image.")


def check_hdr(data: bytes) -> None:
    if not (data.startswith(b"#?RADIANCE") or data.startswith(b"#?RGBE")):
        raise ValueError("The display sky is not a Radiance HDR image.")


def _store(blobs, data, media_type) -> DisplayFile:
    if not 0 < len(data) <= MAX_DISPLAY_BYTES:
        raise ValueError("A display file is empty or too large.")
    sha = hashlib.sha256(data).hexdigest()
    path = blobs / f"{sha}{SUFFIXES[media_type]}"
    if not path.exists():
        path.write_bytes(data)
    return DisplayFile(sha256=sha, size=len(data), media_type=media_type)


def compressed(glb: bytes, notes: list) -> bytes:
    """The checked display GLB with its images as KTX2, or as it is when the encoder is
    missing or fails: the editor draws either."""
    from . import ktx

    if not check_glb(glb).get("images"):
        return glb
    executable, reason = ktx.status()
    if executable is None:
        notes.append(f"Display textures stay JPEG and PNG: {reason}")
        return glb
    try:
        encoded = ktx.encode_glb(glb, executable)
        check_glb(encoded)
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        notes.append(f"Display textures stay JPEG and PNG: {error}"[:300])
        return glb
    if len(encoded) > MAX_DISPLAY_BYTES:
        notes.append("Display textures stay JPEG and PNG: as KTX2 the file is too large.")
        return glb
    return encoded


def store_display(directory, blobs, notes=None) -> EnvironmentDisplay:
    """Check the sandbox's display.glb, display.json and the files it names, and store
    them in `blobs`; the stored sidecar names each file by its content hash. The glTF's
    images are stored as KTX2 when the pinned encoder is installed (ktx.py); why they
    are not goes to `notes`."""
    glb = _read(directory, "display.glb", MAX_DISPLAY_BYTES)
    document = check_glb(glb)
    glb = compressed(glb, notes if notes is not None else [])
    side = _Side.model_validate_json(_read(directory, "display.json", MAX_SIDE_BYTES))
    nodes = {node.get("name") for node in document.get("nodes", [])}
    lightmaps, entries = [], {}
    for node, entry in side.lightmaps.items():
        if node not in nodes:
            raise ValueError(f"A display lightmap names a mesh the glTF lacks: {node[:64]}.")
        data = _read(directory, entry.file, MAX_LIGHTMAP_BYTES)
        check_exr(data)
        stored = _store(blobs, data, "image/x-exr")
        lightmaps.append(stored)
        entries[node] = {"uv": entry.uv, "sha256": stored.sha256, "sun": entry.sun}
    sky, sky_entry = None, None
    if side.sky is not None:
        data = _read(directory, side.sky.file, MAX_SKY_BYTES)
        hdr = side.sky.file.endswith(".hdr")
        (check_hdr if hdr else check_exr)(data)
        sky = _store(blobs, data, "image/vnd.radiance" if hdr else "image/x-exr")
        sky_entry = {
            "strength": side.sky.strength,
            "rotation_z": side.sky.rotation_z,
            "sha256": sky.sha256,
        }
    for light in side.area_lights:
        if not all(math.isfinite(v) for row in light.matrix for v in row):
            raise ValueError("A display area light is not placed.")
    stored_side = {
        "sky": sky_entry,
        "exposure": side.exposure,
        "view_transform": side.view_transform,
        "area_lights": [light.model_dump(mode="json") for light in side.area_lights],
        "lightmaps": entries,
    }
    return EnvironmentDisplay(
        glb=_store(blobs, glb, "model/gltf-binary"),
        side=_store(blobs, json.dumps(stored_side, sort_keys=True).encode(), "application/json"),
        sky=sky,
        lightmaps=tuple(lightmaps),
    )
