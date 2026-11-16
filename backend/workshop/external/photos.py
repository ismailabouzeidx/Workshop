"""What a Cycles photo of a generated environment asks for, and the check of what Blender
wrote. Each render gets its own folder with its inputs and `photo.png`.
"""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..scene import Vector3

# Blender's bundled CC0 skies (Poly Haven), lighting scenes without their own.
SKIES = ("courtyard", "forest", "city", "interior", "night", "studio", "sunrise", "sunset")


class PhotoCamera(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    position: Vector3
    forward: Vector3
    fovy: float = Field(ge=5, le=150)


class PhotoRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    width: int = Field(ge=64, le=3840)
    height: int = Field(ge=64, le=2160)
    samples: int = Field(ge=1, le=4096)
    camera: PhotoCamera
    # Direction the editor's sun shines; used when the scene brings no lights.
    sun: Vector3
    sky: Literal[SKIES] = "courtyard"
    gpu: bool = False


def check_photo(directory, request):
    """The image Blender wrote: a PNG of the requested size. Returns the device used."""
    from PIL import Image

    path = directory / "photo.png"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("Blender did not write the photo.")
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (request.width, request.height):
            raise ValueError("Blender wrote an unexpected image.")
    try:
        device = json.loads((directory / "render.json").read_text())["device"]
    except (OSError, ValueError, KeyError):
        device = "CPU"
    return "GPU" if device == "GPU" else "CPU"
