"""HDRI skies as MuJoCo image lights and skyboxes, and the sun found in them.

A Poly Haven sky (equirectangular Radiance HDR, read by imageio) becomes MuJoCo's cube cross
(".U..LFRB.D.." in a 4x3 grid of square faces), stored 8-bit sRGB with its brightest half
percent clipped. Filament lights the world with it as an image light whose intensity puts
the clipped scale back, and draws it as the background. The sun is the cluster of pixels far
brighter than the clipped sky: its direction and the illuminance it gives become a
directional light, since an 8-bit sky cannot carry it (worked out in the MuJoCo 4 spike,
artifacts/mujoco4-spike/worlds/showcase.py).
"""

import json

import numpy as np

from ..external import polyhaven

LAYOUT = ".U..LFRB.D.."
# Each cube face's forward and up direction in Workshop's Z-up world.
FACES = {
    "R": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "B": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "L": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "F": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "U": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "D": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
}
FACE_SIDE = 1024
# Lux of the sun at a clear noon, which a sky's own sun is scaled to by default.
CLEAR_SUN = 60000.0
# A uniform image light lights a plane this much above pi times its radiance (measured in
# the spike's worlds/calibrate.py), so the sun is raised to match.
IMAGE_LIGHT_BOOST = 1.42
# MuJoCo draws the skybox at Filament's fixed scale apart from the image light; the
# background texels are scaled by this to sit where the image light puts the world.
SKY_DISPLAY = 0.12


def folder(hdri_id):
    return polyhaven.cache_root() / "hdris" / hdri_id


def read(hdri_id):
    """The fetched sky as float RGB (height, width, 3), and its manifest."""
    import imageio.v3 as iio

    path = folder(hdri_id) / "manifest.json"
    if not path.is_file():
        raise ValueError(
            f"Sky {hdri_id!r} is not downloaded: search_assets for skies (hdris), then "
            "fetch_asset it."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("kind") != "hdris":
        raise ValueError(f"{hdri_id!r} is not a sky.")
    # The sharpest copy fetched: 1024-pixel faces need the 4K image (polyhaven.SHARP).
    order = ("_4k.", "_2k.", "_1k.")
    files = sorted(
        folder(hdri_id).glob("*.hdr"),
        key=lambda p: next((i for i, size in enumerate(order) if size in p.name), len(order)),
    )
    if not files:
        raise ValueError(f"Sky {hdri_id!r} has no HDR image; fetch_asset it again.")
    return np.asarray(iio.imread(files[0]), np.float32)[..., :3], manifest


def cube_cross(hdr, side=FACE_SIDE, rotation=0.0):
    """An equirectangular sky (Blender's mapping) as MuJoCo's cube cross, turned `rotation`
    radians about Z."""
    height, width, _ = hdr.shape
    cross = np.zeros((3 * side, 4 * side, 3), np.float32)
    t = (np.arange(side) + 0.5) / side * 2 - 1
    gx, gy = np.meshgrid(t, -t)
    c, s = np.cos(-rotation), np.sin(-rotation)
    for index, letter in enumerate(LAYOUT):
        if letter == ".":
            continue
        forward, up = (np.array(v) for v in FACES[letter])
        right = np.cross(forward, up)
        d = forward[None, None] + gx[..., None] * right + gy[..., None] * up
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        x, y = c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]
        u = (0.5 - np.arctan2(y, x) / (2 * np.pi)) % 1.0
        v = np.arccos(np.clip(d[..., 2], -1, 1)) / np.pi
        face = hdr[
            np.clip((v * height).astype(int), 0, height - 1),
            np.clip((u * width).astype(int), 0, width - 1),
        ]
        row, column = divmod(index, 4)
        # MuJoCo shows a skybox face mirrored left to right from inside.
        cross[row * side : (row + 1) * side, column * side : (column + 1) * side] = face[:, ::-1]
    return cross


def direction(u, v, rotation=0.0):
    """The Z-up direction of equirectangular coordinates (u, v) in [0, 1]."""
    phi = (0.5 - u) * 2 * np.pi + rotation
    theta = v * np.pi
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def find_sun(hdr, clip, rotation=0.0):
    """(direction toward the sun, its irradiance above `clip` in the sky's units): the
    pixels brighter than `clip` are the sun. (None, 0) for a sky without one."""
    height, width, _ = hdr.shape
    luminance = hdr @ np.array([0.2126, 0.7152, 0.0722])
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / width
    solid = (2 * np.pi / width) * (np.pi / height) * np.sin(v * np.pi)[:, None]
    bright = luminance > clip
    excess = np.where(bright, luminance - clip, 0.0) * solid
    total = float(excess.sum())
    if total <= 0:
        return None, 0.0
    rows, cols = np.nonzero(bright)
    weights = excess[rows, cols]
    uu = float((u[cols] * weights).sum() / weights.sum())
    vv = float((v[rows] * weights).sum() / weights.sum())
    return direction(uu, vv, rotation), total


def encode(linear):
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def prepare(hdri_id, rotation_degrees=0.0, sun_lux=CLEAR_SUN):
    """The sky's cube cross as PNG bytes, the image light's intensity, and its sun as
    (direction it shines toward, lux) or None; with the sky's manifest."""
    import io

    from PIL import Image

    hdr, manifest = read(hdri_id)
    rotation = np.radians(rotation_degrees)
    cross = cube_cross(hdr, FACE_SIDE, rotation)
    peak = float(np.percentile(cross, 99.5))
    if not peak > 0:
        raise ValueError(f"Sky {hdri_id!r} is black.")
    toward, irradiance = find_sun(hdr, peak, rotation)
    # The sky's units scaled so its sun gives `sun_lux`; a sky without a sun (an overcast
    # day, an interior) keeps a nominal scale that lights a room like daylight indoors.
    scale = sun_lux / irradiance if toward is not None and toward[2] > 0.02 else 3000.0 / peak
    ldr = np.clip(cross / peak, 0, 1) * SKY_DISPLAY
    out = io.BytesIO()
    Image.fromarray((encode(ldr) * 255 + 0.5).astype(np.uint8)).save(out, "PNG")
    sun = None
    if toward is not None and toward[2] > 0.02:
        sun = (tuple(float(v) for v in -toward), sun_lux * IMAGE_LIGHT_BOOST)
    return out.getvalue(), scale * peak / SKY_DISPLAY, sun, manifest
