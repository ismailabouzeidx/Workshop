"""How Filament lights and films a scene: its lights, sky, exposure and air.

Filament's camera is set for daylight ("sunny 16"), and MuJoCo hands it the sun's intensity
as lux and a lamp's as candela. Exposure compensation is not a plain gain in MuJoCo 4.0.1
(+7 EV came out 1.5x darker than lights raised 128x), and large offsets washed interiors
out, so exposure stays near 0 and lamps are raised by LAMP_GAIN instead (the MuJoCo 4 spike's
calibration: a warehouse with physically plausible lamps fit there). PBR Neutral tone
mapping keeps hues; ACES and filmic turned blue purple and red yellow. With no global
illumination, an image light (the sky, or a soft studio dome) fills the shadows.

A scene without its own look gets the studio: a sun over a soft grey dome, the editor's
backdrop for robots and primitives.
"""

import io
import math
from functools import lru_cache

import mujoco
import numpy as np

from ..scene import Atmosphere, SceneDefinition
from .sky import IMAGE_LIGHT_BOOST, LAYOUT, encode

# Lamps are raised this much over their physical candela to suit daylight exposure: at 350
# a room lit by an 800 and a 2,500 lumen lamp came out dim and blue under its sky's fill, at
# 2,500 warm and lit (measured on a furnished test room); 1,500 keeps a sunlit room's lamps
# from outshining its windows.
LAMP_GAIN = 1500.0
# The studio: a sun of this many lux over a dome whose fill puts shadows at about a fifth.
STUDIO_SUN_LUX = 50000.0
STUDIO_FILL = 16000.0
STUDIO_ZENITH = (0.32, 0.47, 0.72)
STUDIO_HORIZON = (0.82, 0.85, 0.88)
STUDIO_GROUND = (0.42, 0.42, 0.43)
# The studio's background is drawn brighter than a photographed sky's (sky.SKY_DISPLAY).
STUDIO_DISPLAY = 0.3
# Settings every view starts from (MuJoCo's `filament.*` model fields).
BASE = {
    "filament.cg.tone_mapping": "pbr_neutral",
    "filament.shadows.type": "pcss",
    "filament.shadows.map_size": 2048,
    "filament.ao.enabled": 1,
    "filament.ao.quality": "high",
    "filament.ao.radius": 0.3,
    "filament.haze.enabled": 0,
    "filament.aa.fxaa": 1,
}


def candela(light) -> float:
    """A lamp's lumens as the candela MuJoCo passes to Filament, raised by LAMP_GAIN."""
    if light.kind == "point":
        solid = 4 * math.pi
    else:
        solid = 2 * math.pi * (1 - math.cos(math.radians(light.cutoff)))
    return light.intensity / max(solid, 1e-3) * LAMP_GAIN


@lru_cache(maxsize=4)
def dome(
    zenith=STUDIO_ZENITH,
    horizon=STUDIO_HORIZON,
    ground=STUDIO_GROUND,
    side=256,
    display=STUDIO_DISPLAY,
) -> bytes:
    """A soft sky-to-ground gradient as a cube cross PNG (sRGB), in LAYOUT."""
    from PIL import Image

    from .sky import FACES

    cross = np.zeros((3 * side, 4 * side, 3), np.float32)
    t = (np.arange(side) + 0.5) / side * 2 - 1
    gx, gy = np.meshgrid(t, -t)
    zenith, horizon, ground = (np.array(c, np.float32) for c in (zenith, horizon, ground))
    for index, letter in enumerate(LAYOUT):
        if letter == ".":
            continue
        forward, up = (np.array(v) for v in FACES[letter])
        right = np.cross(forward, up)
        d = forward[None, None] + gx[..., None] * right + gy[..., None] * up
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        z = d[..., 2:3]
        sky = horizon + (zenith - horizon) * np.clip(z, 0, 1) ** 0.6
        earth = horizon + (ground - horizon) * np.clip(-z * 4, 0, 1)
        row, column = divmod(index, 4)
        cross[row * side : (row + 1) * side, column * side : (column + 1) * side] = np.where(
            z >= 0, sky, earth
        )
    out = io.BytesIO()
    # Dithered, so the soft gradient shows no 8-bit rings.
    noise = np.random.default_rng(0).uniform(0.0, 1.0, cross.shape)
    levels = np.clip(encode(cross * display) * 255 + noise, 0, 255)
    Image.fromarray(levels.astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


# Faces of the copy of a sky that lights the world. Filament blurs a reflection by how
# rough the surface is, stepping down the light's mip levels; from the 1024-pixel faces the
# background needs, a white arm's matte paint still mirrored the clouds.
LIGHT_SIDE = 32


def softened(png: bytes, side: int = LIGHT_SIDE) -> bytes:
    """A cube cross PNG with `side`-pixel faces, each texel the mean light (linear, not
    sRGB) of the texels it covers."""
    from PIL import Image

    srgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    face = linear.shape[0] // 3
    step = max(1, face // side)
    side = face // step
    small = linear.reshape(3 * side, step, 4 * side, step, 3).mean(axis=(1, 3))
    out = io.BytesIO()
    Image.fromarray(np.clip(encode(small) * 255 + 0.5, 0, 255).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def add_sky(spec, name, png: bytes, intensity: float, show: bool) -> None:
    """The sky as the background (the first skybox texture) and, from a softened copy, as
    the image light."""
    for texture, data in ((name, png), (f"{name}_light", softened(png))):
        spec.assets = {**spec.assets, f"{texture}.png": data}
        spec.add_texture(
            name=texture,
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            file=f"{texture}.png",
            gridsize=[3, 4],
            gridlayout=LAYOUT,
            colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
        )
    light = spec.worldbody.add_light(
        name=f"{name}_light", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture=f"{name}_light"
    )
    light.intensity = float(intensity)


def settings(spec, values) -> None:
    for name, value in values.items():
        if isinstance(value, str):
            spec.add_text(name=name, data=value)
        elif isinstance(value, (tuple, list)):
            spec.add_numeric(name=name, data=[float(v) for v in value])
        else:
            spec.add_numeric(name=name, data=[float(value)])


def air(atmosphere: Atmosphere) -> dict:
    values = {"filament.cg.exposure": atmosphere.exposure}
    if atmosphere.fog > 0:
        values.update(
            {
                "filament.fog.enabled": 1,
                "filament.fog.density": atmosphere.fog,
                "filament.fog.distance": atmosphere.fog_start,
                "filament.fog.color": atmosphere.fog_color,
                "filament.fog.height_falloff": 0.05,
                "filament.fog.maximum_opacity": 0.85,
                # The sky lies beyond this, so fog fades the far ground into it and leaves
                # the sky itself clear.
                "filament.fog.cut_off_distance": 1000.0,
            }
        )
    if atmosphere.bloom > 0:
        values.update({"filament.bloom.enabled": 1, "filament.bloom.strength": atmosphere.bloom})
    else:
        values["filament.bloom.enabled"] = 0
    values["filament.vignette.enabled"] = int(atmosphere.vignette)
    if atmosphere.vignette:
        values["filament.vignette.midpoint"] = 0.6
    return values


def apply(spec: mujoco.MjSpec, scene: SceneDefinition, assets=None) -> None:
    """Light and film `spec`, the render model of `scene`: its look, or the studio."""
    from ..assets import MissingAsset

    spec.visual.headlight.active = 0
    sun = next((light for light in spec.lights if light.name == "workshop_sun"), None)
    look = scene.look
    values = dict(BASE)
    if look is None:
        if sun is not None:
            sun.intensity = STUDIO_SUN_LUX
            sun.diffuse = [1.0, 0.97, 0.92]
            sun.bulbradius = 0.4
        add_sky(spec, "workshop_dome", dome(), STUDIO_FILL / STUDIO_DISPLAY, True)
        # A faint haze takes the ground to the horizon.
        values.update(air(Atmosphere(fog=0.012, fog_start=8.0, fog_color=STUDIO_HORIZON)))
        settings(spec, values)
        return
    if sun is not None:
        spec.delete(sun)
    for light in look.lights:
        kind = {
            "sun": mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            "spot": mujoco.mjtLightType.mjLIGHT_SPOT,
            "point": mujoco.mjtLightType.mjLIGHT_POINT,
        }[light.kind]
        direction = np.asarray(light.direction, float)
        direction /= np.linalg.norm(direction)
        added = spec.worldbody.add_light(
            name=f"light/{light.id}",
            type=kind,
            pos=list(light.position) if light.kind != "sun" else list(-direction * 50),
            dir=list(direction),
            castshadow=light.shadows,
        )
        added.diffuse = list(light.color)
        # The sun is matched to the image light's calibration (sky.IMAGE_LIGHT_BOOST).
        added.intensity = (
            light.intensity * IMAGE_LIGHT_BOOST if light.kind == "sun" else candela(light)
        )
        added.bulbradius = light.radius
        if light.kind == "spot":
            added.cutoff = light.cutoff
            added.exponent = 1
    shown = False
    if look.sky is not None and assets is not None:
        try:
            cube = assets.read(look.sky.cube)
        except MissingAsset:
            cube = None
        if cube is not None:
            add_sky(spec, "workshop_sky", cube, look.sky.light, look.sky.show)
            shown = look.sky.show
    if not shown and look.sky is None:
        # A dome fills the shadows of a world without a sky; dimmer than the studio's,
        # since the world's own lights are the key.
        add_sky(spec, "workshop_dome", dome(), 0.3 * STUDIO_FILL / STUDIO_DISPLAY, True)
        shown = True
    values["filament.skybox.enabled"] = int(shown)
    values.update(air(look.atmosphere))
    settings(spec, values)
