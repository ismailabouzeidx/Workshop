"""Shared look for classic MuJoCo renders: sky, sun shadows, haze and matte surfaces.

The editor viewport, training replays and environment previews use these settings
so every view of a scene matches. Physics and robot cameras do not depend on them.
"""

import mujoco

# The editor keeps a dark studio backdrop; generated worlds sit under a daylight sky.
STUDIO = ((0.07, 0.09, 0.12), (0.27, 0.31, 0.36))
DAYLIGHT = ((0.25, 0.42, 0.68), (0.72, 0.8, 0.88))
FLOOR = (0.16, 0.18, 0.21)
# Shadow casters must lie between the light and its focus; scenes stay below this.
SUN_DISTANCE = 30.0
# The editor's lights, shared by the scene sun (terrain.py) and the headlight below.
DEFAULT_SUN = (0.3, -0.3, -1.0)
SUN_AMBIENT, SUN_DIFFUSE = 0.25, 0.8
HEADLIGHT_AMBIENT, HEADLIGHT_DIFFUSE = 0.22, 0.3
# How much a robot's live shadow darkens a baked surface, at most.
BAKED_SHADOW = 0.45


def sky_horizon(png: bytes):
    """The average color of a skybox cross's horizon band, for fog and haze."""
    import io

    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(png)) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    face = pixels.shape[0] // 3
    # The middle row of faces holds the four horizontal views; take a band at eye level.
    band = pixels[face + int(0.45 * face) : face + int(0.55 * face)]
    return tuple(float(v) for v in band.reshape(-1, 3).mean(axis=0))


def apply_look(spec: mujoco.MjSpec, *, outdoor: bool = False, sky: bytes | None = None) -> None:
    zenith, horizon = DAYLIGHT if outdoor else STUDIO
    if sky is not None:
        horizon = sky_horizon(sky)
    visual = spec.visual
    visual.global_.fovy = 45
    # A dim headlight keeps faces readable; the sun provides shape and shadows.
    visual.headlight.ambient = [HEADLIGHT_AMBIENT] * 3
    visual.headlight.diffuse = [HEADLIGHT_DIFFUSE] * 3
    visual.headlight.specular = [0.05, 0.05, 0.05]
    visual.quality.shadowsize = 4096
    visual.map.shadowclip = 3
    visual.map.fogstart = 1.5
    visual.map.fogend = 6
    visual.rgba.fog = [*horizon, 1]
    visual.rgba.haze = [*horizon, 1]
    if sky is not None:
        # Fog is drawn over the skybox too; a real sky gives depth itself, so the fog
        # only tints what lies far beyond the scene.
        visual.map.fogstart = 2
        visual.map.fogend = 1000
        # The world that lit the scene, rendered by Blender as MuJoCo's cube cross.
        spec.assets = {**spec.assets, "workshop_sky.png": sky}
        spec.add_texture(
            name="background",
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            file="workshop_sky.png",
            gridsize=[3, 4],
            gridlayout=".U..LFRB.D..",
        )
    else:
        spec.add_texture(
            name="background",
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=zenith,
            rgb2=horizon,
            width=256,
            height=1536,
        )
    # Geoms without their own material get a soft, low-gloss finish instead of
    # MuJoCo's plastic default. Its rgba matches the default geom color, so the
    # renderer keeps using each geom's own color.
    spec.add_material(name="workshop_matte", rgba=[0.5, 0.5, 0.5, 1], specular=0.12, shininess=0.15)
    for geom in spec.geoms:
        if not geom.material:
            geom.material = "workshop_matte"


def baked_finish(facing, sun, renderer="classic"):
    """Material color and emission that show a lightmap's texels as baked.

    Classic OpenGL adds emission and the headlight in one pass and each shadow-casting
    light in another, all multiplied by the texture. Splitting the texel's brightness
    between them keeps lit pixels at the baked value while a robot's shadow, which
    removes the sun pass, still darkens the surface (by up to BAKED_SHADOW).

    mujoco_warp ignores emission and light intensities: it multiplies the texture by
    half a sky/ground ambient term plus the sun's cosine, so the color divides that out.
    Warp colors may exceed 1, which MuJoCo accepts for materials.
    """
    import numpy as np

    normal = np.asarray(facing, float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    light = -np.asarray(sun, float)
    light /= max(np.linalg.norm(light), 1e-9)
    cosine = max(0.0, float(normal @ light))
    if renderer == "warp":
        sky = 0.5 * (normal[2] + 1)
        ambient = np.array([0.4, 0.4, 0.45]) * sky + np.array([0.1, 0.1, 0.12]) * (1 - sky)
        return (*(1 / (0.5 * ambient + cosine)), 1.0), 0.0
    share = SUN_AMBIENT + SUN_DIFFUSE * cosine
    depth = min(BAKED_SHADOW, 0.9 * share)
    color = depth / share
    # The headlight's diffuse part depends on view; average it over typical angles.
    emission = (1 - depth) / color - (HEADLIGHT_AMBIENT + 0.5 * HEADLIGHT_DIFFUSE)
    return (color, color, color, 1.0), float(np.clip(emission, 0, 1))


def focus_shadows(
    scene: mujoco.MjvScene, context: mujoco.MjrContext, lookat, distance, baked=frozenset()
) -> None:
    """Fit directional shadow maps around what the camera looks at.

    MuJoCo sizes directional shadows from the whole model extent and centres them
    on the light's position, which blurs them in large generated worlds. Keep the
    shadow map's resolution near the camera's focus instead.
    """
    context.shadowClip = max(2.5, 1.1 * float(distance))
    for light in scene.lights[: scene.nlight]:
        if light.castshadow and light.type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
            light.pos[:] = [lookat[i] - light.dir[i] * SUN_DISTANCE for i in range(3)]
    for geom in scene.geoms[: scene.ngeom]:
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE or geom.matid in baked or geom.rgba[3] < 0.99:
            # Nothing lies below a ground plane, so it never needs to cast a shadow.
            # MuJoCo skips decor geoms in the shadow pass; the plane still receives
            # shadows, without self-shadowing speckle from limited depth precision.
            # Baked surfaces already hold their scene's shadows; casting them live
            # would darken them twice. Glass lets light through.
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR


def scene_flags(scene: mujoco.MjvScene, *, shadows: bool = True) -> None:
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
    scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = True
