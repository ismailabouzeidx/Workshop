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


def apply_look(spec: mujoco.MjSpec, *, outdoor: bool = False) -> None:
    zenith, horizon = DAYLIGHT if outdoor else STUDIO
    visual = spec.visual
    visual.global_.fovy = 45
    # A dim headlight keeps faces readable; the sun provides shape and shadows.
    visual.headlight.ambient = [0.22, 0.22, 0.22]
    visual.headlight.diffuse = [0.3, 0.3, 0.3]
    visual.headlight.specular = [0.05, 0.05, 0.05]
    visual.quality.shadowsize = 4096
    visual.map.shadowclip = 3
    visual.map.fogstart = 1.5
    visual.map.fogend = 6
    visual.rgba.fog = [*horizon, 1]
    visual.rgba.haze = [*horizon, 1]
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


def focus_shadows(scene: mujoco.MjvScene, context: mujoco.MjrContext, lookat, distance) -> None:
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
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            # Nothing lies below a ground plane, so it never needs to cast a shadow.
            # MuJoCo skips decor geoms in the shadow pass; the plane still receives
            # shadows, without self-shadowing speckle from limited depth precision.
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR


def scene_flags(scene: mujoco.MjvScene, *, shadows: bool = True) -> None:
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
    scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = True
