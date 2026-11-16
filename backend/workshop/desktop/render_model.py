"""CPU render-model construction from the same specs used by physics."""

from dataclasses import dataclass

import mujoco
import numpy as np

from ..assets import MissingAsset
from ..geometry import HEADLIGHT_AMBIENT, HEADLIGHT_DIFFUSE, entity_spec
from ..scene import SceneDefinition
from ..terrain import add_world_geometry

# The editor keeps a dark studio backdrop; generated worlds sit under a daylight sky.
STUDIO = ((0.07, 0.09, 0.12), (0.27, 0.31, 0.36))
DAYLIGHT = ((0.25, 0.42, 0.68), (0.72, 0.8, 0.88))
FLOOR = (0.16, 0.18, 0.21)
# Grid, outline and annotation lines drawn on top of the model's own geoms.
DECORATION_GEOMS = 512


def geom_capacity(model) -> int:
    """Scene slots for every geom a view can show; hidden groups use none."""
    visible = int(np.count_nonzero((model.geom_group != 3) & (model.geom_group != 5)))
    return max(1024, visible + DECORATION_GEOMS)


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


@dataclass(frozen=True)
class RenderModel:
    definition: SceneDefinition
    model: mujoco.MjModel
    roots: dict[str, int]
    joints: dict[str, dict[str, int]]
    geom_entities: dict[int, str]
    # Entities drawn without their stored appearance (missing or altered files).
    missing: tuple[str, ...] = ()
    # Materials whose textures hold baked lighting; they never cast live shadows.
    baked: frozenset[int] = frozenset()


def compile_render_model(definition: SceneDefinition, assets=None) -> RenderModel:
    spec = mujoco.MjSpec()
    for entity in definition.entities:
        if entity.mass:
            frame = spec.worldbody.add_frame()
            spec.attach(entity_spec(entity, assets), prefix=f"{entity.id}/", frame=frame)
    # Scene cameras, which the viewport draws as small frustums where they look; a
    # robot file's own cameras (such as a tracking view) are not part of the scene.
    for camera in list(spec.cameras):
        spec.delete(camera)
    for camera in definition.cameras:
        parent = (
            spec.body(f"{camera.entity_id}/{camera.body}") if camera.entity_id else spec.worldbody
        )
        if parent is not None:
            parent.add_camera(
                name=f"camera/{camera.id}",
                pos=camera.position,
                quat=camera.quaternion,
                fovy=camera.fovy,
            )
    missing = add_world_geometry(spec, definition, assets)
    source = definition.source_environment
    sky = None
    if source is not None and source.sky is not None and assets is not None:
        try:
            sky = assets.read(source.sky)
        except MissingAsset:
            sky = None  # The gradient stands in for a sky file that went missing.
    apply_look(spec, outdoor=source is not None, sky=sky)
    model = spec.compile()
    # MuJoCo scales the near clipping plane with the model's extent; imported
    # grounds reach tens of meters, which would clip the floor in front of a robot.
    model.vis.map.znear = min(model.vis.map.znear, 0.02 / max(model.stat.extent, 1e-6))
    # Camera glyphs about 3 cm across, whatever the scene's size.
    model.vis.scale.camera = 0.03 / max(model.stat.meansize, 1e-6)
    roots, joints, owners = {}, {}, {}
    for entity in definition.entities:
        if entity.mass:
            roots[entity.id] = int(model.jnt_qposadr[model.joint(f"{entity.id}/root").id])
            joints[entity.id] = {
                joint.name: int(model.jnt_qposadr[model.joint(f"{entity.id}/{joint.name}").id])
                for joint in entity.initial_joints
            }
        else:
            geom_id = model.geom(entity.id).id
            owners[geom_id] = entity.id
            if entity.shape == "plane" and not definition.source_environment:
                model.geom_rgba[geom_id] = (*FLOOR, 1)
    static = {entity.id for entity in definition.entities if not entity.mass}
    for index, body_id in enumerate(model.geom_bodyid):
        name = model.body(int(body_id)).name
        if "/" in name:
            owners[index] = name.split("/", 1)[0]
        elif name == "terrain":
            owners[index] = "ground"
        elif name in static:
            owners[index] = name  # Every material surface of a static mesh entity.
    baked = frozenset(i for i in range(model.nmat) if model.material(i).name.startswith("baked_"))
    return RenderModel(definition, model, roots, joints, owners, missing, baked)
