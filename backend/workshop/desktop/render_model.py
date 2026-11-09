"""CPU render-model construction from the same specs used by physics."""

from dataclasses import dataclass

import mujoco
import numpy as np

from ..assets import MissingAsset
from ..geometry import entity_spec
from ..render_look import FLOOR, apply_look
from ..scene import SceneDefinition
from ..terrain import add_world_geometry

# Grid, outline and annotation lines drawn on top of the model's own geoms.
DECORATION_GEOMS = 512


def geom_capacity(model) -> int:
    """Scene slots for every geom a view can show; hidden groups use none."""
    visible = int(np.count_nonzero((model.geom_group != 3) & (model.geom_group != 5)))
    return max(1024, visible + DECORATION_GEOMS)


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
