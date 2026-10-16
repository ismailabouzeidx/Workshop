"""CPU render-model construction from the same specs used by physics."""

from dataclasses import dataclass

import mujoco

from ..geometry import entity_spec
from ..scene import SceneDefinition
from ..terrain import add_world_geometry


@dataclass(frozen=True)
class RenderModel:
    definition: SceneDefinition
    model: mujoco.MjModel
    roots: dict[str, int]
    joints: dict[str, dict[str, int]]
    geom_entities: dict[int, str]


def compile_render_model(definition: SceneDefinition) -> RenderModel:
    spec = mujoco.MjSpec()
    spec.visual.global_.fovy = 45
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.add_texture(
        name="background",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[0.16, 0.18, 0.21],
        width=64,
        height=384,
    )
    for entity in definition.entities:
        if entity.mass:
            frame = spec.worldbody.add_frame()
            spec.attach(entity_spec(entity), prefix=f"{entity.id}/", frame=frame)
    add_world_geometry(spec, definition)
    model = spec.compile()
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
                model.geom_rgba[geom_id] = (0.16, 0.18, 0.21, 1)
    for index, body_id in enumerate(model.geom_bodyid):
        name = model.body(int(body_id)).name
        if "/" in name:
            owners[index] = name.split("/", 1)[0]
        elif name == "terrain":
            owners[index] = "ground"
    return RenderModel(definition, model, roots, joints, owners)
