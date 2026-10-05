"""Primitive geometry shared by mjlab construction and the native viewport.

This module builds model descriptions only. It never advances physical state.
"""

import mujoco

from .scene import EntityDefinition


def add_geometry(body, entity: EntityDefinition, name: str = "visual") -> None:
    kinds = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "plane": mujoco.mjtGeom.mjGEOM_PLANE,
    }
    size = (
        [entity.size[0], 0, 0] if entity.shape == "sphere" else [value / 2 for value in entity.size]
    )
    if entity.shape == "plane":
        size[2] = 0.1
    color = [int(entity.color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    body.add_geom(
        name=name,
        type=kinds[entity.shape],
        size=size,
        rgba=[*color, 1],
        mass=entity.mass,
        friction=[0.8, 0.005, 0.0001],
    )


def entity_spec(entity: EntityDefinition) -> mujoco.MjSpec:
    if entity.shape == "robot":
        from .robots import robot_spec

        spec = robot_spec(entity.asset_id)
        # Home joint positions are saved in the scene definition. The XML's
        # angle-like home ctrl values are not valid hold torques for its motors.
        for key in list(spec.keys):
            spec.delete(key)
        # Attachment drops child options; the physics adapter applies these
        # explicitly to the complete world (elliptic cone, impratio=100).
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1
        spec.bodies[1].pos = entity.position
        spec.bodies[1].quat = entity.quaternion
        return spec
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="body", pos=entity.position, quat=entity.quaternion)
    body.add_freejoint(name="root")
    add_geometry(body, entity)
    return spec
