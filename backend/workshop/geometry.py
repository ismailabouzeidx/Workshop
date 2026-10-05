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
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="body")
    body.add_freejoint(name="root")
    add_geometry(body, entity)
    return spec
