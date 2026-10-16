"""Primitive geometry shared by mjlab construction and the native viewport.

This module builds model descriptions only. It never advances physical state.
"""

import mujoco

from .scene import EntityDefinition


def add_geometry(body, entity: EntityDefinition, name: str = "visual", *, spec=None) -> None:
    if entity.shape == "mesh":
        add_mesh_geometry(spec, body, entity, name)
        return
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


def add_mesh_geometry(spec, body, entity, name):
    if spec is None:
        raise ValueError("Mesh geometry needs the shared world specification.")
    color = [int(entity.color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    for index, mesh in enumerate((entity.mesh.visual, *entity.mesh.colliders)):
        mesh_name = f"{entity.id}_mesh_{index}"
        spec.add_mesh(
            name=mesh_name,
            uservert=[x for v in mesh.vertices for x in v],
            userface=[x for f in mesh.faces for x in f],
        )
        body.add_geom(
            name=name if index == 0 else f"{name}_collision_{index}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            # MuJoCo ray sensors skip fully transparent geometry. Keep physical
            # hulls opaque in hidden group 5, separate from visible group 2.
            group=2 if index == 0 else 5,
            contype=0 if index == 0 else 1,
            conaffinity=0 if index == 0 else 1,
            rgba=[*color, 1],
            mass=0,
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
