"""Collider hulls that are axis-aligned boxes become MuJoCo's analytic boxes."""

import mujoco
import numpy as np
import trimesh
from workshop.geometry import box_of, entity_spec
from workshop.meshes import triangle_mesh
from workshop.scene import EntityDefinition, MeshGeometry


def mesh_entity(name, collider):
    return EntityDefinition(
        id=name,
        name=name,
        shape="mesh",
        size=(1, 1, 1),
        position=(0, 0, 0),
        color="#808080",
        mass=5.0,  # A moving body, so the specification compiles on its own.
        mesh=MeshGeometry(visual=collider, colliders=(collider,)),
    )


def test_axis_aligned_box_hulls_become_box_geoms():
    lawn = triangle_mesh(trimesh.creation.box((120, 120, 0.1)).apply_translation((0, 0, -0.05)))
    half, centre = box_of(lawn)
    assert np.allclose(half, (60, 60, 0.05)) and np.allclose(centre, (0, 0, -0.05))
    turned = trimesh.creation.box((1, 2, 0.5)).apply_transform(
        trimesh.transformations.rotation_matrix(0.3, (0, 0, 1))
    )
    assert box_of(triangle_mesh(turned)) is None  # A turned box keeps its hull.
    model = entity_spec(mesh_entity("lawn", lawn)).compile()
    assert mujoco.mjtGeom.mjGEOM_BOX in list(model.geom_type)
    assert np.allclose(
        model.geom_size[list(model.geom_type).index(mujoco.mjtGeom.mjGEOM_BOX)], (60, 60, 0.05)
    )
    model = entity_spec(mesh_entity("bench", triangle_mesh(turned))).compile()
    assert all(kind == mujoco.mjtGeom.mjGEOM_MESH for kind in model.geom_type)
