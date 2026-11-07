"""Geometry checks delegated to Trimesh; shared by imports and portable projects."""

from functools import lru_cache

import numpy as np
import trimesh

from .scene import MeshGeometry, TriangleMesh

MAX_REACH = 64.0  # Meters from the origin; the Blender sandbox fails earlier, naming the object.


def trimesh_mesh(mesh: TriangleMesh):
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=True
    )


def triangle_mesh(mesh):
    return TriangleMesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist())


@lru_cache(maxsize=256)
def validate_geometry(geometry: MeshGeometry):
    for index, mesh in enumerate((geometry.visual, *geometry.colliders)):
        solid = trimesh_mesh(mesh)
        if not solid.is_volume:
            raise ValueError("Mesh geometry must be closed solids with consistent winding.")
        if np.max(np.abs(solid.vertices)) > MAX_REACH:
            raise ValueError(f"Mesh geometry must lie within {MAX_REACH:.0f} m of the origin.")
        if index and not solid.is_convex:
            raise ValueError("Physical collision meshes must be convex decompositions.")
    return geometry
