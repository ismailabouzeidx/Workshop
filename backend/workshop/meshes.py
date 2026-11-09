"""Geometry checks delegated to Trimesh; shared by imports and portable projects."""

from functools import lru_cache

import numpy as np
import trimesh

from .scene import HEIGHTFIELD_LEVELS, HeightField, MeshGeometry, TriangleMesh

MAX_REACH = 64.0  # Meters from the origin; the Blender sandbox fails earlier, naming the object.


def trimesh_mesh(mesh: TriangleMesh):
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=True
    )


def triangle_mesh(mesh):
    return TriangleMesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist())


@lru_cache(maxsize=16)
def field_heights(field: HeightField):
    """A heightfield's samples in meters above its center, as (rows, columns) floats."""
    import base64

    levels = np.frombuffer(base64.b64decode(field.heights), dtype="<u2")
    heights = levels.reshape(field.rows, field.columns) * (field.rise / HEIGHTFIELD_LEVELS)
    heights.flags.writeable = False
    return heights


def grid_heights(heights, u, v):
    """Heights at fractional (column u, row v) grid positions, on the two triangles
    MuJoCo cuts each cell into (along its diagonal from (r, c) to (r + 1, c + 1))."""
    rows, columns = heights.shape
    c = np.clip(np.floor(u), 0, columns - 2).astype(int)
    r = np.clip(np.floor(v), 0, rows - 2).astype(int)
    fu, fv = np.clip(u - c, 0, 1), np.clip(v - r, 0, 1)
    h00, h10 = heights[r, c], heights[r, c + 1]
    h01, h11 = heights[r + 1, c], heights[r + 1, c + 1]
    return np.where(
        fu >= fv,
        h00 + fu * (h10 - h00) + fv * (h11 - h10),
        h00 + fv * (h01 - h00) + fu * (h11 - h01),
    )


def coarser_heights(field: HeightField, spacing: float):
    """The field's heights resampled no finer than `spacing` meters, or as stored."""
    heights = field_heights(field)
    rows, columns = heights.shape
    width, depth = 2 * field.half_size[0], 2 * field.half_size[1]
    if width / (columns - 1) >= spacing and depth / (rows - 1) >= spacing:
        return heights
    new_columns = max(2, int(width / spacing) + 1)
    new_rows = max(2, int(depth / spacing) + 1)
    u = np.linspace(0, columns - 1, min(columns, new_columns))
    v = np.linspace(0, rows - 1, min(rows, new_rows))
    gu, gv = np.meshgrid(u, v)
    return grid_heights(heights, gu, gv)


@lru_cache(maxsize=256)
def validate_geometry(geometry: MeshGeometry):
    field = geometry.heightfield
    if field is not None:
        reach = max(
            abs(field.center[0]) + field.half_size[0], abs(field.center[1]) + field.half_size[1]
        )
        if reach > 2 * MAX_REACH or abs(field.center[2]) + field.rise > 2 * MAX_REACH:
            raise ValueError(f"Mesh geometry must lie within {MAX_REACH:.0f} m of the origin.")
    for index, mesh in enumerate((geometry.visual, *geometry.colliders)):
        solid = trimesh_mesh(mesh)
        if not solid.is_volume:
            raise ValueError("Mesh geometry must be closed solids with consistent winding.")
        if np.max(np.abs(solid.vertices)) > MAX_REACH:
            raise ValueError(f"Mesh geometry must lie within {MAX_REACH:.0f} m of the origin.")
        if index and not solid.is_convex:
            raise ValueError("Physical collision meshes must be convex decompositions.")
    return geometry
