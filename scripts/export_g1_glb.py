#!/usr/bin/env python3
"""Export the visual mesh of a MuJoCo G1 MJCF as a browser-ready GLB.

The output keeps the upstream visual geometry and standing pose, changes only
the coordinate system from MuJoCo's Z-up convention to glTF's Y-up convention,
and excludes collision-only geoms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh


Z_UP_TO_Y_UP = np.array(
  [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ],
)


def export_model(source: Path, output: Path) -> tuple[int, int]:
  model = mujoco.MjModel.from_xml_path(str(source))
  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  mujoco.mj_forward(model, data)

  scene = trimesh.Scene()
  triangle_count = 0
  visual_count = 0

  for geom_id in range(model.ngeom):
    if (
      model.geom_group[geom_id] != 2
      or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH
    ):
      continue

    mesh_id = int(model.geom_dataid[geom_id])
    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])

    vertices = np.asarray(
      model.mesh_vert[vertex_start : vertex_start + vertex_count],
      dtype=float,
    )
    faces = np.asarray(
      model.mesh_face[face_start : face_start + face_count],
      dtype=int,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    world_transform = np.eye(4)
    world_transform[:3, :3] = np.asarray(data.geom_xmat[geom_id]).reshape(3, 3)
    world_transform[:3, 3] = data.geom_xpos[geom_id]
    mesh.apply_transform(Z_UP_TO_Y_UP @ world_transform)

    material_id = int(model.geom_matid[geom_id])
    rgba = np.asarray(
      model.mat_rgba[material_id]
      if material_id >= 0
      else model.geom_rgba[geom_id],
    )
    color = np.clip(rgba * 255, 0, 255).astype(np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
      mesh=mesh,
      face_colors=np.tile(color, (len(mesh.faces), 1)),
    )

    mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
    scene.add_geometry(
      mesh,
      node_name=f"g1_{mesh_name or mesh_id}_{geom_id}",
    )
    triangle_count += face_count
    visual_count += 1

  if not visual_count:
    raise RuntimeError(f"No group-2 visual meshes found in {source}")

  output.parent.mkdir(parents=True, exist_ok=True)
  scene.export(output)
  return visual_count, triangle_count


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("source", type=Path, help="Path to the G1 MJCF XML")
  parser.add_argument("output", type=Path, help="Destination .glb path")
  args = parser.parse_args()

  visual_count, triangle_count = export_model(
    args.source.resolve(),
    args.output.resolve(),
  )
  print(
    f"Exported {visual_count} visual meshes / {triangle_count:,} triangles "
    f"to {args.output}"
  )


if __name__ == "__main__":
  main()
