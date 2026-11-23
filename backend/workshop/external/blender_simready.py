"""Trusted Blender runner for flattening a SimReady model's visible rest pose to glTF."""

import json
from pathlib import Path

import bpy
from mathutils import Vector

layer = json.loads(Path("/workspace/request.json").read_text())["layer"]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(
    filepath=str(Path("/source") / layer),
    import_guide=False,
    import_proxy=False,
    import_curves=False,
    import_lights=False,
    import_cameras=False,
    import_volumes=False,
    support_scene_instancing=False,
    mtl_purpose="MTL_PREVIEW",
    apply_unit_conversion_scale=True,
)
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.polygons]
if not meshes:
    raise ValueError("The USD stage has no visible mesh faces.")
bpy.ops.export_scene.gltf(
    filepath="/workspace/model.glb",
    export_format="GLB",
    export_animations=False,
    export_skins=False,
    export_morph=False,
)

corners = [obj.matrix_world @ Vector(point) for obj in meshes for point in obj.bound_box]
size = [max(p[i] for p in corners) - min(p[i] for p in corners) for i in range(3)]
triangles = sum(len(obj.data.loops) - 2 * len(obj.data.polygons) for obj in meshes)
Path("/workspace/dimensions.json").write_text(
    json.dumps({"dimensions_m": size, "polycount": triangles})
)
