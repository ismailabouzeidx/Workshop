"""Trusted exporter, executed by Blender ONLY inside the external-tool sandbox."""

import json
import random
import sys
from pathlib import Path

import bpy

request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
root = Path("/workspace")
for seed in (*request["train_seeds"], *request["evaluation_seeds"]):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1
    random.seed(seed)
    namespace = {"bpy": bpy, "seed": seed, "random": random, "__name__": "__authoring__"}
    exec(compile(request["authoring_code"], "authoring.py", "exec"), namespace)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not 1 <= len(objects) <= 48:
        raise ValueError("Author 1–48 solid mesh objects, including a physical floor.")
    directory = root / "variants" / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for index, obj in enumerate(objects):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        if len(evaluated.vertices) > 4096 or len(evaluated.polygons) > 8192:
            raise ValueError("An evaluated object exceeds the mesh budget.")
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
        filename = f"part-{index:03}.obj"
        bpy.ops.wm.obj_export(
            filepath=str(directory / filename),
            export_selected_objects=True,
            export_triangulated_mesh=True,
            export_materials=False,
            apply_modifiers=True,
            apply_transform=True,
            forward_axis="Y",
            up_axis="Z",
        )
        rgba = obj.active_material.diffuse_color if obj.active_material else (0.55, 0.6, 0.65, 1)
        color = "#" + "".join(f"{int(max(0, min(1, v)) * 255):02x}" for v in rgba[:3])
        parts.append({"file": filename, "name": obj.name[:80], "color": color})
    bpy.ops.wm.save_as_mainfile(filepath=str(directory / "environment.blend"), compress=True)
    (directory / "export.json").write_text(
        json.dumps({"parts": parts, "blender": bpy.app.version_string})
    )
