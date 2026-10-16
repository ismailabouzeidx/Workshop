"""Trusted exporter, executed by Blender ONLY inside the external-tool sandbox."""

import json
import random
import resource
import sys
from pathlib import Path

import bpy

# Read-only authoring helpers: `from workshop_blender import MATERIALS, use_material`.
sys.path.insert(0, "/opt/workshop")
# Blender's default Principled Base Color and viewport color.
DEFAULT_BASE = (0.8, 0.8, 0.8)
UNPAINTED = (0.55, 0.6, 0.65)


def hex_color(linear):
    """Blender stores scene-linear color; hex colors are sRGB."""
    channels = []
    for value in linear[:3]:
        value = max(0.0, min(1.0, float(value)))
        value = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
        channels.append(f"{round(value * 255):02x}")
    return "#" + "".join(channels)


BAKE_SIZE = 512


def bake_swatch(material, path, size):
    """Bake a procedural Base Color over one unit square of its texture coordinates.

    Workshop makes the swatch tile seamlessly and repeats it every `workshop_scale`
    meters (default 2) when it imports the environment.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    bpy.ops.mesh.primitive_plane_add(size=1)
    plane = bpy.context.object
    swatch = material.copy()
    plane.data.materials.append(swatch)
    image = bpy.data.images.new(path.stem, size, size, alpha=False)
    target = swatch.node_tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    swatch.node_tree.nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    plane.select_set(True)
    bpy.context.view_layer.objects.active = plane
    try:
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=0, use_clear=True)
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.objects.remove(plane, do_unlink=True)
        bpy.data.materials.remove(swatch)
        bpy.data.images.remove(image)


def surface(obj, directory, index):
    """The requested surface; Workshop validates it again outside the sandbox."""
    material = obj.active_material
    if material is None:
        return {"kind": "color"}, hex_color(UNPAINTED)
    if material.get("workshop_material"):
        tint = list(material.get("workshop_tint", (1.0, 1.0, 1.0)))[:3]
        return {
            "kind": "library",
            "id": str(material["workshop_material"]),
            "scale": float(material.get("workshop_scale", 0.0)),
            "tint": [float(value) for value in tint],
        }, None
    principled = (
        next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if material.use_nodes and material.node_tree
        else None
    )
    base = principled.inputs["Base Color"] if principled else None
    if base is not None and base.is_linked:
        name = f"bake-{index:016x}.png"
        size = int(material.get("workshop_resolution", BAKE_SIZE))
        bake_swatch(material, directory / name, min(1024, max(64, size)))
        return {
            "kind": "baked",
            "file": name,
            "scale": float(material.get("workshop_scale", 2.0)),
            "tint": [1.0, 1.0, 1.0],
        }, None
    if (
        base is not None
        and not base.is_linked
        and any(
            abs(value - default) > 1e-3
            for value, default in zip(base.default_value[:3], DEFAULT_BASE, strict=True)
        )
    ):
        return {"kind": "color"}, hex_color(base.default_value)
    return {"kind": "color"}, hex_color(material.diffuse_color)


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
        request_surface, color = surface(obj, directory, index)
        parts.append(
            {"file": filename, "name": obj.name[:80], "color": color, "surface": request_surface}
        )
    bpy.ops.wm.save_as_mainfile(filepath=str(directory / "environment.blend"), compress=True)
    # CPU-seconds so far (all threads), against the sandbox's --cpu limit.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    (directory / "export.json").write_text(
        json.dumps(
            {
                "parts": parts,
                "blender": bpy.app.version_string,
                "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 2),
            }
        )
    )
