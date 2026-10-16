"""Helpers for authoring code inside the Blender sandbox.

    from workshop_blender import MATERIALS, use_material

    floor = bpy.context.object
    use_material(floor, "leafy_grass")           # tiles at the texture's real size
    use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))

Workshop maps library textures with world-aligned box projection at `scale`
meters per tile when it imports the environment, so neighbouring objects line
up. UVs written here are ignored for library materials.
"""

import json
from pathlib import Path

import bpy

LIBRARY = Path("/materials")
CATALOGUE = Path("/opt/workshop/materials.json")
MATERIALS = (
    {entry["id"]: entry for entry in json.loads(CATALOGUE.read_text())["materials"]}
    if LIBRARY.is_dir() and CATALOGUE.is_file()
    else {}
)


def use_material(obj, material_id, scale=None, tint=(1.0, 1.0, 1.0)):
    """Cover `obj` with a CC0 library texture, tiled every `scale` meters."""
    if material_id not in MATERIALS:
        available = ", ".join(sorted(MATERIALS)) or "none: the texture library is not installed"
        raise ValueError(f"Unknown material {material_id!r}. Available: {available}")
    entry = MATERIALS[material_id]
    material = bpy.data.materials.new(name=material_id)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(LIBRARY / f"{material_id}.jpg"), check_existing=True)
    material.node_tree.links.new(
        image.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"]
    )
    material["workshop_material"] = material_id
    material["workshop_scale"] = float(scale or entry["tile_m"])
    material["workshop_tint"] = [float(value) for value in tint]
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material
