"""Helpers for authoring code inside the Blender sandbox.

    from workshop_blender import MATERIALS, use_material

    floor = bpy.context.object
    use_material(floor, "leafy_grass")           # tiles at the texture's real size
    use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))

Library textures are box-projected in world space at `scale` meters per tile, so
neighbouring objects line up; Workshop maps them the same way in the editor, and
Cycles sees the same texture when it bakes lighting or renders photos.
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
    tile = float(scale or entry["tile_m"])
    material = bpy.data.materials.new(name=material_id)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    position = nodes.new("ShaderNodeNewGeometry")
    size = nodes.new("ShaderNodeVectorMath")
    size.operation = "DIVIDE"
    size.inputs[1].default_value = (tile, tile, tile)
    links.new(position.outputs["Position"], size.inputs[0])
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(LIBRARY / f"{material_id}.jpg"), check_existing=True)
    image.projection = "BOX"
    image.projection_blend = 0.15
    links.new(size.outputs["Vector"], image.inputs["Vector"])
    color = image.outputs["Color"]
    if any(abs(value - 1) > 1e-6 for value in tint):
        mix = nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        # The editor multiplies sRGB texels by the tint; Blender works in linear light.
        mix.inputs[7].default_value = (*(max(0.0, value) ** 2.2 for value in tint), 1.0)
        links.new(color, mix.inputs[6])
        color = mix.outputs[2]
    links.new(color, nodes["Principled BSDF"].inputs["Base Color"])
    material["workshop_material"] = material_id
    material["workshop_scale"] = tile
    material["workshop_tint"] = [float(value) for value in tint]
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material
