"""Helpers for authoring code inside the Blender sandbox.

    from workshop_blender import MATERIALS, use_material, use_model, use_sky

    floor = bpy.context.object
    use_material(floor, "leafy_grass")           # tiles at the texture's real size
    use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))
    cart = use_model("tool_cart", location=(1.5, 2.0, 0.0), rotation=1.57)
    use_sky("kloofendal_48d_partly_cloudy")

use_model, use_sky and use_material with a downloaded texture need the asset fetched
first with the fetch_asset tool; MATERIALS lists the pinned texture library.

Library textures are box-projected in world space at `scale` meters per tile, so
neighbouring objects line up; Workshop maps them the same way in the editor, and
Cycles sees the same texture when it bakes lighting or renders photos.
"""

import json
from pathlib import Path

import bpy

LIBRARY = Path("/materials")
# Poly Haven assets an agent downloaded with fetch_asset, mounted read-only.
ASSETS = Path("/assets")
CATALOGUE = Path("/opt/workshop/materials.json")
MATERIALS = (
    {entry["id"]: entry for entry in json.loads(CATALOGUE.read_text())["materials"]}
    if LIBRARY.is_dir() and CATALOGUE.is_file()
    else {}
)


def downloaded(kind, asset_id):
    """The folder of an asset fetched with fetch_asset, and its manifest."""
    folder = ASSETS / kind / str(asset_id)
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        raise ValueError(
            f"{asset_id!r} is not downloaded; call search_assets and fetch_asset first."
        )
    return folder, json.loads(manifest.read_text())


def use_material(obj, material_id, scale=None, tint=(1.0, 1.0, 1.0)):
    """Cover `obj` with a CC0 texture, tiled every `scale` meters: one of MATERIALS or a
    Poly Haven texture downloaded with fetch_asset."""
    rough = None
    if material_id in MATERIALS:
        tile = float(scale or MATERIALS[material_id]["tile_m"])
        color = LIBRARY / f"{material_id}.jpg"
    else:
        try:
            folder, manifest = downloaded("textures", material_id)
        except ValueError:
            available = ", ".join(sorted(MATERIALS)) or "none installed"
            raise ValueError(
                f"Unknown material {material_id!r}. Library: {available}; or fetch_asset a "
                "Poly Haven texture first."
            ) from None
        size = (manifest.get("dimensions_m") or [2.0])[0]
        tile = float(scale or min(20.0, max(0.2, size)))
        color = folder / f"{material_id}_diff_1k.jpg"
        rough = folder / f"{material_id}_rough_1k.jpg"
    material = bpy.data.materials.new(name=material_id)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    position = nodes.new("ShaderNodeNewGeometry")
    size = nodes.new("ShaderNodeVectorMath")
    size.operation = "DIVIDE"
    size.inputs[1].default_value = (tile, tile, tile)
    links.new(position.outputs["Position"], size.inputs[0])
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(color), check_existing=True)
    image.projection = "BOX"
    image.projection_blend = 0.15
    links.new(size.outputs["Vector"], image.inputs["Vector"])
    if rough is not None and rough.is_file():
        # Cycles uses the roughness map when it bakes lighting or renders photos.
        roughness = nodes.new("ShaderNodeTexImage")
        roughness.image = bpy.data.images.load(str(rough), check_existing=True)
        roughness.image.colorspace_settings.name = "Non-Color"
        roughness.projection, roughness.projection_blend = "BOX", 0.15
        links.new(size.outputs["Vector"], roughness.inputs["Vector"])
        links.new(roughness.outputs["Color"], nodes["Principled BSDF"].inputs["Roughness"])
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


def use_model(asset_id, location=(0.0, 0.0, 0.0), rotation=0.0, scale=1.0, collision=True):
    """Place a Poly Haven model downloaded with fetch_asset; returns its root object.

    Models are real-world size in meters with their base at z=0. `rotation` turns the
    model about Z in radians. collision=False makes it visual only, for small decoration.
    """
    placed = next(
        (o for o in bpy.context.scene.objects if o.get("workshop_asset") == str(asset_id)), None
    )
    if placed is not None:
        # Copies share the first one's meshes, materials and textures.
        root = copy_tree(placed, None)
    else:
        folder, _ = downloaded("models", asset_id)
        model = next(iter(sorted(folder.glob("*.gltf"))), None)
        if model is None:
            raise ValueError(f"{asset_id!r} is not a downloaded model.")
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(model))
        root = bpy.data.objects.new(str(asset_id), None)
        bpy.context.scene.collection.objects.link(root)
        for obj in bpy.data.objects:
            if obj not in before and obj is not root and obj.parent is None:
                obj.parent = root
    root.location = location
    root.rotation_euler = (0.0, 0.0, float(rotation))
    root.scale = (float(scale),) * 3
    root["workshop_asset"] = str(asset_id)
    if collision:
        root.pop("workshop_collision", None)
    else:
        root["workshop_collision"] = False
    return root


def copy_tree(obj, parent):
    """A linked duplicate of `obj` and everything parented to it."""
    clone = obj.copy()
    for collection in obj.users_collection:
        collection.objects.link(clone)
    clone.parent = parent
    for child in obj.children:
        copy_tree(child, clone)
    return clone


def use_sky(asset_id, strength=1.0, rotation=0.0):
    """Light the scene with a Poly Haven sky downloaded with fetch_asset.

    Cycles uses it when it bakes lighting and renders photos; add a sun light as well
    for crisp shadows in the editor.
    """
    folder, _ = downloaded("hdris", asset_id)
    world = bpy.context.scene.world or bpy.data.worlds.new("Sky")
    bpy.context.scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    coordinates = nodes.new("ShaderNodeTexCoord")
    turn = nodes.new("ShaderNodeMapping")
    turn.inputs["Rotation"].default_value = (0.0, 0.0, float(rotation))
    sky = nodes.new("ShaderNodeTexEnvironment")
    sky.image = bpy.data.images.load(str(folder / f"{asset_id}_1k.hdr"), check_existing=True)
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = float(strength)
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(coordinates.outputs["Generated"], turn.inputs["Vector"])
    links.new(turn.outputs["Vector"], sky.inputs["Vector"])
    links.new(sky.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])
    world["workshop_sky"] = str(asset_id)
    return world
