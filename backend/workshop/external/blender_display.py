"""The authored scene as Workshop's editor draws it; runs inside the sandbox.

After the physics export and its lighting bake, the same scene is written as glTF for
the editor's three.js view (desktop/display_view.py):

- Blender's own exporter writes the PBR materials with every texture at the resolution
  it was authored with, and shares meshes between copies.
- Surfaces textured by world position (use_material's box projection, which glTF cannot
  express) get real UVs at the same tile size, and their height maps become normal maps.
- With baked lighting, a second Cycles bake on the same lightmap meshes stores the light
  alone (the diffuse pass without the surface colour) as linear EXR: the view multiplies
  it with full-resolution textures, so light stays baked and textures stay sharp.
- `display.json` keeps what glTF cannot carry: the sky's strength and turn, area lights,
  the exposure, and which mesh carries which lightmap.
"""

import json
from pathlib import Path

import bpy
import numpy as np

BOX_UV = "workshop_box"
LIGHTMAP_UV = "workshop_lightmap"
MAX_SKY_BYTES = 256 * 1024 * 1024
MAX_DISPLAY_LIGHTMAP = 4096
# Cycles reports a failed bake only in its log; a display bake dark over more than this
# share of the texels the physics bake lit is not used. Metal and glass have no diffuse
# light of their own while the physics bake counts their reflections, so a castle's
# armour and windows left 17% dark in a sound bake.
MAX_DARK_SHARE = 0.9


def boxed_materials():
    """Materials that project image textures from world position: their tile and images."""
    found = {}
    for material in bpy.data.materials:
        if not (material.use_nodes and material.node_tree):
            continue
        nodes = material.node_tree.nodes
        images = [n for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.projection == "BOX"]
        if not images:
            continue
        tile = next(
            (
                float(n.inputs[1].default_value[0])
                for n in nodes
                if n.bl_idname == "ShaderNodeVectorMath" and n.operation == "DIVIDE"
            ),
            1.0,
        )
        found[material.name] = (tile, images)
    return found


def normal_from_height(height, tile, strength=0.8):
    """A tangent-space normal map from a height image, as use_material's bump shades it
    (2 cm of relief per meter of tile)."""
    width, rows = height.size
    pixels = np.empty(width * rows * 4, np.float32)
    height.pixels.foreach_get(pixels)
    z = pixels.reshape(rows, width, 4)[..., 0]
    dy, dx = np.gradient(z)
    scale = strength * 0.02 * width
    normal = np.dstack([-scale * dx, -scale * dy, np.ones_like(z)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    image = bpy.data.images.new(f"{height.name}_normal", width, rows)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(
        np.dstack([normal * 0.5 + 0.5, np.ones_like(z)]).astype(np.float32).ravel()
    )
    image.pack()
    return image


def rebuild(material, tile, images, normals=None):
    """A plain Principled tree the exporter reads: colour, roughness and normal from the
    box-projected images, sampled through BOX_UV, and use_material's tint as a constant
    multiply, which the exporter writes as the base colour factor. Slow brightness drifts
    are Cycles-only and stay out. `normals` shares one normal map per height image and
    tile between materials: the bake's copies of a material are many, and a 2048² map
    each ran a castle hall out of memory."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        return
    # Copies made later (the live parts' mesh) keep this, so box_uvs finds them too.
    material["workshop_box_tile"] = float(tile)
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = BOX_UV
    colour = height = None
    for image in images:
        image.projection = "FLAT"
        for link in list(image.inputs["Vector"].links):
            links.remove(link)
        links.new(uv.outputs["UV"], image.inputs["Vector"])
        users = {link.to_socket.name for link in image.outputs["Color"].links}
        if image.image is None:
            continue
        if image.image.colorspace_settings.name != "Non-Color":
            colour = image
        elif "Roughness" not in users:
            height = image
    if colour is not None:
        for link in list(bsdf.inputs["Base Color"].links):
            links.remove(link)
        tint = [float(v) for v in material.get("workshop_tint", (1.0, 1.0, 1.0))][:3]
        if len(tint) == 3 and any(abs(v - 1) > 1e-6 for v in tint):
            mix = nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            # As use_material mixes it: the editor's sRGB tint, in Blender's linear light.
            mix.inputs[7].default_value = (*(max(0.0, v) ** 2.2 for v in tint), 1.0)
            links.new(colour.outputs["Color"], mix.inputs[6])
            links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
    for link in list(bsdf.inputs["Normal"].links):
        links.remove(link)
    if height is not None:
        mapped = nodes.new("ShaderNodeTexImage")
        cache = {} if normals is None else normals
        key = (height.image.name, round(float(tile), 6))
        if key not in cache:
            cache[key] = normal_from_height(height.image, tile)
        mapped.image = cache[key]
        links.new(uv.outputs["UV"], mapped.inputs["Vector"])
        normal = nodes.new("ShaderNodeNormalMap")
        normal.uv_map = BOX_UV
        links.new(mapped.outputs["Color"], normal.inputs["Color"])
        links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])


def box_uvs(scene, only_new=False):
    """Per-face UVs from world position divided by its material's tile, on the axis
    and with the mirroring Cycles' box projection picks from the face's object-space
    normal (svm/image.h: x faces read (y, z), y faces (x, z), z faces (y, x)); other
    faces keep their own UVs. Materials rebuild() made carry their tile; `only_new`
    leaves meshes that have their box UVs already."""
    count = 0
    for obj in [o for o in scene.objects if o.type == "MESH"]:
        tiles = [
            float(s.material.get("workshop_box_tile", 0.0)) if s.material else 0.0
            for s in obj.material_slots
        ]
        if not any(tiles) or not obj.data.loops:
            continue
        if only_new and BOX_UV in obj.data.uv_layers:
            continue
        if obj.data.users > 1:
            obj.data = obj.data.copy()  # World-position UVs differ per copy.
        mesh = obj.data
        loops, faces = len(mesh.loops), len(mesh.polygons)
        old = np.zeros(loops * 2, np.float32)
        if mesh.uv_layers.active is not None:
            mesh.uv_layers.active.uv.foreach_get("vector", old)
        layer = mesh.uv_layers.get(BOX_UV) or mesh.uv_layers.new(name=BOX_UV)
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        world = np.c_[co.reshape(-1, 3), np.ones(len(mesh.vertices))] @ np.array(obj.matrix_world).T
        corner = np.empty(loops, np.int32)
        mesh.loops.foreach_get("vertex_index", corner)
        totals = np.empty(faces, np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        slot = np.empty(faces, np.int32)
        mesh.polygons.foreach_get("material_index", slot)
        normals = np.empty(faces * 3, np.float32)
        mesh.polygons.foreach_get("normal", normals)  # Object space, as Cycles reads it.
        normals = normals.reshape(-1, 3)[np.repeat(np.arange(faces), totals)]
        uv = old.reshape(-1, 2).copy()
        face = np.repeat(np.arange(faces), totals)
        tiles = np.array(tiles or [0.0])
        tile = tiles[np.clip(slot, 0, len(tiles) - 1)][face]
        axis = np.abs(normals).argmax(axis=1)
        point = world[corner, :3]
        # (u axis, v axis, the normal's sign that mirrors u) per dominant axis.
        for dominant, (i, j, mirrored) in {0: (1, 2, -1), 1: (0, 2, 1), 2: (1, 0, 1)}.items():
            chosen = (tile > 0) & (axis == dominant)
            u = point[chosen, i] / tile[chosen]
            flip = np.sign(normals[chosen, dominant]) == mirrored
            uv[chosen, 0] = np.where(flip, 1.0 - u, u)
            uv[chosen, 1] = point[chosen, j] / tile[chosen]
        layer.uv.foreach_set("vector", uv.ravel())
        count += 1
    return count


def dark_share(image, physics):
    """The share of the texels the physics bake lit that `image` left black."""
    size, base = image.size[0], physics.size[0] if physics is not None else 0
    if not base or size % base:
        return 0.0
    step = size // base
    pixels = np.empty(size * size * 4, np.float32)
    image.pixels.foreach_get(pixels)
    lit = pixels.reshape(base, step, base, step, 4)[..., :3].max(axis=(1, 3, 4)) > 0
    pixels = np.empty(base * base * 4, np.float32)
    physics.pixels.foreach_get(pixels)
    was = pixels.reshape(base, base, 4)[..., :3].max(axis=2) > 0
    return float((was & ~lit).sum() / max(int(was.sum()), 1))


def save_denoised(image, path):
    """Write a baked float image through Open Image Denoise (the compositor's Denoise
    node, in HDR) to `path` as half-float EXR: Cycles leaves bakes noisy, which the
    editor shows as speckle over every lightmapped surface."""
    from blender_common import one_tile

    width, height = image.size
    scene = bpy.data.scenes.new("workshop_denoise")
    tree = bpy.data.node_groups.new("workshop_denoise", "CompositorNodeTree")
    try:
        render = scene.render
        render.engine = "CYCLES"  # Nothing to render: the compositor alone runs.
        scene.cycles.device, scene.cycles.samples = "CPU", 1
        render.resolution_x, render.resolution_y = width, height
        render.resolution_percentage = 100
        one_tile(scene, width, height)
        render.use_compositing, render.use_sequencer = True, False
        settings = render.image_settings
        settings.file_format, settings.color_depth, settings.exr_codec = "OPEN_EXR", "16", "ZIP"
        settings.color_mode = "RGBA"
        render.filepath = str(path)
        scene.compositing_node_group = tree
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        source = tree.nodes.new("CompositorNodeImage")
        source.image = image
        denoise = tree.nodes.new("CompositorNodeDenoise")
        denoise.inputs["HDR"].default_value = True
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(source.outputs["Image"], denoise.inputs["Image"])
        tree.links.new(denoise.outputs["Image"], output.inputs[0])
        bpy.ops.render.render(scene=scene.name, write_still=True)
    finally:
        bpy.data.scenes.remove(scene)
        bpy.data.node_groups.remove(tree)
    if not path.is_file():
        raise RuntimeError(f"The denoised lightmap {path.name} was not written.")


def bake_sun(scene, image, nodes, margin):
    """The suns' own direct light on each texel, as irradiance / pi in `image`'s alpha:
    Cycles' diffuse direct pass with only the suns lit and the sky dark. The editor shades
    the sun's glints on baked surfaces with it (a floor's specular sheen where light
    comes through a window) and takes exactly the sun's share away under live shadows.
    False, with alpha 0, when no sun lights the scene."""
    width, height = image.size
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, 4)
    lights = [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render]
    suns = [o for o in lights if o.data.type == "SUN" and o.data.energy > 0]
    if not suns:
        pixels[:, 3] = 0.0
        image.pixels.foreach_set(pixels.ravel())
        return False
    lit = bpy.data.images.new("workshop_sun", width, height, float_buffer=True)
    dark = bpy.data.worlds.new("workshop_dark")
    dark.color = (0.0, 0.0, 0.0)
    if dark.node_tree is not None:
        for node in dark.node_tree.nodes:
            if node.bl_idname == "ShaderNodeBackground":
                node.inputs["Strength"].default_value = 0.0
    world, bounces = scene.world, scene.cycles.max_bounces
    others = [o for o in lights if o not in suns]
    try:
        for obj in others:
            obj.hide_render = True
        for _, node in nodes:
            node.image = lit
        scene.world, scene.cycles.max_bounces = dark, 0
        bpy.ops.object.bake(
            type="DIFFUSE",
            pass_filter={"DIRECT"},
            uv_layer=LIGHTMAP_UV,
            margin=margin,
            margin_type="EXTEND",
            use_clear=True,
        )
    finally:
        for obj in others:
            obj.hide_render = False
        for _, node in nodes:
            node.image = image
        scene.world, scene.cycles.max_bounces = world, bounces
        bpy.data.worlds.remove(dark)
    sun = np.empty(width * height * 4, np.float32)
    lit.pixels.foreach_get(sun)
    bpy.data.images.remove(lit)
    pixels[:, 3] = sun.reshape(-1, 4)[:, :3].mean(axis=1)
    image.pixels.foreach_set(pixels.ravel())
    return True


def bake_light(scene, out, bake, notes):
    """Cycles' light without the surface colour on each lightmap mesh, denoised, as linear
    EXR, with the suns' own share in its alpha (bake_sun); the lightmap layout, device and
    samples are the main bake's."""
    from blender_bake import select_only
    from blender_common import BAKE_TILE, one_tile

    entries = {}
    for index, atlas in enumerate(bake["atlases"]):
        target = scene.objects.get(f"workshop_bake_{index}")
        if target is None:
            continue
        # The layout is in 0-1 space, so a larger image is a sharper bake of the same UVs;
        # 2048² is MuJoCo's limit, not the editor's. On the CPU it would take too long.
        size = int(atlas["size"]) * (2 if bake.get("device") == "GPU" else 1)
        size = min(size, MAX_DISPLAY_LIGHTMAP)
        image = bpy.data.images.new(f"workshop_light_{index}", size, size, float_buffer=True)
        added = []
        for material in target.data.materials:
            if material is None or material.node_tree is None:
                continue
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            material.node_tree.nodes.active = node
            added.append((material, node))
        select_only(target)
        one_tile(scene, min(size, BAKE_TILE))
        bpy.ops.object.bake(
            type="DIFFUSE",
            pass_filter={"DIRECT", "INDIRECT"},
            uv_layer=LIGHTMAP_UV,
            margin=size // 128,
            margin_type="EXTEND",
            use_clear=True,
        )
        sun = bake_sun(scene, image, added, size // 128)
        name = f"display-light-{index:03}.exr"
        dark = dark_share(image, bpy.data.images.get(f"workshop_lightmap_{index}"))
        if dark <= MAX_DARK_SHARE:
            save_denoised(image, out / name)
        else:
            notes.append(
                f"The editor's lightmap {index} baked dark over {dark:.0%} of the surfaces the "
                "physics bake lit (see the Blender log); they are lit live in the editor."
            )
        for material, node in added:
            material.node_tree.nodes.remove(node)
        for material in target.data.materials:
            # The physics bake's own atlas nodes are unlinked; drop them too.
            if material is not None and material.node_tree is not None:
                for node in [
                    n
                    for n in material.node_tree.nodes
                    if n.bl_idname == "ShaderNodeTexImage"
                    and n.image is not None
                    and n.image.name.startswith("workshop_lightmap")
                ]:
                    material.node_tree.nodes.remove(node)
        if dark <= MAX_DARK_SHARE:
            layers = [layer.name for layer in target.data.uv_layers]
            entries[target.name] = {"uv": layers.index(LIGHTMAP_UV), "file": name, "sun": sun}
    return entries


def show_what_the_bake_left(scene, parts, instances, atlas, materials, scale):
    """Objects wholly in the lightmap give way to the lightmap meshes; wholly live ones
    are exported as they are, keeping shared meshes; the live triangles of objects in
    between are gathered into one mesh."""
    from blender_bake import bake_mesh

    by_name = {o.name: o for o in scene.objects}
    masks, offset, split = [], 0, 0
    for part, instance in zip(parts, instances, strict=True):
        count = len(part["positions"])
        groups = atlas[offset : offset + count]
        offset += count
        obj = by_name.get(str(instance.get("name")))
        live = groups < 0
        # Thinned leaves give way to the full meshes beside them (blender_scene.full_detail).
        visible = bool(instance.get("visible", True)) and not (
            obj is not None and obj.get("workshop_scatter")
        )
        if live.all():
            if obj is not None:
                obj.hide_render = not visible
            masks.append(np.zeros(count, bool))
        elif not live.any():
            if obj is not None:
                obj.hide_render = True
            masks.append(np.zeros(count, bool))
        else:
            if obj is not None:
                obj.hide_render = True
            masks.append(live & visible)
            split += 1
    if any(mask.any() for mask in masks):
        layouts = [np.full((len(p["positions"]), 3, 2), np.nan, np.float32) for p in parts]
        bake_mesh("workshop_live", parts, masks, materials, scale, layouts)
    return split


def sky(scene, out):
    """The world's environment image as the view's sky and image-based light."""
    world = scene.world
    if world is None or world.node_tree is None:
        return None
    entry = {"strength": 1.0, "rotation_z": 0.0}
    image = None
    for node in world.node_tree.nodes:
        if node.bl_idname == "ShaderNodeBackground":
            entry["strength"] = float(node.inputs["Strength"].default_value)
        elif node.bl_idname == "ShaderNodeMapping":
            entry["rotation_z"] = float(node.inputs["Rotation"].default_value[2])
        elif node.bl_idname == "ShaderNodeTexEnvironment" and node.image is not None:
            image = node.image
    if image is None:
        return None
    suffix = Path(image.filepath or image.name).suffix.lower()
    if suffix not in (".hdr", ".exr"):
        return None
    if image.packed_file is not None:
        data = bytes(image.packed_file.data)
    else:
        path = Path(bpy.path.abspath(image.filepath))
        if not path.is_file() or path.stat().st_size > MAX_SKY_BYTES:
            return None
        data = path.read_bytes()
    if len(data) > MAX_SKY_BYTES:
        return None
    name = f"display-sky{suffix}"
    (out / name).write_bytes(data)
    entry["file"] = name
    return entry


def area_lights(scene):
    lights = []
    for obj in scene.objects:
        if obj.type != "LIGHT" or obj.data.type != "AREA" or obj.hide_render:
            continue
        light = obj.data
        rectangular = light.shape in ("RECTANGLE", "ELLIPSE")
        lights.append(
            {
                "power": float(light.energy * 2**light.exposure),
                "color": [float(v) for v in light.color],
                "size": [float(light.size), float(light.size_y if rectangular else light.size)],
                "matrix": [[float(v) for v in row] for row in obj.matrix_world],
            }
        )
    return lights[:16]


def export_display(out, parts, instances, materials, scale, bake=None, atlas=None, notes=None):
    """Write display.glb, display.json and (with a bake) the light-only EXRs into `out`."""
    scene = bpy.context.scene
    notes = [] if notes is None else notes
    boxed = boxed_materials()
    normals = {}
    for name, (tile, images) in boxed.items():
        rebuild(bpy.data.materials[name], tile, images, normals)
    box_uvs(scene)
    lightmaps = {}
    if bake is not None and atlas is not None:
        lightmaps = bake_light(scene, out, bake, notes)
        split = show_what_the_bake_left(scene, parts, instances, atlas, materials, scale)
        if split:
            notes.append(f"{split} objects are drawn partly from the lightmap and partly live.")
        # The live parts' mesh is new: its box-projected surfaces need their UVs too.
        box_uvs(scene, only_new=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "display.glb"),
        export_format="GLB",
        use_renderable=True,
        export_apply=True,
        export_gpu_instances=True,
        export_lights=True,
        export_cameras=False,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_extras=False,
        export_animations=False,
    )
    side = {
        "sky": sky(scene, out),
        "exposure": float(scene.view_settings.exposure),
        "view_transform": scene.view_settings.view_transform,
        "area_lights": area_lights(scene),
        "lightmaps": lightmaps,
    }
    (out / "display.json").write_text(json.dumps(side))
    return side
