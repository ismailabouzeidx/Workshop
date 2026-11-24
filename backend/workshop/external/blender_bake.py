"""Bake a scene's own lighting into one atlas, ONLY inside the external-tool sandbox.

Builds one mesh from exactly the triangles the importer exported, so the atlas
coordinates map back onto them one to one, gives it lightmap UVs and lets Cycles bake
direct and indirect light into an image. Materials keep their original look: their
Object and Generated texture coordinates come from per-vertex attributes, because
the joined mesh lives in world space. Glass is left out so light passes through it.
"""

import math
import time
from collections import Counter

import bpy
import numpy as np
from blender_common import BAKE_TILE, one_tile
from mathutils import Vector
from uv_layouts import (
    LOST_SHARE,
    black_triangles,
    fit_lightmap,
    grown_size,
    islands,
    own_layout,
    snap_uvs,
    tile_offset,
    weld_corners,
)

# Matches terrain.DEFAULT_SUN, the editor's sun when a scene brings none.
DEFAULT_SUN = (0.3, -0.3, -1.0)

# Texels per meter for the scene's middle and for far geometry, and atlas size limits. A
# scene's textures share 8 million texels, so each atlas is the most a scene gets; a big
# scene bakes at the lower density its atlas can give (uv_layouts.fit_lightmap).
DENSITY = ((50, 256, 2048), (10, 64, 1024))
# Share of an atlas that packed islands fill, for sizing it.
PACKING = 0.5
# Lightmap texels a triangle, or an island of a model's own UV layout, needs at the
# density its atlas can give for the bake to say anything about it. A model tessellated
# finer than that unwraps into so many islands that their packing margins crowd the
# atlas, so it keeps live lighting instead.
MIN_TEXELS = 4


def atlas_size(area, density, low, high):
    """The power-of-two side that gives `area` m² about `density` texels per meter."""
    side = math.sqrt(area * density**2 / PACKING)
    return int(min(high, max(low, 2 ** round(math.log2(max(side, 1))))))


def balanced_percentiles(centroids, objects, percents):
    """Per-axis percentiles of triangle centroids in which every object weighs the
    same, as the importer's robust bounds weigh them."""
    weights = 1.0 / np.bincount(objects)[objects]
    result = np.empty((len(percents), centroids.shape[1]))
    for axis in range(centroids.shape[1]):
        order = np.argsort(centroids[:, axis], kind="stable")
        share = np.cumsum(weights[order]) / weights.sum()
        picks = np.searchsorted(share, np.asarray(percents) / 100)
        result[:, axis] = centroids[order[np.minimum(picks, len(order) - 1)], axis]
    return result


MESHLIKE = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
PROCEDURAL = {
    "TEX_NOISE",
    "TEX_VORONOI",
    "TEX_WAVE",
    "TEX_MAGIC",
    "TEX_GRADIENT",
    "TEX_CHECKER",
    "TEX_BRICK",
    "TEX_WHITE_NOISE",
    "TEX_GABOR",
}


def cycles_device():
    """Use the GPU when the sandbox was given one; Cycles silently falls back otherwise."""
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = kind
            preferences.get_devices()
        except TypeError:
            continue
        if any(device.type == kind for device in preferences.devices):
            for device in preferences.devices:
                device.use = device.type == kind
            return "GPU"
    return "CPU"


def texture_space(material):
    """A copy whose Object/Generated coordinates read the joined mesh's attributes."""
    copy = material.copy()
    tree = copy.node_tree
    if tree is None:
        return copy
    sources = {}

    def attribute(name):
        if name not in sources:
            node = tree.nodes.new("ShaderNodeAttribute")
            node.attribute_type = "GEOMETRY"
            node.attribute_name = name
            sources[name] = node.outputs["Vector"]
        return sources[name]

    for link in list(tree.links):
        if link.from_node.type == "TEX_COORD" and link.from_socket.name in ("Object", "Generated"):
            name = "workshop_object" if link.from_socket.name == "Object" else "workshop_generated"
            target = link.to_socket
            tree.links.remove(link)
            tree.links.new(attribute(name), target)
    for node in list(tree.nodes):
        # Procedural textures without an input read Generated coordinates.
        if (
            node.type in PROCEDURAL
            and "Vector" in node.inputs
            and not node.inputs["Vector"].is_linked
        ):
            tree.links.new(attribute("workshop_generated"), node.inputs["Vector"])
    return copy


def bake_mesh(name, parts, masks, materials, scale, layouts):
    """One mesh of the chosen triangles, in export order, ready to unwrap and bake.

    `layouts` holds each part's own lightmap UVs per triangle, NaN where Blender's
    unwrap takes over. Returns the object, its material copies, the triangle count and
    which triangles are left to unwrap.
    """
    vertices, corners, normals, local, generated = [], [], [], [], []
    material_ids, layers, active_names, offset = [], {}, Counter(), 0
    lightmap, unwrapped, colors, painted_names = [], [], {}, Counter()
    names = sorted({layer for part in parts for layer in part["layers"]})
    painted = sorted({name for part in parts for name in part.get("colors", {})})
    for part, keep, layout in zip(parts, masks, layouts, strict=True):
        if not keep.any():
            continue
        world = part["world"] * scale
        vertices.append(world)
        # Coincident vertices share one, so a model's own islands connect across the
        # seams glTF split them at; Blender joins islands only through shared edges.
        corners.append(weld_corners(world, part["corners"][keep]) + offset)
        normals.append(part["normals"][keep])
        own = layout[keep]
        unwrapped.append(np.isnan(own).any(axis=(1, 2)))
        lightmap.append(np.nan_to_num(own))
        low, high = part["local"].min(axis=0), part["local"].max(axis=0)
        local.append(part["local"])
        generated.append((part["local"] - low) / np.maximum(high - low, 1e-9))
        ids = part["materials"][keep]
        material_ids.append(np.where(ids >= 0, ids, len(materials)))
        loops = part["loops"][keep]
        active_names[part["active"]] += int(keep.sum())
        for layer in [*names, ""]:
            # "" stands for each part's own active map, which materials read by default.
            source = part["layers"].get(layer or part["active"])
            values = source[loops] if source is not None else np.zeros((len(loops), 3, 2))
            layers.setdefault(layer, []).append(values)
        if painted:
            painted_names[part.get("painted", "")] += int(keep.sum())
        for name in [*painted, ""] if painted else []:
            # As for UV maps, "" is each part's own rendering color attribute; a part
            # without one reads black, as Cycles renders it.
            source = part.get("colors", {}).get(name or part.get("painted", ""))
            values = source[loops] if source is not None else np.zeros((len(loops), 3, 4))
            colors.setdefault(name, []).append(values)
        offset += len(part["world"])
    vertices, corners = np.concatenate(vertices), np.concatenate(corners)
    count = len(corners)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    mesh.loops.add(3 * count)
    mesh.loops.foreach_set("vertex_index", corners.astype(np.int32).ravel())
    mesh.polygons.add(count)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * count, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(count, 3, np.int32))
    mesh.polygons.foreach_set("material_index", np.concatenate(material_ids).astype(np.int32))
    mesh.update()
    mesh.normals_split_custom_set(np.concatenate(normals).reshape(-1, 3).tolist())
    primary = active_names.most_common(1)[0][0] or "UVMap"
    for layer in names:
        uv = mesh.uv_layers.new(name=layer)
        values = layers[layer if layer != primary else ""]
        uv.uv.foreach_set("vector", np.concatenate(values).astype(np.float32).ravel())
    if primary not in names:
        uv = mesh.uv_layers.new(name=primary)
        uv.uv.foreach_set("vector", np.concatenate(layers[""]).astype(np.float32).ravel())
    if painted:
        default = painted_names.most_common(1)[0][0] or "Color"
        for name in sorted({*painted, default}):
            attribute = mesh.color_attributes.new(name, "FLOAT_COLOR", "CORNER")
            values = colors[name if name != default else ""]
            attribute.data.foreach_set("color", np.concatenate(values).astype(np.float32).ravel())
        index = mesh.color_attributes.find(default)
        mesh.color_attributes.render_color_index = mesh.color_attributes.active_color_index = index
    uv = mesh.uv_layers.new(name="workshop_lightmap")
    uv.uv.foreach_set("vector", np.concatenate(lightmap).astype(np.float32).ravel())
    mesh.uv_layers.active = uv
    mesh.uv_layers[primary].active_render = True
    for attribute_name, values in (("workshop_object", local), ("workshop_generated", generated)):
        attribute = mesh.attributes.new(attribute_name, "FLOAT_VECTOR", "POINT")
        attribute.data.foreach_set("vector", np.concatenate(values).astype(np.float32).ravel())
    copies = [texture_space(material) for material in materials]
    copies.append(bpy.data.materials.new(f"{name}_unpainted"))
    for material in copies:
        mesh.materials.append(material)
    target = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(target)
    return target, copies, count, np.concatenate(unwrapped)


def light_scene(scene, notes):
    """Give an unlit scene the editor's sun, and a scene without a world a sky."""
    if scene.world is None:
        world = bpy.data.worlds.new("Workshop sky")
        background = world.node_tree.nodes.get("Background")
        background.inputs["Color"].default_value = (0.55, 0.66, 0.85, 1.0)
        background.inputs["Strength"].default_value = 0.8
        scene.world = world
    if not any(
        obj.type == "LIGHT" and not obj.hide_render and obj.data.energy > 0 for obj in scene.objects
    ):
        light = bpy.data.lights.new("Workshop sun", "SUN")
        light.energy, light.angle = 3.5, math.radians(2)
        sun = bpy.data.objects.new("Workshop sun", light)
        scene.collection.objects.link(sun)
        sun.rotation_euler = Vector(DEFAULT_SUN).to_track_quat("-Z", "Y").to_euler()
        notes.append(
            "The scene has no lights; it was baked under Workshop's default sun"
            + (" and its sky." if "workshop_sky" in scene.world else ".")
        )


def select_only(target):
    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    # Selected faces are the selected UVs, so the UV operators follow face selection.
    tools = bpy.context.scene.tool_settings
    tools.use_uv_select_sync, tools.mesh_select_mode = True, (False, False, True)


def overlapping(uvs):
    """Which of the (n, 3, 2) UV triangles overlap another, by Blender's exact test on a
    scratch mesh (touching along an edge does not count)."""
    count = len(uvs)
    mesh = bpy.data.meshes.new("workshop_overlap")
    mesh.vertices.add(3 * count)
    mesh.loops.add(3 * count)
    mesh.loops.foreach_set("vertex_index", np.arange(3 * count, dtype=np.int32))
    mesh.polygons.add(count)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * count, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(count, 3, np.int32))
    mesh.update()
    mesh.uv_layers.new(name="own").uv.foreach_set("vector", uvs.astype(np.float32).ravel())
    scratch = bpy.data.objects.new("workshop_overlap", mesh)
    bpy.context.scene.collection.objects.link(scratch)
    select_only(scratch)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_overlap()
    bpy.ops.object.mode_set(mode="OBJECT")
    flags = np.empty(count, bool)
    scratch.data.polygons.foreach_get("select", flags)
    bpy.data.objects.remove(scratch)
    bpy.data.meshes.remove(mesh)
    return flags


def own_layouts(parts, groups, areas, scale, density):
    """Each part's own lightmap UVs per triangle, NaN where Blender's unwrap takes over.

    A model's own UV layout is reused per material (each material's texture fills the
    unit square on its own) when it is judged usable, offset into a tile of its own so
    the layouts never touch before packing. Returns the layouts, how many were kept and
    each triangle's island on them (-1 where Blender's unwrap takes over).
    """
    layouts, candidates, welds = [], [], {}
    labels = [np.full(len(group), -1) for group in groups]
    for index, (part, group, area) in enumerate(zip(parts, groups, areas, strict=True)):
        layout = np.full((len(group), 3, 2), np.nan)
        layouts.append(layout)
        uv = part["layers"].get(part["active"])
        baked = group >= 0
        if uv is None or not baked.any():
            continue
        welded = welds[index] = weld_corners(part["world"] * scale, part["corners"])
        uv = snap_uvs(welded, uv[part["loops"]])
        for material in np.unique(part["materials"][baked]):
            rows = baked & (part["materials"] == material)
            own = own_layout(uv[rows], welded[rows], area[rows], density, MIN_TEXELS)
            if own is not None:
                layout[rows] = own + tile_offset(len(candidates))
                candidates.append((index, rows))
    if not candidates:
        return layouts, 0, labels
    # Blender's exact overlap test, over every candidate at once since each has its own
    # tile. Overlapping faces are unwrapped afresh like those outside the square; a
    # layout that mostly overlaps itself (mirrored, or every leaf on one texture) cannot
    # carry a lightmap at all.
    chosen = [
        np.flatnonzero(rows & np.isfinite(layouts[index]).all(axis=(1, 2)))
        for index, rows in candidates
    ]
    flags = overlapping(
        np.concatenate([layouts[i][sel] for (i, _), sel in zip(candidates, chosen)])
    )
    kept, start, first = 0, 0, 0
    for (index, rows), sel in zip(candidates, chosen, strict=True):
        overlaps = sel[flags[start : start + len(sel)]]
        start += len(sel)
        layouts[index][overlaps] = np.nan
        lost = rows & np.isnan(layouts[index]).any(axis=(1, 2))
        if float(areas[index][lost].sum()) > LOST_SHARE * float(areas[index][rows].sum()):
            layouts[index][rows] = np.nan
        else:
            kept += 1
            used = np.flatnonzero(rows & ~lost)
            labels[index][used] = first + islands(welds[index][used], layouts[index][used])
            first += len(used)
    return layouts, kept, labels


def lightmap_texels(target, size):
    """How many texels of a `size`² atlas the target's lightmap islands cover."""
    mesh = target.data
    values = np.empty(2 * len(mesh.loops), np.float32)
    mesh.uv_layers["workshop_lightmap"].uv.foreach_get("vector", values)
    uv = values.reshape(-1, 3, 2).astype(np.float64)
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return float(0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) * size * size


def unwrap(target, size, largest, unwrapped, wanted):
    """Lightmap UVs: the models' own islands and angle-based islands for the `unwrapped`
    triangles, all at one texel density and packed as boxes.

    Returns the atlas side the islands fit in. Blender's packer shrinks a layout to fit
    its islands and their margins rather than overflow, so the side grows (up to
    `largest`) until the islands cover most of the `wanted` texels their surface asks
    for; a floor baked at half its texel density shows its lighting as soft blotches.
    """
    mesh = target.data
    mesh.polygons.foreach_set("select", unwrapped)
    select_only(target)
    bpy.ops.object.mode_set(mode="EDIT")
    if unwrapped.any():
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66), island_margin=0, scale_to_bounds=False
        )
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    values = np.empty(2 * len(mesh.loops), np.float32)
    while True:
        bpy.ops.uv.pack_islands(
            shape_method="AABB", margin_method="FRACTION", margin=2 / size, rotate=True
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        layer = target.data.uv_layers["workshop_lightmap"]
        layer.uv.foreach_get("vector", values)
        spread = float(values.max(initial=0))
        grown = grown_size(lightmap_texels(target, size), wanted, size, largest)
        if spread <= 1 and grown == size:
            break
        if spread > 1 and size >= largest:
            break
        size = max(grown, min(largest, 2 ** math.ceil(math.log2(size * spread))))
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
    if spread > 1:
        # Even the largest atlas overflows: shrink the layout, margins included.
        layer.uv.foreach_set("vector", values / spread)
    return size


def fit_atlases(groups, areas, labels, instances, notes):
    """Each atlas's texel density, once what it cannot hold keeps live lighting.

    A part enters an atlas as up to two items: its triangles on its own UV layouts,
    counted by their islands, and those Blender unwraps, at most one island each. A part
    the atlas cannot hold at a useful density leaves every atlas; an item finer than the
    density left resolves leaves its atlas. Their triangles' `groups` become -1.
    """
    baked = [int((group >= 0).sum()) for group in groups]
    densities, whole, fine = [], [], Counter()
    for atlas, (density, _, largest) in enumerate(DENSITY):
        items, rows = [], []
        for index, (group, area, label) in enumerate(zip(groups, areas, labels, strict=True)):
            inside = group == atlas
            own = inside & (label >= 0)
            for chosen, count in (
                (own, len(np.unique(label[own]))),
                (inside & (label < 0), int((inside & (label < 0)).sum())),
            ):
                if count:
                    items.append((index, float(area[chosen].sum()), count))
                    rows.append(chosen)
        reach, parts, starved = fit_lightmap(items, density, PACKING * largest**2, MIN_TEXELS)
        for index in parts:
            whole.append((float(areas[index][groups[index] >= 0].sum()), index))
            groups[index][:] = -1
        for item in starved:
            index = items[item][0]
            fine[index] += int((groups[index][rows[item]] >= 0).sum())
            groups[index][rows[item]] = -1
        densities.append(reach)

    def name(index):
        return str(instances[index].get("name", index))

    if whole:
        notes.append(
            "One lightmap cannot give the scene's largest surfaces half its texel density, "
            "so they keep live lighting: "
            + ", ".join(f"{name(index)} ({area:,.0f} m²)" for area, index in sorted(whole)[::-1])
            + "."
        )
    live = sorted(
        ((count, index) for index, count in fine.items() if count == baked[index]), reverse=True
    )
    partly = len(fine) - len(live)
    if live:
        notes.append(
            f"{len(live)} models with {sum(c for c, _ in live):,} triangles are tessellated "
            f"finer than the lightmap resolves at the {densities[0]:.0f} texels per meter it "
            "can give them, so they keep live lighting: "
            + ", ".join(name(index) for _, index in live[:6])
            + ("…" if len(live) > 6 else "")
            + (f"; so do the finest parts of {partly} more." if partly else ".")
        )
    elif partly:
        notes.append(f"The finest parts of {partly} models keep live lighting.")
    return densities


def bake_lighting(parts, materials, descriptions, instances, out, scale, notes):
    """Bake into `lightmap-000.png` (and `-001` for far geometry).

    Returns the atlases' description, each corner's atlas UV and each triangle's
    atlas index (-1 where nothing was baked, such as glass).
    """
    started = time.monotonic()
    scene = bpy.context.scene
    light_scene(scene, notes)
    # Glass and other see-through surfaces keep their own look and let light pass, as do
    # surfaces cut out by their texture's alpha, which a lightmap could not cut.
    excluded = [
        i
        for i, entry in enumerate(descriptions)
        if entry.get("alpha", 1) < 0.5 or entry.get("cutout")
    ]
    # Most texels go where most geometry is; far-reaching grounds and backdrops
    # share a coarser atlas instead of crowding the scene out of the first one.
    centroids = np.concatenate([part["positions"].mean(axis=1) for part in parts])
    objects = np.concatenate([np.full(len(part["positions"]), i) for i, part in enumerate(parts)])
    low, high = balanced_percentiles(centroids, objects, (1, 99))
    low, high = low - 1.5, high + 1.5
    groups, areas = [], []
    for index, part in enumerate(parts):
        # Movable objects (workshop_mass) keep live lighting, which moves with them.
        keep = ~np.isin(part["materials"], excluded) & bool(
            instances[index]["visible"] and not instances[index].get("mass")
        )
        # A triangle reaching past the middle (a big ground) belongs to the far atlas.
        corners = part["positions"]
        inside = ((corners >= low) & (corners <= high)).all(axis=(1, 2))
        groups.append(np.where(keep, np.where(inside, 0, 1), -1))
        corners = corners.astype(np.float64)
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        areas.append(0.5 * np.linalg.norm(cross, axis=1))
    # Scanned models bring their own UV layouts; what is left is unwrapped afresh.
    layouts, reused, labels = own_layouts(parts, groups, areas, scale, DENSITY[0][0])
    opaque = sum(float(area[group >= 0].sum()) for area, group in zip(areas, groups))
    if opaque * DENSITY[0][0] ** 2 / PACKING <= DENSITY[0][2] ** 2:
        # The whole scene fits the first atlas at full density; nothing needs to be far.
        groups = [np.minimum(group, 0) for group in groups]
    densities = fit_atlases(groups, areas, labels, instances, notes)
    targets = []
    for atlas, (_, smallest, largest) in enumerate(DENSITY):
        masks = [group == atlas for group in groups]
        if not any(mask.any() for mask in masks):
            continue
        area = sum(float(each[mask].sum()) for each, mask in zip(areas, masks, strict=True))
        size = atlas_size(area, densities[atlas], smallest, largest)
        targets.append(
            (
                atlas,
                size,
                *bake_mesh(f"workshop_bake_{atlas}", parts, masks, materials, scale, layouts),
            )
        )
    if not targets:
        raise ValueError("Nothing opaque to bake lighting onto.")
    # Only the bake meshes render; lights and the world stay as the file has them.
    baking = {target for _, _, target, _, _, _ in targets}
    for obj in scene.objects:
        if obj not in baking and (obj.type in MESHLIKE or obj.instance_type != "NONE"):
            obj.hide_render = True
    coverage = []
    for index, (atlas, size, target, copies, count, unwrapped) in enumerate(targets):
        wanted = (
            sum(
                float(each[group == atlas].sum()) for each, group in zip(areas, groups, strict=True)
            )
            * densities[atlas] ** 2
        )
        size = unwrap(target, size, DENSITY[atlas][2], unwrapped, wanted)
        targets[index] = (atlas, size, target, copies, count, unwrapped)
        # Even the largest atlas can leave a layout of too many islands collapsed below
        # a texel, and the bake would write nothing: compare cover with need.
        filled = lightmap_texels(target, size)
        coverage.append(round(filled / max(wanted, 1.0), 3))
        if filled < 0.25 * min(wanted, PACKING * size * size):
            raise ValueError(
                f"The {size}² lightmap layout collapsed: {count:,} triangles unwrapped into "
                f"islands covering {filled:,.0f} texels where they need {wanted:,.0f}. "
                "The scene has too many small surfaces to lightmap; use fewer or lighter "
                "models, or the materials look."
            )
    unwrapped = time.monotonic()
    scene.render.engine = "CYCLES"
    device = cycles_device()
    scene.cycles.device = device
    scene.cycles.samples = 128 if device == "GPU" else 32
    scene.cycles.use_denoising = True
    # Through the file's own color management, as its renders look.
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    atlases, uvs = [], np.full((len(centroids), 3, 2), np.nan, np.float32)
    flat = np.concatenate(groups)
    unlit = 0
    for (atlas, size, target, copies, count, _), covered in zip(targets, coverage, strict=True):
        image = bpy.data.images.new(f"workshop_lightmap_{atlas}", size, size, float_buffer=True)
        for material in copies:
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            material.node_tree.nodes.active = node
        select_only(target)
        one_tile(scene, min(size, BAKE_TILE))
        bpy.ops.object.bake(
            type="COMBINED",
            pass_filter={"EMIT", "DIRECT", "INDIRECT", "DIFFUSE", "GLOSSY", "TRANSMISSION"},
            uv_layer="workshop_lightmap",
            margin=size // 128,
            margin_type="EXTEND",
            use_clear=True,
        )
        name = f"lightmap-{atlas:03}.png"
        image.save_render(str(out / name), scene=scene)
        values = np.empty(3 * count * 2, np.float32)
        # Leaving edit mode rebuilt the mesh; look the layer up again.
        target.data.uv_layers["workshop_lightmap"].uv.foreach_get("vector", values)
        uv = values.reshape(count, 3, 2)
        # A triangle whose texel holds no light (an island thinner than a texel, or a
        # face nothing lights) would show black; it keeps live lighting instead.
        pixels = np.empty(size * size * 4, np.float32)
        image.pixels.foreach_get(pixels)
        lit = pixels.reshape(size, size, 4)[..., :3].max(axis=2) > 0
        black = black_triangles(lit, uv, size)
        rows = np.flatnonzero(flat == atlas)
        uvs[rows[~black]] = uv[~black]
        flat[rows[black]] = -1
        unlit += int(black.sum())
        # `coverage`: the share of the texels the islands asked for that they got, after
        # the packer fit their margins in.
        atlases.append(
            {
                "file": name,
                "size": size,
                "triangles": count,
                "density": round(densities[atlas], 1),
                "coverage": covered,
            }
        )
    finished = time.monotonic()
    notes.append(
        f"Lighting baked on the {device} with {scene.cycles.samples} samples into "
        + " and ".join(f"{a['size']}² ({a['density']:.0f} texels/m)" for a in atlases)
        + f" atlases in {finished - started:.0f} s (unwrap {unwrapped - started:.0f} s)."
        + (
            f" {unlit:,} triangles whose texels baked black keep live lighting instead."
            if unlit
            else ""
        )
    )
    return (
        {
            "atlases": atlases,
            "layouts": reused,  # Own UV layouts (model and material) in the lightmap.
            "device": device,
            "samples": scene.cycles.samples,
            "seconds": round(finished - started, 1),
        },
        uvs,
        flat.astype(np.int8),
    )
