"""Helpers for authoring code inside the Blender sandbox.

    from workshop_blender import room, use_material, use_model, use_sky

    walls = room((7, 6), height=2.7, openings=[("+x", 0, 2.4, 2.2)],
                 floor_material="concrete_floor_worn_001", wall_material=("red_brick", 1.2))
    bench = use_model("workbench", location=(-3.0, -2.0, 0.0), rotation=1.57)
    use_model("metal_toolbox", location=(-3.0, -2.2, 0.0), on=bench)  # Stands on the bench.
    use_model("plastic_crate_01", location=(1.5, 0.5, 0.0), mass=2.0)  # Robots can push it.
    use_material(crate, "weathered_brown_planks", scale=1.0, tint=(1.0, 0.9, 0.8))
    use_sky("kloofendal_48d_partly_cloudy")
    firs = model_parts("fir_tree_01", triangles=400000)  # Three firs in one file.
    place_copy(firs["fir_tree_01_a"], location=(6.0, 4.0, 0.0), rotation=2.1, scale=0.9)
    hills = terrain((40, 40), relief=2.0, flat=[(0, 0, 3)], material="forrest_ground_01")
    use_model("boulder_01", location=(5.0, -3.0, 0.0), on=hills)  # Rests on the slope there.
    log = box("log", (5.0, 0.4, 0.4), (8.0, 2.0, 3.0), mass=25)  # Robots can shove it.
    rest_on(log, hills)  # Lowers it until its base meets the hills.
    print(ground_at(5.0, -3.0, on=hills))  # The hills' height at that spot.

use_model, use_sky and use_material with a downloaded texture need the asset fetched
first with the fetch_asset tool; MATERIALS lists the pinned texture library.

Library textures are box-projected in world space at `scale` meters per tile, so
neighbouring objects line up; Workshop maps them the same way in the editor, and
Cycles sees the same texture when it bakes lighting or renders photos.
"""

import json
import re
import zlib
from pathlib import Path

import bpy
import mesh_pieces
import numpy as np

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


def sharpest(folder, stem):
    """A texture map's 2K copy if downloaded, else its 1K file."""
    sharp = folder / f"{stem}_2k.jpg"
    return sharp if sharp.is_file() else folder / f"{stem}_1k.jpg"


def use_material(obj, material_id, scale=None, tint=(1.0, 1.0, 1.0), variation=0.0):
    """Cover `obj` with a CC0 texture, tiled every `scale` meters: one of MATERIALS or a
    Poly Haven texture downloaded with fetch_asset. `variation` (0-0.6) darkens and
    lightens it in slow drifts about four tiles across, so a large ground stops showing
    its repeats; Cycles and baked lighting show it, a live-lit editor surface does not."""
    # The build checks these too (worker.scale_and_tint); refusing here fails the edit
    # instead of a build minutes later.
    tint = tuple(float(value) for value in tint)
    if len(tint) != 3 or not all(0 <= value <= 1 for value in tint):
        raise ValueError(
            "Material tint needs three channels within [0, 1]; it can only darken. "
            "Choose a lighter material or add light to brighten a surface."
        )
    if scale is not None and not 0.2 <= float(scale) <= 20:
        raise ValueError("Material scale must be 0.2–20 meters per tile.")
    rough = height = None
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
        # The sharper copies where Poly Haven had them (polyhaven.SHARP).
        color, rough, height = (
            sharpest(folder, f"{material_id}_{short}") for short in ("diff", "rough", "disp")
        )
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
    if height is not None and height.is_file():
        # The surface's relief as a bump, about 2 cm per meter of tile: grazing light
        # then picks out the litter, stones and grain the photo shows flat.
        relief = nodes.new("ShaderNodeTexImage")
        relief.image = bpy.data.images.load(str(height), check_existing=True)
        relief.image.colorspace_settings.name = "Non-Color"
        relief.projection, relief.projection_blend = "BOX", 0.15
        links.new(size.outputs["Vector"], relief.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.8
        bump.inputs["Distance"].default_value = 0.02 * tile
        links.new(relief.outputs["Color"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], nodes["Principled BSDF"].inputs["Normal"])
    color = image.outputs["Color"]
    if any(abs(value - 1) > 1e-6 for value in tint):
        mix = nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        # The editor multiplies sRGB texels by the tint; Blender works in linear light.
        mix.inputs[7].default_value = (*(max(0.0, value) ** 2.2 for value in tint), 1.0)
        links.new(color, mix.inputs[6])
        color = mix.outputs[2]
    variation = min(0.6, max(0.0, float(variation)))
    if variation > 0:
        drift = nodes.new("ShaderNodeTexNoise")
        drift.inputs["Scale"].default_value = 1.0 / (4.0 * tile)
        drift.inputs["Detail"].default_value = 2.0
        links.new(position.outputs["Position"], drift.inputs["Vector"])
        spread = nodes.new("ShaderNodeMapRange")
        spread.inputs["To Min"].default_value = 1.0 - variation
        spread.inputs["To Max"].default_value = 1.0 + variation
        spread.inputs["From Min"].default_value = 0.3
        spread.inputs["From Max"].default_value = 0.7
        links.new(drift.outputs["Fac"], spread.inputs["Value"])
        shade = nodes.new("ShaderNodeMix")
        shade.data_type, shade.blend_type = "RGBA", "MULTIPLY"
        shade.inputs[0].default_value = 1.0
        links.new(color, shade.inputs[6])
        links.new(spread.outputs["Result"], shade.inputs[7])
        color = shade.outputs[2]
    links.new(color, nodes["Principled BSDF"].inputs["Base Color"])
    material["workshop_material"] = material_id
    material["workshop_scale"] = tile
    material["workshop_tint"] = [float(value) for value in tint]
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material


# A placed model keeps at most this many triangles; denser ones are lightened once at
# import so a park of trees stays under the scene's 3 million: scattered pieces (leaf
# sprigs, twigs, pebbles) are thinned with the survivors enlarged to keep their cover,
# and solid surfaces are collapsed. Collapsing scattered pieces makes confetti.
MODEL_TRIANGLES = 200_000


def use_model(
    asset_id,
    location=(0.0, 0.0, 0.0),
    rotation=0.0,
    scale=1.0,
    collision=True,
    on=None,
    triangles=None,
    mass=None,
):
    """Place a model downloaded with fetch_asset (from Poly Haven or another source in
    search_assets' results); returns its root object.

    Models are real-world size in meters with their base at z=0. `rotation` turns the
    model about Z in radians. collision=False makes it visual only, for small decoration.
    `mass` in kilograms makes it a body a robot can push (movable): a crate, ball or chair.
    `on` is an object (or a placed model's root) to stand this one on: the location's z
    is replaced by that object's surface under the location (the hills there, or a
    table's top), or by its top beside it. Models denser than `triangles` (default
    MODEL_TRIANGLES) are lightened to fit: solid surfaces collapse, scattered leaves
    and twigs are thinned.
    """
    placed = next(
        (o for o in bpy.context.scene.objects if o.get("workshop_asset") == str(asset_id)), None
    )
    if placed is not None:
        # Copies share the first one's meshes, materials and textures.
        root = copy_tree(placed, None)
    else:
        folder, manifest = downloaded("models", asset_id)
        # The 2K glTF where it was fetched (polyhaven.SHARP), else the 1K one; the other
        # sources (catalogs.py) keep one binary glTF or, for scans, one OBJ.
        files = [*folder.glob("*.gltf"), *folder.glob("*.glb"), *folder.glob("*.obj")]
        model = next(iter(sorted(files, key=lambda p: "_2k." not in p.name)), None)
        if model is None:
            raise ValueError(f"{asset_id!r} is not a downloaded model.")
        before = set(bpy.data.objects)
        if model.suffix == ".obj":
            # Google's scans are Z-up in meters, as Blender is.
            bpy.ops.wm.obj_import(filepath=str(model), up_axis="Z", forward_axis="Y")
        else:
            bpy.ops.import_scene.gltf(filepath=str(model))
        root = bpy.data.objects.new(str(asset_id), None)
        bpy.context.scene.collection.objects.link(root)
        for obj in bpy.data.objects:
            if obj not in before and obj is not root and obj.parent is None:
                obj.parent = root
        face_front(root, float(manifest.get("front_rotation") or 0.0))
        if manifest.get("exact_size"):
            fit_exact_size(root, asset_id, manifest)
        else:
            fit_catalog_size(root, manifest)  # Judged on the file as it came.
        ground_base(root, asset_id)
        lighten(root, asset_id, triangles or MODEL_TRIANGLES)
    if on is not None:
        location = (location[0], location[1], surface_of(on, location))
    root.location = location
    root.rotation_euler = (0.0, 0.0, float(rotation))
    root.scale = (float(scale),) * 3
    if on is not None:
        rest_on(root, on)
    root["workshop_asset"] = str(asset_id)
    if collision:
        root.pop("workshop_collision", None)
    else:
        root["workshop_collision"] = False
    return movable(root, mass)


def model_parts(asset_id, triangles=None, leaves_collide=False):
    """Split a model whose file holds several plants or rocks side by side into one root
    per part, each standing at its own foot at the origin: fir_tree_01 is three firs in
    a row, so placing it whole always shows the same row of three. The catalog's width
    tells such files apart. Returns {part name: root}; move each root, and place more of
    it with place_copy. Thinned needles, leaves and twigs are visual only unless
    `leaves_collide`, so the trunks collide and a robot passes under the branches."""
    import mathutils

    whole = use_model(asset_id, triangles=triangles)
    bpy.context.view_layer.update()
    # Files often wrap their parts in one empty node (a glTF scene root); look inside.
    wrappers, top = [], whole
    while len(top.children) == 1 and top.children[0].type == "EMPTY" and top.children[0].children:
        top = top.children[0]
        wrappers.append(top)
    groups = {}
    for child in list(top.children):
        stem = re.sub(r"(_LOD\d+)?(\.scatter)?(\.\d+)?$", "", child.name)
        groups.setdefault(stem, []).append(child)
    roots = {}
    for stem, parts in groups.items():
        meshes = [o for part in parts for o in descendants(part) if o.type == "MESH" and o.data]
        if not meshes:
            continue
        feet = []
        lowest = min(bounds_of(o)[0][2] for o in meshes)
        for obj in meshes:
            points = np.empty(len(obj.data.vertices) * 3)
            obj.data.vertices.foreach_get("co", points)
            matrix = np.array(obj.matrix_world)
            world = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            feet.append(world[world[:, 2] < lowest + 0.3][:, :2])
        foot = np.concatenate(feet).mean(axis=0)
        root = bpy.data.objects.new(stem, None)
        bpy.context.scene.collection.objects.link(root)
        root["workshop_asset"] = str(asset_id)
        # At the part's own base: a plant standing higher in the file than its
        # neighbours would otherwise float by the difference wherever it is placed.
        root.location = (float(foot[0]), float(foot[1]), float(lowest))
        bpy.context.view_layer.update()
        inverse = root.matrix_world.inverted()
        for part in parts:
            placed = part.matrix_world.copy()
            part.parent = root
            # The offset lives in the part's own transform, so linked copies keep it.
            part.matrix_parent_inverse = mathutils.Matrix.Identity(4)
            part.matrix_basis = inverse @ placed
            if part.name.endswith(".scatter") and not leaves_collide:
                part["workshop_collision"] = False
        root.location = (0.0, 0.0, 0.0)
        roots[stem] = root
    for wrapper in reversed(wrappers):
        bpy.data.objects.remove(wrapper)
    bpy.data.objects.remove(whole)
    print(f"{asset_id}: {len(roots)} parts: {', '.join(sorted(roots))}.")
    return roots


def place_copy(
    model, location=(0.0, 0.0, 0.0), rotation=0.0, scale=1.0, collision=True, on=None, mass=None
):
    """A linked copy of a placed model or part (sharing its meshes, materials and
    textures), moved, turned about Z and scaled like use_model places one; `on` stands
    it on an object's surface and `mass` makes it movable, as use_model does."""
    clone = copy_tree(model, None)
    if on is not None:
        location = (location[0], location[1], surface_of(on, location))
    clone.location = location
    clone.rotation_euler = (0.0, 0.0, float(rotation))
    clone.scale = (float(scale),) * 3
    if on is not None:
        rest_on(clone, on)
    if collision:
        clone.pop("workshop_collision", None)
    else:
        clone["workshop_collision"] = False
    return movable(clone, mass)


def fit_catalog_size(root, manifest):
    """Scale a model whose file is grossly larger or smaller than the size Poly Haven
    lists for it in every direction (one shelf's file is ten times its catalog size),
    and say so. A single long axis is not a unit error: a tree's listing spans the
    LOD copies laid out side by side in its .blend."""
    listed = manifest.get("dimensions_m") or []
    if len(listed) != 3 or min(listed) <= 0:
        return
    bpy.context.view_layer.update()
    try:
        low, high = bounds_of(root)
    except ValueError:
        return
    actual = sorted(max(top - bottom, 1e-6) for bottom, top in zip(low, high))
    wanted = sorted(float(v) for v in listed)
    ratios = [w / a for w, a in zip(wanted, actual)]
    if not (all(r > 2.5 for r in ratios) or all(r < 0.4 for r in ratios)):
        return
    ratio = sorted(ratios)[1]
    for obj in root.children:
        obj.scale = tuple(float(v) * ratio for v in obj.scale)
        obj.location = tuple(float(v) * ratio for v in obj.location)
    print(
        f"{manifest.get('id')}: the file is {max(actual[-1], 1e-6):.2f} m across but the "
        f"catalog lists {max(wanted):.2f} m; scaled by {ratio:.2f} to the catalog size."
    )


def face_front(root, angle):
    """Turn a model's parts about Z by `angle` radians so it faces forward as Workshop's
    other models do: Objaverse files face any way, and ObjaTHOR records the turn."""
    if not angle:
        return
    import mathutils

    bpy.context.view_layer.update()
    turn = mathutils.Matrix.Rotation(angle, 4, "Z")
    for obj in root.children:
        obj.matrix_world = turn @ obj.matrix_world


def fit_exact_size(root, asset_id, manifest):
    """Scale a model whose file has no real unit (Objaverse) so its longest side is the
    longest of its catalog size; the other sides follow its own proportions."""
    listed = manifest.get("dimensions_m") or []
    if len(listed) != 3 or max(listed) <= 0:
        return
    bpy.context.view_layer.update()
    try:
        low, high = bounds_of(root)
    except ValueError:
        return
    ratio = max(listed) / max(max(top - bottom for bottom, top in zip(low, high)), 1e-6)
    for obj in root.children:
        obj.scale = tuple(float(v) * ratio for v in obj.scale)
        obj.location = tuple(float(v) * ratio for v in obj.location)
    bpy.context.view_layer.update()
    size = [round(top - bottom, 2) for bottom, top in zip(*bounds_of(root))]
    print(f"{asset_id}: scaled {ratio:.3g} times to its real size, {size} m.")


def ground_base(root, asset_id):
    """Put a model's lowest point at z=0, as placements assume: a hanging lamp's file has
    its origin at the mount, 1.3 m above its bottom. Says so, with the height, if moved."""
    try:
        low, high = bounds_of(root)
    except ValueError:
        return
    if abs(low[2]) <= 0.01:
        return
    for obj in root.children:
        obj.location.z -= low[2]
    print(
        f"{asset_id}: the file's origin is {abs(low[2]):.2f} m "
        f"{'above' if low[2] < 0 else 'below'} its base; moved so the base is at z=0 "
        f"({high[2] - low[2]:.2f} m tall)."
    )


def lighten(root, asset_id, budget):
    """Bring a model's meshes to about `budget` triangles, once, so later copies share
    them: scattered pieces are thinned (mesh_pieces) into an object of their own and
    the solid surfaces are collapsed in place. Prints what happened."""
    meshes = [o for o in descendants(root) if o.type == "MESH" and o.data is not None]
    total = sum(triangle_count(o.data) for o in meshes)
    if budget <= 0 or total <= budget:
        return
    scattered, kept, _ = lighten_meshes(meshes, asset_id, max(0.02, budget / total))
    pieces = f", {kept:,} of {scattered:,} scattered pieces kept" if scattered else ""
    print(f"{asset_id}: lightened from {total:,} to about {budget:,} triangles{pieces}.")


def lighten_meshes(meshes, label, ratio, keep_full=True):
    """Each object's mesh at about `ratio` of its triangles: scattered pieces thinned
    into a twin object, solid surfaces collapsed. With `keep_full`, physics and its render
    files get the lightened meshes while the lighting bake and the packed copy get the
    full ones back (blender_scene.full_detail); without it, the lighter mesh is all there
    is. Returns how many scattered pieces there were, how many were kept, and the twin
    each object got."""
    factor = min(3.0, ratio**-0.5)
    seed = zlib.crc32(str(label).encode())
    scattered = kept = 0
    twins = {}
    for obj in meshes:
        full = None
        if keep_full:
            # A model lightened once already keeps its first, whole mesh.
            full = obj.get("workshop_full")
            if not isinstance(full, bpy.types.Mesh):
                full = obj.data.copy()
            full.use_fake_user = True
        positions, loop_vertices, starts, totals = mesh_arrays(obj.data)
        labels = mesh_pieces.pieces(positions, loop_vertices, starts, totals)
        keep, scatter = mesh_pieces.thin(labels, totals - 2, ratio, seed)
        if scatter.any():
            positions = mesh_pieces.enlarge(
                positions, loop_vertices, starts, totals, labels, keep, scatter, factor
            )
            loose = (labels >= 0) & scatter[np.maximum(labels, 0)]
            sprigs = subset_mesh(obj.data, keep & loose, positions)
            twin = bpy.data.objects.new(obj.name + ".scatter", sprigs)
            for collection in obj.users_collection:
                collection.objects.link(twin)
            twin.parent = obj.parent
            twin.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
            twin.matrix_basis = obj.matrix_basis.copy()
            for key in obj.keys():
                if key != "workshop_full":
                    twin[key] = obj[key]
            if keep_full:
                # The full mesh already holds every piece these thinned ones stand in for.
                twin["workshop_scatter"] = True
            twins[obj] = twin
            replace_mesh(obj, subset_mesh(obj.data, ~loose, positions))
            scattered += int(scatter.sum())
            kept += int(len(np.unique(labels[keep & loose])))
        if triangle_count(obj.data):
            collapse(obj, ratio)
        if full is not None:
            obj["workshop_full"] = full
    return scattered, kept, twins


def triangle_count(mesh):
    totals = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return int(np.maximum(totals - 2, 0).sum())


def mesh_arrays(mesh):
    """Vertex positions, each loop's vertex, and each polygon's first loop and loop count."""
    positions = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", positions)
    loop_vertices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vertices)
    starts = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return (
        positions.reshape(-1, 3).astype(np.float64),
        loop_vertices.astype(np.int64),
        starts.astype(np.int64),
        totals.astype(np.int64),
    )


def subset_mesh(mesh, keep, positions):
    """A new mesh of the kept polygons at `positions`, with their UV layers, color
    attributes, custom normals, materials and smoothing. Poly Haven's conifers color
    their bark and cut their needles out with vertex colors, so a copy without them
    renders black trunks and no needles at all."""
    _, loop_vertices, starts, totals = mesh_arrays(mesh)
    polygon_of_loop = np.repeat(np.arange(len(starts)), totals)
    kept_loops = keep[polygon_of_loop]
    used = np.zeros(len(mesh.vertices), dtype=bool)
    used[loop_vertices[kept_loops]] = True
    remap = np.cumsum(used) - 1
    kept_totals = totals[keep]
    # Empty when nothing is kept: a model made only of leaf cards keeps no solid part.
    kept_starts = (np.cumsum(kept_totals) - kept_totals).astype(np.int32)
    made = bpy.data.meshes.new(mesh.name)
    made.vertices.add(int(used.sum()))
    made.vertices.foreach_set("co", np.asarray(positions)[used].astype(np.float32).ravel())
    made.loops.add(int(kept_loops.sum()))
    made.loops.foreach_set("vertex_index", remap[loop_vertices[kept_loops]].astype(np.int32))
    made.polygons.add(len(kept_totals))
    made.polygons.foreach_set("loop_start", kept_starts)
    try:
        made.polygons.foreach_set("loop_total", kept_totals.astype(np.int32))
    except Exception:  # Derived from the offsets in current Blender.
        pass
    for name, kind in (("material_index", np.int32), ("use_smooth", bool)):
        values = np.empty(len(mesh.polygons), kind)
        mesh.polygons.foreach_get(name, values)
        made.polygons.foreach_set(name, values[keep])
    for layer in mesh.uv_layers:
        values = np.empty(len(mesh.loops) * 2, np.float32)
        layer.uv.foreach_get("vector", values)
        made.uv_layers.new(name=layer.name).uv.foreach_set(
            "vector", values.reshape(-1, 2)[kept_loops].ravel()
        )
    copy_colors(mesh, made, used, kept_loops, keep)
    for material in mesh.materials:
        made.materials.append(material)
    made.update(calc_edges=True)
    made.validate()
    if mesh.has_custom_normals:
        normals = np.empty(len(mesh.loops) * 3, np.float32)
        mesh.corner_normals.foreach_get("vector", normals)
        try:
            made.normals_split_custom_set(normals.reshape(-1, 3)[kept_loops].tolist())
        except Exception:  # Shading falls back to the faces' own normals.
            pass
    return made


def copy_colors(mesh, made, used, kept_loops, kept_polygons):
    """`mesh`'s color attributes onto `made`, for the kept vertices, corners or faces,
    keeping which one renders and which one is active."""
    kept = {"POINT": used, "CORNER": kept_loops, "FACE": kept_polygons}
    names = [attribute.name for attribute in mesh.color_attributes]
    for attribute in mesh.color_attributes:
        if attribute.domain not in kept:
            continue
        values = np.empty(len(attribute.data) * 4, np.float32)
        attribute.data.foreach_get("color", values)
        values = values.reshape(-1, 4)[kept[attribute.domain]]
        target = made.color_attributes.new(attribute.name, attribute.data_type, attribute.domain)
        target.data.foreach_set("color", values.ravel())
    for index_name in ("render_color_index", "active_color_index"):
        index = getattr(mesh.color_attributes, index_name)
        if 0 <= index < len(names) and names[index] in made.color_attributes:
            setattr(made.color_attributes, index_name, made.color_attributes.find(names[index]))


def replace_mesh(obj, mesh):
    old = obj.data
    obj.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)


def collapse(obj, ratio):
    """Edge-collapse an object's mesh to `ratio` of its faces and bake that in, so copies
    of the object share one evaluated mesh instead of each evaluating a modifier."""
    modifier = obj.modifiers.new("workshop_decimate", "DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = True
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    collapsed = bpy.data.meshes.new_from_object(
        obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph
    )
    obj.modifiers.remove(modifier)
    replace_mesh(obj, collapsed)


def descendants(obj):
    yield obj
    for child in obj.children:
        yield from descendants(child)


def bounds_of(obj):
    """World-space bounds ((x0, y0, z0), (x1, y1, z1)) of an object and its children."""
    import mathutils

    bpy.context.view_layer.update()  # Transforms set a moment ago count.
    low = mathutils.Vector((float("inf"),) * 3)
    high = -low
    for each in descendants(obj):
        if each.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
            for corner in each.bound_box:
                point = each.matrix_world @ mathutils.Vector(corner)
                low = mathutils.Vector(map(min, low, point))
                high = mathutils.Vector(map(max, high, point))
    if low.x == float("inf"):
        raise ValueError(f"{obj.name!r} has no mesh to measure.")
    return tuple(low), tuple(high)


def top_of(obj):
    """Height of the top of an object, where something stood on it rests."""
    bpy.context.view_layer.update()
    return bounds_of(obj)[1][2]


def ground_at(x, y, on=None):
    """Height of the surface under (x, y): of `on` (an object, or a placed model's root
    with its parts) when given, else of the highest visible mesh there, a canopy
    included. None when nothing lies under the point."""
    import mathutils

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = mathutils.Vector((float(x), float(y), 10_000.0))
    down = mathutils.Vector((0.0, 0.0, -1.0))
    if on is None:
        hit, location, *_ = bpy.context.scene.ray_cast(depsgraph, origin, down)
        return location.z if hit else None
    best = None
    for obj in descendants(on):
        if obj.type != "MESH":
            continue
        inverse = obj.matrix_world.inverted()
        direction = (inverse.to_3x3() @ down).normalized()
        hit, location, *_ = obj.ray_cast(inverse @ origin, direction, depsgraph=depsgraph)
        if hit:
            height = (obj.matrix_world @ location).z
            best = height if best is None else max(best, height)
    return best


def surface_of(obj, location):
    """Where something placed at `location` stands on `obj`: its surface there, or its
    top when the location is beside it."""
    height = ground_at(location[0], location[1], on=obj)
    return top_of(obj) if height is None else height


# Vertices this close above an object's lowest point are its base, as the layout report
# reads it; at most BASE_POINTS of them are checked against the ground.
BASE = 0.03
BASE_POINTS = 64


def rest_on(obj, on):
    """Lower `obj` (a placed model's root, or any object) until the part of its base
    nearest the surface of `on` touches it, so a log or a rock never hangs over a hollow;
    use_model(..., on=) and place_copy(..., on=) do this themselves. Returns the drop in
    meters (0 when some of the base already reaches the surface)."""
    bpy.context.view_layer.update()
    points = []
    for each in descendants(obj):
        if each.type == "MESH" and each.data and len(each.data.vertices):
            local = np.empty(len(each.data.vertices) * 3)
            each.data.vertices.foreach_get("co", local)
            matrix = np.array(each.matrix_world)
            points.append(local.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    if not points:
        return 0.0
    points = np.concatenate(points)
    base = points[points[:, 2] <= points[:, 2].min() + BASE]
    base = base[:: max(1, len(base) // BASE_POINTS)]
    heights = [ground_at(x, y, on=on) for x, y, _ in base]
    gaps = [z - h for (_, _, z), h in zip(base, heights, strict=True) if h is not None]
    if not gaps or min(gaps) <= 0.005:
        return 0.0
    obj.location.z -= min(gaps)
    return float(min(gaps))


# Ground cells: no finer than this, and no more than TERRAIN_CELLS of them.
TERRAIN_CELL = 0.1
TERRAIN_CELLS = 250_000


def terrain(
    size=(40.0, 40.0),
    relief=1.5,
    feature=10.0,
    roughness=0.5,
    cell=0.25,
    flat=(),
    seed=0,
    material=None,
    scale=None,
    variation=0.3,
    name="ground",
):
    """Sculpted ground centred on the origin: `size` meters of hills `relief` meters
    from the lowest hollow to the highest top, with features about `feature` meters
    across and finer bumps by `roughness` (0 smooth to 1 rugged), in square cells of
    `cell` meters. `flat` lists (x, y, radius) spots levelled to their centre's height
    and blended into the hills over half the radius again: the spawn, a clearing, a
    building's footprint. The ground at the origin, or at the first flat spot, is at
    height 0. `seed` changes the hills; `material` (with `scale` and `variation`) is
    applied with use_material. Workshop collides it exactly as a heightfield; stand
    models on it with use_model(..., on=<the ground>). Returns the object."""
    from mathutils import Vector, noise

    width, depth = float(size[0]), float(size[1])
    cell = max(float(cell), TERRAIN_CELL, (width * depth / TERRAIN_CELLS) ** 0.5)
    columns, rows = max(2, round(width / cell)) + 1, max(2, round(depth / cell)) + 1
    xs = np.linspace(-width / 2, width / 2, columns)
    ys = np.linspace(-depth / 2, depth / 2, rows)
    gx, gy = np.meshgrid(xs, ys)
    smooth = 1.2 - 0.8 * min(max(float(roughness), 0.0), 1.0)
    offset = Vector((17.3 * seed, -29.1 * seed, 3.7 * seed))
    heights = np.array(
        [
            noise.fractal(Vector((x / feature, y / feature, 0.0)) + offset, smooth, 2.0, 6)
            for x, y in zip(gx.ravel(), gy.ravel(), strict=True)
        ]
    ).reshape(gx.shape)
    span = float(np.ptp(heights)) or 1.0
    heights = (heights - heights.min()) / span * float(relief)

    def at(x, y):
        column = np.interp(x, xs, np.arange(columns))
        row = np.interp(y, ys, np.arange(rows))
        return float(heights[int(round(row)), int(round(column))])

    for fx, fy, radius in flat:
        level = at(fx, fy)
        distance = np.hypot(gx - fx, gy - fy)
        blend = np.clip((1.5 * radius - distance) / (0.5 * radius), 0.0, 1.0)
        blend = blend * blend * (3 - 2 * blend)
        heights = heights * (1 - blend) + level * blend
    anchor = flat[0][:2] if flat else (0.0, 0.0)
    heights -= at(*anchor)
    vertices = np.column_stack([gx.ravel(), gy.ravel(), heights.ravel()])
    index = np.arange(rows * columns).reshape(rows, columns)
    quads = np.column_stack(
        [
            index[:-1, :-1].ravel(),
            index[:-1, 1:].ravel(),
            index[1:, 1:].ravel(),
            index[1:, :-1].ravel(),
        ]
    )
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], quads.tolist())
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj["workshop_ground"] = True
    if material is not None:
        use_material(obj, material, scale=scale, variation=variation)
    print(
        f"{name}: {width:g} x {depth:g} m in {cell:.2f} m cells, heights "
        f"{heights.min():.2f} to {heights.max():.2f} m."
    )
    return obj


def box(name, size, center, collision=True, mass=None):
    """A box mesh of full `size` (x, y, z) meters at `center`; walls, floors, slabs, or
    with `mass` in kilograms a crate a robot can push (movable)."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.scale = tuple(float(v) for v in size)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if not collision:
        obj["workshop_collision"] = False
    return movable(obj, mass)


def movable(obj, mass):
    """Make `obj` (a placed model's root, or any object) and everything under it one body
    of `mass` kilograms that falls, slides and is pushed in the editor's physics: a
    crate, ball, chair or log. Workshop collides it with its own convex shapes, keeps it
    out of the lighting bake and places it as authored; None or 0 leaves it static.
    Returns `obj`. The same as setting obj["workshop_mass"] = mass."""
    if mass:
        if not 0 < float(mass) <= 1000:
            raise ValueError("mass is in kilograms, more than 0 and at most 1000.")
        obj["workshop_mass"] = float(mass)
    else:
        obj.pop("workshop_mass", None)
    return obj


def room(
    size,
    height=2.7,
    thickness=0.2,
    center=(0.0, 0.0),
    openings=(),
    ceiling=False,
    floor_material=None,
    wall_material=None,
    ceiling_material=None,
):
    """Architecture for a rectangular room: a floor slab whose top is z=0, four walls
    outside the inner footprint `size` (x, y), optionally a ceiling, with openings cut as
    separate wall pieces (so every piece stays a solid box that collides).

    Each opening is (wall, offset, width, height[, sill]): wall is "+x", "-x", "+y" or
    "-y"; offset runs along that wall from its middle in meters; sill is the height of
    its bottom (0 for a doorway, about 0.9 for a window). Materials are library ids, or
    (id, scale) pairs, for use_material. Returns {"floor", "walls", "ceiling"}.
    """
    width, depth = float(size[0]), float(size[1])
    cx, cy = float(center[0]), float(center[1])
    t = float(thickness)
    made = {"floor": None, "walls": [], "ceiling": None}
    made["floor"] = box(
        "floor", (width + 2 * t, depth + 2 * t, max(0.1, t)), (cx, cy, -max(0.1, t) / 2)
    )
    cuts = {}
    for opening in openings:
        wall, offset, span, top, *rest = opening
        cuts.setdefault(wall, []).append(
            (float(offset), float(span), float(top), float(rest[0]) if rest else 0.0)
        )
    for wall in ("+x", "-x", "+y", "-y"):
        along_x = wall[1] == "y"
        length = width + 2 * t if along_x else depth + 2 * t
        sign = 1.0 if wall[0] == "+" else -1.0
        # The wall's middle line, outside the inner footprint.
        across = (cy + sign * (depth / 2 + t / 2)) if along_x else (cx + sign * (width / 2 + t / 2))
        middle = cx if along_x else cy

        def piece(name, start, end, bottom, top):
            if end - start < 1e-3 or top - bottom < 1e-3:
                return
            mid = (start + end) / 2
            size = (end - start, t, top - bottom) if along_x else (t, end - start, top - bottom)
            at = (mid, across, (bottom + top) / 2) if along_x else (across, mid, (bottom + top) / 2)
            made["walls"].append(box(name, size, at))

        edge = middle - length / 2
        for number, (offset, span, top, sill) in enumerate(sorted(cuts.get(wall, ())), start=1):
            start, end = middle + offset - span / 2, middle + offset + span / 2
            piece(f"wall{wall}_{number}", edge, start, 0.0, height)
            piece(f"wall{wall}_lintel_{number}", start, end, min(top, height), height)
            piece(f"wall{wall}_sill_{number}", start, end, 0.0, min(sill, height))
            edge = end
        piece(
            f"wall{wall}" if not cuts.get(wall) else f"wall{wall}_end",
            edge,
            middle + length / 2,
            0.0,
            height,
        )
    if ceiling:
        made["ceiling"] = box(
            "ceiling", (width + 2 * t, depth + 2 * t, 0.05), (cx, cy, height + 0.025)
        )
    for objects, material in (
        ([made["floor"]], floor_material),
        (made["walls"], wall_material),
        ([made["ceiling"]] if made["ceiling"] else [], ceiling_material),
    ):
        if material is None:
            continue
        material_id, scale = (material, None) if isinstance(material, str) else material
        for obj in objects:
            use_material(obj, material_id, scale=scale)
    return made


def copy_tree(obj, parent):
    """A linked duplicate of `obj` and everything parented to it, each part where it
    sits relative to its parent (assigning a parent drops its parent-inverse matrix, so
    that offset moves into the copy's own transform)."""
    clone = obj.copy()
    for collection in obj.users_collection:
        collection.objects.link(clone)
    import mathutils

    local = obj.matrix_parent_inverse @ obj.matrix_basis
    clone.parent = parent
    clone.matrix_parent_inverse = mathutils.Matrix.Identity(4)
    clone.matrix_basis = local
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
    path = folder / f"{asset_id}_4k.hdr"
    path = path if path.is_file() else folder / f"{asset_id}_1k.hdr"
    sky.image = bpy.data.images.load(str(path), check_existing=True)
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = float(strength)
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(coordinates.outputs["Generated"], turn.inputs["Vector"])
    links.new(turn.outputs["Vector"], sky.inputs["Vector"])
    links.new(sky.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])
    world["workshop_sky"] = str(asset_id)
    return world
