"""Read a Blender scene the way it renders, ONLY inside the external-tool sandbox.

Shared by imports (a person's .blend or .glb) and generation (a model's script):
modifiers, drivers, constraints and instancing are evaluated, objects hidden from
renders are skipped, and everything is written as plain arrays and descriptions
that Workshop checks again outside the sandbox.
"""

import json
import math
import resource
import zlib
from pathlib import Path

import bpy
import numpy as np
from blender_common import BAKE_SIZE, bake_swatch, srgb

MESHLIKE = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
# Physics, its render files and the lighting bake's targets read at most this many
# triangles; a heavier scene is lightened to it (fit), keeping whole meshes beside them.
MAX_TRIANGLES = 3_000_000
# The whole meshes, which the bake sees around its targets and the packed copy keeps, hold
# at most this many, lightened for good.
WHOLE_TRIANGLES = 10_000_000
# How far lightening may go: a share of an object's triangles, and a few per copy.
MIN_RATIO = 0.02
MIN_COPY_TRIANGLES = 12
MAX_REACH = 64.0  # Meters from the origin a scene may reach; workshop.meshes checks it too.
MAX_MATERIALS = 256
MAX_IMAGES = 128
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_SWATCHES = 64
SKY_FACE = 512
# Each face of the editor's skybox: the direction it shows and the camera's up. MuJoCo
# shows every face mirrored left to right from inside, so the host flips each render.
SKY_FACES = {
    "R": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "B": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "L": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "F": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "U": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "D": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
}
PNG, JPEG = b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def flag(value):
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none", "off")
    return bool(value)


def tag(keys, *objects):
    """The first of `keys` set on the object, its parents or its instancer, as a flag;
    None lets Workshop decide."""
    for obj in objects:
        while obj is not None:
            for key in keys:
                if key in obj.keys():
                    return flag(obj[key])
            obj = obj.parent
    return None


def collision_tag(*objects):
    """`workshop_collision` (or an MJCF-derived `mjcf_collision`)."""
    return tag(("workshop_collision", "mjcf_collision"), *objects)


def ground_tag(*objects):
    """`workshop_ground`: whether the object is ground for a heightfield (ground.py)."""
    return tag(("workshop_ground",), *objects)


def mass_tag(depsgraph, obj, owner, placed):
    """`workshop_mass` on the object, a parent or its instancer: kilograms that make the
    nearest tagged object, with everything under it, one body a robot can push. Returns
    (kilograms, body name, the tagged object's world matrix), or None when untagged or 0.
    `obj` is the evaluated object and `placed` this instance's world matrix."""
    original, holder, inside = obj.original, None, False
    for start in (original, owner):
        holder = start
        while holder is not None and "workshop_mass" not in holder.keys():
            holder = holder.parent
        if holder is not None:
            inside = owner is not None and start is original
            break
    if holder is None:
        return None
    try:
        mass = float(holder["workshop_mass"])
    except (TypeError, ValueError):
        mass = math.nan
    if not math.isfinite(mass) or mass < 0:
        raise ValueError(f"{holder.name}: workshop_mass must be a number of kilograms.")
    if not mass:
        return None
    if holder is original:
        frame = placed
    else:
        frame = np.array(holder.evaluated_get(depsgraph).matrix_world, dtype=np.float64)
        if inside:
            # A parent within an instanced collection, carried to where this copy is.
            frame = placed @ np.linalg.pinv(np.array(obj.matrix_world)) @ frame
    name = holder.name[:120]
    if inside:
        # Every copy of an instanced object is a body of its own.
        name += f"@{owner.name[:80]}:{zlib.crc32(np.round(frame, 4).tobytes()):08x}"
    return mass, name, frame


def lineage(original, owner):
    """The top-level object a part belongs to, and the Poly Haven asset it came from.

    A placed model is an Empty with the asset's parts under it; an instanced
    collection belongs to its instancer. Layout checks use the top-level object,
    while the inspector selects the placed asset or the individual authored mesh.
    """
    root, asset = None, None
    selection = owner or original
    for obj in (original, owner):
        while obj is not None:
            if asset is None and "workshop_asset" in obj.keys():
                asset = str(obj["workshop_asset"])[:80]
                selection = owner or obj
            root = obj
            obj = obj.parent
    return (root.name[:120] if root is not None else ""), asset, selection.name[:120]


# Each material becomes a library texture, a constant color, an image shown through
# UVs (with an optional multiply tint and 2D mapping), or a procedural swatch.
def shader_of(material):
    # Blender 5 materials always use their node tree (`use_nodes` is deprecated).
    tree = material.node_tree
    output = tree and (tree.get_output_node("CYCLES") or tree.get_output_node("ALL"))
    stack, seen = ([output.inputs["Surface"]] if output else []), set()
    while stack:
        for link in stack.pop().links:
            node = link.from_node
            if node.name in seen:
                continue
            seen.add(node.name)
            if node.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "EMISSION"):
                return node
            stack.extend(i for i in node.inputs if i.type == "SHADER")
    return None


def mapping_matrix(node):
    """A Mapping node as a 2D affine UV transform, or None when it is not 2D."""
    if node.vector_type not in ("POINT", "TEXTURE") or any(s.is_linked for s in node.inputs[1:]):
        return None
    location = node.inputs["Location"].default_value
    rotation = node.inputs["Rotation"].default_value
    size = node.inputs["Scale"].default_value
    if abs(rotation[0]) > 1e-6 or abs(rotation[1]) > 1e-6 or abs(size[0] * size[1]) < 1e-9:
        return None
    c, s = math.cos(rotation[2]), math.sin(rotation[2])
    matrix = np.array(
        [
            [c * size[0], -s * size[1], location[0]],
            [s * size[0], c * size[1], location[1]],
            [0, 0, 1],
        ]
    )
    return (np.linalg.inv(matrix) if node.vector_type == "TEXTURE" else matrix)[:2].tolist()


def uv_input(vector):
    """(uv_map, matrix) when an image node reads UVs; "" means the active map."""
    if not vector.is_linked:
        return "", IDENTITY
    link = vector.links[0]
    matrix = IDENTITY
    if link.from_node.type == "MAPPING":
        matrix = mapping_matrix(link.from_node)
        inner = link.from_node.inputs["Vector"]
        if matrix is None or not inner.is_linked:
            return None
        link = inner.links[0]
    if link.from_node.type == "UVMAP":
        return link.from_node.uv_map, matrix
    if link.from_node.type == "TEX_COORD" and link.from_socket.name == "UV":
        return "", matrix
    return None


def image_source(socket):
    """(image, tint, uv_map, matrix) when the socket shows an image through UVs."""
    tint = np.ones(3)
    while socket.is_linked:
        node = socket.links[0].from_node
        if node.type == "TEX_IMAGE":
            mapped = uv_input(node.inputs["Vector"])
            if node.image is None or node.projection != "FLAT" or mapped is None:
                return None
            return node.image, tint, *mapped
        if node.type == "MIX" and node.data_type == "RGBA":
            a, b, factor = node.inputs[6], node.inputs[7], node.inputs[0]
        elif node.type == "MIX_RGB":
            a, b, factor = node.inputs["Color1"], node.inputs["Color2"], node.inputs["Fac"]
        else:
            return None
        if (
            node.blend_type != "MULTIPLY"
            or factor.is_linked
            or abs(factor.default_value - 1) > 1e-4
        ):
            return None
        painted = [vertex_colors(side) for side in (a, b)]
        if a.is_linked and b.is_linked and painted[0] != painted[1]:
            # An image times vertex colors (Poly Haven's bark and twigs): the renderers
            # have no vertex colors, so the image shows as it is.
            socket = b if painted[0] else a
            continue
        if a.is_linked == b.is_linked:
            return None
        constant, socket = (b, a) if a.is_linked else (a, b)
        tint = tint * np.array(constant.default_value[:3])
    return None


def corner_colors(mesh):
    """`mesh`'s color attributes per loop, and the name of the one that renders."""
    domains = {"CORNER": None}
    if any(attribute.domain == "POINT" for attribute in mesh.color_attributes):
        domains["POINT"] = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", domains["POINT"])
    if any(attribute.domain == "FACE" for attribute in mesh.color_attributes):
        totals = np.empty(len(mesh.polygons), np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        domains["FACE"] = np.repeat(np.arange(len(totals)), totals)
    colors = {}
    for attribute in mesh.color_attributes:
        if attribute.domain not in domains:
            continue
        values = np.empty(len(attribute.data) * 4, np.float32)
        attribute.data.foreach_get("color", values)
        values = values.reshape(-1, 4)
        if domains[attribute.domain] is not None:
            values = values[domains[attribute.domain]]
        colors[attribute.name] = values.astype(np.float16)
    names = [attribute.name for attribute in mesh.color_attributes]
    index = mesh.color_attributes.render_color_index
    return colors, names[index] if 0 <= index < len(names) else ""


def vertex_colors(socket):
    """Whether a socket reads the mesh's color attribute."""
    return socket.is_linked and socket.links[0].from_node.type in ("VERTEX_COLOR", "ATTRIBUTE")


class SceneReader:
    """The current Blender scene, read once into `out`."""

    def __init__(self, out, notes, colors=False):
        self.out, self.notes = out, notes
        # A lighting bake renders the materials on a mesh of its own, so it needs the
        # color attributes they read: Poly Haven's bark multiplies its image by them, and
        # Cycles reads a missing one as black.
        self.colors = colors
        self.scene = bpy.context.scene
        units = self.scene.unit_settings
        self.scale = float(units.scale_length) if units.system != "NONE" else 1.0
        if not 1e-4 <= self.scale <= 1e4:
            raise ValueError("The scene's unit scale is outside 0.0001–10000.")
        self.images = {}
        self.material_index, self.materials = {}, []
        self.rendered = self.renderable_collections()

    def renderable_collections(self):
        """Collections that render: not disabled for renders, nor any ancestor."""
        visible, stack = set(), [self.scene.collection]
        while stack:
            collection = stack.pop()
            visible.add(collection)
            stack.extend(child for child in collection.children if not child.hide_render)
        return visible

    def hidden(self, obj, instanced=False):
        # Instanced objects render through their instancer, whatever their own collection.
        return obj.hide_render or (
            not instanced and not any(c in self.rendered for c in obj.users_collection)
        )

    def export_image(self, image):
        """The image Blender would show, copied as-is when it is a PNG or JPEG."""
        images = self.images
        if image.name in images:
            return images[image.name]
        images[image.name] = None
        if len(images) > MAX_IMAGES or image.source not in ("FILE", "GENERATED"):
            self.notes.append(
                f"Image {image.name[:60]} is not a single still image; shown as a color."
            )
            return None
        data = None
        if image.packed_file is not None:
            data = bytes(image.packed_file.data)
        elif image.source == "FILE":
            path = Path(bpy.path.abspath(image.filepath, library=image.library))
            if path.is_file() and path.stat().st_size <= MAX_IMAGE_BYTES:
                data = path.read_bytes()
        index = sum(1 for name in images.values() if name)
        if data and len(data) <= MAX_IMAGE_BYTES and data.startswith((PNG, JPEG)):
            name = f"image-{index:03}.{'png' if data.startswith(PNG) else 'jpg'}"
            (self.out / name).write_bytes(data)
            images[image.name] = name
            return name
        try:
            width, height = image.size
            if not width or not height or width * height > 8192 * 8192:
                raise ValueError
            pixels = np.empty(width * height * 4, np.float32)
            image.pixels.foreach_get(pixels)
        except (RuntimeError, ValueError):
            self.notes.append(
                f"Image {image.name[:60]} could not be read (an external file that is not "
                "packed?); shown as a color. Pack resources in Blender before importing."
            )
            return None
        pixels = pixels.reshape(-1, 4)
        if image.is_float:
            pixels[:, :3] = np.asarray([srgb(p) for p in pixels[:, :3]])
        name = f"image-{index:03}.png"
        copy = bpy.data.images.new("workshop-export", width, height, alpha=True)
        try:
            copy.pixels.foreach_set(pixels.ravel())
            copy.filepath_raw = str(self.out / name)
            copy.file_format = "PNG"
            copy.save()
        finally:
            bpy.data.images.remove(copy)
        images[image.name] = name
        return name

    def describe(self, material):
        """How the material looks in Blender's renders, as plain values."""
        entry = {
            "name": material.name[:120],
            "kind": "color",
            "color": srgb(material.diffuse_color),
            "alpha": float(material.diffuse_color[3]),
            "emission": 0.0,
            "metallic": float(material.metallic),
            "roughness": float(material.roughness),
        }
        if material.get("workshop_material"):
            # A library texture from workshop_blender.use_material; Workshop maps it.
            tint = list(material.get("workshop_tint", (1.0, 1.0, 1.0)))[:3]
            entry.update(
                kind="library",
                id=str(material["workshop_material"])[:80],
                scale=float(material.get("workshop_scale", 0.0)),
                tint=[float(value) for value in tint],
            )
            return entry
        shader = shader_of(material)
        if shader is None:
            return entry
        inputs = shader.inputs
        if shader.type == "BSDF_PRINCIPLED":
            entry["metallic"] = float(inputs["Metallic"].default_value)
            entry["roughness"] = float(inputs["Roughness"].default_value)
            if not inputs["Alpha"].is_linked:
                entry["alpha"] = float(inputs["Alpha"].default_value)
            else:
                # Cut out by a texture (needles, leaves, moss). A lightmap has no alpha,
                # so a bake would draw the clear texels as dark opaque cards.
                entry["cutout"] = True
            if inputs["Transmission Weight"].default_value > 0.5:
                entry["alpha"] = min(entry["alpha"], 0.35)  # Glass stays see-through.
            strength = float(inputs["Emission Strength"].default_value)
            color = inputs["Emission Color"]
            if strength > 0 and not color.is_linked and max(color.default_value[:3]) > 0:
                entry["emission"] = min(1.0, strength * max(color.default_value[:3]))
                entry["color"] = srgb(color.default_value)
        elif shader.type == "EMISSION":
            color = inputs["Color"].default_value
            entry["emission"] = min(1.0, float(inputs["Strength"].default_value) * max(color[:3]))
        base = inputs.get("Base Color") or inputs.get("Color")
        if base is None or entry["emission"] >= 1:
            if base is not None and not base.is_linked and not entry["emission"]:
                entry["color"] = srgb(base.default_value)
            return entry
        if not base.is_linked:
            entry["color"] = srgb(base.default_value)
            return entry
        found = image_source(base)
        name = found and self.export_image(found[0])
        if name:
            _, tint, uv_map, matrix = found
            entry.update(kind="image", image=name, tint=srgb(tint), uv_map=uv_map, uv_matrix=matrix)
        else:
            entry["kind"] = "procedural"
        return entry

    def material_id(self, material):
        if material is None:
            return -1
        material = material.original
        if material not in self.material_index:
            if len(self.materials) >= MAX_MATERIALS:
                raise ValueError(f"The scene uses more than {MAX_MATERIALS} materials.")
            self.material_index[material] = len(self.materials)
            self.materials.append(material)
        return self.material_index[material]

    def drawn(self, depsgraph):
        """Each drawn instance of a mesh-like object: the evaluated object, its original,
        the object instancing it (or None) and its world matrix."""
        for instance in depsgraph.object_instances:
            obj = instance.object
            if obj.type not in MESHLIKE or not instance.show_self:
                continue
            original = obj.original
            owner = instance.parent.original if instance.is_instance and instance.parent else None
            if self.hidden(original, owner is not None) or (
                owner is not None and self.hidden(owner)
            ):
                continue
            if original.is_holdout:
                continue
            matrix = np.array(instance.matrix_world, dtype=np.float64)
            corners = np.array([list(c) for c in obj.bound_box]) @ matrix[:3, :3].T + matrix[:3, 3]
            reach = float(np.max(np.abs(corners))) * self.scale
            if reach > MAX_REACH:
                raise ValueError(
                    f"{original.name} reaches {reach:.0f} m from the origin; a scene must stay "
                    f"within {MAX_REACH:.0f} m of it, so shrink far-reaching grounds and backdrops."
                )
            yield obj, original, owner, matrix

    def census(self, whole=False):
        """{original: [triangles per copy, copies]} for every drawn object, and the objects
        whose modifiers instance others. With `whole`, as the bake and the packed copy see
        it: lightened models whole (workshop_full) and their thinned twins not."""
        from workshop_blender import triangle_count

        depsgraph = bpy.context.evaluated_depsgraph_get()
        counts, instancers = {}, set()
        for obj, original, owner, _ in self.drawn(depsgraph):
            if owner is not None:
                instancers.add(owner)
            if whole and original.get("workshop_scatter"):
                continue
            entry = counts.get(original)
            if entry is None:
                full = original.get("workshop_full") if whole else None
                if isinstance(full, bpy.types.Mesh):
                    count = triangle_count(full)
                elif (
                    original.type == "MESH"
                    and not original.modifiers
                    and original.data is not None
                    and original.data.shape_keys is None
                ):
                    count = triangle_count(original.data)  # As drawn, without a copy.
                else:
                    try:
                        mesh = obj.to_mesh()
                    except RuntimeError:
                        continue
                    try:
                        mesh.calc_loop_triangles()
                        count = len(mesh.loop_triangles)
                    finally:
                        obj.to_mesh_clear()
                entry = counts[original] = [count, 0]
            entry[1] += 1
        return counts, instancers

    def geometry(self):
        """Pass 1: evaluated triangles per instance; bpy.data stays unchanged meanwhile."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        parts, instances, total, weights = [], [], 0, {}
        for obj, original, owner, matrix in self.drawn(depsgraph):
            try:
                mesh = obj.to_mesh()
            except RuntimeError:
                continue
            try:
                if hasattr(mesh, "calc_loop_triangles"):
                    mesh.calc_loop_triangles()
                count = len(mesh.loop_triangles)
                if not count:
                    continue
                root, asset, selection = lineage(original, owner)
                moving = mass_tag(depsgraph, obj, owner, matrix)
                weights[asset or root] = weights.get(asset or root, 0) + count
                total += count
                if total > MAX_TRIANGLES:  # fit lightens first; this is what it could not.
                    heavy = sorted(weights.items(), key=lambda item: -item[1])[:5]
                    raise ValueError(
                        f"The scene has more than {MAX_TRIANGLES:,} triangles after lightening. "
                        "Heaviest so far: "
                        + ", ".join(f"{name} ({number:,})" for name, number in heavy)
                        + "."
                    )
                vertices = np.empty(len(mesh.vertices) * 3, np.float32)
                mesh.vertices.foreach_get("co", vertices)
                corners = np.empty(count * 3, np.int32)
                mesh.loop_triangles.foreach_get("vertices", corners)
                loops = np.empty(count * 3, np.int32)
                mesh.loop_triangles.foreach_get("loops", loops)
                slots = np.empty(count, np.int32)
                mesh.loop_triangles.foreach_get("material_index", slots)
                bent = np.empty(len(mesh.loops) * 3, np.float32)
                mesh.corner_normals.foreach_get("vector", bent)
                layers = {}
                for layer in mesh.uv_layers:
                    values = np.empty(len(mesh.loops) * 2, np.float32)
                    layer.uv.foreach_get("vector", values)
                    layers[layer.name] = values.reshape(-1, 2)
                active = next((layer.name for layer in mesh.uv_layers if layer.active_render), "")
                colors, painted = corner_colors(mesh) if self.colors else ({}, "")
                slot_ids = [self.material_id(slot.material) for slot in obj.material_slots]
            finally:
                obj.to_mesh_clear()
            corners, loops = corners.reshape(-1, 3), loops.reshape(-1, 3)
            if np.linalg.det(matrix[:3, :3]) < 0:
                # Mirrored instances flip their winding; keep faces pointing outward.
                corners, loops = corners[:, ::-1], loops[:, ::-1]
            world = vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            bent = bent.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3])
            bent /= np.maximum(np.linalg.norm(bent, axis=1, keepdims=True), 1e-12)
            lookup = np.array([*slot_ids, -1], np.int32)
            ids = lookup[np.where((slots >= 0) & (slots < len(slot_ids)), slots, len(slot_ids))]
            parts.append(
                {
                    "positions": (world[corners] * self.scale).astype(np.float32),
                    "normals": bent[loops].astype(np.float32),
                    "loops": loops,
                    "layers": layers,
                    "active": active,
                    "colors": colors,
                    "painted": painted,
                    "materials": ids,
                    # Kept for a lighting bake: shared vertices and texture-space coordinates.
                    "world": world,
                    "local": vertices.reshape(-1, 3),
                    "corners": corners,
                }
            )
            instances.append(
                {
                    "name": original.name[:120],
                    "parent": (
                        (owner or original.parent).name[:120] if owner or original.parent else ""
                    ),
                    "root": root,
                    "object": selection,
                    "asset": asset,
                    "collision": collision_tag(original, owner),
                    "ground": ground_tag(original, owner),
                    # A movable body: its kilograms, name and the tagged object's frame.
                    "mass": moving and moving[0],
                    "body": moving and moving[1],
                    "frame": moving and self.frame(moving[2]),
                    "visible": not original.is_shadow_catcher,
                    "triangles": count,
                }
            )
        if not parts:
            raise ValueError("The scene has no visible mesh objects.")
        return parts, instances

    def frame(self, matrix):
        """A world matrix with its translation in meters."""
        matrix = np.array(matrix, dtype=np.float64)
        matrix[:3, 3] *= self.scale
        return matrix.tolist()

    def surroundings(self):
        """The strongest sun, the active camera and `workshop_spawn` empties."""
        scene, scale = self.scene, self.scale
        lights = [
            o
            for o in scene.objects
            if o.type == "LIGHT"
            and o.data.type == "SUN"
            and not self.hidden(o)
            and o.data.energy > 0
        ]
        sun = None
        if lights:
            light = max(lights, key=lambda o: o.data.energy)
            direction = np.array(light.matrix_world)[:3, :3] @ np.array([0.0, 0.0, -1.0])
            sun = {
                "direction": (direction / np.linalg.norm(direction)).tolist(),
                "color": list(light.data.color),
                "energy": float(light.data.energy),
            }
        camera = None
        if scene.camera is not None and scene.camera.type == "CAMERA":
            view = np.array(scene.camera.matrix_world)
            lens = scene.camera.data
            camera = {
                "position": (view[:3, 3] * scale).tolist(),
                "forward": (-view[:3, 2] / np.linalg.norm(view[:3, 2])).tolist(),
                "up": (view[:3, 1] / np.linalg.norm(view[:3, 1])).tolist(),
                "fovy": math.degrees(lens.angle_y) if lens.type == "PERSP" else None,
                "ortho_scale": lens.ortho_scale * scale if lens.type == "ORTHO" else None,
            }
        spawns = [
            (np.array(o.matrix_world)[:3, 3] * scale).tolist()
            for o in sorted(scene.objects, key=lambda o: o.name)
            if o.type == "EMPTY" and o.name.lower().startswith("workshop_spawn")
        ][:4]
        return sun, camera, spawns


def full_detail(scene):
    """Lightened models (workshop_blender.lighten) back on their full meshes, their thinned
    leaves hidden: what physics needed lightened, renders draw whole."""
    restored = 0
    for obj in scene.objects:
        full = obj.get("workshop_full")
        if obj.type == "MESH" and isinstance(full, bpy.types.Mesh):
            obj.data = full
            restored += 1
        if obj.get("workshop_scatter"):
            obj.hide_render = True
    return restored


def bake_modifiers(obj):
    """Apply an object's modifiers into a mesh of its own, so lightening changes what
    is drawn; the modifiers would otherwise run again on the lighter mesh."""
    from workshop_blender import replace_mesh

    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(
        obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph
    )
    obj.modifiers.clear()
    obj.shape_key_clear()
    replace_mesh(obj, mesh)


def _groups(counts, instancers, whole):
    """What can be lightened together: objects sharing an unmodified mesh (or, drawing
    whole, one full mesh) are one group; curves, text and objects whose modifiers
    instance others are drawn as they are."""
    groups = {}
    for obj, (count, copies) in counts.items():
        full = obj.get("workshop_full") if whole else None
        if isinstance(full, bpy.types.Mesh):
            key = full
        elif obj.type == "MESH" and obj.data is not None and obj not in instancers:
            key = obj if len(obj.modifiers) or obj.data.shape_keys else obj.data
        else:
            key = ("fixed", obj)
        group = groups.setdefault(key, {"objects": [], "count": count, "copies": 0})
        group["objects"].append(obj)
        group["copies"] += copies
    return groups


def _lighten_group(key, group, ratio, whole):
    from workshop_blender import collapse, lighten_meshes

    objects = group["objects"]
    if isinstance(key, bpy.types.Mesh) and whole and objects[0].get("workshop_full") == key:
        # A model lightened for physics already: collapse its whole mesh in its place.
        holder = bpy.data.objects.new("workshop_whole", key)
        bpy.context.scene.collection.objects.link(holder)
        collapse(holder, ratio)
        whole = holder.data
        bpy.data.objects.remove(holder)
        whole.use_fake_user = True
        key.use_fake_user = False
        for obj in objects:
            obj["workshop_full"] = whole
        if key.users == 0:
            bpy.data.meshes.remove(key)
        return
    first = objects[0]
    if len(first.modifiers) or first.data.shape_keys:
        bake_modifiers(first)
    _, _, twins = lighten_meshes([first], first.name, ratio, keep_full=not whole)
    twin = twins.get(first)
    for obj in objects[1:]:  # Copies keep sharing the lighter mesh.
        obj.data = first.data
        if "workshop_full" in first:
            obj["workshop_full"] = first["workshop_full"]
        if twin is not None:
            copy = twin.copy()
            for collection in obj.users_collection:
                collection.objects.link(copy)
            copy.parent = obj.parent
            copy.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
            copy.matrix_basis = obj.matrix_basis.copy()


def fit(reader, notes):
    """Lighten the heaviest objects, instead of refusing the scene: first, for good, to
    what the full-detail scene may hold (WHOLE_TRIANGLES), then to what physics, its render
    files and the bake's targets read (MAX_TRIANGLES), keeping the whole meshes for the
    bake and the packed copy. Light objects stay whole; the heaviest give way first
    (mesh_pieces.shares)."""
    from mesh_pieces import shares

    for budget, whole, purpose in (
        (WHOLE_TRIANGLES, True, "the full-detail scene"),
        (MAX_TRIANGLES, False, "physics and the lighting bake"),
    ):
        before, lightened = None, {}
        for _ in range(3):  # An edge collapse lands near its ratio, not on it.
            counts, instancers = reader.census(whole)
            total = sum(count * copies for count, copies in counts.values())
            before = total if before is None else before
            if total <= budget:
                break
            groups = _groups(counts, instancers, whole)
            keys = list(groups)
            weights = [groups[k]["count"] * groups[k]["copies"] for k in keys]
            floors = [
                weight
                if isinstance(k, tuple)
                else max(weight * MIN_RATIO, groups[k]["copies"] * MIN_COPY_TRIANGLES)
                for k, weight in zip(keys, weights, strict=True)
            ]
            kept = shares(weights, floors, budget * 0.97)
            if kept is None:
                heavy = sorted(zip(weights, keys, strict=True), key=lambda item: -item[0])[:5]
                raise ValueError(
                    f"The scene has {total:,} triangles and cannot be lightened to "
                    f"{budget:,} for {purpose}: "
                    + ", ".join(
                        f"{groups[k]['objects'][0].name[:60]} ({w:,}"
                        + (f" in {groups[k]['copies']:,} copies" if groups[k]["copies"] > 1 else "")
                        + (", not lightenable" if isinstance(k, tuple) else "")
                        + ")"
                        for w, k in heavy
                    )
                    + "."
                )
            for key, weight, keep in zip(keys, weights, kept, strict=True):
                if keep < 0.97 * weight:
                    name = groups[key]["objects"][0].name[:60]
                    lightened.setdefault(name, weight)
                    _lighten_group(key, groups[key], keep / weight, whole)
        if lightened:
            counts, _ = reader.census(whole)
            after = sum(count * copies for count, copies in counts.values())
            heavy = sorted(lightened.items(), key=lambda item: -item[1])[:4]
            notes.append(
                f"Lightened {len(lightened)} heavy objects for {purpose}, from {before:,} to "
                f"{after:,} triangles: " + ", ".join(f"{n} ({w:,})" for n, w in heavy) + "."
            )


def extract(out, *, look, source_sha256, notes=None):
    """Write the current scene into `out`: arrays, images, lightmaps or swatches,
    a packed render copy and `scene.json`."""
    out.mkdir(parents=True)
    notes = [] if notes is None else notes
    reader = SceneReader(out, notes, colors=look == "baked")
    fit(reader, notes)
    parts, instances = reader.geometry()
    # Pass 2: materials (which may convert images), then each triangle's UVs from the
    # map its material's image reads, with that image's 2D mapping applied.
    descriptions = [reader.describe(material) for material in reader.materials]
    texcoords = []
    for part in parts:
        uv = np.full((len(part["materials"]), 3, 2), np.nan, np.float32)
        for material in np.unique(part["materials"]):
            entry = descriptions[material] if material >= 0 else {}
            name = entry.get("uv_map") or part["active"]
            if name not in part["layers"]:
                continue
            rows = part["materials"] == material
            values = part["layers"][name][part["loops"][rows]].astype(np.float64)
            matrix = np.array(entry.get("uv_matrix", IDENTITY))
            uv[rows] = values @ matrix[:, :2].T + matrix[:, 2]
        texcoords.append(uv)
    for entry in descriptions:
        entry.pop("uv_matrix", None)
    arrays = {
        "positions": np.concatenate([p["positions"] for p in parts]),
        "normals": np.concatenate([p["normals"] for p in parts]),
        "uvs": np.concatenate(texcoords),
        "materials": np.concatenate([p["materials"] for p in parts]),
        "instances": np.concatenate(
            [np.full(len(p["materials"]), i, np.int32) for i, p in enumerate(parts)]
        ),
    }
    del texcoords
    sun, camera, spawns = reader.surroundings()
    world = reader.scene.world
    assets = sorted(
        {str(o["workshop_asset"])[:80] for o in reader.scene.objects if "workshop_asset" in o}
        | ({str(world["workshop_sky"])[:80]} if world and "workshop_sky" in world else set())
    )[:64]

    # Physics has read the lightened models; the bake sees them at full detail.
    full_detail(reader.scene)
    # A self-contained copy of the scene, saved before baking changes render settings.
    try:
        bpy.ops.file.pack_all()
    except RuntimeError:
        notes.append("Some external files could not be packed into the render copy.")
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "environment.blend"), compress=True, copy=True)

    bake = None
    if look == "baked":
        from blender_bake import bake_lighting

        bake, arrays["lightmap"], arrays["atlas"] = bake_lighting(
            parts, reader.materials, descriptions, instances, out, reader.scale, notes
        )
    del parts
    # Surfaces too fine to bake keep live lighting, so their materials still need colors.
    live = (
        {int(m) for m in np.unique(arrays["materials"][arrays["atlas"] < 0]) if m >= 0}
        if bake is not None
        else None
    )
    np.savez(out / "geometry.npz", **arrays)
    del arrays

    swatches = 0
    for index, (material, entry) in enumerate(zip(reader.materials, descriptions, strict=True)):
        if entry["kind"] != "procedural":
            continue
        entry["kind"] = "color"  # A lighting bake carries the color; else unless baked below.
        if (live is not None and index not in live) or swatches >= MAX_SWATCHES:
            continue
        name = f"bake-{swatches:016x}.png"
        try:
            size = int(material.get("workshop_resolution", BAKE_SIZE))
            bake_swatch(material, out / name, min(1024, max(64, size)))
        except (RuntimeError, ValueError, TypeError):
            continue
        entry.update(kind="swatch", swatch=name, scale=float(material.get("workshop_scale", 1.0)))
        swatches += 1

    sky = sky_faces(out, notes)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    (out / "scene.json").write_text(
        json.dumps(
            {
                "source_sha256": source_sha256,
                "blender": bpy.app.version_string,
                "unit_scale": reader.scale,
                "materials": descriptions,
                "bake": bake,
                "instances": instances,
                "sun": sun,
                "camera": camera,
                "spawns": spawns,
                "sky": sky,
                "assets": assets,
                "notes": notes[:20],
                "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 2),
            }
        )
    )


def sky_faces(out, notes):
    """The scene's world as six square Cycles renders of the background alone, one per
    cube face, with Blender's AgX view transform, so the editor's sky is the one that lit
    the scene. Runs last: the objects it hides and the settings it changes stay so only
    in this seed's discarded scene. None without an authored world."""
    from mathutils import Matrix, Vector

    scene = bpy.context.scene
    world = scene.world
    if world is None:
        return None
    for obj in scene.objects:
        obj.hide_render = True
    lens = bpy.data.cameras.new("workshop_sky_lens")
    lens.sensor_fit = "AUTO"
    lens.angle = math.pi / 2
    lens.clip_start, lens.clip_end = 0.01, 10.0
    camera = bpy.data.objects.new("workshop_sky_camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = SKY_FACE
    render.resolution_percentage = 100
    render.film_transparent = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "AgX"
    faces = {}
    try:
        for face, (forward, up) in SKY_FACES.items():
            f, w = Vector(forward), Vector(up)
            camera.matrix_world = Matrix((f.cross(w), w, -f)).transposed().to_4x4()
            name = f"sky-{face}.png"
            render.filepath = str(out / name)
            bpy.ops.render.render(write_still=True)
            faces[face] = name
    except RuntimeError as error:
        notes.append(f"The sky could not be rendered for the editor: {error}"[:300])
        return None
    label = str(world["workshop_sky"]) if "workshop_sky" in world else world.name
    return {
        "faces": faces,
        "size": SKY_FACE,
        "name": label[:120],
        "poly_haven": "workshop_sky" in world,
    }
