"""Catalog models as physical Workshop geometry with Filament PBR surfaces.

Any model the asset catalog fetches (Poly Haven and Amazon's glTF, Objaverse's GLB, Google's
scanned OBJ) becomes MeshGeometry at its real size in meters, Z up, standing on z = 0 and
centered over the origin, facing -Y as the catalog's models do (the conventions the Blender
importer followed: Objaverse's recorded front turn and real size, Google's Z-up scans):

- one render surface per material and 65,536 triangles: a UV-mapped OBJ, a base color image
  (sRGB) and an occlusion-roughness-metal image, with the material's own factors;
- convex collision shapes cut by CoACD (colliders.part_hulls), so a bowl holds fruit and a
  shelf has room on it, at most MAX_HULLS a model;
- the volume of those shapes, from which a movable model's mass comes.

A model holding more than the triangles asked for (MODEL_TRIANGLES unless a placement asks)
is lightened to them first (lighten.lightened): Poly Haven's trees hold one to seven million.

trimesh reads every format. A model is converted once per scale and kept beside the
catalog's download; placing it copies its files into the project's asset store, as
training/objects.publish does for task objects.
"""

import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass

import numpy as np

from ..external import polyhaven
from ..external.colliders import hull_mesh, hull_of, merge_hulls, part_hulls, thin
from ..external.importer import MAX_SURFACE_TRIANGLES, proxy_mesh, surface_obj
from ..external.worker import store_blob
from ..meshes import triangle_mesh, validate_geometry
from ..scene import MeshAppearance, MeshGeometry, TriangleMesh
from .lighten import lightened
from .surfaces import fit, jpeg, matter_of, png

# Bumped whenever converted files change, so old conversions are made again.
VERSION = 3
# glTF is Y up; Workshop is Z up (as Blender's glTF importer turns it).
UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# A model's images at most this many pixels on a side: a robot sees props from a meter or
# more, and MuJoCo keeps every texture decoded in memory.
TEXTURE_SIDE = 1024
MAX_HULLS = 32
# Past MAX_HULLS the smallest pieces are hulled in this many groups of neighbours: one hull
# around all of them spanned a whole counter run and filled the space over its worktop.
LEFTOVER_GROUPS = 8
DECOMPOSE_SECONDS = 90.0
# Pieces at least this many meters across keep their concavities (colliders.part_hulls).
SMALLEST = 0.05
MAX_SURFACES = 64
# Triangles a model keeps unless its placement asks for more or fewer, and the most it may
# ask for; a world's distinct models hold 3 million (check.TRIANGLE_BUDGET).
MODEL_TRIANGLES = 250_000
MIN_MODEL_TRIANGLES = 1_000
MAX_MODEL_TRIANGLES = 1_500_000
# Files heavier than this are refused rather than lightened: loading one takes gigabytes.
MAX_SOURCE_TRIANGLES = 8_000_000


@dataclass(frozen=True)
class Converted:
    geometry: MeshGeometry
    # Width (x), depth (y) and height (z) in meters at this scale.
    size: tuple[float, float, float]
    # Cubic meters inside the collision shapes.
    volume: float
    name: str
    matter: str
    credit: str
    license: str
    notes: tuple[str, ...]


def folder(asset_id):
    return polyhaven.cache_root() / "models" / asset_id


def manifest_of(asset_id):
    path = folder(asset_id) / "manifest.json"
    if not path.is_file():
        raise ValueError(
            f"Model {asset_id!r} is not downloaded: find it with search_assets or "
            "browse_assets, then fetch_asset it."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("kind") != "models":
        raise ValueError(f"{asset_id!r} is a {manifest.get('kind', 'non-model')} asset.")
    return manifest


def model_file(asset_id):
    """The 1K glTF where Poly Haven has one (its 2K images would be shrunk anyway), else the
    source's one binary glTF or, for Google's scans, its OBJ."""
    root = folder(asset_id)
    files = [*root.glob("*.gltf"), *root.glob("*.glb"), *root.glob("*.obj")]
    if not files:
        raise ValueError(f"{asset_id!r} has no model file; fetch_asset it again.")
    return sorted(files, key=lambda p: ("_1k." not in p.name, p.suffix != ".gltf", p.name))[0]


def linear_to_srgb(value):
    value = min(max(float(value), 0.0), 1.0)
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


@dataclass
class Part:
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None
    material: dict


def material_of(visual) -> dict:
    """A trimesh visual's material as plain PBR values and PIL images."""
    material = getattr(visual, "material", None)
    found = {
        "name": getattr(material, "name", None),
        "color": None,
        "factor": (1.0, 1.0, 1.0, 1.0),
        "metallic": None,
        "roughness": None,
        "mr": None,
        "occlusion": None,
        "cutout": False,
        # The file draws it see-through (Poly Haven's leaves blend, even with JPEG colors).
        "blend": False,
    }
    if material is None:
        colors = getattr(visual, "vertex_colors", None)
        if colors is not None and len(colors):
            mean = np.asarray(colors, float)[:, :3].mean(axis=0) / 255
            found["factor"] = (*mean, 1.0)
        return found
    if hasattr(material, "baseColorTexture"):  # glTF's PBR material.
        factor = material.baseColorFactor
        if factor is not None:
            factor = np.asarray(factor, float)
            found["factor"] = tuple(factor / 255 if factor.max() > 1 else factor)
        found["color"] = material.baseColorTexture
        found["metallic"] = material.metallicFactor
        found["roughness"] = material.roughnessFactor
        found["mr"] = material.metallicRoughnessTexture
        found["occlusion"] = material.occlusionTexture
        found["cutout"] = found["blend"] = (material.alphaMode or "OPAQUE") != "OPAQUE"
    else:  # An OBJ's material: a diffuse color and image.
        found["color"] = getattr(material, "image", None)
        diffuse = getattr(material, "diffuse", None)
        if diffuse is not None and found["color"] is None:
            found["factor"] = (*(np.asarray(diffuse[:3], float) / 255), 1.0)
    if found["color"] is not None and found["color"].mode not in ("RGBA", "LA", "P"):
        found["cutout"] = False
    return found


def load(asset_id, manifest, triangles=MODEL_TRIANGLES, member=None):
    """The model's parts (or one `member` of a model set's), Z up at its real size,
    lightened to about `triangles`, and notes on what was changed."""
    import trimesh

    path = model_file(asset_id)
    scene = trimesh.load(path, force="scene", process=False)
    chosen = member_nodes(scene, asset_id, member) if member else None
    # Counted with every instance before anything is copied: a catalog's polycount can be far
    # off (a tree listed at 312k held 3.9M), and converting it whole took 19 GB.
    held = sum(
        len(getattr(scene.geometry[scene.graph[node][1]], "faces", ()))
        for node in scene.graph.nodes_geometry
        if chosen is None or node in chosen
    )
    if held > MAX_SOURCE_TRIANGLES:
        raise ValueError(
            f"{asset_id!r} has {held:,} triangles; models over {MAX_SOURCE_TRIANGLES:,} are "
            "too heavy to lighten here. Choose a lighter one."
        )
    turn = float(manifest.get("front_rotation") or 0.0)
    c, s = math.cos(turn), math.sin(turn)
    # Z up, then (Objaverse) the recorded turn to the front; Google's scans are Z up already.
    frame = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if path.suffix != ".obj":
        frame = frame @ UP
    parts, corners = [], []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            continue
        # The whole set sets the scale, so a member keeps the size it has among the others.
        box = trimesh.bounds.corners(mesh.bounds)
        corners.append(trimesh.transform_points(box, transform) @ frame.T)
        if chosen is not None and node not in chosen:
            continue
        mesh = mesh.copy()
        mesh.apply_transform(transform)
        uv = getattr(mesh.visual, "uv", None)
        vertices = np.asarray(mesh.vertices, float)
        parts.append(
            Part(
                vertices @ frame.T,
                np.asarray(mesh.vertex_normals, float) @ frame.T,
                np.asarray(mesh.faces, np.int64),
                None if uv is None or len(uv) != len(vertices) else np.asarray(uv, float),
                material_of(mesh.visual),
            )
        )
    if not parts:
        raise ValueError(f"{asset_id!r} holds no triangles.")
    parts = merged(parts)
    notes = []
    corners = np.vstack(corners)
    ratio = catalog_ratio(manifest, corners.max(axis=0) - corners.min(axis=0))
    if ratio != 1.0:
        notes.append(f"scaled {ratio:.3g} times to the catalog's {manifest.get('dimensions_m')} m")
    low = np.min([p.vertices.min(axis=0) for p in parts], axis=0)
    high = np.max([p.vertices.max(axis=0) for p in parts], axis=0)
    shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    for part in parts:
        part.vertices = (part.vertices - shift) * ratio
    if held > triangles:  # In meters now: pieces are told apart by distances.
        parts = lightened(parts, triangles)
        kept = sum(len(part.faces) for part in parts)
        heavier = f" ({triangles:,} asked: it would not go lower without breaking its branches)"
        notes.append(
            f"simplified from {held:,} to {kept:,} triangles"
            + (heavier if kept > 1.05 * triangles else "")
        )
    return parts, notes


def members(asset_id) -> list[dict]:
    """A model set's members: Poly Haven lays variants side by side in one glTF (8 gazania
    flowers, 3 firs 6 m apart, 21 grass tufts), each a root node. Their short names and
    sizes in meters, read from the file without loading its meshes; empty for one model."""
    path = model_file(asset_id)
    if path.suffix != ".gltf":
        return []
    data = json.loads(path.read_text())
    nodes = data.get("nodes") or []
    roots = (data.get("scenes") or [{}])[data.get("scene", 0)].get("nodes") or []
    if len(roots) < 2:
        return []
    found = []
    for root in roots:
        points = []
        stack = [(root, np.eye(4))]
        while stack:
            index, parent = stack.pop()
            node = nodes[index]
            matrix = parent @ node_matrix(node)
            if "mesh" in node:
                for primitive in data["meshes"][node["mesh"]]["primitives"]:
                    vertices = positions(data, path, primitive["attributes"]["POSITION"])
                    points.append((vertices @ matrix[:3, :3].T + matrix[:3, 3]) @ UP.T)
            stack.extend((child, matrix) for child in node.get("children") or ())
        if points:
            points = np.vstack(points)
            size = points.max(axis=0) - points.min(axis=0)
            found.append(
                {
                    "member": short_name(asset_id, nodes[root].get("name") or f"node{root}"),
                    "size_m": [round(float(v), 3) for v in size],
                }
            )
    return found


def positions(data, path, index):
    """A glTF accessor's vertex positions, read from its buffer file alone (Poly Haven tilts
    each member, so the accessor's box would overstate its size)."""
    accessor = data["accessors"][index]
    view = data["bufferViews"][accessor["bufferView"]]
    uri = data["buffers"][view["buffer"]].get("uri", "")
    if accessor.get("componentType") != 5126 or uri.startswith("data:") or not uri:
        raise ValueError("Only float positions in a buffer file are read.")
    stride = view.get("byteStride") or 12
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    raw = np.fromfile(
        path.parent / uri, dtype=np.uint8, count=stride * accessor["count"], offset=start
    )
    rows = np.lib.stride_tricks.as_strided(raw, (accessor["count"], 12), (stride, 1))
    return np.ascontiguousarray(rows).view(np.float32).reshape(-1, 3).astype(float)


def short_name(asset_id, node_name):
    """A set member's name without its asset's prefix or level-of-detail suffix."""
    name = node_name.removeprefix(f"{asset_id}_").removesuffix("_LOD0")
    return re.sub(r"[^A-Za-z0-9_]", "_", name) or "member"


def node_matrix(node):
    """A glTF node's local transform as a 4 x 4 matrix."""
    if "matrix" in node:
        return np.asarray(node["matrix"], float).reshape(4, 4).T  # Column-major.
    x, y, z, w = node.get("rotation") or (0.0, 0.0, 0.0, 1.0)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get("scale") or (1.0, 1.0, 1.0), float)
    matrix[:3, 3] = node.get("translation") or (0.0, 0.0, 0.0)
    return matrix


def member_nodes(scene, asset_id, member):
    """The geometry nodes of a set's member, found by its short or full root name."""
    roots = list(scene.graph.transforms.children.get(scene.graph.base_frame, []))
    root = next(
        (r for r in roots if member in (r, short_name(asset_id, r))),
        None,
    )
    if root is None:
        listed = ", ".join(sorted(short_name(asset_id, r) for r in roots)[:24])
        raise ValueError(f"{asset_id!r} has no member {member!r}; its members: {listed}.")
    found, stack = set(), [root]
    geometry = set(scene.graph.nodes_geometry)
    while stack:
        node = stack.pop()
        if node in geometry:
            found.add(node)
        stack.extend(scene.graph.transforms.children.get(node, []))
    return found


def merged(parts):
    """Parts that share a material as one part: a set of books is forty meshes but two
    materials, and each material becomes one surface."""
    groups = {}
    for part in parts:
        material = part.material
        key = material["name"] or id(part)
        groups.setdefault((key, part.uv is None), []).append(part)
    joined = []
    for members in groups.values():
        if len(members) == 1:
            joined.append(members[0])
            continue
        offsets = np.cumsum([0] + [len(m.vertices) for m in members[:-1]])
        joined.append(
            Part(
                np.vstack([m.vertices for m in members]),
                np.vstack([m.normals for m in members]),
                np.vstack([m.faces + o for m, o in zip(members, offsets, strict=True)]),
                None if members[0].uv is None else np.vstack([m.uv for m in members]),
                members[0].material,
            )
        )
    return joined


def catalog_ratio(manifest, extent):
    """How much to scale a file to its real size: Objaverse files have no unit, so their
    longest side becomes the catalog's; others only when grossly off in every direction (one
    shelf's file is ten times its catalog size), as fit_catalog_size did in Blender."""
    listed = [float(v) for v in manifest.get("dimensions_m") or []]
    if len(listed) != 3 or min(listed) <= 0:
        return 1.0
    if manifest.get("exact_size"):
        return max(listed) / max(float(extent.max()), 1e-6)
    actual = sorted(max(float(v), 1e-6) for v in extent)
    ratios = [w / a for w, a in zip(sorted(listed), actual, strict=True)]
    if all(r > 2.5 for r in ratios) or all(r < 0.4 for r in ratios):
        return sorted(ratios)[1]
    return 1.0


def orm_image(material):
    """glTF's metal-roughness (G roughness, B metal) and occlusion (R) as one image."""
    from PIL import Image

    mr, occlusion = material["mr"], material["occlusion"]
    if mr is None and occlusion is None:
        return None
    base = fit((mr or occlusion).convert("RGB"), TEXTURE_SIDE)
    out = np.full((base.size[1], base.size[0], 3), 255, np.uint8)
    if mr is not None:
        values = np.asarray(base)
        out[..., 1] = values[..., 1]
        out[..., 2] = values[..., 2]
    else:
        out[..., 2] = 0
    if occlusion is not None:
        out[..., 0] = np.asarray(occlusion.convert("RGB").resize(base.size))[..., 0]
    return Image.fromarray(out)


def convert(
    asset_id: str,
    scale: float = 1.0,
    *,
    centered=False,
    deadline_seconds=DECOMPOSE_SECONDS,
    triangles: int = MODEL_TRIANGLES,
    member: str | None = None,
    cut: bool = True,
) -> Converted:
    """The catalog model `asset_id` (or one `member` of a model set, members) at `scale`
    with at most about `triangles` triangles, converted once and kept on disk (other scales
    are scaled copies, cached); with `centered`, its middle rather than its base at the
    origin (as task objects are). Without `cut`, for a model CoACD crashed on, its
    collision shapes are one hull per connected piece."""
    if not 0.05 <= scale <= 20 or not math.isfinite(scale):
        raise ValueError("Scale a model by 0.05 to 20.")
    if not MIN_MODEL_TRIANGLES <= triangles <= MAX_MODEL_TRIANGLES:
        raise ValueError(
            f"Keep {MIN_MODEL_TRIANGLES:,} to {MAX_MODEL_TRIANGLES:,} triangles of a model."
        )
    manifest = manifest_of(asset_id)
    found = cached(asset_id, scale, centered=centered, triangles=triangles, member=member)
    if found is not None:
        return found
    whole, light = cache_files(asset_id, scale, centered, triangles, member)
    parts, notes = load(asset_id, manifest, triangles, member)
    path = light if any(note.startswith("simplified") for note in notes) else whole
    cache = path.parent
    if centered:
        height = max(float(p.vertices[:, 2].max()) for p in parts)
        for part in parts:
            part.vertices = part.vertices - [0.0, 0.0, height / 2]
    blobs = cache / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    source = manifest.get("source") or asset_id
    license = manifest.get("license") or "unknown"
    images = {}

    def texture(image, kind, alpha=False, name=None):
        key = (name or id(image), kind)
        if key not in images:
            fitted = fit(image.convert("RGBA" if alpha else "RGB"), TEXTURE_SIDE)
            data, media = (png(fitted), "image/png") if alpha else (jpeg(fitted), "image/jpeg")
            images[key] = store_blob(
                blobs,
                data,
                media,
                width=fitted.size[0],
                height=fitted.size[1],
                source=source[:200],
                license=license[:64],
            )
        return images[key]

    surfaces, points, faces, offset = [], [], [], 0
    # A lightened tree's leaves and twigs draw but do not collide: its trunk does.
    colliding = [part for part in parts if not part.material.get("foliage")] or parts
    for part in parts:
        vertices = part.vertices * scale
        m = part.material
        color = (
            texture(m["color"], "color", alpha=m["cutout"], name=m["name"])
            if m["color"] is not None
            else None
        )
        orm = None
        if m["mr"] is not None or m["occlusion"] is not None:
            key = (m["name"] or id(m["mr"]), "orm")
            if key not in images:
                image = orm_image(m)
                images[key] = store_blob(
                    blobs,
                    jpeg(image),
                    "image/jpeg",
                    width=image.size[0],
                    height=image.size[1],
                    source=source[:200],
                    license=license[:64],
                )
            orm = images[key]
        factor = m["factor"]
        # glTF's factors are linear; MuJoCo hands a material's color to Filament as sRGB.
        tint = (
            *(round(linear_to_srgb(c), 4) for c in factor[:3]),
            round(float(min(max(factor[3], 0), 1)), 4),
        )
        textured = m["mr"] is not None
        metallic = m["metallic"] if m["metallic"] is not None else (1.0 if textured else 0.0)
        roughness = m["roughness"] if m["roughness"] is not None else (1.0 if textured else 0.7)
        corners = part.faces
        for start in range(0, len(corners), MAX_SURFACE_TRIANGLES):
            batch = corners[start : start + MAX_SURFACE_TRIANGLES]
            data = surface_obj(
                vertices[batch],
                part.normals[batch],
                None if part.uv is None or color is None and orm is None else part.uv[batch],
            )
            surfaces.append(
                MeshAppearance(
                    mesh=store_blob(blobs, data, "model/obj"),
                    triangles=len(batch),
                    texture=color,
                    tint=tint,
                    metallic=float(min(max(metallic, 0), 1)),
                    roughness=float(min(max(roughness, 0), 1)),
                    orm=orm if part.uv is not None else None,
                    color_space="srgb",
                    cutout=bool(m["cutout"] and color is not None),
                )
            )
        points.append(vertices)
        if any(part is solid for solid in colliding):
            faces.append(part.faces + offset)
        offset += len(vertices)
    if len(surfaces) > MAX_SURFACES:
        raise ValueError(
            f"{asset_id!r} has {len(surfaces)} material surfaces; a model may have "
            f"{MAX_SURFACES}. Choose another model."
        )
    points, faces = np.vstack(points), np.vstack(faces)
    meshes = kept_shapes(asset_id, scale, centered, member)
    if meshes is None:
        hulls = collision_hulls(points, faces, time.monotonic() + deadline_seconds, cut=cut)
        meshes = [hull_mesh(thin(*hull)[0]) for hull in hulls]
        if not cut:
            notes.append("collision shapes are one hull per piece: cutting them crashed")
    geometry = validate_geometry(
        MeshGeometry(
            visual=proxy_mesh(meshes),
            colliders=tuple(
                TriangleMesh(vertices=m.vertices.tolist(), faces=m.faces.tolist()) for m in meshes
            ),
            surfaces=tuple(surfaces),
        )
    )
    size = tuple(float(v) for v in points.max(axis=0) - points.min(axis=0))
    name = (manifest.get("name") or asset_id) + (f" ({member})" if member else "")
    result = Converted(
        geometry=geometry,
        size=size,
        volume=float(sum(m.volume for m in meshes)),
        name=name,
        matter=matter_of(name, *(manifest.get("tags") or ())).name,
        credit=(manifest.get("credit") or f"{name} ({license})")[:300],
        license=license,
        notes=tuple(notes),
    )
    keep(path, result)
    return result


def keep(path, result: Converted):
    path.write_text(
        json.dumps(
            {
                "geometry": result.geometry.model_dump(mode="json"),
                **{
                    field.name: getattr(result, field.name)
                    for field in dataclasses.fields(result)
                    if field.name != "geometry"
                },
            }
        )
    )


def ready_models() -> set[str]:
    """The downloaded models with a conversion kept: placing one takes seconds, where a
    new one takes a download and a minute or more of collision shapes."""
    root = polyhaven.cache_root() / "models"
    if not root.is_dir():
        return set()
    return {
        folder.name
        for folder in root.iterdir()
        if (folder / "workshop-world").is_dir()
        and any((folder / "workshop-world").glob(f"v{VERSION}-*.json"))
    }


def cache_files(asset_id, scale, centered, triangles, member=None):
    """Where a conversion is kept: whole (it fits any request it is within) and lightened
    to `triangles`."""
    cache = folder(asset_id) / "workshop-world"
    stem = f"v{VERSION}-{scale:.4f}{'-centered' if centered else ''}"
    if member:
        stem += f"-{short_name(asset_id, member)}"
    return cache / f"{stem}.json", cache / f"{stem}-{triangles}.json"


def cached(asset_id, scale=1.0, *, centered=False, triangles=MODEL_TRIANGLES, member=None):
    """The kept conversion that answers this request, or None. One kept at another scale
    answers it scaled about its origin, and is kept at this scale too: converting again would
    differ only in CoACD's cut, which is a share of the model's size anyway."""
    path, found = kept(asset_id, scale, centered, triangles, member)
    if found is not None:
        return found
    for other in kept_scales(asset_id, scale, centered, member):
        path, found = kept(asset_id, other, centered, triangles, member)
        if found is None:
            continue
        try:
            found = rescaled(found, scale / other, path.parent / "blobs")
        except ValueError:  # Too large to place, or too small to stay a solid.
            return None
        # Kept as its source was: whole (for any request it is within) or lightened.
        whole, light = cache_files(asset_id, scale, centered, triangles, member)
        lightened = path == cache_files(asset_id, other, centered, triangles, member)[1]
        keep(light if lightened else whole, found)
        return found
    return None


def kept(asset_id, scale, centered, triangles, member):
    """The conversion kept at `scale` that answers a request for `triangles`, and its file;
    (None, None) when there is none."""
    whole, light = cache_files(asset_id, scale, centered, triangles, member)
    for path in (whole, light):
        if not path.is_file():
            continue
        stored = json.loads(path.read_text())
        geometry = MeshGeometry.model_validate(stored["geometry"])
        if path == light or sum(s.triangles for s in geometry.surfaces) <= triangles:
            return path, Converted(
                geometry=geometry,
                **{
                    k: (tuple(v) if isinstance(v, list) else v)
                    for k, v in stored.items()
                    if k != "geometry"
                },
            )
    return None, None


def kept_files(asset_id, scale, centered, member):
    """Every kept conversion of this model (or member, centered or not), at any scale and
    triangles, as (scale, file): nearest scale first, then the most detailed (whole, or
    lightened least)."""
    whole, _ = cache_files(asset_id, scale, centered, MODEL_TRIANGLES, member)
    if not whole.parent.is_dir():
        return []
    tail = re.escape(whole.name[len(f"v{VERSION}-{scale:.4f}") : -len(".json")])
    pattern = re.compile(rf"v{VERSION}-(\d+\.\d{{4}}){tail}(-\d+)?\.json")
    found = [
        (float(match.group(1)), -int(match.group(2)[1:]) if match.group(2) else -math.inf, path)
        for path in whole.parent.glob("*.json")
        if (match := pattern.fullmatch(path.name))
    ]
    found.sort(key=lambda item: (abs(math.log(item[0] / scale)), item[1]))
    return [(other, path) for other, _, path in found]


def kept_scales(asset_id, scale, centered, member):
    """The other scales this model is kept at, nearest first."""
    here = float(f"{scale:.4f}")
    kept = kept_files(asset_id, scale, centered, member)
    return list(dict.fromkeys(other for other, _ in kept if other != here))


def kept_shapes(asset_id, scale, centered, member):
    """The collision shapes of a kept conversion of this model at `scale`, or None. They
    follow its solid parts, not how many triangles its surfaces keep, so another triangles=
    needs no new cut."""
    for other, path in kept_files(asset_id, scale, centered, member):
        colliders = json.loads(path.read_text())["geometry"]["colliders"]
        factor = scale / other
        return [hull_mesh(np.asarray(shape["vertices"], float) * factor) for shape in colliders]
    return None


def rescaled(found: Converted, factor: float, blobs) -> Converted:
    """`found` grown by `factor` about its origin (its base, or its middle when centered):
    the same images, its surfaces' and collision shapes' vertices scaled."""

    def grown(mesh):
        # Hulled again: scaled down, points a hair apart merge and leave a shape open.
        return triangle_mesh(hull_mesh(np.asarray(mesh.vertices, float) * factor))

    surfaces = tuple(
        surface.model_copy(
            update={
                "mesh": store_blob(
                    blobs,
                    scaled_obj((blobs / f"{surface.mesh.sha256}.obj").read_bytes(), factor),
                    "model/obj",
                )
            }
        )
        for surface in found.geometry.surfaces
    )
    geometry = found.geometry.model_copy(
        update={
            "visual": grown(found.geometry.visual),
            "colliders": tuple(grown(mesh) for mesh in found.geometry.colliders),
            "surfaces": surfaces,
        }
    )
    return dataclasses.replace(
        found,
        geometry=validate_geometry(geometry),
        size=tuple(v * factor for v in found.size),
        volume=found.volume * factor**3,
    )


def scaled_obj(data: bytes, factor: float) -> bytes:
    """An OBJ that surface_obj wrote, its positions scaled by `factor` (normals keep)."""
    lines = data.decode().splitlines()
    for index, line in enumerate(lines):
        if line.startswith("v "):
            x, y, z = (float(value) * factor for value in line.split()[1:])
            lines[index] = f"v {x:.5f} {y:.5f} {z:.5f}"
    return ("\n".join(lines) + "\n").encode()


def collision_hulls(points, faces, deadline, cut=True):
    """Convex shapes for the model's triangles: CoACD pieces merged where they barely
    change the shape, the smallest folded into one hull past MAX_HULLS. Without `cut`, one
    hull per connected piece of the mesh."""
    if cut:
        # Concavities a hand's width deep matter on a world's props (a bowl's hollow, a
        # shelf's gaps), so pieces from SMALLEST up are cut, to about 2% of the model's size.
        size = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        threshold = min(0.03, max(0.004, 0.02 * size))
        hulls = part_hulls(
            points, faces, threshold=threshold, seed=0, deadline=deadline, smallest=SMALLEST
        )
        hulls = merge_hulls(hulls, deadline=deadline)
    else:
        import trimesh

        pieces = trimesh.Trimesh(points, faces, process=False).split(only_watertight=False)
        hulls = [hull for piece in pieces if (hull := hull_of(piece.vertices)) is not None]
    if not hulls:
        whole = hull_of(points)
        if whole is None:
            raise ValueError("The model spans no volume to collide with.")
        return [whole]
    if len(hulls) > MAX_HULLS:
        hulls = sorted(hulls, key=lambda hull: hull[1], reverse=True)
        kept = MAX_HULLS - LEFTOVER_GROUPS
        hulls = hulls[:kept] + neighbours(hulls[kept:], LEFTOVER_GROUPS)
    return hulls


def neighbours(pieces, groups):
    """`pieces` (hull points first) hulled in at most `groups` groups of pieces near one
    another (k-means on their middles), so each hull stays where its pieces are."""
    middles = np.array([piece[0].mean(axis=0) for piece in pieces])
    # Farthest-point seeds, then a few rounds of assigning each piece its nearest seed.
    seeds = [middles[0]]
    for _ in range(min(groups, len(pieces)) - 1):
        gaps = np.min([np.linalg.norm(middles - s, axis=1) for s in seeds], axis=0)
        seeds.append(middles[int(np.argmax(gaps))])
    seeds = np.array(seeds)
    for _ in range(10):
        nearest = np.argmin(np.linalg.norm(middles[:, None] - seeds[None], axis=2), axis=1)
        seeds = np.array(
            [
                middles[nearest == g].mean(axis=0) if np.any(nearest == g) else seeds[g]
                for g in range(len(seeds))
            ]
        )
    found = []
    for group in range(len(seeds)):
        members = [pieces[i][0] for i in np.flatnonzero(nearest == group)]
        if members:
            hull = hull_of(np.vstack(members))
            if hull is not None:
                found.append(hull)
    return found


def publish(geometry: MeshGeometry, asset_id: str, store) -> None:
    """Copy a converted model's surface files into a project's asset store."""
    from ..assets import AssetStore

    cache = AssetStore(folder(asset_id) / "workshop-world" / "blobs")
    for surface in geometry.surfaces:
        for ref in (surface.mesh, surface.texture, surface.orm):
            if ref is not None:
                store.ingest(cache.path(ref), ref)
