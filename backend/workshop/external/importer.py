"""Subprocess import adapter: sandboxed Blender → collision shapes → portable assets.

The sandbox only describes the scene (`import/scene.json`, `import/geometry.npz`,
images and swatches). Everything here re-checks those values, builds MuJoCo
collision shapes, splits the scene into a few multi-material static entities and
writes the same asset and blobs as a generated environment.
"""

import hashlib
import io
import json
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import numpy as np

from ..meshes import validate_geometry
from ..projects import MAX_PROJECT_BYTES, MAX_TEXELS, ProjectDocument
from ..scene import (
    MAX_ENVIRONMENT_PARTS,
    MAX_ENVIRONMENT_PROPS,
    AuthoredFaces,
    EntityDefinition,
    EnvironmentSource,
    MeshAppearance,
    MeshGeometry,
    SceneDefinition,
    TriangleMesh,
    drop_scene,
)
from ..training.files import write_bytes, write_json
from .colliders import (
    fit_budget,
    hull_mesh,
    hull_of,
    merge_hulls,
    part_hulls,
    pick_spawns,
    spawn_candidates,
    thin,
)
from .ground import build_ground, find_grounds, spacing_for
from .models import EnvironmentAsset, EnvironmentVariant, ImportEnvironment, LayoutReport
from .providers import BlenderProvider
from .validation import clearance_check
from .worker import (
    MAX_BLOB_BYTES,
    baked_surface,
    digest,
    library_license,
    library_surface,
    render_bytes,
    run_blender,
    safe_file,
    store_blob,
)

MAX_PARTS = MAX_ENVIRONMENT_PARTS
MAX_PART_HULLS = 128
# Hulls are packed MAX_PART_HULLS to a part and capped so a scene stays quick to load;
# the parts beyond them are for regions whose triangles or materials alone fill one.
HULL_BUDGET = 36 * MAX_PART_HULLS
MAX_PART_TRIANGLES = 262144
MAX_SURFACE_TRIANGLES = 65536
MAX_SURFACES = 32  # Render surfaces a part may carry (scene.MeshGeometry.surfaces).
# Separate pieces of sculpted ground a scene may have, each its own heightfield.
MAX_GROUNDS = 8
# Movable objects (workshop_mass) a scene may hold, how heavy one may be in kilograms, and
# the convex shapes one keeps before it collides as its hull.
MAX_BODIES = MAX_ENVIRONMENT_PROPS
MAX_MASS = 1000.0
MAX_BODY_HULLS = 32
MAX_IMAGE_SIDE = 1024
MAX_COORDINATE = 1000.0
UNPAINTED = (0.55, 0.6, 0.65)
IMAGE_FILE = re.compile(r"image-[0-9]{3}\.(png|jpg)")
ATLAS_FILE = re.compile(r"lightmap-[0-9]{3}\.png")
ASSET_NAME = re.compile(r"[A-Za-z0-9_]{1,80}")
SWATCH_FILE = re.compile(r"bake-[0-9a-f]{16}\.png")
SOURCE_LICENSE = "As licensed by the imported file"
# Time for CoACD on concave solids; afterwards they fall back to their hull. Drafts
# are for looking at, so they get hulls almost at once.
DECOMPOSITION_SECONDS = 300
DRAFT_DECOMPOSITION_SECONDS = 15
# Time for merging neighbouring shapes afterwards.
MERGE_SECONDS = 60
DRAFT_MERGE_SECONDS = 10


def load_export(directory, request, source_sha256):
    """The sandbox's description, checked for shape, range and provenance.

    `source_sha256` is the imported file's or the authoring code's hash.
    """
    scene = json.loads(safe_file(directory, "scene.json", 32 * 1024 * 1024).read_text())
    if scene.get("source_sha256") != source_sha256:
        raise ValueError("Blender read a different source than the job's.")
    materials, instances = scene["materials"], scene["instances"]
    if not isinstance(materials, list) or len(materials) > 256:
        raise ValueError("The import describes too many materials.")
    if not isinstance(instances, list) or not 1 <= len(instances) <= 200_000:
        raise ValueError("The import describes no or too many objects.")
    with np.load(safe_file(directory, "geometry.npz", 1024**3), allow_pickle=False) as arrays:
        geometry = {key: arrays[key] for key in arrays.files}
    expected = {"positions", "normals", "uvs", "materials", "instances"}
    if request.look == "baked":
        expected |= {"lightmap", "atlas"}
    if set(geometry) != expected:
        raise ValueError("Unexpected arrays in the Blender import.")
    count = len(geometry["materials"])
    shapes = {
        "positions": (count, 3, 3),
        "normals": (count, 3, 3),
        "uvs": (count, 3, 2),
        "materials": (count,),
        "instances": (count,),
        "lightmap": (count, 3, 2),
        "atlas": (count,),
    }
    if not 1 <= count <= 3_000_000 or any(
        geometry[key].shape != shape for key, shape in shapes.items() if key in geometry
    ):
        raise ValueError("Imported geometry arrays have inconsistent shapes.")
    positions = geometry["positions"].astype(np.float64)
    if not np.isfinite(positions).all() or np.abs(positions).max() > MAX_COORDINATE:
        raise ValueError(f"Imported geometry must lie within {MAX_COORDINATE:.0f} m.")
    if not np.isfinite(geometry["normals"]).all():
        raise ValueError("Imported normals must be finite.")
    if (geometry["materials"].min() < -1 or geometry["materials"].max() >= len(materials)) or (
        geometry["instances"].min() < 0 or geometry["instances"].max() >= len(instances)
    ):
        raise ValueError("Imported triangles reference unknown materials or objects.")
    if request.look == "baked":
        atlases = (scene.get("bake") or {}).get("atlases")
        if not isinstance(atlases, list) or not 1 <= len(atlases) <= 2:
            raise ValueError("The lighting bake did not describe its atlases.")
        baked = geometry["atlas"] >= 0
        if (
            geometry["atlas"].min() < -1
            or geometry["atlas"].max() >= len(atlases)
            or not np.isfinite(geometry["lightmap"][baked]).all()
            or np.abs(geometry["lightmap"][baked] - 0.5).max(initial=0) > 0.51
        ):
            raise ValueError("Baked lightmap coordinates are out of range.")
    geometry["positions"] = positions
    return scene, geometry


def fill_dark_texels(pixels):
    """Black texels, the gaps between islands and the floor under objects where no light
    arrives, take the nearest lit texel's colour: the renderer's bilinear and mipmap
    filtering would otherwise blend their darkness into the visible surface beside them."""
    from scipy import ndimage

    dark = pixels.max(axis=2) < 3
    if not dark.any():
        return pixels
    _, (rows, columns) = ndimage.distance_transform_edt(dark, return_indices=True)
    return pixels[rows, columns]


def atlas_textures(directory, label, scene, blobs):
    """The baked lightmaps, checked, re-encoded and stored as textures."""
    from PIL import Image

    textures = []
    for atlas in scene["bake"]["atlases"]:
        name, size = str(atlas.get("file")), atlas.get("size")
        if not ATLAS_FILE.fullmatch(name) or size not in (64, 128, 256, 512, 1024, 2048):
            raise ValueError("Unexpected lightmap in the Blender import.")
        with Image.open(safe_file(directory, name, 64 * 1024 * 1024)) as image:
            if image.format != "PNG" or image.size != (size, size):
                raise ValueError("Lightmaps must be square PNGs of their recorded size.")
            color = image.convert("RGB")
            if color.getbbox() is None:
                raise ValueError(
                    f"Lightmap {name} is entirely black: the lighting bake wrote no light "
                    "into it, so the scene would render black in the editor."
                )
            buffer = io.BytesIO()
            Image.fromarray(fill_dark_texels(np.asarray(color))).save(
                buffer, format="PNG", compress_level=6
            )
        textures.append(
            store_blob(
                blobs,
                buffer.getvalue(),
                "image/png",
                width=size,
                height=size,
                source=f"bake/{label}#{name.removesuffix('.png')}"[:200],
                license="Baked from the scene's own lighting",
            )
        )
    return textures


def finish(entry):
    """MuJoCo's highlight strength and tightness from Blender's metallic/roughness."""
    metallic = float(np.clip(entry.get("metallic", 0), 0, 1))
    roughness = float(np.clip(entry.get("roughness", 0.5), 0, 1))
    specular = 0.06 + 0.5 * metallic + 0.1 * (1 - roughness) * (1 - metallic)
    return round(specular, 3), round(0.05 + 0.75 * (1 - roughness), 3)


def channel_values(values, default):
    values = [float(v) for v in (values if isinstance(values, list) else default)][:3]
    if len(values) != 3 or not all(np.isfinite(values)):
        raise ValueError("Imported colors need three finite channels.")
    # Rounded so float noise from color conversions never changes a scene's hash.
    return [round(float(np.clip(v, 0, 1)), 6) for v in values]


def hex_of(rgb):
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def shrink_texture(data, side, media_type):
    """An encoded texture downscaled so neither side exceeds `side`, with its size."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if max(image.size) <= side:
            return data, image.size
        image = image.convert("RGB")
        scale = side / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
        buffer = io.BytesIO()
        if media_type == "image/png":
            image.save(buffer, format="PNG", optimize=True)
        else:
            image.save(buffer, format="JPEG", quality=90, optimize=True)
        return buffer.getvalue(), image.size


def image_texture(directory, name, side):
    """Decode a copied image within limits, downscale, and re-encode it."""
    from PIL import Image

    if not IMAGE_FILE.fullmatch(name):
        raise ValueError("Unexpected image file in the Blender import.")
    Image.MAX_IMAGE_PIXELS = 8192 * 8192
    with Image.open(safe_file(directory, name, 64 * 1024 * 1024)) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Imported images must be PNG or JPEG.")
        image = image.convert("RGB")
        scale = min(1.0, side / max(image.size))
        if scale < 1:
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        jpeg = name.endswith(".jpg")
        image.save(buffer, format="JPEG" if jpeg else "PNG", quality=90, optimize=True)
        mean = np.asarray(image, dtype=np.float64).reshape(-1, 3).mean(axis=0) / 255
    return buffer.getvalue(), image.size, "image/jpeg" if jpeg else "image/png", mean


def material_looks(directory, label, materials, blobs, *, reserved=0, needed=None):
    """One look per material: texture, tint, finish, UV mapping and entity color.

    Only materials in `needed` (default: all) get their texture stored; under baked
    lighting the lightmap already shows the others. Returns the looks and the library
    materials the scene uses, for attribution.
    """
    needed = set(range(len(materials))) if needed is None else needed
    wanted = [m for i, m in enumerate(materials) if i in needed]
    images = {m.get("image") for m in wanted if m.get("kind") == "image"}
    swatches = sum(1 for m in wanted if m.get("kind") == "swatch")
    library = {
        material.id: max(material.width, material.height)
        for material in (library_surface(m)[0] for m in wanted if m.get("kind") == "library")
    }
    # Fit every texture into the scene's texel budget by downscaling, the largest kind
    # first: the images a scene brings, then the library's photo textures, then the
    # swatches baked from procedural materials.
    sizes = {"image": MAX_IMAGE_SIDE, "library": 2048, "swatch": 512}
    floors = {"image": 64, "library": 256, "swatch": 128}

    def texels():
        return (
            reserved
            + len(images) * sizes["image"] ** 2
            + sum(min(size, sizes["library"]) ** 2 for size in library.values())
            + swatches * sizes["swatch"] ** 2
        )

    while texels() > MAX_TEXELS:
        kind = max(sizes, key=lambda k: (sizes[k] > floors[k], sizes[k]))
        if sizes[kind] <= floors[kind]:
            break
        sizes[kind] //= 2
    if texels() > MAX_TEXELS:
        raise ValueError(
            "The scene's textures exceed the 8 million texels a scene can hold even at "
            "their smallest; use fewer library or procedural materials."
        )
    side = sizes["image"]
    looks, decoded, libraries = [], {}, set()
    for index, entry in enumerate(materials):
        specular, shininess = finish(entry)
        alpha = float(np.clip(entry.get("alpha", 1.0), 0.05, 1.0))
        color = channel_values(entry.get("color"), UNPAINTED)
        look = {
            "texture": None,
            "tint": (*color, alpha),
            "specular": specular,
            "shininess": shininess,
            "emission": float(np.clip(entry.get("emission", 0), 0, 1)),
            "uv": None,
            "scale": 1.0,
            "color": hex_of(color),
        }
        kind = entry.get("kind")
        if kind == "library":
            material, scale, tint, data, mean = library_surface(entry)
            libraries.add(material.id)
            look.update(color=mean, tint=(*tint, alpha))
            if index in needed:
                data, (width, height) = shrink_texture(data, sizes["library"], "image/jpeg")
                look.update(
                    texture=store_blob(
                        blobs,
                        data,
                        "image/jpeg",
                        width=width,
                        height=height,
                        source=f"polyhaven/{material.id}@{material.sha256[:12]}",
                        license=library_license(),
                    ),
                    uv="box",
                    scale=scale,
                )
        elif kind == "image":
            name = str(entry.get("image"))
            if not IMAGE_FILE.fullmatch(name):
                raise ValueError("Unexpected image file in the Blender export.")
            tint = channel_values(entry.get("tint"), (1, 1, 1))
            look["tint"] = (*tint, alpha)
            if index in needed:
                if name not in decoded:
                    decoded[name] = image_texture(directory, name, side)
                data, (width, height), media_type, mean = decoded[name]
                look.update(
                    texture=store_blob(
                        blobs,
                        data,
                        media_type,
                        width=width,
                        height=height,
                        source=f"{label}#{entry.get('name', '')}"[:200],
                        license=SOURCE_LICENSE,
                    ),
                    uv="own",
                    color=hex_of(mean * np.array(tint)),
                )
        elif kind == "swatch":
            if not SWATCH_FILE.fullmatch(str(entry.get("swatch"))):
                raise ValueError("Unexpected swatch file in the Blender export.")
            scale, _, data, size, mean = baked_surface(
                directory, {"file": entry["swatch"], "scale": entry.get("scale", 1.0)}
            )
            data, (size, _) = shrink_texture(data, sizes["swatch"], "image/png")
            look.update(
                texture=store_blob(
                    blobs,
                    data,
                    "image/png",
                    width=size,
                    height=size,
                    source=f"bake/{hashlib.sha256(data).hexdigest()[:12]}",
                    license="Baked from the scene's material",
                ),
                tint=(1.0, 1.0, 1.0, alpha),
                uv="box",
                scale=scale,
                color=mean,
            )
        elif kind != "color":
            raise ValueError("Unknown material kind in the Blender export.")
        looks.append(look)
    unpainted = finish({})
    looks.append(
        {
            "texture": None,
            "tint": (*UNPAINTED, 1.0),
            "specular": unpainted[0],
            "shininess": unpainted[1],
            "emission": 0.0,
            "uv": None,
            "scale": 1.0,
            "color": hex_of(UNPAINTED),
        }
    )
    return looks, libraries  # Index -1 (no material) is the last look.


def box_uvs(positions, scale):
    """World-aligned box projection, as generated environments use for swatches."""
    normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    axis = np.abs(normals).argmax(axis=1)[:, None]
    sign = np.where(normals[np.arange(len(normals)), axis[:, 0]] < 0, -1.0, 1.0)[:, None]
    x, y, z = positions[..., 0], positions[..., 1], positions[..., 2]
    u = np.where(axis == 0, y * sign, np.where(axis == 1, -x * sign, x * sign))
    v = np.where(axis == 2, y, z)
    return np.stack([u, v], axis=-1) / scale


def surface_obj(positions, normals, uvs):
    """Indexed OBJ with per-corner normals and, when textured, UVs."""
    corners = positions.reshape(-1, 3)
    columns = [corners, normals.reshape(-1, 3)]
    if uvs is not None:
        columns.append(uvs.reshape(-1, 2))
    rows = np.round(np.column_stack(columns), 5)
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1) + 1
    lines = [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in unique[:, 0:3]]
    lines += [f"vn {a:.4f} {b:.4f} {c:.4f}" for a, b, c in unique[:, 3:6]]
    if uvs is not None:
        lines += [f"vt {a:.5f} {b:.5f}" for a, b in unique[:, 6:8]]
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in inverse.reshape(-1, 3)]
    else:
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in inverse.reshape(-1, 3)]
    # MuJoCo needs four vertices per mesh; a lone triangle gets unused companions.
    x, y, z = unique[0, :3]
    lines += [f"v {x + 1e-5 * k:.5f} {y:.5f} {z:.5f}" for k in range(1, 5 - len(unique))]
    return ("\n".join(lines) + "\n").encode()


def build_hulls(scene, geometry, request, deadline, merge_seconds=MERGE_SECONDS, moving=()):
    """Collision shapes for every static object that collides (all but the objects in
    `moving`): ground as heightfields (ground.py), everything else convex shapes merged
    within objects and across slabs. The biggest objects are decomposed first, so the
    time budget goes to what a robot can bump into rather than to clutter. Returns the
    hulls, how many objects collide, how many were simplified to fit the budget, and the
    grounds as (Ground, triangle rows)."""
    order = np.argsort(geometry["instances"], kind="stable")
    starts = np.searchsorted(geometry["instances"][order], np.arange(len(scene["instances"]) + 1))
    pieces = []
    for index, instance in enumerate(scene["instances"]):
        if instance.get("collision") is False or index in moving:
            continue
        rows = order[starts[index] : starts[index + 1]]
        if not len(rows):
            continue
        corners = geometry["positions"][rows].reshape(-1, 3)
        pieces.append((float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))), index))
    hulls, owners, grounds = [], [], []
    for _, index in sorted(pieces, key=lambda piece: -piece[0]):
        rows = order[starts[index] : starts[index + 1]]
        triangles = geometry["positions"][rows]
        found, rest = find_grounds(triangles, scene["instances"][index].get("ground"))
        grounds += [rows[part] for part in found]
        if not len(rest):
            continue
        corners = triangles[rest].reshape(-1, 3)
        found = part_hulls(
            corners,
            np.arange(len(corners)).reshape(-1, 3),
            threshold=request.collision_threshold,
            seed=index,
            deadline=deadline,
        )
        hulls += found
        owners += [index] * len(found)
    if not hulls and not grounds:
        raise ValueError(
            "Nothing in the scene can collide; untag `workshop_collision` on floors and walls."
        )
    if len(grounds) > MAX_GROUNDS:
        raise ValueError(
            f"The scene has {len(grounds)} separate pieces of sculpted ground; join them into "
            f"at most {MAX_GROUNDS} objects."
        )
    merged = (
        merge_hulls(hulls, owners=owners, deadline=time.monotonic() + merge_seconds)
        if hulls
        else []
    )
    fitted, simplified = fit_budget(merged, {i: d for d, i in pieces}, HULL_BUDGET)
    spacing = spacing_for(
        [
            np.prod(np.ptp(geometry["positions"][rows].reshape(-1, 3)[:, :2], axis=0))
            for rows in grounds
        ]
    )
    built = [(build_ground(geometry["positions"][rows], spacing), rows) for rows in grounds]
    return [(points, volume) for points, volume, _ in fitted], len(pieces), len(simplified), built


def movable_bodies(scene):
    """Objects tagged with workshop_mass, checked and grouped into the bodies they belong
    to: {name: (kilograms, the tagged object's world matrix, [instance indices])}."""
    bodies = {}
    for index, instance in enumerate(scene["instances"]):
        mass, name = instance.get("mass"), instance.get("body")
        if mass is None:
            continue
        try:
            frame = np.asarray(instance.get("frame"), dtype=np.float64)
        except (TypeError, ValueError):
            frame = np.empty(0)
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 240
            or not isinstance(mass, (int, float))
            or not 0 < mass <= MAX_MASS
            or frame.shape != (4, 4)
            or not np.isfinite(frame).all()
            or np.abs(frame[:3, 3]).max() > MAX_COORDINATE
        ):
            raise ValueError(
                f"A movable object needs workshop_mass between 0 and {MAX_MASS:.0f} kg and a "
                "place within the scene."
            )
        bodies.setdefault(name, (float(mass), frame, []))[2].append(index)
    if len(bodies) > MAX_BODIES:
        raise ValueError(
            f"The scene tags {len(bodies)} movable objects with workshop_mass; at most "
            f"{MAX_BODIES} may move, so leave the rest static."
        )
    return bodies


def body_rotation(frame):
    """The rotation nearest a tagged object's world matrix, without its scale or shear,
    as a wxyz quaternion and a matrix."""
    from scipy.spatial.transform import Rotation

    u, _, vt = np.linalg.svd(frame[:3, :3])
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1  # A mirrored object still turns as a proper rotation.
    quaternion = Rotation.from_matrix(u @ vt).as_quat(scalar_first=True)
    quaternion = np.round(quaternion * np.sign(quaternion[0] or 1), 6)
    return quaternion, Rotation.from_quat(quaternion, scalar_first=True).as_matrix()


def build_bodies(scene, geometry, request, bodies, deadline, merge_seconds=MERGE_SECONDS):
    """Each movable object's triangles and convex shapes in a frame of its own: turned as
    its tagged object is and centred on its bounds there. Parts tagged
    workshop_collision = False ride along without colliding."""
    built = []
    for name, (mass, frame, members) in bodies.items():
        rows = np.flatnonzero(np.isin(geometry["instances"], members))
        if not len(rows):
            continue
        quaternion, rotation = body_rotation(frame)
        corners = (geometry["positions"][rows] - frame[:3, 3]) @ rotation
        low, high = corners.reshape(-1, 3).min(axis=0), corners.reshape(-1, 3).max(axis=0)
        position = np.round(frame[:3, 3] + rotation @ ((low + high) / 2), 6)
        local = (geometry["positions"][rows] - position) @ rotation
        solid = np.array(
            [scene["instances"][i].get("collision") is not False for i in members], dtype=bool
        )
        colliding = solid[np.searchsorted(members, geometry["instances"][rows])]
        points = local[colliding].reshape(-1, 3)
        hulls = (
            part_hulls(
                points,
                np.arange(len(points)).reshape(-1, 3),
                threshold=request.collision_threshold,
                seed=members[0],
                deadline=deadline,
            )
            if len(points)
            else []
        )
        merged = merge_hulls(hulls, deadline=time.monotonic() + merge_seconds) if hulls else []
        if not merged or len(merged) > MAX_BODY_HULLS:
            # Too fine for its own shapes (or every part under 4 cm): its hull.
            whole = hull_of(points) if len(points) else None
            if whole is None:
                raise ValueError(
                    f"{name} is tagged workshop_mass but has nothing solid to collide with; "
                    "untag workshop_collision = False on its parts or leave it static."
                )
            merged = [(*thin(*whole), 0)]
        built.append(
            {
                "name": name.split("@")[0][:60],
                "mass": round(mass, 6),
                "rows": rows,
                "position": position,
                "quaternion": quaternion,
                "rotation": rotation,
                "size": np.maximum(high - low, 0.01),
                "hulls": [hull for hull, _, _ in merged],
            }
        )
    return built


def balanced_percentiles(centroids, objects, percents):
    """Per-axis percentiles of triangle centroids in which every object weighs the
    same, so one finely modelled object does not pull them onto itself."""
    weights = 1.0 / np.bincount(objects)[objects]
    result = np.empty((len(percents), centroids.shape[1]))
    for axis in range(centroids.shape[1]):
        order = np.argsort(centroids[:, axis], kind="stable")
        share = np.cumsum(weights[order]) / weights.sum()
        picks = np.searchsorted(share, np.asarray(percents) / 100)
        result[:, axis] = centroids[order[np.minimum(picks, len(order) - 1)], axis]
    return result


def robust_bounds(centroids, objects):
    """Where most objects are, ignoring far-reaching ground planes and backdrops."""
    low, high = balanced_percentiles(centroids, objects, (1, 99))
    low, high = low - 0.5, high + 0.5
    return low, np.maximum(high, low + 0.1)


# Layout judgements from world-aligned bounds: a prop this far above what is under it
# floats; this far below the floor it is sunk; two props sharing this much of the
# smaller one's box overlap. Walls, floors, ceilings and trees are architecture.
FLOAT_GAP = 0.05
SINK_DEPTH = 0.05
OVERLAP_SHARE = 0.3
TOUCH = 0.03
MAX_FINDINGS = 12


def group_bounds(scene, geometry, ground_objects=()):
    """World bounds, triangle counts, rows and asset of each top-level object: a placed
    model with all its parts, or one scripted mesh; `ground` when it holds sculpted
    ground (one of `ground_objects`)."""
    owner = geometry["instances"]
    order = np.argsort(owner, kind="stable")
    starts = np.searchsorted(owner[order], np.arange(len(scene["instances"]) + 1))
    low_of = geometry["positions"].min(axis=1)
    high_of = geometry["positions"].max(axis=1)
    groups = {}
    for index, instance in enumerate(scene["instances"]):
        rows = order[starts[index] : starts[index + 1]]
        if not len(rows):
            continue
        key = str(instance.get("root") or instance.get("name") or index)[:120]
        asset = instance.get("asset")
        low, high = low_of[rows].min(axis=0), high_of[rows].max(axis=0)
        group = groups.get(key)
        if group is None:
            groups[key] = {
                "low": low,
                "high": high,
                "triangles": len(rows),
                "asset": str(asset)[:80] if asset else None,
                "rows": [rows],
                "ground": index in ground_objects,
            }
        else:
            group["low"] = np.minimum(group["low"], low)
            group["high"] = np.maximum(group["high"], high)
            group["triangles"] += len(rows)
            group["rows"].append(rows)
            group["ground"] |= index in ground_objects
    return groups


# Vertices this close above an object's lowest point are its base, where it meets what
# it stands on.
BASE = 0.03


def ground_under(grounds, x, y):
    """The highest ground at world points; NaN where there is none."""
    heights = np.full(np.shape(x), np.nan)
    for ground in grounds:
        z = ground.at(x, y)
        heights = np.where(np.isfinite(z) & ~(z <= heights), z, heights)
    return heights


def layout_report(scene, geometry, grounds=(), ground_objects=()):
    """Floating, sunk, overlapping and stray objects, counts and the heaviest assets.
    Objects over sculpted ground (`grounds`, from the objects `ground_objects`) are
    judged against its heights under their base rather than its bounding box."""
    groups = group_bounds(scene, geometry, ground_objects)
    names = list(groups)
    low = np.array([groups[n]["low"] for n in names]).reshape(-1, 3)
    high = np.array([groups[n]["high"] for n in names]).reshape(-1, 3)
    terrain = np.array([groups[n]["ground"] for n in names], dtype=bool)
    size = high - low
    area = size[:, 0] * size[:, 1]
    flat = (area >= 1.0) & (size[:, 2] <= 0.6) & ~terrain
    architecture = flat | terrain | (area >= 3.0) | (size[:, 2] >= 1.8) | (size.max(axis=1) >= 4.0)
    floor = int(np.argmax(np.where(flat, area, -1))) if flat.any() else None
    floor_z = float(high[floor, 2]) if floor is not None else None
    ground = (low[flat].min(axis=0)[:2], high[flat].max(axis=0)[:2]) if flat.any() else None
    floating, sunk, overlapping, outside = [], [], [], []
    props = np.flatnonzero(~architecture)

    def on_ground(i, beside=""):
        """Judge object i against the sculpted ground under its base; False when its
        base is not over ground. Floating when no part of the base reaches the ground,
        sunk when all of it lies deeper than a fifth of the object's height: rocks and
        posts are set into the ground a little, as they are outdoors."""
        if not grounds:
            return False
        corners = geometry["positions"][np.concatenate(groups[names[i]]["rows"])]
        corners = corners.reshape(-1, 3)
        base = corners[corners[:, 2] <= low[i, 2] + BASE]
        heights = ground_under(grounds, base[:, 0], base[:, 1])
        known = np.isfinite(heights)
        if not known.any():
            return False
        gaps = base[known, 2] - heights[known]
        if gaps.min() > FLOAT_GAP:
            floating.append(f"{names[i]} floats {gaps.min():.2f} m above the ground{beside}")
        elif gaps.max() < -max(SINK_DEPTH, 0.2 * size[i, 2]):
            sunk.append(f"{names[i]} is sunk {-gaps.max():.2f} m into the ground")
        return True

    # Trees, rocks and buildings standing on sculpted ground are judged by it too.
    if grounds:
        for i in np.flatnonzero(architecture & ~flat & ~terrain):
            on_ground(i)
    # Anything but floors and ground can hold something fixed to its side: walls hold
    # frames and lintels, pegboards hold tools, a bench's legs hold its rail.
    holders = np.flatnonzero(~flat & ~terrain)
    for i in props:
        # Whatever lies under at least half of the prop's footprint can support it.
        span = np.maximum(
            0, np.minimum(high[:, :2], high[i, :2]) - np.maximum(low[:, :2], low[i, :2])
        )
        under = (span[:, 0] * span[:, 1] >= 0.5 * max(area[i], 1e-4)) & (
            high[:, 2] <= low[i, 2] + TOUCH
        )
        under[i] = False
        under &= ~terrain  # Ground is judged by its heights below.
        # Things fixed to something (frames and lintels on walls, tools on a pegboard)
        # touch it from the side at their own height; they are held, not floating.
        others = holders[holders != i]
        reach = np.maximum(
            0,
            np.minimum(high[others, :2], high[i, :2] + TOUCH)
            - np.maximum(low[others, :2], low[i, :2] - TOUCH),
        )
        held = (
            (reach > 0).all(axis=1)
            & (low[others, 2] <= high[i, 2])
            & (high[others, 2] >= low[i, 2])
        ).any()
        # Lamps, fans and signs hang from a ceiling they touch from below or are set into.
        above = (
            flat
            & (low[:, 2] - TOUCH <= high[i, 2])
            & (high[i, 2] <= high[:, 2])
            & (low[:, 2] > low[i, 2])
        )
        above[i] = False
        hung = (above & (span[:, 0] * span[:, 1] > 0)).any()
        if held or hung:
            continue
        # Something almost fixed to a wall or shelf side is told how far off it is.
        beside = ""
        if len(others):
            apart = np.maximum(low[others, :2], low[i, :2]) - np.minimum(
                high[others, :2], high[i, :2]
            )
            level = (low[others, 2] <= high[i, 2]) & (high[others, 2] >= low[i, 2])
            distance = np.where(level, apart.max(axis=1), np.inf)
            nearest = int(np.argmin(distance))
            if TOUCH < distance[nearest] <= 0.25:
                beside = f", {distance[nearest]:.2f} m off {names[others[nearest]]}"
        if not under.any() and on_ground(i, beside):
            continue
        if under.any():
            support = int(np.argmax(np.where(under, high[:, 2], -np.inf)))
            gap, name = float(low[i, 2] - high[support, 2]), names[support]
        elif floor_z is not None:
            gap, name = float(low[i, 2] - floor_z), "the floor"
        else:
            continue
        if gap > FLOAT_GAP:
            floating.append(f"{names[i]} floats {gap:.2f} m above {name}{beside}")
        elif gap < -SINK_DEPTH and name == "the floor":
            sunk.append(f"{names[i]} is sunk {-gap:.2f} m into the floor")
        if ground is not None and not (
            (ground[0] <= (low[i, :2] + high[i, :2]) / 2).all()
            and ((low[i, :2] + high[i, :2]) / 2 <= ground[1]).all()
        ):
            outside.append(f"{names[i]} stands outside the floor")
    # Pairs of props whose boxes share much of the smaller one; flat things such as
    # rugs are left out, since anything standing on them would count.
    solid = props[size[props, 2] > TOUCH]
    if len(solid) > 1:
        a, b = np.triu_indices(len(solid), 1)
        a, b = solid[a], solid[b]
        inner = np.maximum(0, np.minimum(high[a], high[b]) - np.maximum(low[a], low[b]))
        shared = inner.prod(axis=1) / np.maximum(
            np.minimum(size[a].prod(axis=1), size[b].prod(axis=1)), 1e-9
        )
        for pair in np.argsort(-shared):
            if shared[pair] < OVERLAP_SHARE or len(overlapping) >= MAX_FINDINGS:
                break
            overlapping.append(
                f"{names[a[pair]]} and {names[b[pair]]} overlap ({shared[pair]:.0%} of the smaller)"
            )
    weights = {}
    for name in names:
        key = groups[name]["asset"] or name
        weights[key] = weights.get(key, 0) + groups[name]["triangles"]
    heavy = sorted(weights.items(), key=lambda item: -item[1])[:6]
    assets = [groups[n]["asset"] for n in names if groups[n]["asset"]]
    return LayoutReport(
        floor_z=None if floor_z is None else round(floor_z, 3),
        models=len(set(assets)),
        placements=len(assets),
        primitives=len(names) - len(assets),
        floating=tuple(floating[:MAX_FINDINGS]),
        sunk=tuple(sunk[:MAX_FINDINGS]),
        overlapping=tuple(overlapping),
        outside=tuple(outside[:MAX_FINDINGS]),
        heaviest=tuple(f"{name}: {number:,} triangles" for name, number in heavy),
    )


def partition(hull_points, centroids, keys=None):
    """Split hulls (and the triangles in their cells) into at most MAX_PARTS groups.

    Along its longest axis a group gives whole parts of MAX_PART_HULLS hulls to one side,
    so n hulls take about n / MAX_PART_HULLS parts instead of a power of two; a group
    whose triangles alone overfill a part, or would need more than MAX_SURFACES render
    surfaces (`keys` names each triangle's), is halved. When only a lone hull is left to
    such a crowd of triangles, the triangles are halved and both halves keep the hull."""
    hull_centers = np.array([points.mean(axis=0) for points in hull_points])
    keys = np.zeros(len(centroids), dtype=np.int64) if keys is None else np.asarray(keys)
    leaves = []

    def surfaces(triangles):
        counts = np.unique(keys[triangles], return_counts=True)[1]
        return int(np.ceil(counts / MAX_SURFACE_TRIANGLES).sum())

    def split(hulls, triangles):
        fits = (
            len(hulls) <= MAX_PART_HULLS
            and len(triangles) <= MAX_PART_TRIANGLES
            and surfaces(triangles) <= MAX_SURFACES
        )
        if fits or len(hulls) < 2 and len(triangles) < 2:
            leaves.append((hulls, triangles))
            return
        if len(hulls) < 2:
            centers = centroids[triangles]
            axis = int(np.argmax(np.ptp(centers, axis=0)))
            order = np.argsort(centers[:, axis], kind="stable")
            left = np.zeros(len(triangles), dtype=bool)
            left[order[: len(triangles) // 2]] = True
            split(hulls, triangles[left])
            split(hulls, triangles[~left])
            return
        centers = hull_centers[hulls]
        axis = int(np.argmax(np.ptp(centers, axis=0)))
        order = np.argsort(centers[:, axis], kind="stable")
        parts = -(-len(hulls) // MAX_PART_HULLS)
        count = parts // 2 * MAX_PART_HULLS if parts > 1 else len(hulls) // 2
        left = np.zeros(len(hulls), dtype=bool)
        left[order[:count]] = True
        on_left = centroids[triangles, axis] <= float(centers[order[count - 1], axis])
        split(hulls[left], triangles[on_left])
        split(hulls[~left], triangles[~on_left])

    split(np.arange(len(hull_points)), np.arange(len(centroids)))
    if len(leaves) > MAX_PARTS:
        raise ValueError(
            f"The scene needs more than {MAX_PARTS} parts; simplify collision detail or tag "
            "small decoration with workshop_collision = False."
        )
    return leaves


def proxy_mesh(meshes):
    """The part's largest hull, drawn when its render files are unavailable."""
    largest = max(meshes, key=lambda mesh: mesh.volume)
    return TriangleMesh(vertices=largest.vertices.tolist(), faces=largest.faces.tolist())


def facing_of(geometry, rows):
    """Each triangle's normal, and the axis and side it mostly faces as 0..5."""
    world = geometry["positions"][rows]
    normals = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    axis = np.abs(normals).argmax(axis=1)
    side = normals[np.arange(len(rows)), axis] < 0
    return normals, axis * 2 + side


def baked_surfaces(geometry, rows, atlases, center):
    """Lightmapped triangles grouped by atlas and the axis they mostly face.

    Renderers calibrate each group from its average normal (geometry.baked_finish),
    so walls facing away from the sun keep their baked brightness too.
    """
    world = geometry["positions"][rows]
    normals, facing = facing_of(geometry, rows)
    keys = geometry["atlas"][rows].astype(int) * 6 + facing
    surfaces = []
    for key in np.unique(keys):
        chosen = np.flatnonzero(keys == key)
        facing = normals[chosen].sum(axis=0)
        facing /= max(np.linalg.norm(facing), 1e-12)
        for start in range(0, len(chosen), MAX_SURFACE_TRIANGLES):
            batch = chosen[start : start + MAX_SURFACE_TRIANGLES]
            surfaces.append(
                (
                    rows[batch],
                    atlases[int(key) // 6],
                    tuple(float(v) for v in facing),
                    surface_obj(
                        world[batch] - center,
                        geometry["normals"][rows[batch]],
                        geometry["lightmap"][rows[batch]].astype(np.float64),
                    ),
                )
            )
    return surfaces


def surface_count(keys, triangles):
    """Render surfaces a part needs for these triangles: one per key and full batch."""
    counts = np.unique(keys[triangles], return_counts=True)[1]
    return int(np.ceil(counts / MAX_SURFACE_TRIANGLES).sum())


def ground_tiles(ground, rows, centroids, keys):
    """A ground and its triangles in tiles that each fit a part: halves of the grid that
    share their middle line of heights, each with the triangles centred over it."""
    tiles = []

    def split(piece, triangles):
        height, width = piece.shape
        fits = (
            len(triangles) <= MAX_PART_TRIANGLES and surface_count(keys, triangles) <= MAX_SURFACES
        )
        if fits or max(height, width) < 3:
            tiles.append((piece, triangles))
            return
        axis = 0 if (width - 1) * piece.spacing_x >= (height - 1) * piece.spacing_y else 1
        first, second = piece.split(axis)
        line = second.x0 if axis == 0 else second.y0
        before = centroids[triangles, axis] < line
        split(first, triangles[before])
        split(second, triangles[~before])

    split(ground, rows)
    return tiles


def box_proxy(points):
    """The box around a part's triangles, drawn if its render files are missing."""
    import trimesh

    low, high = points.min(axis=0), points.max(axis=0)
    size = np.maximum(high - low, 0.01)
    box = trimesh.creation.box(size).apply_translation((low + high) / 2)
    return TriangleMesh(vertices=box.vertices.tolist(), faces=box.faces.tolist())


def authored_faces(geometry, rows, names, offset):
    if names is None or not len(rows):
        return ()
    owners = geometry["instances"][rows]
    ends = np.r_[np.flatnonzero(owners[1:] != owners[:-1]) + 1, len(rows)]
    groups = []
    start = 0
    for end in ends:
        points = geometry["positions"][rows[start:end]].reshape(-1, 3)
        groups.append(
            AuthoredFaces(
                name=names[owners[start]],
                end=int(end),
                low=points.min(axis=0) - offset,
                high=points.max(axis=0) - offset,
            )
        )
        start = end
    return tuple(groups)


def material_surfaces(geometry, looks, rows, blobs, counts, offset, rotation=None, *, names=None):
    """Render surfaces for the triangles `rows`, one per material and full batch, in the
    frame at `offset` turned by `rotation`; adds each material's triangles to `counts`
    under its color."""
    material_ids = geometry["materials"]
    surfaces = []
    for material in np.unique(material_ids[rows]):
        look = looks[material]
        chosen = rows[material_ids[rows] == material]
        counts[look["color"]] = counts.get(look["color"], 0) + len(chosen)
        for start in range(0, len(chosen), MAX_SURFACE_TRIANGLES):
            batch = chosen[start : start + MAX_SURFACE_TRIANGLES]
            world = geometry["positions"][batch]
            uvs = None
            if look["uv"] == "box":
                uvs = box_uvs(world, look["scale"])
            elif look["uv"] == "own":
                uvs = geometry["uvs"][batch].astype(np.float64)
                missing = ~np.isfinite(uvs).all(axis=(1, 2))
                uvs[missing] = box_uvs(world[missing], 1.0)
            positions, normals = world - offset, geometry["normals"][batch]
            if rotation is not None:
                positions, normals = positions @ rotation, normals @ rotation
            data = surface_obj(positions, normals, uvs)
            surfaces.append(
                MeshAppearance(
                    mesh=store_blob(blobs, data, "model/obj"),
                    triangles=len(batch),
                    objects=authored_faces(geometry, batch, names, offset),
                    texture=look["texture"],
                    tint=look["tint"],
                    specular=look["specular"],
                    shininess=look["shininess"],
                    emission=look["emission"],
                )
            )
    return surfaces


def body_entities(geometry, looks, bodies, blobs):
    """Each movable object as an entity of its own, placed and turned as it was authored:
    its kilograms, convex shapes and render surfaces in its own frame. Returns the
    entities, their content signatures and their triangle count."""
    entities, signatures, triangles = [], [], 0
    for number, body in enumerate(bodies):
        meshes = [m for m in (hull_mesh(points) for points in body["hulls"]) if m.is_volume]
        if not meshes:
            raise ValueError(f"{body['name']} is too thin to move as a solid.")
        if len(body["rows"]) > MAX_PART_TRIANGLES:
            raise ValueError(
                f"{body['name']} has {len(body['rows']):,} triangles; a movable object may "
                f"have {MAX_PART_TRIANGLES:,}. Lighten it with use_model's triangles=."
            )
        counts = {}
        surfaces = material_surfaces(
            geometry, looks, body["rows"], blobs, counts, body["position"], body["rotation"]
        )
        if len(surfaces) > MAX_SURFACES:
            raise ValueError(f"{body['name']} mixes more than {MAX_SURFACES} materials.")
        triangles += len(body["rows"])
        mesh = validate_geometry(
            MeshGeometry(
                visual=proxy_mesh(meshes),
                colliders=tuple(
                    TriangleMesh(vertices=m.vertices.tolist(), faces=m.faces.tolist())
                    for m in meshes
                ),
                surfaces=tuple(surfaces),
            )
        )
        entities.append(
            EntityDefinition(
                id=f"prop_{number}",
                name=body["name"],
                shape="mesh",
                size=tuple(float(v) for v in body["size"]),
                position=tuple(float(v) for v in body["position"]),
                quaternion=tuple(float(v) for v in body["quaternion"]),
                color=max(counts, key=counts.get),
                mass=body["mass"],
                mesh=mesh,
            )
        )
        signatures.append(
            [
                sorted(np.round(p, 5).tolist() for p in body["hulls"]),
                sorted(s.mesh.sha256 for s in surfaces),
                [body["mass"], *body["position"].tolist(), *body["quaternion"].tolist()],
            ]
        )
    return entities, signatures, triangles


def build_entities(
    request, geometry, looks, hull_points, blobs, atlases=(), grounds=(), moving=(), *, names=None
):
    """The scene's static parts: convex shapes with the triangles around them, and each
    ground's tiles with their heightfields and their own triangles. The triangles in
    `moving` belong to movable objects (body_entities)."""
    centroids = geometry["positions"].mean(axis=1)
    material_ids = geometry["materials"]
    # The render surface each triangle will join: its material, or for lightmapped
    # triangles its atlas and facing, so no part is cut to carry more than it may.
    keys = np.asarray(material_ids, dtype=np.int64).copy()
    if atlases:
        baked = np.flatnonzero(geometry["atlas"] >= 0)
        atlas = geometry["atlas"][baked].astype(np.int64)
        keys[baked] = int(keys.max()) + 1 + atlas * 6 + facing_of(geometry, baked)[1]
    taken = np.concatenate([np.asarray(moving, np.int64), *(rows for _, rows in grounds)])
    others = np.setdiff1d(np.arange(len(centroids)), taken)
    leaves = [
        (hulls, others[triangles], None)
        for hulls, triangles in partition(hull_points, centroids[others], keys[others])
        if len(hulls) or len(triangles)
    ]
    for ground, rows in grounds:
        leaves += [
            (np.empty(0, np.int64), triangles, tile)
            for tile, triangles in ground_tiles(ground, rows, centroids, keys)
        ]
    if len(leaves) > MAX_PARTS:
        raise ValueError(
            f"The scene needs more than {MAX_PARTS} parts; simplify collision detail or tag "
            "small decoration with workshop_collision = False."
        )
    entities, signatures, triangles = [], [], 0
    for number, (hulls, rows, ground) in enumerate(leaves):
        points = [hull_points[i] for i in hulls]
        extent = [*points, geometry["positions"][rows].reshape(-1, 3)]
        if ground is not None:
            (x0, y0), (x1, y1) = ground.bounds
            extent.append(
                np.array([[x0, y0, ground.heights.min()], [x1, y1, ground.heights.max()]])
            )
        extent = np.vstack(extent)
        center = (extent.min(axis=0) + extent.max(axis=0)) / 2
        # A decomposition can leave a sliver whose hull is no closed solid; such a
        # shape is dropped rather than failing the whole scene.
        meshes = [m for m in (hull_mesh(p - center) for p in points) if m.is_volume]
        if not meshes and ground is None and not len(rows):
            continue
        shown = geometry["positions"][rows].reshape(-1, 3) - center
        surfaces = []
        counts = {}
        if atlases:
            baked = rows[geometry["atlas"][rows] >= 0]
            for batch, texture, facing, data in baked_surfaces(geometry, baked, atlases, center):
                surfaces.append(
                    MeshAppearance(
                        mesh=store_blob(blobs, data, "model/obj"),
                        triangles=len(batch),
                        objects=authored_faces(geometry, batch, names, center),
                        texture=texture,
                        specular=0,
                        shininess=0,
                        lighting="baked",
                        facing=facing,
                    )
                )
                triangles += len(batch)
            for material in np.unique(material_ids[baked]):
                count = int((material_ids[baked] == material).sum())
                counts[looks[material]["color"]] = counts.get(looks[material]["color"], 0) + count
            rows = rows[geometry["atlas"][rows] < 0]
        surfaces += material_surfaces(geometry, looks, rows, blobs, counts, center, names=names)
        triangles += len(rows)
        if len(surfaces) > 32:
            raise ValueError("A part of the scene mixes more than 32 materials.")
        field = ground.field(center) if ground is not None else None
        mesh = validate_geometry(
            MeshGeometry(
                visual=(
                    proxy_mesh(meshes)
                    if meshes
                    else ground.proxy(center)
                    if ground is not None
                    else box_proxy(shown)
                ),
                colliders=tuple(
                    TriangleMesh(vertices=m.vertices.tolist(), faces=m.faces.tolist())
                    for m in meshes
                ),
                heightfield=field,
                surfaces=tuple(surfaces),
            )
        )
        entities.append(
            EntityDefinition(
                id=f"asset_{number}",
                name=f"{request.description[:60]} · "
                + ("ground" if ground is not None else "part")
                + f" {number + 1}",
                shape="mesh",
                size=tuple(np.maximum(extent.max(axis=0) - extent.min(axis=0), 0.01)),
                position=tuple(center),
                color=max(counts, key=counts.get) if counts else hex_of(UNPAINTED),
                mesh=mesh,
            )
        )
        signatures.append(
            [
                sorted(np.round(p, 5).tolist() for p in points),
                sorted(s.mesh.sha256 for s in surfaces),
            ]
            + ([hashlib.sha256(field.model_dump_json().encode()).hexdigest()] if field else [])
        )
    return entities, signatures, triangles


# The sandbox code each job kind runs; recorded with every job's versions.
SANDBOX_CODE = (
    "blender_scene.py",
    "blender_common.py",
    "blender_bake.py",
    "uv_layouts.py",
)
RUNNER_FILES = {
    "import": ("blender_import.py", "workshop_blender.py", "mesh_pieces.py", *SANDBOX_CODE),
    "generate": ("blender_export.py", "workshop_blender.py", "mesh_pieces.py", *SANDBOX_CODE),
}


SKY_LAYOUT = ".U..LFRB.D.."


def sky_texture(directory, sky, blobs):
    """The six face renders as MuJoCo's skybox cube cross, a checked PNG texture; None
    without a sky or when its faces are not what the runner writes."""
    from PIL import Image

    if not isinstance(sky, dict) or not isinstance(sky.get("faces"), dict):
        return None
    size = int(sky.get("size") or 0)
    if not 64 <= size <= 512 or set(sky["faces"]) != set(SKY_LAYOUT) - {"."}:
        return None
    cross = np.zeros((3 * size, 4 * size, 3), np.uint8)
    for index, letter in enumerate(SKY_LAYOUT):
        if letter == ".":
            continue
        name = str(sky["faces"][letter])
        if not re.fullmatch(r"sky-[A-Z]\.png", name):
            return None
        with Image.open(safe_file(directory, name, 4 * 1024 * 1024)) as image:
            if image.size != (size, size):
                return None
            pixels = np.asarray(image.convert("RGB"))
        row, column = divmod(index, 4)
        # MuJoCo shows a skybox face mirrored left to right from inside.
        cross[row * size : (row + 1) * size, column * size : (column + 1) * size] = pixels[:, ::-1]
    buffer = io.BytesIO()
    Image.fromarray(cross).save(buffer, format="PNG", optimize=True)
    name = str(sky.get("name") or "the scene's world")[:120]
    return store_blob(
        blobs,
        buffer.getvalue(),
        "image/png",
        width=4 * size,
        height=3 * size,
        source=f"Sky: {name}"[:200],
        license="CC0-1.0" if sky.get("poly_haven") else "Scene's own",
    )


def runner_sha256(kind):
    sha = hashlib.sha256()
    for name in RUNNER_FILES[kind]:
        sha.update(Path(__file__).with_name(name).read_bytes())
    return sha.hexdigest()


def run(directory, executable):
    request = ImportEnvironment.model_validate_json((directory / "request.json").read_bytes())
    write_json(
        directory / "phase.json",
        {"status": "generating", "message": f"Opening {request.source_name} in isolated Blender."},
    )
    run_blender(
        directory,
        BlenderProvider(Path(executable)).command(directory, kind="import"),
        seconds=3600,
        files=512,
        # The packed render copy can outweigh the source.
        size=4 * 1024**3 + 2 * request.source_bytes,
        activity="import",
    )
    build(directory, request)


def blobs_folder(directory):
    """Render files are written by the trusted host process only, never the sandbox."""
    blobs = directory / "blobs"
    if blobs.exists():
        raise ValueError("Unexpected blobs folder in the Blender export.")
    blobs.mkdir()
    return blobs


def build(directory, request):
    """Turn the sandbox's description in `import/` into the job's asset."""
    write_json(
        directory / "phase.json",
        {"status": "processing", "message": "Building collision shapes and surfaces."},
    )
    blobs = blobs_folder(directory)
    variant, blender = build_variant(directory, request, 0, directory / "import", blobs)
    if render_bytes(blobs) > MAX_BLOB_BYTES:
        raise ValueError(
            f"Render data exceeds {MAX_BLOB_BYTES >> 20} MiB; decimate the scene and import again."
        )
    # The arrays served their purpose; render files live in blobs/.
    (directory / "import" / "geometry.npz").unlink()
    write_json(
        directory / "result.json",
        {
            "variants": [variant.model_dump(mode="json")],
            "versions": {
                "blender": blender,
                "trimesh": version("trimesh"),
                "coacd": version("coacd"),
                "source_sha256": request.source_sha256,
                "runner_sha256": runner_sha256("import"),
            },
        },
    )


def build_variant(directory, request, seed, exported, blobs):
    """One seed's sandbox export as a checked asset in `variants/<seed>/`.

    Imports are a single seed 0; generated jobs build one variant per seed.
    """
    job_id = UUID(directory.name)
    generated = request.kind == "generate"
    if generated:
        source_sha256 = hashlib.sha256(request.authoring_code.encode()).hexdigest()
        label, split = "generated", "train" if seed in request.train_seeds else "evaluation"
    else:
        source_sha256, label, split = (
            request.source_sha256,
            f"import/{request.source_name}",
            "train",
        )
    scene, geometry = load_export(exported, request, source_sha256)
    tagged = movable_bodies(scene)
    moving = {index for _, _, members in tagged.values() for index in members}
    movers = np.flatnonzero(np.isin(geometry["instances"], sorted(moving)))
    if "atlas" in geometry:
        geometry["atlas"][movers] = -1  # Movable objects keep live lighting.
    atlases = (
        atlas_textures(exported, label.removeprefix("import/"), scene, blobs)
        if request.look == "baked"
        else []
    )
    # Under baked lighting only unbaked surfaces (glass) still show their textures.
    needed = (
        {int(m) for m in np.unique(geometry["materials"][geometry["atlas"] < 0]) if m >= 0}
        if atlases
        else None
    )
    looks, libraries = material_looks(
        exported,
        label,
        scene["materials"],
        blobs,
        reserved=sum(texture.width * texture.height for texture in atlases),
        needed=needed,
    )
    draft = bool(getattr(request, "draft", False))
    deadline = time.monotonic() + (DRAFT_DECOMPOSITION_SECONDS if draft else DECOMPOSITION_SECONDS)
    merge_seconds = DRAFT_MERGE_SECONDS if draft else MERGE_SECONDS
    # Movable objects first: they are few, and what a robot pushes.
    bodies = build_bodies(scene, geometry, request, tagged, deadline, merge_seconds)
    hulls, colliding, simplified, grounds = build_hulls(
        scene, geometry, request, deadline, merge_seconds, moving
    )
    hull_points = [points for points, _ in hulls]
    colliding += sum(scene["instances"][i].get("collision") is not False for i in moving)
    shapes = len(hulls) + sum(len(body["hulls"]) for body in bodies)
    centroids = geometry["positions"].mean(axis=1)
    low, high = robust_bounds(centroids, geometry["instances"])
    fields = [ground for ground, _ in grounds]
    layout = layout_report(
        scene,
        geometry,
        fields,
        {int(geometry["instances"][rows[0]]) for _, rows in grounds},
    )
    entities, signatures, triangles = build_entities(
        request,
        geometry,
        looks,
        hull_points,
        blobs,
        atlases,
        grounds,
        movers,
        names=[
            str(
                i.get("object")
                or (i.get("root") if i.get("asset") else None)
                or i.get("name")
                or f"Object {n + 1}"
            )[:120]
            for n, i in enumerate(scene["instances"])
        ],
    )
    props, prop_signatures, prop_triangles = body_entities(geometry, looks, bodies, blobs)
    entities, signatures, triangles = (
        entities + props,
        signatures + prop_signatures,
        triangles + prop_triangles,
    )
    spawns = request.spawn_points or tuple(
        tuple(round(float(v), 4) for v in point) for point in scene.get("spawns", [])[:4]
    )
    origin = (
        {"origin": "generated"}
        if generated
        else {
            "origin": "imported",
            "source_sha256": request.source_sha256,
        }
    )
    if not spawns:
        candidates = spawn_candidates(
            hulls,
            np.median(centroids, axis=0),
            (tuple(low), tuple(high)),
            fields,
            # A robot never starts on or beside something that moves.
            obstacles=[
                (points @ body["rotation"].T + body["position"], 0.0)
                for body in bodies
                for points in body["hulls"]
            ],
        )
        if len(candidates):
            # Confirm each spot with the same MuJoCo check that validation runs.
            provisional = EnvironmentSource(
                job_id=job_id,
                seed=seed,
                split=split,
                description=request.description,
                content_sha256="0" * 64,
                manifest_sha256="0" * 64,
                spawn_points=(tuple(candidates[0]),),
                bounds=(tuple(low), tuple(high)),
                **origin,
            )
            obstruction = clearance_check(entities, provisional)
            spawns = pick_spawns(candidates, lambda point: obstruction(point) is None)
    if not spawns:
        raise ValueError(
            "No open floor was found for a robot. Add an Empty named workshop_spawn where "
            "a robot should start, or give spawn_points."
        )
    for point in spawns:
        low[:2] = np.minimum(low[:2], np.asarray(point[:2]) - 0.5)
        high[:2] = np.maximum(high[:2], np.asarray(point[:2]) + 0.5)
    sun = scene.get("sun") or {}
    direction = sun.get("direction")
    if (
        not (isinstance(direction, list) and len(direction) == 3 and np.isfinite(direction).all())
        or direction[2] > -0.05
    ):
        direction = None
    content_hash = digest(sorted(signatures, key=json.dumps))
    manifest_hash = digest([e.model_dump(mode="json") for e in entities])
    source = EnvironmentSource(
        job_id=job_id,
        seed=seed,
        split=split,
        description=request.description,
        content_sha256=content_hash,
        manifest_sha256=manifest_hash,
        spawn_points=spawns,
        bounds=(tuple(float(v) for v in low), tuple(float(v) for v in high)),
        sun_direction=tuple(float(v) for v in direction) if direction else None,
        sky=sky_texture(exported, scene.get("sky"), blobs),
        **origin,
    )
    asset = EnvironmentAsset(source=source, entities=tuple(entities))
    # Checked as loading checks it, so a scene that could never load fails its build.
    ProjectDocument.supported_scene(
        SceneDefinition(
            entities=(drop_scene().entities[0], *asset.entities), source_environment=source
        )
    )
    variant_directory = directory / "variants" / str(seed)
    variant_directory.mkdir(parents=True, exist_ok=True)
    # A loaded environment's entities go into the project file, so they must fit in one.
    contents = asset.model_dump_json().encode()
    if len(contents) > MAX_PROJECT_BYTES:
        raise ValueError(
            f"The scene's physics data is {len(contents) / 2**20:.0f} MiB, over the "
            f"{MAX_PROJECT_BYTES // 2**20} MiB a project holds: give decor collision=False "
            "or use fewer, simpler collision shapes."
        )
    write_bytes(variant_directory / "asset.json", contents)
    notes = [str(note)[:300] for note in scene.get("notes", [])[:20]]
    notes.insert(
        0,
        f"{colliding} of {len(scene['instances'])} objects collide "
        f"({shapes} convex shapes); the rest are visual only.",
    )
    if bodies:
        notes.insert(
            1,
            f"{len(bodies)} object{'s' if len(bodies) > 1 else ''} move when pushed, each a "
            "body of its own: "
            + ", ".join(
                f"{b['name']} {b['mass']:g} kg ({len(b['hulls'])} convex "
                f"shape{'s' if len(b['hulls']) > 1 else ''})"
                for b in bodies[:6]
            )
            + ("…" if len(bodies) > 6 else "."),
        )
    if fields:
        spacing = min(min(f.spacing_x, f.spacing_y) for f in fields)
        outside = max(f.outside for f in fields)
        notes.insert(
            1,
            f"Sculpted ground collides exactly as {len(fields)} heightfield"
            f"{'s' if len(fields) > 1 else ''} with heights every {spacing * 100:.0f} cm"
            + (
                f"; {outside:.0%} of its grid lies beyond the ground's outline, at its lowest "
                "height."
                if outside > 0.05
                else "."
            ),
        )
    if simplified:
        notes.insert(
            1,
            f"The {simplified} smallest objects keep one collision shape each to fit the "
            f"scene's budget of {HULL_BUDGET:,} shapes.",
        )
    if draft:
        notes.insert(0, "Draft: unbaked, with coarse collision shapes; not loadable.")
    assets = [str(a) for a in scene.get("assets", [])[:64] if ASSET_NAME.fullmatch(str(a))]
    if assets:
        from .catalogs import credits

        notes.extend(credits(assets))
    if layout.lines():
        notes.append(
            f"Layout: {len(layout.lines())} objects float, overlap, are sunk or stray; "
            + "; ".join(layout.lines()[:4])[:240]
            + "."
        )
    variant = EnvironmentVariant(
        seed=seed,
        split=split,
        content_sha256=content_hash,
        manifest_sha256=manifest_hash,
        bounds=source.bounds,
        objects=len(entities),
        collision_hulls=shapes,
        textures=tuple(sorted(libraries)),
        spawn_points=spawns,
        triangles=triangles,
        notes=tuple(notes),
        layout=layout,
    )
    return variant, str(scene.get("blender", ""))[:80]


if __name__ == "__main__":
    from workshop.runtime_install import activate

    activate()  # The downloaded physics runtime, with its .pth files.
    directory = Path(sys.argv[1]).resolve()
    try:
        run(directory, sys.argv[2])
    except Exception as error:
        write_json(directory / "error.json", {"message": str(error)})
        raise
