"""Subprocess asset adapter: Blender sandbox → Trimesh → CoACD → portable assets."""

import hashlib
import io
import json
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import coacd
import numpy as np
import trimesh

from ..assets import SUFFIXES
from ..meshes import triangle_mesh, validate_geometry
from ..scene import (
    AssetRef,
    EntityDefinition,
    EnvironmentSource,
    MeshAppearance,
    MeshGeometry,
    TextureRef,
)
from ..training.files import write_json
from .materials import (
    MANIFEST,
    library_root,
    library_status,
    load_manifest,
    manifest_sha256,
)
from .models import EnvironmentAsset, EnvironmentVariant, GenerateEnvironment, Preview
from .providers import BlenderProvider


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def safe_file(directory, name, limit=4 * 1024 * 1024):
    path = directory / name
    if (
        path.is_symlink()
        or path.parent != directory
        or not path.is_file()
        or path.stat().st_size > limit
    ):
        raise ValueError("Invalid or oversized Blender export.")
    return path


def blender_failure(log, returncode):
    """The Python error from Blender's log, so the author can correct its code."""
    text = log.read_text(errors="replace")
    sandbox = next((line for line in text.splitlines() if line.startswith("bwrap: ")), None)
    if sandbox:
        # Host setup, not authoring code: a corrected script cannot fix it.
        return (
            f"The Blender sandbox could not start ({sandbox}). This host blocks Bubblewrap "
            "user namespaces; see docs/blender-environments.md. Do not retry."
        )
    start = text.rfind("Traceback (most recent call last):")
    if start < 0:
        return f"Blender exited {returncode}; inspect blender.log."
    lines, runner = [], False
    for line in text[start:].split("\nError: script failed")[0].splitlines():
        # Frames inside Workshop's trusted runner are noise for the author.
        if line.startswith("  File "):
            runner = line.startswith('  File "/runner.py"')
        elif not line.startswith("    "):
            runner = False
        if not runner:
            lines.append(line)
    return "Blender authoring failed:\n" + "\n".join(lines)[-1500:]


# Smooth normals across shallow edges only; boxes keep crisp corners.
SMOOTH_ANGLE = np.radians(35)
MAX_LIBRARY_TEXTURES = 8  # 8 x 1024^2 texels: the scene texture budget.
MAX_BLOB_BYTES = 256 * 1024 * 1024
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
BAKED_FILE = re.compile(r"bake-[0-9a-f]{16}\.png")


def surface_obj(solid, center, scale):
    """Canonical render OBJ: world-aligned box-projected UVs and crease-aware normals.

    UVs come from world coordinates, so a texture tiles continuously across
    neighbouring objects at `scale` meters per repeat. Model-written UVs are ignored.
    """
    faces = solid.faces
    corners = solid.vertices[faces]
    normals = solid.face_normals
    axis = np.abs(normals).argmax(axis=1)[:, None]
    sign = np.where(normals[np.arange(len(faces)), axis[:, 0]] < 0, -1.0, 1.0)[:, None]
    x, y, z = corners[..., 0], corners[..., 1], corners[..., 2]
    # Right and up as seen from outside each face, so textures are never mirrored.
    u = np.where(axis == 0, y * sign, np.where(axis == 1, -x * sign, x * sign))
    v = np.where(axis == 2, y, z)
    uv = np.stack([u, v], axis=-1) / scale
    smooth = solid.vertex_normals[faces]
    flat = np.repeat(normals[:, None, :], 3, axis=1)
    keep = (smooth * flat).sum(axis=-1) > np.cos(SMOOTH_ANGLE)
    corner_normals = np.where(keep[..., None], smooth, flat)
    lines = [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in (corners - center).reshape(-1, 3)]
    lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv.reshape(-1, 2)]
    lines += [f"vn {a:.6f} {b:.6f} {c:.6f}" for a, b, c in corner_normals.reshape(-1, 3)]
    lines += [
        f"f {i}/{i}/{i} {i + 1}/{i + 1}/{i + 1} {i + 2}/{i + 2}/{i + 2}"
        for i in range(1, 3 * len(faces), 3)
    ]
    return ("\n".join(lines) + "\n").encode()


def store_blob(blobs, data, media_type, **texture):
    sha = hashlib.sha256(data).hexdigest()
    path = blobs / f"{sha}{SUFFIXES[media_type]}"
    if not path.exists():
        path.write_bytes(data)
    if texture:
        return TextureRef(sha256=sha, size=len(data), media_type=media_type, **texture)
    return AssetRef(sha256=sha, size=len(data), media_type=media_type)


def scale_and_tint(request, default_scale):
    scale = float(request.get("scale") or default_scale)
    tint = tuple(float(value) for value in request.get("tint", (1.0, 1.0, 1.0)))
    if not 0.2 <= scale <= 20 or not np.isfinite(scale):
        raise ValueError("Material scale must be 0.2–20 meters per tile.")
    if len(tint) != 3 or not all(0 <= value <= 1 for value in tint):
        raise ValueError("Material tint needs three channels within [0, 1].")
    return scale, tint


def tinted_hex(rgb, tint):
    return "#" + "".join(f"{round(channel * t):02x}" for channel, t in zip(rgb, tint, strict=True))


def library_surface(request):
    """Validate a sandbox's library request; the texture comes from the host's library."""
    available, reason = library_status()
    if not available:
        raise ValueError(reason)
    material = load_manifest().get(str(request.get("id")))
    scale, tint = scale_and_tint(request, material.tile_m)
    data = (library_root() / f"{material.id}.jpg").read_bytes()
    if hashlib.sha256(data).hexdigest() != material.sha256:
        raise ValueError(
            f"Texture library file {material.id}.jpg changed; rerun fetch_materials.py."
        )
    rgb = [int(material.color[i : i + 2], 16) for i in (1, 3, 5)]
    return material, scale, tint, data, tinted_hex(rgb, tint)


def tileable(pixels):
    """Make a baked swatch repeat without seams, one axis at a time.

    Each pass cross-fades with a copy rolled by half along that axis. The rolled
    copy wraps continuously at the borders, where it takes over, and the original
    covers the rolled copy's own seam in the middle along the whole other axis.
    """
    result = pixels.astype(float)
    for axis in (1, 0):
        size = result.shape[axis]
        ramp = np.clip((1 - np.abs(np.linspace(-1, 1, size))) * 4, 0, 1)
        weight = ramp[None, :, None] if axis == 1 else ramp[:, None, None]
        result = result * weight + np.roll(result, size // 2, axis=axis) * (1 - weight)
    return result.round().astype(np.uint8)


def baked_surface(directory, request):
    """Check a sandbox swatch before decoding, then re-encode a seamless copy."""
    from PIL import Image

    name = str(request.get("file", ""))
    if not BAKED_FILE.fullmatch(name):
        raise ValueError("Unexpected baked texture file in the Blender export.")
    scale, tint = scale_and_tint(request, 2.0)
    with Image.open(safe_file(directory, name)) as image:
        if image.format != "PNG" or not 64 <= image.width == image.height <= 1024:
            raise ValueError("Baked textures must be square PNGs of 64–1024 pixels.")
        pixels = tileable(np.asarray(image.convert("RGB")))
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", optimize=True)
    rgb = [round(value) for value in pixels.reshape(-1, 3).mean(axis=0)]
    return scale, tint, buffer.getvalue(), pixels.shape[0], tinted_hex(rgb, tint)


def process_variant(directory, request, job_id, seed, blobs):
    raw = json.loads(safe_file(directory, "export.json").read_text())
    parts = raw["parts"]
    if not 1 <= len(parts) <= 48:
        raise ValueError("Export needs 1–48 solid mesh objects.")
    entities, signatures = [], []
    world_bounds = []
    textures, materials = set(), set()
    for index, part in enumerate(parts):
        filename = f"part-{index:03}.obj"
        if part["file"] != filename:
            raise ValueError("Unexpected export filename.")
        mesh = trimesh.load_mesh(
            io.BytesIO(safe_file(directory, filename).read_bytes()),
            file_type="obj",
            skip_materials=True,
            resolver=None,
        )
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Export each object as one solid mesh.")
        # OBJ splits vertices at UV/normal seams. Welding positions restores
        # topology before Trimesh checks a physically closed solid.
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        mesh.fix_normals()
        if (
            not mesh.is_volume
            or not np.isfinite(mesh.vertices).all()
            or np.abs(mesh.vertices).max() > 32
        ):
            raise ValueError("Author closed, consistently oriented solids within 32 meters.")
        if len(mesh.vertices) > 4096 or len(mesh.faces) > 8192:
            raise ValueError("Mesh exceeds 4096 vertices / 8192 triangles per object.")
        world_bounds.append(mesh.bounds.copy())
        # Geometry-only identity: independent of labels/materials, triangulation and object order.
        signatures.append(
            (
                mesh.identifier_hash,
                mesh.bounds.round(6).tolist(),
                mesh.center_mass.round(6).tolist(),
            )
        )
        center = mesh.bounds.mean(axis=0)
        appearance, color = None, part.get("color")
        surface = part.get("surface") or {"kind": "color"}
        if surface.get("kind") == "library":
            material, scale, tint, data, color = library_surface(surface)
            texture = store_blob(
                blobs,
                data,
                "image/jpeg",
                width=material.width,
                height=material.height,
                source=f"polyhaven/{material.id}@{material.sha256[:12]}",
                license=load_manifest().license,
            )
            textures.add(texture.sha256)
            materials.add(material.id)
            if len(textures) > MAX_LIBRARY_TEXTURES:
                raise ValueError(
                    f"Use at most {MAX_LIBRARY_TEXTURES} different textured materials per "
                    "environment."
                )
            appearance = MeshAppearance(
                mesh=store_blob(blobs, surface_obj(mesh, center, scale), "model/obj"),
                triangles=len(mesh.faces),
                texture=texture,
                tint=(*tint, 1.0),
            )
        elif surface.get("kind") == "baked":
            scale, tint, data, size, color = baked_surface(directory, surface)
            texture = store_blob(
                blobs,
                data,
                "image/png",
                width=size,
                height=size,
                source=f"bake/{hashlib.sha256(data).hexdigest()[:12]}",
                license="Generated in this job",
            )
            textures.add(texture.sha256)
            if len(textures) > MAX_LIBRARY_TEXTURES:
                raise ValueError(
                    f"Use at most {MAX_LIBRARY_TEXTURES} different textured materials per "
                    "environment."
                )
            appearance = MeshAppearance(
                mesh=store_blob(blobs, surface_obj(mesh, center, scale), "model/obj"),
                triangles=len(mesh.faces),
                texture=texture,
                tint=(*tint, 1.0),
            )
        elif surface.get("kind") != "color":
            raise ValueError("Unknown surface request in the Blender export.")
        if not isinstance(color, str) or not HEX_COLOR.fullmatch(color):
            raise ValueError("Exported colors must be six-digit hex colors.")
        mesh.apply_translation(-center)
        if mesh.is_convex:
            hulls = [mesh.convex_hull]
        else:
            result = coacd.run_coacd(
                coacd.Mesh(mesh.vertices, mesh.faces),
                threshold=request.collision_threshold,
                real_metric=True,
                max_convex_hull=16,
                seed=seed,
                resolution=2000,
                mcts_iterations=60,
                mcts_nodes=15,
                preprocess_mode="auto",
            )
            hulls = [trimesh.Trimesh(vertices=v, faces=f, process=True) for v, f in result]
        geometry = validate_geometry(
            MeshGeometry(
                visual=triangle_mesh(mesh),
                colliders=tuple(triangle_mesh(h) for h in hulls),
                surfaces=(appearance,) if appearance else (),
            )
        )
        entities.append(
            EntityDefinition(
                id=f"asset_{index}",
                name=part["name"],
                shape="mesh",
                size=tuple(mesh.extents),
                position=tuple(center),
                color=color,
                mesh=geometry,
            )
        )
    bounds = np.asarray(world_bounds)
    content_hash = digest(sorted(signatures, key=lambda s: json.dumps(s)))
    manifest_hash = digest([e.model_dump(mode="json") for e in entities])
    source = EnvironmentSource(
        job_id=job_id,
        seed=seed,
        split="train" if seed in request.train_seeds else "evaluation",
        description=request.description,
        content_sha256=content_hash,
        manifest_sha256=manifest_hash,
        spawn_points=request.spawn_points,
        bounds=(tuple(bounds[:, 0].min(0)), tuple(bounds[:, 1].max(0))),
    )
    asset = EnvironmentAsset(source=source, entities=tuple(entities))
    write_json(directory / "asset.json", asset.model_dump(mode="json"))
    return EnvironmentVariant(
        seed=seed,
        split=source.split,
        content_sha256=content_hash,
        manifest_sha256=manifest_hash,
        bounds=source.bounds,
        objects=len(entities),
        collision_hulls=sum(len(e.mesh.colliders) for e in entities),
        textures=tuple(sorted(materials)),
    ), raw["blender"]


def render_variant_previews(directory, variants, blobs):
    """Render previews with the editor's renderer; a host without EGL still gets a job."""
    from ..assets import AssetStore
    from .previews import PREVIEW_VIEWS, render_previews

    write_json(
        directory / "phase.json",
        {"status": "processing", "message": "Rendering previews of each variant."},
    )
    previews = directory / "previews"
    if previews.exists():
        raise ValueError("Unexpected previews folder in the Blender export.")
    previews.mkdir()
    store, rendered = AssetStore(blobs), []
    for variant in variants:
        try:
            asset = EnvironmentAsset.model_validate_json(
                (directory / "variants" / str(variant.seed) / "asset.json").read_bytes()
            )
            images = render_previews(asset, store)
        except Exception as error:
            note = f"Previews unavailable on this host: {error}"[:300]
            rendered.append(variant.model_copy(update={"preview_note": note}))
            continue
        refs = []
        for view, data in images.items():
            name = f"{variant.seed}-{view}.jpg"
            (previews / name).write_bytes(data)
            width, height = PREVIEW_VIEWS[view]
            refs.append(
                Preview(
                    view=view,
                    file=name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    width=width,
                    height=height,
                )
            )
        rendered.append(variant.model_copy(update={"previews": tuple(refs)}))
    return rendered


def runner_sha256():
    digest = hashlib.sha256()
    for name in ("blender_export.py", "workshop_blender.py", "blender_common.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def run_blender(directory, command, *, seconds, files, size, activity="authoring", stop=None):
    """Run sandboxed Blender within wall-clock, file-count and byte budgets.

    `stop` is polled; when it returns True Blender is killed and the run cancelled.
    """

    def check(log):
        tree = list(directory.rglob("*"))
        if len(tree) > files or any(p.is_symlink() for p in tree):
            raise ValueError("Invalid export tree: symlinks and excessive files are rejected.")
        if sum(p.stat().st_size for p in tree if p.is_file()) > size:
            raise ValueError(f"Export exceeds the {size // 2**20} MiB job budget.")
        if log is not None and log.tell() > 8 * 1024 * 1024:
            raise ValueError("Blender's log exceeds its 8 MiB budget.")

    with (directory / "blender.log").open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + seconds
            while process.poll() is None:
                check(log)
                if stop is not None and stop():
                    raise RuntimeError(f"The {activity} was cancelled.")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Blender exceeded its {seconds}-second {activity} budget.")
                time.sleep(0.1)
            if process.returncode != 0:
                raise RuntimeError(blender_failure(directory / "blender.log", process.returncode))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    check(None)


def run(directory, executable):
    request = GenerateEnvironment.model_validate_json((directory / "request.json").read_bytes())
    job_id = UUID(directory.name)
    write_json(
        directory / "phase.json",
        {"status": "generating", "message": "Authoring scenes in isolated Blender."},
    )
    run_blender(
        directory,
        BlenderProvider(Path(executable)).command(directory),
        seconds=140,
        files=1024,
        size=64 * 1024 * 1024,
    )
    write_json(
        directory / "phase.json",
        {"status": "processing", "message": "Validating meshes and decomposing collision solids."},
    )
    # Render files are written by this trusted process only, never by the sandbox.
    blobs = directory / "blobs"
    if blobs.exists():
        raise ValueError("Unexpected blobs folder in the Blender export.")
    blobs.mkdir()
    variants = []
    for seed in (*request.train_seeds, *request.evaluation_seeds):
        variant, blender_version = process_variant(
            directory / "variants" / str(seed), request, job_id, seed, blobs
        )
        variants.append(variant)
    if sum(p.stat().st_size for p in blobs.iterdir()) > MAX_BLOB_BYTES:
        raise ValueError("Render data exceeds 256 MiB; use fewer seeds or simpler meshes.")
    variants = render_variant_previews(directory, variants, blobs)
    training_hashes = {v.content_sha256 for v in variants if v.split == "train"}
    if any(v.content_sha256 in training_hashes for v in variants if v.split == "evaluation"):
        raise ValueError(
            "Training/evaluation layouts are identical. Make authoring_code use seed or random "
            "to change object positions or sizes, or omit evaluation_seeds."
        )
    write_json(
        directory / "result.json",
        {
            "variants": [v.model_dump(mode="json") for v in variants],
            "versions": {
                "blender": blender_version,
                "trimesh": version("trimesh"),
                "coacd": version("coacd"),
                "generator_sha256": hashlib.sha256(request.authoring_code.encode()).hexdigest(),
                "runner_sha256": runner_sha256(),
                "materials_manifest_sha256": manifest_sha256(MANIFEST),
            },
        },
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    try:
        run(directory, sys.argv[2])
    except Exception as error:
        write_json(directory / "error.json", {"message": str(error)})
        raise
