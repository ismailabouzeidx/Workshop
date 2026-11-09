"""Generation adapter: the model's Blender script, read as an imported scene.

The sandbox runs the authoring code once per seed and describes each scene (see
blender_scene.py); importer.build_variant turns every description into a checked,
portable asset. The helpers here are shared with imports and photos.
"""

import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..assets import SUFFIXES
from ..scene import AssetRef, TextureRef
from ..training.files import write_json
from .materials import (
    MANIFEST,
    library_root,
    library_status,
    load_manifest,
    manifest_sha256,
)
from .models import EnvironmentAsset, GenerateEnvironment, Preview
from .providers import SCRATCH, BlenderProvider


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
            runner = line.startswith(('  File "/runner.py"', '  File "/opt/workshop/'))
        elif not line.startswith("    "):
            runner = False
        if not runner:
            lines.append(line)
    return "Blender authoring failed:\n" + "\n".join(lines)[-1500:]


# Render files are indexed OBJ text at about 130 bytes a triangle, so this holds a scene
# at the 3 million triangle cap; MuJoCo reads it in well under a minute.
MAX_BLOB_BYTES = 512 * 1024 * 1024
# Blender's temporary files in the sandbox's scratch folder: Cycles' tile cache for a
# 4096² bake and the exporter's re-encoded images, with room to spare.
MAX_SCRATCH = 16 * 1024**3
MAX_SCRATCH_FILES = 4096
# AssetRef's files; the editor's display files (glTF, EXR, HDR, JSON) have their own limit.
RENDER_SUFFIXES = (".obj", ".png", ".jpg")
BAKED_FILE = re.compile(r"bake-[0-9a-f]{16}\.png")


def render_bytes(blobs):
    """What the render files in `blobs` weigh together."""
    return sum(p.stat().st_size for p in blobs.iterdir() if p.suffix in RENDER_SUFFIXES)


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
    """Validate a sandbox's library request; the texture comes from the host's library:
    the pinned set, or a Poly Haven texture an agent downloaded with fetch_asset."""
    from .polyhaven import texture_material

    material_id = str(request.get("id"))
    if not any(m.id == material_id for m in load_manifest().materials):
        material, data = texture_material(material_id)
        scale, tint = scale_and_tint(request, material.tile_m)
        rgb = [int(material.color[i : i + 2], 16) for i in (1, 3, 5)]
        return material, scale, tint, data, tinted_hex(rgb, tint)
    available, reason = library_status()
    if not available:
        raise ValueError(reason)
    material = load_manifest().get(material_id)
    scale, tint = scale_and_tint(request, material.tile_m)
    data = (library_root() / f"{material.id}.jpg").read_bytes()
    if hashlib.sha256(data).hexdigest() != material.sha256:
        raise ValueError(
            f"Texture library file {material.id}.jpg changed; rerun fetch_materials.py."
        )
    rgb = [int(material.color[i : i + 2], 16) for i in (1, 3, 5)]
    return material, scale, tint, data, tinted_hex(rgb, tint)


def library_license():
    return load_manifest().license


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


PHOTO_SAMPLES = 48
PHOTO_SECONDS = 900
# Blender's wall-clock for every seed's authoring, export and lighting bake together. A
# forest of downloaded models bakes in about 11 minutes, most of it laying out lightmap UVs.
AUTHORING_SECONDS = 2700
# Matches render_look.DEFAULT_SUN, the editor's sun when a scene brings none.
DEFAULT_SUN = (0.3, -0.3, -1.0)


def render_variant_photos(directory, variants, blobs, executable):
    """Cycles photos of the first training variant, from the cameras photo_views lays
    out: what the scene looks like with its own lights and materials, for its author
    to judge. Photos use the GPU only when WORKSHOP_BLENDER_GPU opts in, as photos
    of the editor do; a host without one renders on the CPU."""
    import os
    import shutil

    import mujoco
    from PIL import Image

    from ..desktop.render_model import compile_render_model
    from ..robots import robot_definition
    from ..scene import SceneDefinition, drop_scene
    from .photo_scene import entities_glb
    from .photos import PhotoCamera, PhotoRequest, check_photo
    from .previews import PHOTO_SIZE, photo_views
    from .providers import gpu_devices

    folder = directory / "photos"
    if folder.exists():
        raise ValueError("Unexpected photos folder in the Blender export.")
    folder.mkdir()
    first = next((i for i, v in enumerate(variants) if v.split == "train"), None)
    if first is None:
        return variants
    variant = variants[first]
    write_json(
        directory / "phase.json",
        {"status": "processing", "message": f"Photographing seed {variant.seed} with Cycles."},
    )
    try:
        asset = EnvironmentAsset.model_validate_json(
            (directory / "variants" / str(variant.seed) / "asset.json").read_bytes()
        )
        source = directory / "variants" / str(variant.seed) / "import" / "environment.blend"
        if not source.is_file():
            raise ValueError("the variant has no packed Blender scene")
        # A Go2 at the first spawn gives scale; the scene itself comes from Blender.
        robot = robot_definition("unitree_go2", "go2_1", asset.source.spawn_points[0])
        built = compile_render_model(
            SceneDefinition(entities=(drop_scene().entities[0], robot), next_robot=2)
        )
        data = mujoco.MjData(built.model)
        address = built.roots[robot.id]
        data.qpos[address : address + 7] = (*robot.position, *robot.quaternion)
        for joint in robot.initial_joints:
            data.qpos[built.joints[robot.id][joint.name]] = joint.position
        mujoco.mj_kinematics(built.model, data)
        others = {
            body
            for body in range(built.model.nbody)
            if not built.model.body(body).name.startswith(f"{robot.id}/")
        }
        entities = entities_glb(built.model, data, others)
        width, height = PHOTO_SIZE
        refs = []
        for view, camera, cutaway in photo_views(asset):
            workspace = folder / f"{variant.seed}-{view}"
            (workspace / "source").mkdir(parents=True)
            try:
                os.link(source, workspace / "source" / "environment.blend")
            except OSError:
                shutil.copyfile(source, workspace / "source" / "environment.blend")
            (workspace / "entities.glb").write_bytes(entities)
            request = PhotoRequest(
                width=width,
                height=height,
                samples=PHOTO_SAMPLES,
                camera=PhotoCamera(**camera),
                sun=asset.source.sun_direction or DEFAULT_SUN,
                gpu=bool(gpu_devices()),
            )
            payload = request.model_dump(mode="json")
            payload.update(environment=True, cutaway=cutaway)
            write_json(workspace / "request.json", payload)
            run_blender(
                workspace,
                BlenderProvider(Path(executable)).command(workspace, kind="render"),
                seconds=PHOTO_SECONDS,
                files=32,
                size=512 * 1024**2,
                activity="photo",
            )
            check_photo(workspace, request)
            buffer = io.BytesIO()
            with Image.open(workspace / "photo.png") as image:
                image.convert("RGB").save(buffer, format="JPEG", quality=88)
            shutil.rmtree(workspace)
            name = f"{variant.seed}-{view}.jpg"
            (folder / name).write_bytes(buffer.getvalue())
            refs.append(
                Preview(
                    view=view,
                    file=name,
                    sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                    width=width,
                    height=height,
                )
            )
        variants[first] = variant.model_copy(update={"photos": tuple(refs)})
    except Exception as error:
        # The job itself is fine; only its photos are missing.
        note = f"Photos unavailable: {error}"[:300]
        variants[first] = variant.model_copy(update={"photo_note": note})
    return variants


def usage(root, skip=None):
    """Entries under `root` (files and folders, leaving out its `skip` folder), whether any
    is a symlink, and the files' bytes. Files Blender removes while this walks, such as
    the exporter's temporary images, are passed over rather than failing the job."""
    entries, links, total = 0, False, 0
    for folder, folders, names in os.walk(root, onerror=lambda error: None):
        if skip is not None and Path(folder) == Path(root) and skip in folders:
            folders.remove(skip)
        for name in (*folders, *names):
            path = os.path.join(folder, name)
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                continue
            entries += 1
            links = links or stat.S_ISLNK(info.st_mode)
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return entries, links, total


def run_blender(directory, command, *, seconds, files, size, activity="authoring", stop=None):
    """Run sandboxed Blender within wall-clock, file-count and byte budgets.

    `stop` is polled; when it returns True Blender is killed and the run cancelled. The
    sandbox's scratch folder (its /tmp, providers.SCRATCH) has a budget of its own and is
    removed when Blender exits.
    """
    scratch = directory / SCRATCH

    def check(log):
        entries, links, used = usage(directory, skip=SCRATCH)
        if entries > files or links:
            raise ValueError("Invalid export tree: symlinks and excessive files are rejected.")
        if used > size:
            raise ValueError(f"Export exceeds the {size // 2**20} MiB job budget.")
        entries, _, used = usage(scratch)
        if entries > MAX_SCRATCH_FILES or used > MAX_SCRATCH:
            raise ValueError(f"Blender's temporary files exceed {MAX_SCRATCH // 2**30} GiB.")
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
            shutil.rmtree(scratch, ignore_errors=True)
    check(None)


# Blender's glTF importer logs every imported node to stdout; the author's own prints
# are what matter.
IMPORTER_LOG = re.compile(r"^\d\d:\d\d:\d\d \| (?:INFO|WARNING|ERROR|DEBUG): ")


def script_output(directory, seed):
    """What the authoring code printed for a seed, as the sandbox wrote it."""
    try:
        path = safe_file(directory / "variants" / str(seed), "authoring.txt", 16 * 1024)
    except (ValueError, OSError):
        return ""
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    return "".join(line for line in lines if not IMPORTER_LOG.match(line))[-2000:]


def run(directory, executable):
    from .importer import blobs_folder, build_variant, runner_sha256

    request = GenerateEnvironment.model_validate_json((directory / "request.json").read_bytes())
    write_json(
        directory / "phase.json",
        {"status": "generating", "message": "Authoring scenes in isolated Blender."},
    )
    try:
        run_blender(
            directory,
            BlenderProvider(Path(executable)).command(directory),
            seconds=AUTHORING_SECONDS,
            files=2048,
            size=4 * 1024**3,
        )
    except RuntimeError as error:
        printed = "".join(script_output(directory, seed) for seed in request.seeds[:1])
        raise RuntimeError(
            str(error) + (f"\nThe code printed before failing:\n{printed}" if printed else "")
        ) from None
    blobs = blobs_folder(directory)
    variants, blender = [], ""
    for seed in request.seeds:
        write_json(
            directory / "phase.json",
            {"status": "processing", "message": f"Building seed {seed}: shapes and surfaces."},
        )
        exported = directory / "variants" / str(seed) / "import"
        variant, blender = build_variant(directory, request, seed, exported, blobs)
        variants.append(variant.model_copy(update={"output": script_output(directory, seed)}))
    if render_bytes(blobs) > MAX_BLOB_BYTES:
        raise ValueError(
            f"Render data exceeds {MAX_BLOB_BYTES >> 20} MiB; use fewer seeds, fewer copies "
            "of dense models or a lower triangles= budget in use_model."
        )
    variants = render_variant_previews(directory, variants, blobs)
    variants = render_variant_photos(directory, variants, blobs, executable)
    training_hashes = {v.content_sha256 for v in variants if v.split == "train"}
    if any(v.content_sha256 in training_hashes for v in variants if v.split == "evaluation"):
        raise ValueError(
            "Training/evaluation layouts are identical. Make authoring_code use seed or random "
            "to change object positions or sizes, or omit evaluation_seeds."
        )
    for seed in request.seeds:
        # The arrays served their purpose; render files live in blobs/.
        (directory / "variants" / str(seed) / "import" / "geometry.npz").unlink()
    write_json(
        directory / "result.json",
        {
            "variants": [v.model_dump(mode="json") for v in variants],
            "versions": {
                "blender": blender,
                "trimesh": version("trimesh"),
                "coacd": version("coacd"),
                "generator_sha256": hashlib.sha256(request.authoring_code.encode()).hexdigest(),
                "runner_sha256": runner_sha256("generate"),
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
