"""Subprocess asset adapter: Blender sandbox → Trimesh → CoACD → portable assets."""

import hashlib
import io
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import coacd
import numpy as np
import trimesh

from ..meshes import triangle_mesh, validate_geometry
from ..scene import EntityDefinition, EnvironmentSource, MeshGeometry
from ..training.files import write_json
from .models import EnvironmentAsset, EnvironmentVariant, GenerateEnvironment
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


def process_variant(directory, request, job_id, seed):
    raw = json.loads(safe_file(directory, "export.json").read_text())
    parts = raw["parts"]
    if not 1 <= len(parts) <= 48:
        raise ValueError("Export needs 1–48 solid mesh objects.")
    entities, signatures = [], []
    world_bounds = []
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
                visual=triangle_mesh(mesh), colliders=tuple(triangle_mesh(h) for h in hulls)
            )
        )
        entities.append(
            EntityDefinition(
                id=f"asset_{index}",
                name=part["name"],
                shape="mesh",
                size=tuple(mesh.extents),
                position=tuple(center),
                color=part["color"],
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
    ), raw["blender"]


def run(directory, executable):
    request = GenerateEnvironment.model_validate_json((directory / "request.json").read_bytes())
    job_id = UUID(directory.name)
    write_json(
        directory / "phase.json",
        {"status": "generating", "message": "Authoring scenes in isolated Blender."},
    )
    provider = BlenderProvider(Path(executable))
    with (directory / "blender.log").open("wb") as log:
        process = subprocess.Popen(
            provider.command(directory),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 140
            while process.poll() is None:
                files = list(directory.rglob("*"))
                if len(files) > 1024 or any(p.is_symlink() for p in files):
                    raise ValueError("Invalid export tree: symlinks/excessive files.")
                size = sum(p.stat().st_size for p in files if p.is_file())
                if size > 64 * 1024 * 1024 or log.tell() > 8 * 1024 * 1024:
                    raise ValueError("Export exceeds its file/log budget.")
                if time.monotonic() > deadline:
                    raise RuntimeError("Blender exceeded its 140-second authoring budget.")
                time.sleep(0.1)
            if process.returncode != 0:
                raise RuntimeError(blender_failure(directory / "blender.log", process.returncode))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    files = list(directory.rglob("*"))
    if len(files) > 1024 or any(p.is_symlink() for p in files):
        raise ValueError("Invalid export tree: symlinks and excessive files are rejected.")
    if sum(p.stat().st_size for p in files if p.is_file()) > 64 * 1024 * 1024:
        raise ValueError("Export exceeds the 64 MiB job budget.")
    write_json(
        directory / "phase.json",
        {"status": "processing", "message": "Validating meshes and decomposing collision solids."},
    )
    variants = []
    for seed in (*request.train_seeds, *request.evaluation_seeds):
        variant, blender_version = process_variant(
            directory / "variants" / str(seed), request, job_id, seed
        )
        variants.append(variant)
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
