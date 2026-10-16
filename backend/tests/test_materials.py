"""Pinned CC0 texture library, sandbox mounts and host validation of surface requests."""

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.external import materials, worker
from workshop.external.materials import MaterialManifest, library_status, load_manifest
from workshop.external.models import GenerateEnvironment
from workshop.external.providers import BlenderProvider

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def jpeg(color, size=64):
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def fake_library(tmp_path, count=2):
    """A manifest of tiny file:// textures plus its source files."""
    sources = tmp_path / "sources"
    sources.mkdir()
    entries = []
    for index in range(count):
        data = jpeg((40 * index % 255, 120, 60))
        path = sources / f"m{index}.jpg"
        path.write_bytes(data)
        entries.append(
            {
                "id": f"m{index}",
                "name": f"Material {index}",
                "tile_m": 2.0,
                "color": "#806040",
                "tags": ["test"],
                "url": path.as_uri(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "width": 64,
                "height": 64,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source": "Test",
                "homepage": "https://example.invalid",
                "license": "CC0-1.0",
                "attribution": "Test textures",
                "materials": entries,
            }
        )
    )
    return manifest


def test_pinned_manifest_is_valid_and_unique():
    manifest = load_manifest()
    ids = [m.id for m in manifest.materials]
    assert len(ids) == len(set(ids)) >= 30
    assert manifest.license == "CC0-1.0" and "Poly Haven" in manifest.attribution
    assert all(m.url.startswith("https://dl.polyhaven.org/") for m in manifest.materials)
    assert all(m.width <= 1024 and m.height <= 1024 for m in manifest.materials)


def test_fetch_installs_verified_library_and_rejects_mismatches(tmp_path):
    from fetch_materials import fetch

    manifest_path = fake_library(tmp_path)
    root = tmp_path / "library"
    assert fetch(manifest_path, root) == ["m0", "m1"]
    assert fetch(manifest_path, root) == []  # Verified files are not downloaded again.
    manifest = MaterialManifest.model_validate_json(manifest_path.read_bytes())
    assert library_status(root, manifest)[0]
    (root / "m0.jpg").write_bytes(jpeg((255, 0, 0)))
    assert not library_status(root, manifest)[0]
    (tmp_path / "sources" / "m0.jpg").write_bytes(jpeg((1, 2, 3)))
    with pytest.raises(SystemExit, match="pinned sha256"):
        fetch(manifest_path, root)
    (root / "notes.txt").write_text("x")
    assert "differs" in library_status(root, manifest)[1]
    assert not library_status(tmp_path / "absent", manifest)[0]


def fake_tools(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("bwrap", "prlimit", "blender"):
        (bin_dir / name).write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return BlenderProvider(bin_dir / "blender")


def test_sandbox_mounts_the_library_only_when_verified(tmp_path, monkeypatch):
    provider = fake_tools(tmp_path, monkeypatch)
    monkeypatch.setattr(materials, "library_status", lambda *args: (False, "absent"))
    command = provider.command(tmp_path)
    assert "/opt/workshop/workshop_blender.py" in command and "/materials" not in command
    monkeypatch.setattr(materials, "library_status", lambda *args: (True, "verified"))
    command = provider.command(tmp_path)
    mount = command.index("/materials")
    assert command[mount - 2] == "--ro-bind" and "--cpu=240" in command


def box_obj(size, center):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(center)
    return trimesh.exchange.obj.export_obj(mesh).encode()


def fake_export(directory, surfaces):
    directory.mkdir(parents=True)
    parts = []
    for index, (surface, color) in enumerate(surfaces):
        size = (8, 8, 0.2) if index == 0 else (0.5, 0.5, 0.5)
        center = (0, 0, -0.1) if index == 0 else (index - 2.5, 2, 0.25)
        (directory / f"part-{index:03}.obj").write_bytes(box_obj(size, center))
        parts.append(
            {
                "file": f"part-{index:03}.obj",
                "name": f"p{index}",
                "color": color,
                "surface": surface,
            }
        )
    (directory / "export.json").write_text(json.dumps({"parts": parts, "blender": "test"}))


@pytest.fixture
def library(tmp_path, monkeypatch):
    from fetch_materials import fetch

    manifest_path = fake_library(tmp_path, count=9)
    root = tmp_path / "library"
    fetch(manifest_path, root)
    manifest = MaterialManifest.model_validate_json(manifest_path.read_bytes())
    monkeypatch.setattr(worker, "library_status", lambda: (True, "verified"))
    monkeypatch.setattr(worker, "load_manifest", lambda: manifest)
    monkeypatch.setattr(worker, "library_root", lambda: root)
    return manifest


def process(tmp_path, surfaces):
    directory = tmp_path / "job" / "variants" / "42"
    fake_export(directory, surfaces)
    blobs = tmp_path / "job" / "blobs"
    blobs.mkdir()
    request = GenerateEnvironment(description="t", authoring_code="pass")
    worker.process_variant(directory, request, uuid4(), 42, blobs)
    from workshop.external.models import EnvironmentAsset

    return EnvironmentAsset.model_validate_json((directory / "asset.json").read_bytes()), blobs


def library_request(material_id="m0", **changes):
    return {"kind": "library", "id": material_id, "scale": 0, "tint": [1, 1, 1], **changes}, None


def test_library_surfaces_get_box_mapped_render_files(tmp_path, library):
    asset, blobs = process(
        tmp_path,
        [
            library_request("m0"),
            library_request("m1", tint=[1, 0.5, 0.5]),
            ({"kind": "color"}, "#ff0000"),
        ],
    )
    floor, crate, block = asset.entities
    assert floor.mesh.appearance.texture.source.startswith("polyhaven/m0@")
    assert floor.mesh.appearance.texture.license == "CC0-1.0"
    assert crate.mesh.appearance.tint == (1, 0.5, 0.5, 1) and crate.color == "#803020"
    assert block.mesh.appearance is None and block.color == "#ff0000"
    obj = (blobs / f"{floor.mesh.appearance.mesh.sha256}.obj").read_text()
    uv = np.array([line.split()[1:] for line in obj.splitlines() if line.startswith("vt ")], float)
    # The 8 m floor at 2 m per tile spans four texture repeats in each direction.
    assert uv[:, 0].max() - uv[:, 0].min() == pytest.approx(4)
    texture = floor.mesh.appearance.texture
    assert hashlib.sha256((blobs / f"{texture.sha256}.jpg").read_bytes()).hexdigest() == (
        texture.sha256
    )
    assert len(list(blobs.iterdir())) == 4  # Two OBJs and two shared textures.


@pytest.mark.parametrize(
    "surface,message",
    [
        (library_request("nope"), "Unknown library material"),
        (library_request(scale=100), "0.2–20 meters"),
        (library_request(tint=[2, 1, 1]), "tint"),
        (({"kind": "procedural"}, "#ffffff"), "Unknown surface"),
        (({"kind": "color"}, "red"), "six-digit hex"),
    ],
)
def test_untrusted_surface_requests_are_rejected(tmp_path, library, surface, message):
    with pytest.raises(ValueError, match=message):
        process(tmp_path, [({"kind": "color"}, "#808080"), surface])


def test_more_than_eight_library_textures_are_rejected(tmp_path, library):
    surfaces = [library_request(f"m{index}") for index in range(9)]
    with pytest.raises(ValueError, match="at most 8"):
        process(tmp_path, surfaces)


def test_missing_library_rejects_library_surfaces(tmp_path, library, monkeypatch):
    monkeypatch.setattr(worker, "library_status", lambda: (False, "Texture library not installed"))
    with pytest.raises(ValueError, match="not installed"):
        process(tmp_path, [library_request()])


def test_sandbox_cannot_plant_render_files(tmp_path, library, monkeypatch):
    directory = tmp_path / str(uuid4())
    directory.mkdir()
    (directory / "request.json").write_text(
        GenerateEnvironment(description="t", authoring_code="pass").model_dump_json()
    )
    fake_export(directory / "variants" / "42", [({"kind": "color"}, "#808080")])
    (directory / "blobs").mkdir()  # As if authoring code wrote it into /workspace.
    monkeypatch.setattr(BlenderProvider, "command", lambda self, directory: ["true"])
    with pytest.raises(ValueError, match="Unexpected blobs"):
        worker.run(directory, "/usr/bin/true")


BLENDER = os.getenv("WORKSHOP_TEST_BLENDER") == "1"
LIBRARY_CODE = """
import bpy
from workshop_blender import use_material
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.1))
floor = bpy.context.object
floor.scale = (8, 8, 0.2)
use_material(floor, "leafy_grass")
bpy.ops.mesh.primitive_cube_add(size=1, location=(2, 2, 0.5))
block = bpy.context.object
paint = bpy.data.materials.new("Paint")
paint.use_nodes = True
paint.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0, 0, 1)
block.data.materials.append(paint)
"""


@pytest.mark.skipif(
    not BLENDER or not library_status()[0], reason="Requires Blender and the texture library"
)
def test_real_blender_library_material_is_reproducible(tmp_path):
    from workshop.assets import AssetStore
    from workshop.external.service import EnvironmentService

    store = AssetStore(tmp_path / "assets")
    service = EnvironmentService(tmp_path / "environments", assets=store)
    request = GenerateEnvironment(
        description="Textured floor", authoring_code=LIBRARY_CODE, spawn_points=((0, 0, 0.55),)
    )
    try:
        jobs = []
        for _ in range(2):
            job = service.start(request)
            while service.get(job.id).active:
                time.sleep(0.1)
            jobs.append(service.get(job.id))
        assert [j.status for j in jobs] == ["ready", "ready"], jobs[0].message
        first, second = (j.variants[0] for j in jobs)
        assert first.manifest_sha256 == second.manifest_sha256
        assert first.textures == ("leafy_grass",)
        assert jobs[0].versions["runner_sha256"] and jobs[0].versions["materials_manifest_sha256"]
        assert service.validate(jobs[0].id, 42).passed
        floor, block = service.asset(jobs[0].id, 42).entities
        assert floor.mesh.appearance.texture.source.startswith("polyhaven/leafy_grass@")
        assert block.color == "#ff0000" and block.mesh.appearance is None
        assert store.read(floor.mesh.appearance.texture)  # Ingested into the project store.
    finally:
        service.close()
