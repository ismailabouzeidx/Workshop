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


def fake_library(tmp_path, count=2, side=64):
    """A manifest of tiny file:// textures plus its source files."""
    sources = tmp_path / "sources"
    sources.mkdir()
    entries = []
    for index in range(count):
        data = jpeg((40 * index % 255, 120, 60), side)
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
                "width": side,
                "height": side,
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
    assert "/opt/workshop/mesh_pieces.py" in command
    assert "/opt/workshop/uv_layouts.py" in command
    monkeypatch.setattr(materials, "library_status", lambda *args: (True, "verified"))
    command = provider.command(tmp_path)
    mount = command.index("/materials")
    assert command[mount - 2] == "--ro-bind" and "--cpu=5400" in command


def fake_export(directory, materials, source_sha256):
    """A sandbox description: an 8 m floor, then one 0.5 m box per further material."""
    directory.mkdir(parents=True)
    meshes = []
    for index in range(len(materials)):
        size = (8, 8, 0.2) if index == 0 else (0.5, 0.5, 0.5)
        center = (0, 0, -0.1) if index == 0 else (index - 2.5, 2, 0.25)
        mesh = trimesh.creation.box(size)
        mesh.apply_translation(center)
        meshes.append(mesh)
    positions = np.concatenate([m.vertices[m.faces] for m in meshes]).astype(np.float32)
    np.savez(
        directory / "geometry.npz",
        positions=positions,
        normals=np.concatenate(
            [np.repeat(m.face_normals[:, None], 3, axis=1) for m in meshes]
        ).astype(np.float32),
        uvs=np.full((len(positions), 3, 2), np.nan, np.float32),
        materials=np.concatenate(
            [np.full(len(m.faces), i, np.int32) for i, m in enumerate(meshes)]
        ),
        instances=np.concatenate(
            [np.full(len(m.faces), i, np.int32) for i, m in enumerate(meshes)]
        ),
    )
    scene = {
        "source_sha256": source_sha256,
        "blender": "test",
        "materials": [
            {"name": f"m{index}", "color": [0.5, 0.5, 0.5], **material}
            for index, material in enumerate(materials)
        ],
        "instances": [
            {"name": f"p{index}", "parent": "", "collision": None, "visible": True}
            for index in range(len(materials))
        ],
        "sun": None,
        "spawns": [[0, 0, 0.55]],
        "notes": [],
    }
    (directory / "scene.json").write_text(json.dumps(scene))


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


def process(tmp_path, materials, files=None):
    from workshop.external import importer
    from workshop.external.models import EnvironmentAsset

    directory = tmp_path / str(uuid4())
    exported = directory / "variants" / "42" / "import"
    request = GenerateEnvironment(description="t", authoring_code="pass", look="materials")
    fake_export(exported, materials, hashlib.sha256(b"pass").hexdigest())
    for name, data in (files or {}).items():
        (exported / name).write_bytes(data)
    blobs = directory / "blobs"
    blobs.mkdir()
    variant, _ = importer.build_variant(directory, request, 42, exported, blobs)
    asset = EnvironmentAsset.model_validate_json(
        (directory / "variants" / "42" / "asset.json").read_bytes()
    )
    return asset, blobs, variant


def library_material(material_id="m0", **changes):
    return {"kind": "library", "id": material_id, "scale": 0, "tint": [1, 1, 1], **changes}


def surfaces_of(asset):
    return [surface for entity in asset.entities for surface in entity.mesh.surfaces]


def test_library_surfaces_get_box_mapped_render_files(tmp_path, library):
    asset, blobs, variant = process(
        tmp_path,
        [
            library_material("m0"),
            library_material("m1", tint=[1, 0.5, 0.5]),
            {"kind": "color", "color": [1.0, 0.0, 0.0]},
        ],
    )
    assert variant.textures == ("m0", "m1")  # Credited in the Environments tab.
    surfaces = surfaces_of(asset)
    floor = next(s for s in surfaces if s.texture and s.texture.source.startswith("polyhaven/m0@"))
    crate = next(s for s in surfaces if s.texture and s.texture.source.startswith("polyhaven/m1@"))
    block = next(s for s in surfaces if s.texture is None)
    assert floor.texture.license == "CC0-1.0"
    assert crate.tint == (1, 0.5, 0.5, 1) and block.tint == (1, 0, 0, 1)
    obj = (blobs / f"{floor.mesh.sha256}.obj").read_text()
    uv = np.array([line.split()[1:] for line in obj.splitlines() if line.startswith("vt ")], float)
    # The 8 m floor at 2 m per tile spans four texture repeats in each direction.
    assert uv[:, 0].max() - uv[:, 0].min() == pytest.approx(4)
    texture = floor.texture
    assert hashlib.sha256((blobs / f"{texture.sha256}.jpg").read_bytes()).hexdigest() == (
        texture.sha256
    )
    assert len(list(blobs.glob("*.jpg"))) == 2 and len(list(blobs.glob("*.obj"))) == 3


@pytest.mark.parametrize(
    "material,message",
    [
        (library_material("nope"), "Unknown library material"),
        (library_material(scale=100), "0.2–20 meters"),
        (library_material(tint=[2, 1, 1]), "tint"),
        ({"kind": "procedural"}, "Unknown material kind"),
        ({"kind": "image", "image": "../escape.png"}, "Unexpected image"),
    ],
)
def test_untrusted_material_descriptions_are_rejected(tmp_path, library, material, message):
    with pytest.raises(ValueError, match=message):
        process(tmp_path, [{"kind": "color"}, material])


def test_textures_beyond_the_texel_budget_are_rejected(tmp_path, library):
    from workshop.external import importer
    from workshop.projects import MAX_TEXELS

    with pytest.raises(ValueError, match="8 million texels"):
        importer.material_looks(
            tmp_path, "generated", [library_material("m0")], tmp_path, reserved=MAX_TEXELS
        )


def test_library_textures_shrink_into_the_texel_budget(tmp_path, monkeypatch):
    from fetch_materials import fetch
    from workshop.external import importer
    from workshop.projects import MAX_TEXELS

    manifest_path = fake_library(tmp_path, count=3, side=512)
    root = tmp_path / "library"
    fetch(manifest_path, root)
    manifest = MaterialManifest.model_validate_json(manifest_path.read_bytes())
    monkeypatch.setattr(worker, "library_status", lambda: (True, "verified"))
    monkeypatch.setattr(worker, "load_manifest", lambda: manifest)
    monkeypatch.setattr(worker, "library_root", lambda: root)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    materials = [library_material(f"m{i}") for i in range(3)]
    room = MAX_TEXELS - 3 * 300**2  # Three 512² textures overflow; three 256² fit.
    looks, used = importer.material_looks(tmp_path, "generated", materials, blobs, reserved=room)
    assert used == {"m0", "m1", "m2"}
    assert [(look["texture"].width, look["texture"].height) for look in looks[:3]] == [
        (256, 256)
    ] * 3
    looks, _ = importer.material_looks(tmp_path, "generated", materials, blobs, reserved=0)
    assert looks[0]["texture"].width == 512  # Within budget they keep their size.


def test_missing_library_rejects_library_surfaces(tmp_path, library, monkeypatch):
    monkeypatch.setattr(worker, "library_status", lambda: (False, "Texture library not installed"))
    with pytest.raises(ValueError, match="not installed"):
        process(tmp_path, [library_material()])


def test_sandbox_cannot_plant_render_files(tmp_path, library, monkeypatch):
    directory = tmp_path / str(uuid4())
    directory.mkdir()
    (directory / "request.json").write_text(
        GenerateEnvironment(description="t", authoring_code="pass").model_dump_json()
    )
    (directory / "blobs").mkdir()  # As if authoring code wrote it into /workspace.
    monkeypatch.setattr(
        BlenderProvider, "command", lambda self, directory, kind="generate": ["true"]
    )
    with pytest.raises(ValueError, match="Unexpected blobs"):
        worker.run(directory, "/usr/bin/true")


def png(width, height, kind="PNG", seed=0):
    pixels = (np.random.default_rng(seed).random((height, width, 3)) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=kind)
    return buffer.getvalue()


def test_tileable_removes_wrap_seams_without_new_ones():
    ramp = np.repeat(np.linspace(0, 255, 256)[None, :, None], 256, axis=0).repeat(3, axis=2)
    pixels = worker.tileable((ramp + ramp.transpose(1, 0, 2)) / 2)
    gray = pixels.mean(axis=2)
    steps = np.abs(np.diff(gray, axis=1)).max(), np.abs(np.diff(gray, axis=0)).max()
    wraps = np.abs(gray[:, 0] - gray[:, -1]).max(), np.abs(gray[0] - gray[-1]).max()
    assert max(wraps) <= max(steps) + 1  # The repeat is as smooth as the interior.
    assert max(steps) < 8  # No hard seam replaces the original 127-level wrap jump.


SWATCH = {"kind": "swatch", "swatch": "bake-0000000000000001.png", "scale": 3}


def test_baked_swatches_are_checked_and_reencoded(tmp_path, library):
    source = png(128, 128)
    asset, blobs, _ = process(tmp_path, [{"kind": "color"}, SWATCH], {SWATCH["swatch"]: source})
    texture = next(s.texture for s in surfaces_of(asset) if s.texture)
    assert texture.media_type == "image/png" and (texture.width, texture.height) == (128, 128)
    assert (
        texture.source.startswith("bake/") and texture.license == "Baked from the scene's material"
    )
    stored = (blobs / f"{texture.sha256}.png").read_bytes()
    assert stored != source and Image.open(io.BytesIO(stored)).format == "PNG"


@pytest.mark.parametrize(
    "name,make,message",
    [
        ("../escape.png", lambda: png(64, 64), "Unexpected swatch"),
        (SWATCH["swatch"], lambda: png(128, 64), "square PNGs"),
        (SWATCH["swatch"], lambda: png(64, 64, kind="JPEG"), "square PNGs"),
        (SWATCH["swatch"], lambda: png(2048, 2048), "oversized|square PNGs"),
    ],
    ids=["escape", "not-square", "jpeg", "oversized"],
)
def test_untrusted_baked_files_are_rejected(tmp_path, library, name, make, message):
    material = {**SWATCH, "swatch": name}
    files = {SWATCH["swatch"]: make()} if name == SWATCH["swatch"] else {}
    with pytest.raises(ValueError, match=message):
        process(tmp_path, [{"kind": "color"}, material], files)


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
        description="Textured floor",
        authoring_code=LIBRARY_CODE,
        spawn_points=((0, 0, 0.55),),
        look="materials",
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
        surfaces = surfaces_of(service.asset(jobs[0].id, 42))
        floor = next(s for s in surfaces if s.texture)
        assert floor.texture.source.startswith("polyhaven/leafy_grass@")
        assert any(s.texture is None and s.tint == (1, 0, 0, 1) for s in surfaces)  # Paint.
        assert store.read(floor.texture)  # Ingested into the project store.
        variant = service.get(jobs[0].id).variants[0]
        # The worker subprocess renders previews headless, or says why it could not.
        assert variant.previews or variant.preview_note
        for preview in variant.previews:
            assert service.preview(jobs[0].id, 42, preview.view).startswith(b"\xff\xd8")
    finally:
        service.close()


PROCEDURAL_CODE = """
import bpy
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.1))
floor = bpy.context.object
floor.scale = (8, 8, 0.2)
soil = bpy.data.materials.new("Soil")
soil.use_nodes = True
tree = soil.node_tree
noise = tree.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 6
ramp = tree.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.08, 0.04, 0.02, 1)
ramp.color_ramp.elements[1].color = (0.35, 0.22, 0.1, 1)
tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
tree.links.new(ramp.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
soil["workshop_scale"] = 3.0
floor.data.materials.append(soil)
"""


@pytest.mark.skipif(not BLENDER, reason="Requires Blender")
def test_real_blender_bakes_procedural_materials_reproducibly(tmp_path):
    from workshop.external.service import EnvironmentService

    service = EnvironmentService(tmp_path / "environments")
    request = GenerateEnvironment(
        description="Procedural soil",
        authoring_code=PROCEDURAL_CODE,
        train_seeds=(42, 43, 44),
        spawn_points=((0, 0, 0.55),),
        look="materials",
    )
    try:
        jobs = []
        for _ in range(2):
            job = service.start(request)
            while service.get(job.id).active:
                time.sleep(0.1)
            jobs.append(service.get(job.id))
        assert [j.status for j in jobs] == ["ready", "ready"], jobs[0].message
        assert [v.manifest_sha256 for v in jobs[0].variants] == [
            v.manifest_sha256 for v in jobs[1].variants
        ]
        directory = service.root / str(jobs[0].id)
        export = json.loads((directory / "variants" / "44" / "import" / "scene.json").read_text())
        assert export["cpu_seconds"] < 1800
        surfaces = surfaces_of(service.asset(jobs[0].id, 42, require_validated=False))
        texture = next(s.texture for s in surfaces if s.texture)
        assert texture.source.startswith("bake/")
        pixels = np.asarray(Image.open(directory / "blobs" / f"{texture.sha256}.png"))
        assert pixels.std() > 5  # A real pattern, not a flat color.
        # The same material on three seeds produced one shared swatch.
        assert len(list((directory / "blobs").glob("*.png"))) == 1
    finally:
        service.close()
