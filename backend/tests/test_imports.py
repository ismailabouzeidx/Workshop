"""Imported .blend/.glb scenes: collision shapes, surfaces, provenance and real Blender."""

import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_session import TestEngine
from workshop.assets import AssetStore
from workshop.external import importer
from workshop.external.colliders import merge_hulls, part_hulls, pick_spawns, spawn_candidates
from workshop.external.models import EnvironmentJob, EnvironmentVariant, ImportEnvironment
from workshop.external.providers import BlenderProvider, ProviderRegistry
from workshop.external.service import EnvironmentService
from workshop.scene import MeshGeometry
from workshop.session import SimulationSession
from workshop.training.files import write_json


def hulls_of(mesh, **options):
    return part_hulls(mesh.vertices, mesh.faces, **options)


def inside(hulls, point):
    return any(trimesh.convex.convex_hull(points).contains([point])[0] for points, *_ in hulls)


def test_collision_shapes_follow_how_objects_are_modelled():
    (box,) = hulls_of(trimesh.creation.box((1, 2, 0.5)))
    assert box[1] == pytest.approx(1.0)
    # A single-sided floor becomes a slab under its visible side.
    floor = trimesh.Trimesh(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], [[0, 1, 2], [0, 2, 3]]
    )
    (slab,) = hulls_of(floor)
    assert slab[0][:, 2].max() == pytest.approx(0) and slab[0][:, 2].min() < -0.04
    # A room modelled from the inside is six slabs around free space, not a solid.
    room = trimesh.creation.box((4, 4, 3))
    room.invert()
    walls = hulls_of(room)
    assert len(walls) == 6 and not inside(walls, (0, 0, 0))
    # Bevels often leave solids open; an outward, convex part is still one solid.
    leg = trimesh.creation.cylinder(radius=0.03, height=0.7, sections=24)
    leg.update_faces(leg.face_normals[:, 2] < 0.9)
    leg.remove_unreferenced_vertices()
    assert not leg.is_watertight
    (solid,) = hulls_of(leg)
    assert solid[1] == pytest.approx(np.pi * 0.03**2 * 0.7, rel=0.05)
    assert hulls_of(trimesh.creation.box((0.01, 0.01, 0.01))) == []


def test_merging_joins_tiles_but_keeps_doorways_and_legs_apart():
    tiles = [
        hulls_of(
            trimesh.creation.box(
                (0.49, 0.49, 0.02),
                trimesh.transformations.translation_matrix((x * 0.5, y * 0.5, 0)),
            )
        )[0]
        for x in range(4)
        for y in range(4)
    ]
    assert len(merge_hulls(tiles)) == 1
    wall = [
        hulls_of(trimesh.creation.box(size, trimesh.transformations.translation_matrix(center)))[0]
        for size, center in (
            ((1.5, 0.15, 2.4), (-1.25, 0, 1.2)),
            ((1.5, 0.15, 2.4), (1.25, 0, 1.2)),
            ((1.0, 0.15, 0.3), (0, 0, 2.25)),
        )
    ]
    merged = merge_hulls(wall)
    assert not inside(merged, (0, 0, 1.0))  # The doorway stays open.
    legs = [
        hulls_of(
            trimesh.creation.cylinder(
                0.02, 0.45, transform=trimesh.transformations.translation_matrix((x, y, 0.225))
            )
        )[0]
        for x in (0, 0.4)
        for y in (0, 0.4)
    ]
    assert len(merge_hulls(legs)) == 4


def test_props_merge_only_within_their_object_and_slabs_across_objects():
    cube = trimesh.creation.box((0.5, 0.5, 0.5))
    pair = [
        hulls_of(cube.copy().apply_translation((x, 0, 0)))[0] for x in (0.0, 0.5)
    ]  # Two touching cubes: cheap to merge.
    assert len(merge_hulls(pair, owners=[1, 1])) == 1
    assert len(merge_hulls(pair, owners=[1, 2])) == 2  # Clutter from two objects stays apart.
    tiles = [
        hulls_of(
            trimesh.creation.box(
                (0.49, 0.49, 0.02),
                trimesh.transformations.translation_matrix((x * 0.5, y * 0.5, 0)),
            )
        )[0]
        for x in range(4)
        for y in range(4)
    ]
    assert len(merge_hulls(tiles, owners=list(range(16)))) == 1  # Tiles are slabs.
    assert len(merge_hulls(pair, owners=[1, 1], deadline=time.monotonic() - 1)) == 2
    # Small concave objects keep their hull; big ones are decomposed.
    ring = trimesh.creation.annulus(r_min=0.06, r_max=0.1, height=0.08, sections=24)
    assert ring.is_watertight and len(hulls_of(ring)) == 1
    assert len(hulls_of(ring.copy().apply_scale(5))) >= 2


def test_spawns_prefer_open_floor_with_room_ahead():
    def slab(size, center):
        return hulls_of(
            trimesh.creation.box(size, trimesh.transformations.translation_matrix(center))
        )[0]

    floor = slab((10, 10, 0.2), (0, 0, -0.1))
    # A wall standing on the floor shares the floor's height at its base.
    wall = slab((0.2, 10, 2.5), (0.6, 0, 1.25))
    roof = slab((10, 10, 0.2), (0, 0, 3.0))
    bounds = ((-5, -5, -0.2), (5, 5, 3.1))
    candidates = spawn_candidates([floor, wall, roof], (0, 0, 1), bounds)
    assert not (np.abs(candidates[:, 0] - 0.6) < 0.45).any()  # Never in or against the wall.
    ((x, y, z),) = pick_spawns(candidates, lambda point: True)
    assert z == pytest.approx(0.55, abs=0.01)  # On the floor below the roof.
    assert x + 2.0 <= 0.5 or x >= 0.7  # Never facing the wall up close.
    assert pick_spawns(candidates, lambda point: point[0] < 0)[0][0] < 0  # Checked spots only.
    assert len(spawn_candidates([wall], (0, 0, 1), bounds)) == 0  # No floor wide enough.


def triangles(mesh):
    return mesh.vertices[mesh.faces]


def write_export(directory, *, source_sha256, tamper=None, baked=False):
    """A synthetic sandbox export: floor, textured panel, glass, lamp and decor."""
    exported = directory / "import"
    exported.mkdir(parents=True)
    floor = trimesh.creation.box(
        (8, 8, 0.2), trimesh.transformations.translation_matrix((0, 0, -0.1))
    )
    panel = trimesh.creation.box(
        (2, 0.1, 1), trimesh.transformations.translation_matrix((2, 2, 0.5))
    )
    glass = trimesh.creation.box(
        (1, 0.02, 1), trimesh.transformations.translation_matrix((-2, 2, 0.5))
    )
    lamp = trimesh.creation.icosphere(subdivisions=1, radius=0.1)
    lamp.apply_translation((-2, -2, 2.5))
    decor = trimesh.creation.box(
        (0.3, 0.3, 0.3), trimesh.transformations.translation_matrix((2, -2, 0.15))
    )
    parts = [(floor, 0), (panel, 1), (glass, 2), (lamp, 3), (decor, -1)]
    positions = np.concatenate([triangles(mesh) for mesh, _ in parts]).astype(np.float32)
    normals = np.concatenate(
        [np.repeat(mesh.face_normals[:, None], 3, axis=1) for mesh, _ in parts]
    ).astype(np.float32)
    uvs = np.full((len(positions), 3, 2), np.nan, np.float32)
    start = len(floor.faces)
    uvs[start : start + len(panel.faces)] = panel.vertices[panel.faces][..., :2] / 2
    materials = np.concatenate([np.full(len(mesh.faces), m, np.int32) for mesh, m in parts])
    instances = np.concatenate(
        [np.full(len(mesh.faces), i, np.int32) for i, (mesh, _) in enumerate(parts)]
    )
    if tamper == "nan":
        positions[0, 0, 0] = np.nan
    if tamper == "material":
        materials[0] = 9
    extra = {}
    if baked:
        # Everything but the glass is lightmapped into one 64² atlas.
        extra["atlas"] = np.where(materials == 2, -1, 0).astype(np.int8)
        extra["lightmap"] = np.where(
            extra["atlas"][:, None, None] >= 0,
            np.random.default_rng(0).uniform(0.05, 0.95, (len(materials), 3, 2)),
            np.nan,
        ).astype(np.float32)
        if tamper == "lightmap":
            extra["lightmap"][0, 0, 0] = 3.0
        shade = (0, 0, 0) if tamper == "black" else (230, 210, 180)
        lightmap = Image.new("RGB", (64, 64), shade)
        if tamper == "holes":
            # Unbaked gap along one edge and a black patch where an object stands.
            lightmap.paste((0, 0, 0), (0, 48, 64, 64))
            lightmap.paste((0, 0, 0), (20, 20, 30, 30))
            lightmap.paste((120, 60, 40), (31, 20, 40, 30))
        lightmap.save(exported / "lightmap-000.png")
    np.savez(
        exported / "geometry.npz",
        positions=positions,
        normals=normals,
        uvs=uvs,
        materials=materials,
        instances=instances,
        **extra,
    )
    Image.new("RGB", (2048, 1024), (200, 40, 40)).save(exported / "image-000.png")
    Image.new("RGB", (64, 64), (90, 120, 60)).save(exported / "bake-0000000000000000.png")
    scene = {
        "source_sha256": source_sha256,
        "blender": "5.2.1",
        "unit_scale": 1.0,
        "materials": [
            {
                "name": "grass",
                "kind": "swatch",
                "swatch": "bake-0000000000000000.png",
                "scale": 1.0,
                "color": [0.9, 0.9, 0.9],
                "alpha": 1.0,
                "emission": 0.0,
                "metallic": 0.0,
                "roughness": 0.8,
            },
            {
                "name": "poster",
                "kind": "image",
                "image": "image-000.png" if tamper != "file" else "../x.png",
                "tint": [1.0, 0.5, 1.0],
                "uv_map": "",
                "color": [1, 1, 1],
                "alpha": 1.0,
                "emission": 0.0,
                "metallic": 0.0,
                "roughness": 0.5,
            },
            {
                "name": "glass",
                "kind": "color",
                "color": [0.8, 0.95, 0.95],
                "alpha": 0.35,
                "emission": 0.0,
                "metallic": 0.0,
                "roughness": 0.05,
            },
            {
                "name": "glow",
                "kind": "color",
                "color": [1.0, 0.7, 0.3],
                "alpha": 1.0,
                "emission": 1.0,
                "metallic": 0.0,
                "roughness": 0.5,
            },
        ],
        "instances": [
            {"name": "Floor", "parent": "", "collision": None, "visible": True, "triangles": 12},
            {"name": "Poster", "parent": "", "collision": True, "visible": True, "triangles": 12},
            {"name": "Glass", "parent": "", "collision": None, "visible": True, "triangles": 12},
            {"name": "Lamp", "parent": "", "collision": None, "visible": True, "triangles": 80},
            {"name": "Vase", "parent": "", "collision": False, "visible": True, "triangles": 12},
        ],
        "sun": {"direction": [0.3, 0.2, -0.9], "color": [1, 1, 1], "energy": 3.0},
        "camera": None,
        "spawns": [[-1.0, -1.0, 0.55]],
        "notes": ["Image Sky could not be read; shown as a color."],
        "cpu_seconds": 1.0,
    }
    if baked:
        scene["bake"] = {
            "atlases": [{"file": "lightmap-000.png", "size": 64, "triangles": 116}],
            "device": "CPU",
            "samples": 32,
            "seconds": 1.0,
        }
    (exported / "scene.json").write_text(json.dumps(scene))


def import_request(**update):
    values = dict(
        description="Courtyard",
        source_name="courtyard.blend",
        format="blend",
        source_sha256="b" * 64,
        source_bytes=100,
    )
    return ImportEnvironment(**{**values, **update})


def built_job(tmp_path, look="materials"):
    request = import_request(look=look)
    job = EnvironmentJob(request=request, status="ready")
    root = tmp_path / "environments"
    directory = root / str(job.id)
    write_export(directory, source_sha256=request.source_sha256, baked=look == "baked")
    importer.build(directory, request)
    result = json.loads((directory / "result.json").read_text())
    variants = tuple(EnvironmentVariant.model_validate(v) for v in result["variants"])
    job = job.model_copy(update={"variants": variants, "versions": result["versions"]})
    write_json(directory / "job.json", job.model_dump(mode="json"))
    return EnvironmentService(root, registry=ProviderRegistry((BlenderProvider(None),))), job


def test_an_export_becomes_a_loadable_multi_material_world(tmp_path):
    service, job = built_job(tmp_path)
    try:
        (variant,) = job.variants
        assert variant.spawn_points == ((-1.0, -1.0, 0.55),)  # The file's workshop_spawn.
        assert "4 of 5 objects collide" in variant.notes[0] and "Sky" in variant.notes[1]
        asset = service.asset(job.id, 0, require_validated=False)
        assert asset.source.origin == "imported" and asset.source.source_sha256 == "b" * 64
        assert asset.source.sun_direction == (0.3, 0.2, -0.9)
        surfaces = [s for e in asset.entities for s in e.mesh.surfaces]
        assert sum(s.triangles for s in surfaces) == variant.triangles == 12 * 4 + 80
        poster = next(s for s in surfaces if s.texture and s.texture.source.endswith("#poster"))
        assert (poster.texture.width, poster.texture.height) == (1024, 512)  # Downscaled.
        assert poster.tint == (1.0, 0.5, 1.0, 1.0)
        assert any(s.tint[3] == pytest.approx(0.35) for s in surfaces)  # Glass.
        assert any(s.emission == 1.0 for s in surfaces)  # The lamp glows.
        obj = (service.root / str(job.id) / "blobs" / f"{poster.mesh.sha256}.obj").read_text()
        assert "\nvt " in obj and "\nvn " in obj and "\nf " in obj
        # The vase was tagged visual only: nothing collides near it.
        hulls = [
            (np.asarray(c.vertices) + e.position, 0)
            for e in asset.entities
            for c in e.mesh.colliders
        ]
        assert not inside(hulls, (2, -2, 0.15))
        assert service.validate(job.id, 0).passed
        store = AssetStore(tmp_path / "assets")
        service.assets = store
        session = SimulationSession(engine_factory=TestEngine)
        try:
            initial = session.submit("prepare").result(5)
            loaded = session.submit(service.load_command(job.id, 0, initial.scene.version)).result(
                10
            )
            assert loaded.scene.source_environment.origin == "imported"
            assert all(store.read(s.mesh) for s in surfaces)  # Copied into the project.
        finally:
            session.close()
    finally:
        service.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Requires the native Qt desktop"
)
def test_loading_an_environment_keeps_the_robot_selected(qt_app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from test_desktop import wait_for
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project

    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    service, job = built_job(tmp_path)
    try:
        assert service.validate(job.id, 0).passed
        service.assets = AssetStore(tmp_path / "assets")
        project = create_project(tmp_path, "Scenery", "go2_check")
        session = SimulationSession(engine_factory=TestEngine, scene=project.document.scene)
        window = WorkshopWindow(session, project=project, remember_layout=False)
        try:
            window.show()
            initial = session.submit("prepare").result(5)
            wait_for(lambda: window.snapshot.ready)
            assert window.selected_id == "go2_1"
            session.submit(service.load_command(job.id, 0, initial.scene.version)).result(10)
            wait_for(lambda: window.snapshot.scene.source_environment is not None)
            # The scenery's static parts arrive, but the robot stays selected.
            assert any(e.shape == "mesh" for e in window.snapshot.scene.entities)
            assert window.selected_id == window.view.selected_id == "go2_1"
        finally:
            window.close()
            session.close()
    finally:
        service.close()


def test_a_scene_too_large_for_a_project_fails_its_build(tmp_path, monkeypatch):
    request = import_request()
    directory = tmp_path / "00000000-0000-4000-8000-000000000000"
    write_export(directory, source_sha256=request.source_sha256)
    importer.build(directory, request)
    written = (directory / "variants" / "0" / "asset.json").read_bytes()
    assert b"\n" not in written  # Compact: whitespace would count against the limit.
    monkeypatch.setattr(importer, "MAX_PROJECT_BYTES", len(written) - 1)
    directory = tmp_path / "00000000-0000-4000-8000-000000000001"
    write_export(directory, source_sha256=request.source_sha256)
    with pytest.raises(ValueError, match="physics data is 0 MiB, over"):
        importer.build(directory, request)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("sha", "different source"),
        ("nan", "within"),
        ("material", "unknown materials"),
        ("file", "Unexpected image"),
    ],
)
def test_import_rejects_altered_exports(tmp_path, tamper, message):
    request = import_request()
    directory = tmp_path / "00000000-0000-4000-8000-000000000000"
    write_export(
        directory,
        source_sha256="c" * 64 if tamper == "sha" else request.source_sha256,
        tamper=tamper,
    )
    with pytest.raises(ValueError, match=message):
        importer.build(directory, request)


def test_baked_lighting_becomes_calibrated_lightmapped_surfaces(tmp_path):
    service, job = built_job(tmp_path, look="baked")
    try:
        asset = service.asset(job.id, 0, require_validated=False)
        surfaces = [s for e in asset.entities for s in e.mesh.surfaces]
        baked = [s for s in surfaces if s.lighting == "baked"]
        live = [s for s in surfaces if s.lighting == "live"]
        assert sum(s.triangles for s in baked) == 116 and [s.tint[3] for s in live] == [0.35]
        assert {s.texture.source for s in baked} == {"bake/courtyard.blend#lightmap-000"}
        # Groups follow the axis they face, e.g. the floor's top and the panel's sides.
        assert {tuple(np.round(s.facing)) for s in baked} >= {(0, 0, 1), (0, 0, -1), (1, 0, 0)}
        store = AssetStore(tmp_path / "assets")
        for surface in surfaces:
            store.ingest(
                service.root / str(job.id) / "blobs" / f"{surface.mesh.sha256}.obj", surface.mesh
            )
        for texture in {s.texture for s in surfaces if s.texture}:
            store.ingest(service.root / str(job.id) / "blobs" / f"{texture.sha256}.png", texture)
        from workshop.desktop.render_model import compile_render_model
        from workshop.scene import SceneDefinition, drop_scene

        scene = SceneDefinition(
            entities=(drop_scene().entities[0], *asset.entities), source_environment=asset.source
        )
        built = compile_render_model(scene, store)
        assert built.baked and all(
            built.model.material(i).name.startswith("baked_") for i in built.baked
        )
    finally:
        service.close()
    request = import_request(look="baked")
    directory = tmp_path / "00000000-0000-4000-8000-000000000001"
    write_export(directory, source_sha256=request.source_sha256, baked=True, tamper="lightmap")
    with pytest.raises(ValueError, match="out of range"):
        importer.build(directory, request)
    directory = tmp_path / "00000000-0000-4000-8000-000000000002"
    write_export(directory, source_sha256=request.source_sha256, baked=True, tamper="black")
    with pytest.raises(ValueError, match="entirely black"):
        importer.build(directory, request)
    directory = tmp_path / "00000000-0000-4000-8000-000000000003"
    write_export(directory, source_sha256=request.source_sha256, baked=True, tamper="holes")
    importer.build(directory, request)
    asset = json.loads((directory / "variants" / "0" / "asset.json").read_text())
    surfaces = [s for e in asset["entities"] for s in e["mesh"]["surfaces"]]
    sha256 = next(s["texture"]["sha256"] for s in surfaces if s["lighting"] == "baked")
    stored = np.asarray(Image.open(directory / "blobs" / f"{sha256}.png").convert("RGB"))
    assert stored.max(axis=2).min() >= 3  # No black texel is left to blend into the floor.
    assert tuple(stored[25, 25]) == (230, 210, 180)  # The patch took the floor's colour,
    assert tuple(stored[25, 31]) == (120, 60, 40)  # not the darker surface beside it.
    assert tuple(stored[60, 10]) == (230, 210, 180)  # The gap took its island's colour.


def test_baked_finish_keeps_lightmap_texels_in_both_renderers():
    from workshop.render_look import (
        BAKED_SHADOW,
        HEADLIGHT_AMBIENT,
        HEADLIGHT_DIFFUSE,
        SUN_AMBIENT,
        SUN_DIFFUSE,
        baked_finish,
    )

    sun = (0.6, 0.2, -0.78)
    light = -np.array(sun) / np.linalg.norm(sun)
    for facing in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, -1)):
        cosine = max(0.0, float(np.dot(facing, light)))
        (red, green, blue, _), emission = baked_finish(facing, sun)
        headlight = HEADLIGHT_AMBIENT + 0.5 * HEADLIGHT_DIFFUSE
        lit = red * (emission + headlight + SUN_AMBIENT + SUN_DIFFUSE * cosine)
        shadow = red * (emission + headlight)
        assert lit == pytest.approx(1.0, abs=1e-6) and red == green == blue
        assert 1 - BAKED_SHADOW - 1e-6 <= shadow < 1  # A robot's shadow still shows.
        rgba, emission = baked_finish(facing, sun, "warp")
        sky = 0.5 * (facing[2] + 1)
        ambient = np.array([0.4, 0.4, 0.45]) * sky + np.array([0.1, 0.1, 0.12]) * (1 - sky)
        assert np.allclose(np.array(rgba[:3]) * (0.5 * ambient + cosine), 1) and emission == 0


def test_projects_and_jobs_from_before_imports_still_open(tmp_path):
    mesh = trimesh.creation.box((1, 1, 1))
    triangle = {"vertices": mesh.vertices.tolist(), "faces": mesh.faces.tolist()}
    surface = {"mesh": {"sha256": "d" * 64, "size": 10, "media_type": "model/obj"}, "triangles": 12}
    geometry = MeshGeometry.model_validate(
        {"visual": triangle, "colliders": [triangle], "appearance": surface}
    )
    assert len(geometry.surfaces) == 1 and geometry.surfaces[0].emission == 0
    assert (
        MeshGeometry.model_validate(
            {"visual": triangle, "colliders": [triangle], "appearance": None}
        ).surfaces
        == ()
    )
    old = json.loads(EnvironmentJob(request=import_request()).model_dump_json())
    generated = {**old, "request": {"description": "x", "authoring_code": "pass"}}
    assert EnvironmentJob.model_validate(generated).request.kind == "generate"


def test_service_copies_and_hashes_the_chosen_file(tmp_path, monkeypatch):
    available = BlenderProvider(None)
    monkeypatch.setattr(BlenderProvider, "availability", lambda self: (True, ""))
    monkeypatch.setattr(EnvironmentService, "_run", lambda self, job_id: None)
    service = EnvironmentService(tmp_path / "environments", registry=ProviderRegistry((available,)))
    source = tmp_path / "My House.glb"
    source.write_bytes(b"glTF" + bytes(1000))
    try:
        job = service.import_file(source)
        copy = service.root / str(job.id) / "source" / "My House.glb"
        assert copy.read_bytes() == source.read_bytes()
        assert job.request.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
        assert job.request.format == "glb" and job.request.description == "My House"
        assert not list(service.root.glob(".import-*"))
        with pytest.raises(ValueError, match="active"):
            service.import_file(source)
        service._update(service.get(job.id).model_copy(update={"status": "failed"}))
        with pytest.raises(ValueError, match=r"\.blend"):
            service.import_file(tmp_path / "house.obj")
    finally:
        service.close()


BLENDER = os.getenv("WORKSHOP_TEST_BLENDER") == "1"
SCENE = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
def box(name, size, location, material=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name, obj.scale = name, size
    bpy.ops.object.transform_apply(scale=True)
    if material:
        obj.data.materials.append(material)
    return obj
def paint(material, node):
    base = material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    material.node_tree.links.new(node.outputs["Color"], base)
plaster = bpy.data.materials.new("plaster")
paint(plaster, plaster.node_tree.nodes.new("ShaderNodeTexNoise"))
poster = bpy.data.materials.new("poster")
image = bpy.data.images.new("poster", 64, 32)
image.pixels.foreach_set([0.8, 0.1, 0.1, 1.0] * 64 * 32)
image.pack()
texture = poster.node_tree.nodes.new("ShaderNodeTexImage")
texture.image = image
paint(poster, texture)
bpy.ops.mesh.primitive_plane_add(size=10)
floor = bpy.context.object
floor.name = "Floor"
for name, size, location in (
    ("Wall left", (1.5, 0.15, 2.4), (-1.25, 3, 1.2)),
    ("Wall right", (1.5, 0.15, 2.4), (1.25, 3, 1.2)),
    ("Lintel", (1.0, 0.15, 0.3), (0, 3, 2.25)),
):
    box(name, size, location, plaster)
board = box("Board", (1, 0.05, 0.6), (3, -2, 1), poster)
bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=0.3, location=(-3, -3, 0.3))
ball = bpy.context.object
ball.name = "Ball"
ball.modifiers.new("Bevel", "BEVEL").width = 0.01
twin = ball.copy()  # A linked duplicate shares the mesh.
twin.location = (-3, -1.5, 0.3)
bpy.context.collection.objects.link(twin)
hidden = box("Hidden", (1, 1, 1), (0, 0, 5))
hidden.hide_render = True
staging = bpy.data.collections.new("Staging")
staging.hide_render = True
bpy.context.scene.collection.children.link(staging)
inner = bpy.data.collections.new("Inner")
staging.children.link(inner)
stored = box("Stored", (1, 1, 1), (0, -3, 6))
for collection in stored.users_collection:
    collection.objects.unlink(stored)
inner.objects.link(stored)
bpy.ops.object.empty_add(location=(-1, -1, 0.55))
bpy.context.object.name = "workshop_spawn"
bpy.ops.object.light_add(type="SUN", rotation=(0.6, 0.2, 0))
bpy.ops.wm.save_as_mainfile(filepath=PATH + ".blend")
bpy.ops.export_scene.gltf(filepath=PATH + ".glb", export_format="GLB", use_renderable=True)
"""


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_blender_imports_blend_and_glb_scenes(tmp_path):
    executable = BlenderProvider.from_environment().executable
    path = tmp_path / "studio"
    subprocess.run(
        [
            str(executable),
            "--background",
            "--factory-startup",
            "--python-expr",
            f"PATH = {str(path)!r}\n" + SCENE,
        ],
        check=True,
        capture_output=True,
    )
    service = EnvironmentService(tmp_path / "environments")
    try:
        for suffix in (".blend", ".glb"):
            job = service.import_file(path.with_suffix(suffix))
            deadline = time.monotonic() + 900
            while service.get(job.id).active and time.monotonic() < deadline:
                time.sleep(0.2)
            job = service.get(job.id)
            assert job.status == "ready", job.message
            (variant,) = job.variants
            asset = service.asset(job.id, 0, require_validated=False)
            surfaces = [s for e in asset.entities for s in e.mesh.surfaces]
            # Floor, walls, lintel, board and two balls; the hidden box is skipped.
            assert variant.triangles == sum(s.triangles for s in surfaces) < 5000
            assert any(s.texture and s.texture.source.endswith("#poster") for s in surfaces)
            hulls = [
                (np.asarray(c.vertices) + e.position, 0)
                for e in asset.entities
                for c in e.mesh.colliders
            ]
            assert not inside(hulls, (0, 3, 1.0))  # The doorway stays open.
            assert not inside(hulls, (0, 0, 5))
            assert inside(hulls, (-3, -1.5, 0.3))  # The linked duplicate collides.
            if suffix == ".blend":
                # glTF export keeps this one; the .blend hides its parent collection.
                assert not inside(hulls, (0, -3, 6))
                assert variant.spawn_points == ((-1.0, -1.0, 0.55),)
                assert asset.source.sun_direction is not None
                assert (service.root / str(job.id) / "import" / "environment.blend").is_file()
            assert service.validate(job.id, 0).passed
        job = service.import_file(path.with_suffix(".blend"), look="baked")
        deadline = time.monotonic() + 900
        while service.get(job.id).active and time.monotonic() < deadline:
            time.sleep(0.2)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        asset = service.asset(job.id, 0, require_validated=False)
        baked = [s for e in asset.entities for s in e.mesh.surfaces if s.lighting == "baked"]
        assert baked and all(
            s.texture.source.startswith("bake/studio.blend#lightmap") for s in baked
        )
        assert any("Lighting baked" in note for note in job.variants[0].notes)
        assert job.variants[0].previews and service.validate(job.id, 0).passed
        # The editor's display scene: glTF with a light-only lightmap on the bake mesh.
        display = asset.source.display
        assert display is not None and len(display.lightmaps) == 1, job.variants[0].notes
        blobs = service.root / str(job.id) / "blobs"
        from workshop.external.display import check_glb

        document = check_glb((blobs / f"{display.glb.sha256}.glb").read_bytes())
        side = json.loads((blobs / f"{display.side.sha256}.json").read_bytes())
        (node,) = side["lightmaps"]
        assert node in {n.get("name") for n in document["nodes"]}
        assert side["lightmaps"][node]["sun"]  # The studio's sun is in the lightmap's alpha.
        lightmap = (blobs / f"{display.lightmaps[0].sha256}.exr").read_bytes()
        assert lightmap[:4] == b"\x76\x2f\x31\x01"  # OpenEXR.
    finally:
        service.close()


HEAVY = """
import bpy
import numpy as np
def grid(name, cuts, location):
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=cuts, y_subdivisions=cuts, size=4, location=location
    )
    obj = bpy.context.object
    obj.name = name
    return obj
# 2.9 million triangles once its modifier runs, and a pair sharing 0.9 million each.
rock = grid("Rock", 613, (0, 0, 0.5))
rock.modifiers.new("Subdivide", "SUBSURF").levels = 1
pair = grid("Pair", 671, (6, 0, 0.5))
twin = pair.copy()
twin.location = (-6, 0, 0.5)
bpy.context.collection.objects.link(twin)
# Ten thousand leaf cards: light enough to stay whole.
rng = np.random.default_rng(3)
centers = rng.uniform((-8, -8, 1), (8, 8, 3), (10000, 3))
corners = np.array([(-0.05, 0, -0.05), (0.05, 0, -0.05), (0.05, 0, 0.05), (-0.05, 0, 0.05)])
verts = (centers[:, None] + corners).reshape(-1, 3)
leaves = bpy.data.meshes.new("Leaves")
leaves.from_pydata(verts.tolist(), [], [tuple(range(4 * i, 4 * i + 4)) for i in range(10000)])
bpy.context.collection.objects.link(bpy.data.objects.new("Leaves", leaves))
bpy.ops.mesh.primitive_plane_add(size=20)
bpy.ops.object.light_add(type="SUN", rotation=(0.6, 0.2, 0))
bpy.ops.wm.save_as_mainfile(filepath=PATH)
"""


def drawn_triangles(path):
    """Triangles a GLB draws, counting each node's mesh once per node and GPU instance."""
    data = path.read_bytes()
    size = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + size])
    accessors = document["accessors"]
    per_mesh = [
        sum(accessors[p["indices"]]["count"] // 3 for p in mesh["primitives"])
        for mesh in document["meshes"]
    ]
    total = 0
    for node in document["nodes"]:
        if "mesh" in node:
            instancing = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
            copies = (
                accessors[instancing["attributes"]["TRANSLATION"]]["count"] if instancing else 1
            )
            total += per_mesh[node["mesh"]] * copies
    return total


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_blender_lightens_a_heavy_scene_instead_of_refusing_it(tmp_path):
    executable = BlenderProvider.from_environment().executable
    path = tmp_path / "heavy.blend"
    subprocess.run(
        [
            str(executable),
            "--background",
            "--factory-startup",
            "--python-expr",
            f"PATH = {str(path)!r}\n" + HEAVY,
        ],
        check=True,
        capture_output=True,
    )
    service = EnvironmentService(tmp_path / "environments")
    try:
        job = service.import_file(path)
        deadline = time.monotonic() + 1800
        while service.get(job.id).active and time.monotonic() < deadline:
            time.sleep(0.5)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        (variant,) = job.variants
        # Physics reads under its budget; the rock and the pair gave way, the leaves not.
        assert 2_000_000 < variant.triangles <= 3_000_000, variant.notes
        (note,) = [n for n in variant.notes if n.startswith("Lightened")]
        assert "for physics" in note and "Rock" in note and "Pair" in note
        assert "Leaves" not in note
        # The editor's display scene draws every triangle of the file.
        asset = service.asset(job.id, 0, require_validated=False)
        blobs = service.root / str(job.id) / "blobs"
        shown = drawn_triangles(blobs / f"{asset.source.display.glb.sha256}.glb")
        assert shown >= 4_600_000, shown
    finally:
        service.close()


GL = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


@pytest.mark.skipif(not GL, reason="Requires the native Qt desktop")
def test_environments_tab_imports_a_chosen_scene(qt_app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from workshop.desktop.environment_panel import EnvironmentPanel

    service, job = built_job(tmp_path)
    chosen = []

    def import_file(path, look):
        chosen.append((path, look))
        return job

    monkeypatch.setattr(service, "import_file", import_file)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args: (str(tmp_path / "house.blend"), "")
    )
    session = SimulationSession(engine_factory=TestEngine)
    panel = EnvironmentPanel(service, session)
    try:
        panel.refresh()
        top = panel.jobs.topLevelItem(0)
        assert top.text(0) == "courtyard.blend" and top.child(0).text(0) == "imported scene"
        panel.jobs.setCurrentItem(top.child(0))
        details = panel.details.text()
        assert "4 of 5 objects collide" in details and "triangles" in details
        assert panel.import_button.isEnabled()
        panel.import_button.click()
        deadline = time.monotonic() + 5
        while panel.busy and time.monotonic() < deadline:
            qt_app.processEvents()
        assert chosen == [(str(tmp_path / "house.blend"), "baked")]  # Baking is the default.
        assert "Importing courtyard.blend" in panel.summary.text()
    finally:
        panel.close_service()
        session.close()


def test_parts_pack_hulls_and_the_budget_collapses_clutter():
    from workshop.external.colliders import fit_budget
    from workshop.external.importer import MAX_PART_HULLS, partition

    cube = trimesh.creation.box((0.1, 0.1, 0.1)).vertices
    row = [cube + (x * 0.2, 0, 0) for x in range(MAX_PART_HULLS * 2 + 50)]
    assert len(partition(row, np.zeros((1, 3)))) == 3  # A median split would make 4.
    many = [cube + (x * 0.2, x % 7 * 0.2, 0) for x in range(MAX_PART_HULLS * 32 + 1)]
    assert len(partition(many, np.zeros((1, 3)))) == 33  # Not 64.
    heavy = np.repeat([[-0.5, 0, 0], [1.5, 0, 0]], 131073, axis=0)  # Overfills one part.
    leaves = partition([cube, cube + (1.0, 0, 0)], heavy)
    assert len(leaves) == 2 and all(len(rows) == 131073 for _, rows in leaves)
    varied = np.repeat([[-0.5, 0, 0], [1.5, 0, 0]], 40, axis=0)  # 80 materials, two sides.
    keys = np.arange(80)
    leaves = partition([cube, cube + (1.0, 0, 0)], varied, keys)
    assert len(leaves) == 4 and all(len(np.unique(keys[rows])) <= 32 for _, rows in leaves)
    assert sorted(len(hulls) for hulls, _ in leaves) == [1, 1, 1, 1]  # The lone hull is shared.
    assert all(len(rows) for _, rows in leaves)
    assert len(partition([cube], varied, np.zeros(80, dtype=int))) == 1  # One material fits.

    def pair(owner, size, origin):
        box = trimesh.creation.box((size, size, size)).vertices + origin
        return [(box, size**3, owner), (box + (size, 0, 0), size**3, owner)]

    hulls = pair(1, 0.5, (0, 0, 0)) + pair(2, 0.1, (3, 0, 0)) + pair(3, 0.2, (6, 0, 0))
    hulls.append((cube + (9, 0, 0), 0.001, -1))  # A slab merged across objects.
    extents = {1: 0.5, 2: 0.1, 3: 0.2}
    fitted, simplified = fit_budget(hulls, extents, 7)
    assert len(fitted) == 7 and simplified == ()
    fitted, simplified = fit_budget(hulls, extents, 5)
    assert simplified == (2, 3) and len(fitted) == 5  # Smallest objects first.
    assert sum(owner == 1 for _, _, owner in fitted) == 2  # The big one keeps its shapes.
    assert sum(owner == -1 for _, _, owner in fitted) == 1


def test_on_hull_measures_convexity_in_blocks():
    from workshop.external.colliders import on_hull

    fine = trimesh.creation.icosphere(subdivisions=5)  # 20,480 facets force several blocks.
    assert on_hull(trimesh.creation.icosphere(subdivisions=3), fine.vertices) > 0.99
    ball = trimesh.creation.icosphere(subdivisions=3)
    pair = trimesh.util.concatenate(
        [ball.copy().apply_translation((-1.5, 0, 0)), ball.copy().apply_translation((1.5, 0, 0))]
    )
    assert on_hull(pair, pair.vertices) < 0.9  # The halves facing each other are inside.


def test_many_small_pieces_collide_as_clumps():
    pebble = trimesh.creation.box((0.05, 0.05, 0.05))
    heap = trimesh.util.concatenate(
        [pebble.copy().apply_translation((0.07 * (i % 8), 0.07 * (i // 8), 0)) for i in range(60)]
    )
    assert len(hulls_of(heap)) <= 2  # Sixty pebbles in half a meter: a clump or two.
    scattered = trimesh.util.concatenate(
        [pebble.copy().apply_translation((1.5 * i, 0, 0)) for i in range(40)]
    )
    assert 20 <= len(hulls_of(scattered)) <= 40  # Spread out: one clump per cell.
    few = trimesh.util.concatenate(
        [pebble.copy().apply_translation((0.07 * i, 0, 0)) for i in range(10)]
    )
    assert len(hulls_of(few)) == 10  # Ten pebbles stay ten shapes.
