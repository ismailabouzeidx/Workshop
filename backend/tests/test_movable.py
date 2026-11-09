"""Objects tagged workshop_mass in Blender become movable bodies (external/importer.py)."""

import json
import math
import os

import mujoco
import numpy as np
import pytest
import trimesh
from test_ground import grid_triangles, hills, soup
from test_imports import import_request
from test_session import TestEngine
from workshop.contracts import LoadEnvironment, SpawnRobot
from workshop.desktop.render_model import compile_render_model
from workshop.external import importer
from workshop.external.models import EnvironmentAsset, EnvironmentVariant
from workshop.external.validation import validate_asset
from workshop.geometry import box_of, heightfield_spacing
from workshop.projects import ProjectDocument
from workshop.scene import SceneDefinition, drop_scene
from workshop.session import SimulationSession

YAW = math.radians(30)


def frame(angle, center):
    """A tagged object's world matrix: turned `angle` about z, its origin at `center`."""
    matrix = trimesh.transformations.rotation_matrix(angle, (0, 0, 1))
    matrix[:3, 3] = center
    return matrix


def write_props_export(directory, source_sha256, on_hills=False):
    """A synthetic sandbox export: a floor slab (or a hillside) and a wall, a 0.6 m crate
    turned 30° about z, 0.3 m up, with a label on its lid that only shows, and a ball."""
    from PIL import Image

    exported = directory / "import"
    exported.mkdir(parents=True)
    height = (lambda x, y: float(hills(x, y))) if on_hills else (lambda x, y: 0.0)
    crate_at = (3.0, 3.0) if on_hills else (1.0, 2.0)
    crate_center = (*crate_at, height(*crate_at) + 0.6)
    crate_frame = frame(YAW, crate_center)
    crate = trimesh.creation.box((0.6, 0.6, 0.6)).apply_transform(crate_frame)
    label = trimesh.creation.box((0.3, 0.2, 0.004))
    label.apply_translation((0, 0, 0.302)).apply_transform(crate_frame)
    ball_center = (-1.5, 1.0, height(-1.5, 1.0) + 0.25)
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.15).apply_translation(ball_center)
    if on_hills:
        ground = grid_triangles(size=16, cells=64)
    else:
        ground = soup(trimesh.creation.box((10, 10, 0.2)).apply_translation((0, 0, -0.1)))
    wall = trimesh.creation.box((0.2, 10, 2.0)).apply_translation((4.9, 0, 1.0))
    parts = [ground, soup(wall), soup(crate), soup(label), soup(ball)]
    names = ["Ground", "Wall", "Crate", "Label", "Ball"]
    bodies = {
        "Crate": (12.0, "Crate", crate_frame),
        "Label": (12.0, "Crate", crate_frame),
        "Ball": (0.5, "Ball", frame(0.0, ball_center)),
    }
    positions = np.concatenate(parts).astype(np.float32)
    normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    np.savez(
        exported / "geometry.npz",
        positions=positions,
        normals=np.repeat(normals[:, None], 3, axis=1).astype(np.float32),
        uvs=np.full((len(positions), 3, 2), np.nan, np.float32),
        materials=np.concatenate(
            [np.full(len(p), min(i, 2), np.int32) for i, p in enumerate(parts)]
        ),
        instances=np.concatenate([np.full(len(p), i, np.int32) for i, p in enumerate(parts)]),
    )
    Image.new("RGB", (64, 64), (90, 120, 60)).save(exported / "bake-0000000000000000.png")
    finish = {"alpha": 1.0, "emission": 0.0, "metallic": 0.0, "roughness": 0.8}
    instances = []
    for name, part in zip(names, parts, strict=True):
        mass, body, matrix = bodies.get(name, (None, None, None))
        instances.append(
            {
                "name": name,
                "parent": "Crate" if name == "Label" else "",
                "root": "Crate" if name == "Label" else name,
                "collision": False if name == "Label" else None,
                "ground": None,
                "visible": True,
                "triangles": len(part),
                "mass": mass,
                "body": body,
                "frame": None if matrix is None else matrix.tolist(),
            }
        )
    scene = {
        "source_sha256": source_sha256,
        "blender": "5.2.1",
        "unit_scale": 1.0,
        "materials": [
            {
                "name": "soil",
                "kind": "swatch",
                "swatch": "bake-0000000000000000.png",
                "scale": 1.0,
                "color": [0.9, 0.9, 0.9],
                **finish,
            },
            {"name": "plaster", "kind": "color", "color": [0.8, 0.8, 0.75], **finish},
            {"name": "planks", "kind": "color", "color": [0.55, 0.35, 0.2], **finish},
        ],
        "instances": instances,
        "sun": {"direction": [0.3, 0.2, -0.9], "color": [1, 1, 1], "energy": 3.0},
        "camera": None,
        "spawns": [],
        "notes": [],
        "cpu_seconds": 1.0,
    }
    (exported / "scene.json").write_text(json.dumps(scene))
    return crate_center, ball_center


def built(tmp_path, on_hills=False):
    request = import_request(description="Yard")
    directory = tmp_path / "environments" / "6f0e8e64-1d1a-4c3e-9a35-5c8f1d6bd1a2"
    centers = write_props_export(directory, request.source_sha256, on_hills)
    importer.build(directory, request)
    result = json.loads((directory / "result.json").read_text())
    (variant,) = (EnvironmentVariant.model_validate(v) for v in result["variants"])
    asset = EnvironmentAsset.model_validate_json(
        (directory / "variants" / "0" / "asset.json").read_text()
    )
    return variant, asset, centers


def editor_scene(asset):
    """The scene as loading leaves it, checked as a project scene is."""
    return ProjectDocument.supported_scene(
        SceneDefinition(
            entities=(drop_scene().entities[0], *asset.entities), source_environment=asset.source
        )
    )


def settle(scene, seconds):
    """The editor's model of the scene stepped by MuJoCo; each movable entity's pose."""
    built = compile_render_model(scene)
    model, data = built.model, mujoco.MjData(built.model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    poses = {}
    for entity in scene.entities:
        if entity.mass:
            address = built.roots[entity.id]
            velocity = model.jnt_dofadr[model.joint(f"{entity.id}/root").id]
            speed = float(np.linalg.norm(data.qvel[velocity : velocity + 3]))
            poses[entity.id] = (data.qpos[address : address + 7].copy(), speed)
    return poses


def test_a_tagged_crate_becomes_a_movable_body_that_falls_and_rests(tmp_path):
    variant, asset, (crate_center, ball_center) = built(tmp_path)
    assert "2 objects move when pushed" in variant.notes[1], variant.notes
    assert "Crate 12 kg (1 convex shape)" in variant.notes[1]
    props = {e.name: e for e in asset.entities if e.mass}
    crate, ball = props["Crate"], props["Ball"]
    assert (crate.mass, ball.mass) == (12.0, 0.5)
    # Placed and turned as authored, centred on its own bounds (the label adds 4 mm).
    assert crate.position == pytest.approx((*crate_center[:2], crate_center[2] + 0.002), abs=1e-3)
    assert crate.quaternion == pytest.approx((math.cos(YAW / 2), 0, 0, math.sin(YAW / 2)), abs=1e-5)
    assert crate.size == pytest.approx((0.6, 0.6, 0.604), abs=1e-3)
    # In its own frame the crate is an axis-aligned box: MuJoCo collides it exactly.
    (collider,) = crate.mesh.colliders
    half, _ = box_of(collider)
    assert half == pytest.approx((0.3, 0.3, 0.3), abs=1e-3)
    # The label rides on the crate without colliding; the static parts lost both.
    assert sum(s.triangles for s in crate.mesh.surfaces) == 24
    static = [e for e in asset.entities if not e.mass]
    assert sum(s.triangles for e in static for s in e.mesh.surfaces) == 24
    assert all(
        np.linalg.norm(np.asarray(c.vertices) + e.position - crate_center, axis=1).min() > 0.5
        for e in static
        for c in e.mesh.colliders
    )
    # A robot never starts on or against a movable object.
    ((x, y, _),) = variant.spawn_points
    assert min(math.dist((x, y), crate_center[:2]), math.dist((x, y), ball_center[:2])) > 0.6
    assert validate_asset(asset).passed
    poses = settle(editor_scene(asset), 2.0)
    (pose, speed) = poses[next(e.id for e in asset.entities if e.name == "Crate")]
    # It fell its 0.3 m and rests on the floor, still turned as authored.
    assert pose[2] == pytest.approx(0.3, abs=0.01) and speed < 0.01
    assert pose[:2] == pytest.approx(crate_center[:2], abs=0.01)
    assert abs(pose[3:]) @ np.abs((math.cos(YAW / 2), 0, 0, math.sin(YAW / 2))) > 0.9999
    (pose, _) = poses[next(e.id for e in asset.entities if e.name == "Ball")]
    # The ball rolls on the floor; its hull keeps 64 of the sphere's vertices, so its
    # facets ride a little lower than its radius.
    assert 0.13 < pose[2] < 0.155 and abs(pose[0]) < 4.8 and abs(pose[1]) < 5


def test_loading_places_movable_objects_and_keeps_robots(tmp_path):
    _, asset, _ = built(tmp_path)
    session = SimulationSession(engine_factory=TestEngine)
    try:
        session.submit("prepare").result(5)
        spawned = session.submit(SpawnRobot(asset_id="unitree_go2", scene_version=0)).result(5)
        loaded = session.submit(
            LoadEnvironment(
                scene_version=spawned.scene.version, source=asset.source, entities=asset.entities
            )
        ).result(10)
        props = {e.id: e for e in loaded.scene.entities if e.shape == "mesh" and e.mass}
        assert props == {e.id: e for e in asset.entities if e.mass}
        (robot,) = [e for e in loaded.scene.entities if e.shape == "robot"]
        assert robot.position[:2] == asset.source.spawn_points[0][:2]
    finally:
        session.close()
    # A movable mesh needs convex shapes to collide with, and sculpted ground never moves.
    crate = next(e for e in asset.entities if e.name == "Crate")
    for broken in (
        crate.model_copy(update={"mesh": crate.mesh.model_copy(update={"colliders": ()})}),
        crate.model_copy(
            update={"mesh": crate.mesh.model_copy(update={"heightfield": hills_field()})}
        ),
    ):
        entities = tuple(broken if e.id == crate.id else e for e in asset.entities)
        with pytest.raises(ValueError, match="convex colliders"):
            editor_scene(asset.model_copy(update={"entities": entities}))


def hills_field():
    from workshop.external.ground import build_ground

    return build_ground(grid_triangles(size=4, cells=16), 0.25).field()


def test_import_rejects_movable_tags_it_cannot_place(tmp_path):
    request = import_request()
    directory = tmp_path / "00000000-0000-4000-8000-00000000000a"
    write_props_export(directory, request.source_sha256)
    path = directory / "import" / "scene.json"
    scene = json.loads(path.read_text())
    scene["instances"][2]["mass"] = 5000.0
    path.write_text(json.dumps(scene))
    with pytest.raises(ValueError, match="workshop_mass between 0 and 1000 kg"):
        importer.build(directory, request)
    many = {
        "instances": [
            {"mass": 1.0, "body": f"crate_{i}", "frame": np.eye(4).tolist()} for i in range(17)
        ]
    }
    with pytest.raises(ValueError, match="at most 16 may move"):
        importer.movable_bodies(many)


def test_a_movable_crate_rests_on_sculpted_ground(tmp_path):
    variant, asset, (crate_center, _) = built(tmp_path, on_hills=True)
    assert any("heightfield" in note for note in variant.notes)
    scene = editor_scene(asset)
    crate = next(e for e in asset.entities if e.name == "Crate")
    # mujoco_warp keeps 50 prisms per pair: cells of a quarter of the crate's diagonal.
    assert heightfield_spacing(scene.entities) == pytest.approx(0.6 * math.sqrt(3) / 4, abs=1e-3)
    poses = settle(scene, 3.0)
    pose, speed = poses[crate.id]
    assert speed < 0.05
    corners = np.array([[x, y, -0.3] for x in (-0.3, 0.3) for y in (-0.3, 0.3)])
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, pose[3:])
    world = pose[:3] + corners @ matrix.reshape(3, 3).T
    gaps = world[:, 2] - hills(world[:, 0], world[:, 1])
    # It touches the hills at some corner and sinks into them at none.
    assert -0.03 < gaps.min() < 0.03, gaps


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab"
)
def test_go2_shoves_an_imported_crate_in_the_editors_physics(tmp_path):
    import torch
    from workshop.engine import MjlabEngine
    from workshop.robots import robot_definition

    _, asset, _ = built(tmp_path)
    scene = editor_scene(asset)
    crate = next(e for e in scene.entities if e.name == "Crate")
    # The Go2 stands facing +x with the crate square ahead of it, 5 cm from its head.
    x, y = -2.5, -2.0
    robot = robot_definition("unitree_go2", "go2_1", (x, y, 0.45))
    crate = crate.model_copy(update={"position": (x + 0.7, y, 0.302), "quaternion": (1, 0, 0, 0)})
    definition = scene.model_copy(
        update={
            "entities": tuple(crate if e.id == crate.id else e for e in scene.entities) + (robot,),
            "next_robot": 2,
        }
    )
    engine = MjlabEngine(definition, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    try:
        for _ in range(240):  # The robot settles on its feet; the crate on the floor.
            engine.step()
        before = {s.id: s for s in engine.snapshot()}
        go2 = engine.scene["go2_1"]
        # A shove forward, as a stumble would give it.
        go2.write_root_link_velocity_to_sim(
            torch.tensor([[2.0, 0, 0, 0, 0, 0]], device=engine.device, dtype=torch.float32)
        )
        for _ in range(480):
            engine.step()
        after = {s.id: s for s in engine.snapshot()}
    finally:
        engine.close()
    still, moved = before[crate.id], after[crate.id]
    assert still.position[2] == pytest.approx(0.3, abs=0.01)  # It rests on the floor.
    # The robot ran into it and pushed it along the floor, upright.
    assert moved.position[0] - still.position[0] > 0.03, (still.position, moved.position)
    assert moved.position[2] == pytest.approx(0.3, abs=0.02)
    start, end = before["go2_1"].position, after["go2_1"].position
    # The robot lunged until the crate stopped it, and stayed on its feet.
    assert end[0] > start[0] + 0.02 and end[2] > 0.2, (start, end)


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab"
)
def test_an_imported_crate_rests_on_sculpted_ground_in_the_editors_physics(tmp_path):
    from workshop.engine import MjlabEngine

    _, asset, _ = built(tmp_path, on_hills=True)
    scene = editor_scene(asset)
    crate = next(e for e in scene.entities if e.name == "Crate")
    # mujoco_warp keeps 50 prisms per pair and skips the rest; on 13 cm cells (a fifth of
    # its width) the crate kept the contacts of one side only and slid 3.5 m over the hills.
    engine = MjlabEngine(scene, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    try:
        for _ in range(720):  # Three seconds.
            engine.step()
        state = next(s for s in engine.snapshot() if s.id == crate.id)
    finally:
        engine.close()
    corners = np.array([[x, y, -0.302] for x in (-0.3, 0.3) for y in (-0.3, 0.3)])
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(state.quaternion))
    world = np.asarray(state.position) + corners @ matrix.reshape(3, 3).T
    gaps = world[:, 2] - hills(world[:, 0], world[:, 1])
    # It touches the hills at some corner and sinks into them at none.
    assert -0.03 < gaps.min() < 0.03, gaps
    assert np.linalg.norm(state.velocity) < 0.05


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_BLENDER") != "1",
    reason="Requires installed Blender and Bubblewrap",
)
def test_real_blender_tagged_objects_become_movable_bodies(tmp_path):
    import time

    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    code = """
import math
import os
import bpy
from workshop_blender import box, movable
box('floor', (8, 8, 0.2), (0, 0, -0.1))
box('wall', (0.2, 8, 1.5), (3.9, 0, 0.75))
# A crate turned 30 degrees, 0.3 m up, tagged on its parent with a label that only shows.
crate = bpy.data.objects.new('crate', None)
bpy.context.scene.collection.objects.link(crate)
for part in (box('crate_box', (0.6, 0.6, 0.6), (0, 0, 0)),
             box('crate_label', (0.3, 0.2, 0.004), (0, 0, 0.302), collision=False)):
    part.parent = crate
crate.location = (1.5, 1.0, 0.6)
crate.rotation_euler = (0, 0, math.radians(30))
movable(crate, 12)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(-1.5, 1.0, 0.25))
movable(bpy.context.object, 0.5)
# Two copies of an instanced stool: each is a body of its own.
stools = bpy.data.collections.new('stools')
stool = box('stool', (0.4, 0.4, 0.45), (0, 0, 0.225), mass=3)
for collection in stool.users_collection:
    collection.objects.unlink(stool)
stools.objects.link(stool)
for x in (-1.0, -2.0):
    copy = bpy.data.objects.new(f'stools_{x}', None)
    copy.instance_type = 'COLLECTION'
    copy.instance_collection = stools
    copy.location = (x, -2.0, 0.0)
    bpy.context.scene.collection.objects.link(copy)
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 3.0
sun.rotation_euler = (0.6, 0.2, 0.0)
bpy.context.scene.collection.objects.link(sun)
spawn = bpy.data.objects.new('workshop_spawn', None)
bpy.context.scene.collection.objects.link(spawn)
spawn.location = (-1.0, 2.5, 0.55)
"""
    service = EnvironmentService(tmp_path / "external")
    try:
        job = service.start(GenerateEnvironment(description="Yard", authoring_code=code))
        while service.get(job.id).active:
            time.sleep(0.5)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        (variant,) = job.variants
        assert any("4 objects move when pushed" in note for note in variant.notes), variant.notes
        assert service.validate(job.id, variant.seed).passed
        asset = service.asset(job.id, variant.seed)
    finally:
        service.close()
    props = sorted((e for e in asset.entities if e.mass), key=lambda e: (e.name, e.position))
    assert [(e.name, e.mass) for e in props] == [
        ("Sphere", 0.5),
        ("crate", 12.0),
        ("stool", 3.0),
        ("stool", 3.0),
    ]
    crate, stools = props[1], props[2:]
    assert [s.position for s in stools] == [
        pytest.approx((-2.0, -2.0, 0.225), abs=1e-3),
        pytest.approx((-1.0, -2.0, 0.225), abs=1e-3),
    ]
    assert crate.position == pytest.approx((1.5, 1.0, 0.602), abs=1e-3)
    assert crate.quaternion == pytest.approx((math.cos(YAW / 2), 0, 0, math.sin(YAW / 2)), abs=1e-4)
    assert crate.size == pytest.approx((0.6, 0.6, 0.604), abs=1e-3)
    (collider,) = crate.mesh.colliders
    assert box_of(collider) is not None
    # Movable objects keep live lighting; the baked floor holds the scene's light.
    assert all(s.lighting == "live" for e in props for s in e.mesh.surfaces)
    assert any(s.lighting == "baked" for e in asset.entities if not e.mass for s in e.mesh.surfaces)
    poses = settle(editor_scene(asset), 2.0)
    pose, speed = poses[crate.id]
    assert pose[2] == pytest.approx(0.3, abs=0.01) and speed < 0.01
    for stool in stools:
        pose, speed = poses[stool.id]
        assert pose[2] == pytest.approx(0.225, abs=0.01) and speed < 0.01
