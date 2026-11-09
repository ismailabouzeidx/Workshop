"""Sculpted ground becomes MuJoCo heightfields that collide exactly (external/ground.py)."""

import mujoco
import numpy as np
import pytest
import trimesh
from workshop.external import ground as ground_module
from workshop.external.ground import build_ground, find_grounds, is_ground, rasterize
from workshop.meshes import field_heights, trimesh_mesh, validate_geometry
from workshop.scene import EntityDefinition, HeightField, MeshGeometry


def hills(x, y):
    return 0.8 * np.sin(x / 3.1) * np.cos(y / 4.3) + 0.3 * np.sin(x / 1.3 + y / 1.7)


def grid_triangles(size=40.0, cells=100, height=hills, center=(0.0, 0.0)):
    """A displaced grid as a triangle soup (T, 3, 3), faces up."""
    xs = np.linspace(-size / 2, size / 2, cells + 1) + center[0]
    ys = np.linspace(-size / 2, size / 2, cells + 1) + center[1]
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    points = np.stack([gx, gy, height(gx, gy)], axis=-1)
    a, b = points[:-1, :-1].reshape(-1, 3), points[1:, :-1].reshape(-1, 3)
    c, d = points[1:, 1:].reshape(-1, 3), points[:-1, 1:].reshape(-1, 3)
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def soup(mesh):
    return np.asarray(mesh.vertices)[np.asarray(mesh.faces)]


def test_rasterized_heights_follow_the_surface():
    triangles = grid_triangles()
    top, second = rasterize(triangles, -19.5, -19.5, 0.13, 0.13, 300, 300)
    xs = -19.5 + 0.13 * np.arange(300)
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    assert np.isfinite(top).all() and not np.isfinite(second).any()
    # Rows run along y and columns along x; flat triangles 0.4 m wide bend away from the
    # curve by millimeters.
    assert np.abs(top - hills(gx, gy)).max() < 0.02


def test_ground_heights_match_mujocos_own_rays():
    triangles = grid_triangles(size=10.0, cells=40)
    ground = build_ground(triangles, 0.25)
    field = ground.field()
    entity = EntityDefinition(
        id="land",
        name="land",
        shape="mesh",
        size=(10, 10, 2),
        position=(0, 0, 0),
        color="#808080",
        mesh=MeshGeometry(visual=ground.proxy(), heightfield=field),
    )
    spec = mujoco.MjSpec()
    from workshop.geometry import add_geometry

    add_geometry(spec.worldbody, entity, name="land", spec=spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(3)
    points = rng.uniform(-4.9, 4.9, size=(200, 2))
    hit = np.zeros(1, np.int32)
    group = np.array([0, 0, 0, 0, 0, 1], np.uint8)  # The collision shapes, not the proxy.
    rays = [
        10.0
        - mujoco.mj_ray(
            model, data, np.array([x, y, 10.0]), np.array([0, 0, -1.0]), group, 1, -1, hit
        )
        for x, y in points
    ]
    assert np.abs(np.array(rays) - ground.at(points[:, 0], points[:, 1])).max() < 1e-3
    assert (
        np.abs(ground.at(points[:, 0], points[:, 1]) - hills(points[:, 0], points[:, 1])).max()
        < 0.05
    )


def test_what_counts_as_ground():
    assert is_ground(grid_triangles())
    # A flat floor stays with the convex slabs, which are exact for it.
    assert not is_ground(grid_triangles(height=lambda x, y: 0 * x))
    # A sculpted rock is too small to be ground.
    rock = soup(trimesh.creation.icosphere(subdivisions=3, radius=0.8))
    assert not is_ground(rock)
    # A hollow under an overhang has two upward layers over much of it.
    shelf = grid_triangles(
        size=12, cells=30, height=lambda x, y: 2.0 + 0.1 * np.sin(x), center=(2, 0)
    )
    low = grid_triangles(size=12, cells=30, height=lambda x, y: 0.2 * np.sin(y))
    assert not is_ground(np.concatenate([shelf, low]))
    # A solid hill (a displaced slab with a bottom and sides) is ground: its top covers once.
    lid = grid_triangles(size=10, cells=20)
    xs = np.linspace(-5, 5, 21)
    gx, gy = np.meshgrid(xs, xs)  # Rows along y, as heightfields lay them out.
    upper = np.column_stack([gx.ravel(), gy.ravel(), hills(gx, gy).ravel()])
    lower = upper - (0, 0, 2.0)
    solid = ground_module.closed_grid(upper, lower, 21, 21)
    assert trimesh_mesh(solid).is_volume
    assert is_ground(soup(trimesh_mesh(solid)))
    assert lid.shape[0] == 800


def test_ground_parts_are_split_from_what_stands_on_them():
    land = grid_triangles(size=20, cells=40)
    boulder = soup(
        trimesh.creation.icosphere(subdivisions=2, radius=1.0).apply_translation((3, 2, 1.5))
    )
    leaves = np.concatenate(
        [
            soup(trimesh.creation.box((0.1, 0.1, 0.01)).apply_translation((x, 0, 3)))
            for x in range(8)
        ]
    )
    triangles = np.concatenate([land, boulder, leaves])
    grounds, rest = find_grounds(triangles)
    assert len(grounds) == 1 and np.array_equal(grounds[0], np.arange(len(land)))
    assert np.array_equal(rest, np.arange(len(land), len(triangles)))
    # The tag decides either way.
    assert find_grounds(triangles, forced=False)[0] == []
    forced, rest = find_grounds(boulder, forced=True)
    assert len(forced) == 1 and len(rest) == 0
    # Too small to bother with: nothing is split.
    assert find_grounds(boulder)[0] == []


def test_heightfield_round_trips_and_checks_its_samples():
    ground = build_ground(grid_triangles(size=10, cells=40), 0.1)
    field = ground.field(origin=(1.0, 2.0, 0.5))
    heights = field_heights(field)
    assert heights.shape == (field.rows, field.columns) == ground.heights.shape
    assert np.abs(heights + field.center[2] + 0.5 - ground.heights).max() < field.rise / 60000
    assert np.allclose(field.center[:2], (-1.0, -2.0), atol=1e-9)
    with pytest.raises(ValueError):
        HeightField(**{**field.model_dump(), "rows": field.rows - 1})
    flat = np.zeros((4, 4), "<u2")
    with pytest.raises(ValueError, match="highest level"):
        import base64

        HeightField(
            center=(0, 0, 0),
            half_size=(1, 1),
            rows=4,
            columns=4,
            rise=1.0,
            heights=base64.b64encode(flat.tobytes()).decode(),
        )
    proxy = trimesh_mesh(ground.proxy())
    assert proxy.is_volume and len(proxy.vertices) <= 4096
    validate_geometry(MeshGeometry(visual=ground.proxy(), heightfield=ground.field()))


def test_a_crate_rests_on_the_hills():
    from workshop.geometry import add_geometry

    ground = build_ground(grid_triangles(size=10, cells=40), 0.1)
    origin = (0.5, -0.5, 0.2)
    entity = EntityDefinition(
        id="land",
        name="land",
        shape="mesh",
        size=(10, 10, 2),
        position=origin,
        color="#808080",
        mesh=MeshGeometry(visual=ground.proxy(origin), heightfield=ground.field(origin)),
    )
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="land", pos=origin)
    add_geometry(body, entity, name="land", spec=spec)
    crate = spec.worldbody.add_body(name="crate", pos=(1.3, 0.7, 2.0))
    crate.add_freejoint()
    crate.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.3, 0.3, 0.1), mass=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.qvel[:3]) < 0.05  # At rest on the slope.
    corners = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.3, 0.3) for z in (-0.1,)])
    body_id = model.body("crate").id
    world = data.xpos[body_id] + corners @ data.xmat[body_id].reshape(3, 3).T
    gaps = world[:, 2] - ground.at(world[:, 0], world[:, 1])
    # It touches the hills at some corner and sinks into them at none.
    assert gaps.min() > -0.02 and gaps.min() < 0.03


def write_hills_export(directory, source_sha256):
    """A synthetic sandbox export of a hillside: the ground, a boulder and a tree set on
    it, a crate floating above it, a post sunk into it and visual-only grass."""
    import json

    from PIL import Image

    exported = directory / "import"
    exported.mkdir(parents=True)

    def standing(mesh, x, y, offset=0.0):
        low = mesh.bounds[0][2]
        return mesh.apply_translation((x, y, float(hills(x, y)) - low + offset))

    land = grid_triangles(size=30, cells=120)
    boulder = standing(trimesh.creation.icosphere(subdivisions=2, radius=0.6), 4, 3, -0.15)
    trunk = standing(trimesh.creation.cylinder(radius=0.2, height=3.0, sections=16), -4, 5)
    crate = standing(trimesh.creation.box((0.6, 0.6, 0.6)), 6, -5, 0.3)
    post = standing(trimesh.creation.box((0.2, 0.2, 0.4)), -6, -6, -0.6)
    grass = standing(trimesh.creation.box((0.05, 0.05, 0.3)), 1, 1)
    parts = [land, *(soup(m) for m in (boulder, trunk, crate, post, grass))]
    names = ["Ground", "Boulder", "Tree", "Crate", "Post", "Grass"]
    positions = np.concatenate(parts).astype(np.float32)
    normals = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    np.savez(
        exported / "geometry.npz",
        positions=positions,
        normals=np.repeat(normals[:, None], 3, axis=1).astype(np.float32),
        uvs=np.full((len(positions), 3, 2), np.nan, np.float32),
        materials=np.concatenate(
            [np.full(len(p), 0 if i == 0 else 1, np.int32) for i, p in enumerate(parts)]
        ),
        instances=np.concatenate([np.full(len(p), i, np.int32) for i, p in enumerate(parts)]),
    )
    Image.new("RGB", (64, 64), (90, 120, 60)).save(exported / "bake-0000000000000000.png")
    color = {"alpha": 1.0, "emission": 0.0, "metallic": 0.0, "roughness": 0.8}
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
                **color,
            },
            {"name": "bark", "kind": "color", "color": [0.4, 0.3, 0.2], **color},
        ],
        "instances": [
            {
                "name": name,
                "parent": "",
                "collision": False if name == "Grass" else None,
                "ground": None,
                "visible": True,
                "triangles": len(part),
            }
            for name, part in zip(names, parts, strict=True)
        ],
        "sun": {"direction": [0.3, 0.2, -0.9], "color": [1, 1, 1], "energy": 3.0},
        "camera": None,
        "spawns": [],
        "notes": [],
        "cpu_seconds": 1.0,
    }
    (exported / "scene.json").write_text(json.dumps(scene))


def test_a_hillside_export_becomes_walkable_ground(tmp_path):
    import json

    from test_imports import import_request
    from workshop.external import importer
    from workshop.external.models import EnvironmentAsset, EnvironmentVariant
    from workshop.external.validation import validate_asset

    request = import_request(description="Hillside")
    directory = tmp_path / "environments" / "6f0e8e64-1d1a-4c3e-9a35-5c8f1d6bd1a1"
    write_hills_export(directory, request.source_sha256)
    importer.build(directory, request)
    result = json.loads((directory / "result.json").read_text())
    (variant,) = (EnvironmentVariant.model_validate(v) for v in result["variants"])
    asset = EnvironmentAsset.model_validate_json(
        (directory / "variants" / "0" / "asset.json").read_text()
    )
    fields = [e for e in asset.entities if e.mesh.heightfield is not None]
    assert len(fields) == 1 and not fields[0].mesh.colliders
    assert "heightfield" in variant.notes[1]
    # The ground's own triangles ride with its heightfield; nothing else carries them.
    assert sum(s.triangles for s in fields[0].mesh.surfaces) == 2 * 120 * 120
    # Nothing was decomposed for the ground: the other objects keep a few shapes each.
    assert variant.collision_hulls < 20
    layout = variant.layout
    # Measured where the ground comes closest: the slope rises under the crate's uphill side.
    (crate,) = [line for line in layout.floating if line.startswith("Crate floats")]
    assert 0.15 < float(crate.split()[2]) <= 0.3, layout
    (post,) = [line for line in layout.sunk if line.startswith("Post is sunk")]
    assert 0.5 < float(post.split()[3]) <= 0.65, layout  # Its base is 0.6 m down.
    # The boulder is set 0.15 m into the slope, as rocks are; the tree stands on it.
    assert not any("Boulder" in line or "Tree" in line for line in layout.lines()), layout
    # A spawn was found on the hills, standing over the ground where it is.
    ((x, y, z),) = variant.spawn_points
    assert z == pytest.approx(float(hills(x, y)) + 0.55, abs=0.05)
    report = validate_asset(asset)
    assert report.passed, report


@pytest.mark.skipif(
    __import__("os").getenv("WORKSHOP_TEST_PHYSICS") != "1",
    reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab",
)
def test_go2_stands_on_hills_in_the_editors_physics():
    import os
    import uuid

    from workshop.engine import MjlabEngine
    from workshop.meshes import triangle_mesh
    from workshop.robots import robot_definition
    from workshop.scene import EnvironmentSource, drop_scene

    ground = build_ground(grid_triangles(size=16, cells=64), 0.1)
    origin = (0.0, 0.0, 0.0)
    land = EntityDefinition(
        id="asset_0",
        name="hills",
        shape="mesh",
        size=(16, 16, 2),
        position=origin,
        color="#6b7d4a",
        mesh=MeshGeometry(visual=ground.proxy(origin), heightfield=ground.field(origin)),
    )
    x, y = 2.0, -1.0
    robot = robot_definition("unitree_go2", "go2_1", (x, y, float(ground.at(x, y)) + 0.45))
    rock = triangle_mesh(trimesh.creation.icosphere(subdivisions=1, radius=0.2))
    stone = EntityDefinition(
        id="stone",
        name="stone",
        shape="mesh",
        size=(0.4, 0.4, 0.4),
        position=(-3.0, 2.0, float(ground.at(-3.0, 2.0)) + 1.0),
        color="#808080",
        mass=2.0,
        mesh=MeshGeometry(visual=rock, colliders=(rock,)),
    )
    # Wider than the grid lets mujoco_warp hold: the physics build coarsens it.
    crate = EntityDefinition(
        id="crate",
        name="crate",
        shape="box",
        size=(0.8, 0.8, 0.8),
        position=(3.0, 3.0, float(ground.at(3.0, 3.0)) + 1.0),
        color="#a07040",
        mass=2.0,
    )
    source = EnvironmentSource(
        job_id=uuid.uuid4(),
        seed=0,
        split="train",
        description="hills",
        content_sha256="a" * 64,
        manifest_sha256="a" * 64,
        spawn_points=((x, y, float(ground.at(x, y)) + 0.55),),
        bounds=((-8, -8, -2), (8, 8, 2)),
    )
    definition = drop_scene().model_copy(
        update={
            "entities": (drop_scene().entities[0], land, robot, stone, crate),
            "source_environment": source,
        }
    )
    engine = MjlabEngine(definition, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    try:
        for _ in range(720):  # Three seconds.
            engine.step()
        states = {state.id: state for state in engine.snapshot()}
        contacts = engine.contacts()
    finally:
        engine.close()
    px, py, pz = states["go2_1"].position
    # Standing on its feet over the hills, not fallen through or onto its back.
    assert 0.2 < pz - float(ground.at(px, py)) < 0.4, (pz, ground.at(px, py))
    assert contacts >= 4
    for name in ("crate", "stone"):
        sx, sy, sz = states[name].position
        half = 0.4 if name == "crate" else 0.2
        assert half - 0.05 < sz - float(ground.at(sx, sy)) < 1.8 * half, (name, sz)


@pytest.mark.skipif(
    __import__("os").getenv("WORKSHOP_TEST_BLENDER") != "1",
    reason="Requires installed Blender and Bubblewrap",
)
def test_real_blender_hills_become_ground_a_go2_stands_on(tmp_path):
    import os
    import time

    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    service = EnvironmentService(tmp_path / "external")
    opened = service.open_session()
    try:
        built = opened.edit(
            "import bpy\nfrom workshop_blender import box, ground_at, rest_on, terrain\n"
            "hills = terrain((30, 30), relief=2.5, feature=8, flat=[(0, 0, 2.5)], seed=seed)\n"
            "for x, y in ((6, 4), (-5, 7), (8, -6)):\n"
            "    box(f'block_{x}', (1, 1, 1), (x, y, ground_at(x, y, on=hills) + 0.5))\n"
            "print('top', round(ground_at(6, 4), 3), 'ground',\n"
            "      round(ground_at(6, 4, on=hills), 3))\n"
            "print('spawn ground', round(ground_at(0, 0, on=hills), 3))\n"
            "log = box('log', (5, 0.4, 0.4), (-8, -3, 6))\n"
            "print('log drop', round(rest_on(log, hills), 3))\n"
            "spawn = bpy.data.objects.new('workshop_spawn', None)\n"
            "bpy.context.scene.collection.objects.link(spawn)\n"
            "spawn.location = (0, 0, 0.55)\n"
        )
        assert built["ok"], built["error"]
        lines = dict(line.split(" ", 1) for line in built["output"].splitlines() if line)
        top, ground = (float(v) for v in lines["top"].split()[::2])
        assert top == pytest.approx(ground + 1.0, abs=0.01)  # The block stands on the hills.
        assert float(lines["spawn"].split()[1]) == pytest.approx(0.0, abs=0.01)  # Levelled.
        assert float(lines["log"].split()[1]) > 2.0  # It fell from 6 m onto the hills.
        answer, images = opened.look(("robot", "corner"), (), "quick")
        assert len(images) == 2
        job = service.start(
            GenerateEnvironment(
                description="Hills", authoring_code=opened.replay(), look="materials"
            )
        )
        while service.get(job.id).active:
            time.sleep(0.5)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        (variant,) = job.variants
        assert any("heightfield" in note for note in variant.notes), variant.notes
        assert not variant.layout.floating and not variant.layout.sunk, variant.layout
        report = service.validate(job.id, variant.seed)
        assert report.passed, report
        asset = service.asset(job.id, variant.seed)
        assert sum(e.mesh.heightfield is not None for e in asset.entities) == 1
    finally:
        opened.close()
        service.close()
    if os.getenv("WORKSHOP_TEST_PHYSICS") != "1":
        return
    from workshop.engine import MjlabEngine
    from workshop.robots import robot_definition
    from workshop.scene import drop_scene

    spawn = asset.source.spawn_points[0]
    robot = robot_definition("unitree_go2", "go2_1", spawn)
    definition = drop_scene().model_copy(
        update={
            "entities": (drop_scene().entities[0], *asset.entities, robot),
            "source_environment": asset.source,
        }
    )
    engine = MjlabEngine(definition, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    try:
        for _ in range(480):
            engine.step()
        (state,) = [s for s in engine.snapshot() if s.id == "go2_1"]
        contacts = engine.contacts()
    finally:
        engine.close()
    assert 0.2 < state.position[2] - (spawn[2] - 0.55) < 0.4 and contacts >= 4
