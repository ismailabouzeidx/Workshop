"""Worlds composed in MuJoCo: structures, surfaces, catalog models, looks and checks."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call
from test_session import TestEngine
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import LanguageRequest
from workshop.agents.runtime import AgentRuntime
from workshop.assets import AssetStore
from workshop.projects import ProjectDocument
from workshop.scene import LightDefinition, drop_scene
from workshop.session import SimulationSession
from workshop.worlds import compose, look, sky, structures, views
from workshop.worlds.check import check
from workshop.worlds.convert import catalog_ratio, linear_to_srgb
from workshop.worlds.structures import Opening, StructureSpec
from workshop.worlds.surfaces import matter_of


def scene_with(*entities):
    base = drop_scene()
    return base.model_copy(update={"entities": (base.entities[0], *entities)})


def test_every_structure_is_convex_solids_within_the_collider_limit():
    specs = {
        "floor": StructureSpec(size=(6, 4)),
        "wall": StructureSpec(length=5, openings=(Opening(offset=1.5, width=1.0),)),
        "room": StructureSpec(
            size=(5, 4),
            openings=(Opening(wall="+x"), Opening(wall="-y", width=1.2, height=1.2, sill=0.9)),
            ceiling=True,
        ),
        "platform": StructureSpec(size=(2, 2), height=0.3),
        "stairs": StructureSpec(steps=6, rise=0.1, run=0.3),
        "ramp": StructureSpec(length=3, rise=0.4),
        "spiral_ramp": StructureSpec(radius=2.5, width=1.3, turns=1.5, rise=2.0),
        "spiral_stairs": StructureSpec(radius=2.0, width=1.0, turns=1, rise=1.2, steps=16),
        "column": StructureSpec(radius=0.2, height=3),
        "plaza": StructureSpec(radius=6, curb=0.1),
        "bed": StructureSpec(shape="rect", size=(3, 1.5), rise=0.15),
    }
    for kind, spec in specs.items():
        solids = structures.solids(kind, spec)
        assert 1 <= len(solids) <= structures.MAX_SOLIDS
        assert {s.part for s in solids} <= set(structures.parts(kind))
        low, high = structures.extent(solids)
        assert low[2] >= -0.2 and high[2] > 0
    # A doorway leaves the wall open from the floor to its top; a window keeps its sill.
    wall = structures.solids(
        "wall", StructureSpec(length=4, openings=(Opening(offset=1, width=1),))
    )
    assert len(wall) == 3  # Left of the door, above it, right of it.
    with pytest.raises(ValueError, match="solids"):
        structures.solids("spiral_ramp", StructureSpec(turns=5, segments=64))


def test_textures_stand_upright_on_walls_and_lie_flat_on_floors():
    solid = structures.box((0, 0, 0), (2, 0.2, 3), "walls")
    triangles, normals, uvs = structures.surface_triangles([solid], tile=1.0)
    side = np.flatnonzero(np.abs(normals[:, 0, 1]) > 0.9)
    for index in side:
        heights, vs = triangles[index][:, 2], uvs[index][:, 1]
        # v rises with height, at one repeat per meter.
        assert np.allclose(np.diff(vs), np.diff(heights))
    top = np.flatnonzero(normals[:, 0, 2] > 0.9)
    assert np.allclose(uvs[top][..., 0], triangles[top][..., 0])


def test_a_spiral_ramp_climbs_steadily_around_its_column(tmp_path):
    store = AssetStore(tmp_path / "assets")
    spec = StructureSpec(radius=2.5, width=1.2, turns=1.0, rise=1.5, segments=24, rail=0.3)
    entity = compose.structure_entity(store, "spiral", "spiral_ramp", spec, (0, 0, 0), 0, {})
    middle = 2.5 - 0.6
    heights = []
    for k in range(1, 23):
        angle = 2 * math.pi * (k + 0.5) / 24
        x, y = middle * math.cos(angle), middle * math.sin(angle)
        heights.append(compose.support_height((entity,), x, y))
    assert all(b > a for a, b in zip(heights, heights[1:], strict=False))
    assert heights[-1] == pytest.approx(1.5 * 22.5 / 24, abs=0.02)
    # The column fills the middle up past the top.
    assert compose.support_height((entity,), 0, 0) > 1.5
    assert ProjectDocument.supported_scene(scene_with(entity))


def test_structures_and_painted_ground_collide_in_mujoco(tmp_path):
    from workshop.geometry import entity_spec
    from workshop.scene import EntityDefinition
    from workshop.terrain import add_world_geometry

    store = AssetStore(tmp_path / "assets")
    platform = compose.structure_entity(
        store,
        "deck",
        "platform",
        StructureSpec(size=(1, 1), height=0.3),
        (0, 0, 0),
        0,
        {"floor": "#7a6a55"},
    )
    ground = compose.ground_entity(store, drop_scene().entities[0], "#556644")
    crate = EntityDefinition(
        id="crate",
        name="Crate",
        shape="box",
        size=(0.2, 0.2, 0.2),
        position=(0, 0, 0.6),
        color="#aa8844",
        mass=1,
    )
    scene = drop_scene().model_copy(update={"entities": (ground, platform, crate)})
    ProjectDocument.supported_scene(scene)
    spec = mujoco.MjSpec()
    add_world_geometry(spec, scene, None)
    frame = spec.worldbody.add_frame()
    spec.attach(entity_spec(crate), prefix="crate/", frame=frame)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    # The crate rests on the platform's top, 0.3 m up, not on the ground.
    assert data.body("crate/body").xpos[2] == pytest.approx(0.4, abs=0.01)
    # Paint keeps the surface's matter: the default solid's friction.
    assert platform.friction == matter_of().friction


def test_support_heights_stand_models_on_what_is_under_them(tmp_path):
    store = AssetStore(tmp_path / "assets")
    table = compose.structure_entity(
        store, "table", "platform", StructureSpec(size=(1, 0.6), height=0.75), (2, 0, 0), 30, {}
    )
    assert compose.support_height((table,), 2, 0) == pytest.approx(0.75)
    assert compose.support_height((table,), 0, 0) == 0.0
    # Below a height, the floor under the table counts instead of its top.
    assert compose.support_height((table,), 2, 0, below=0.5) == 0.0
    # A movable table carries only what is placed on it by name.
    loose = table.model_copy(update={"mass": 20.0})
    assert compose.support_height((loose,), 2, 0) == 0.0
    assert compose.support_height((loose,), 2, 0, movable=True) == pytest.approx(0.75)


def test_training_starts_on_a_rooms_floor_and_an_arms_things_on_its_table(tmp_path):
    from workshop.scene import drop_scene
    from workshop.training.floors import floor_under, support_under

    store = AssetStore(tmp_path / "assets")
    room = compose.structure_entity(
        store,
        "room",
        "room",
        StructureSpec(size=(5, 4), height=2.6, ceiling=True),
        (0, 0, 0),
        0,
        {},
    )
    table = compose.structure_entity(
        store, "table", "platform", StructureSpec(size=(1, 0.6), height=0.75), (1, 1, 0), 0, {}
    )
    scene = drop_scene().model_copy(update={"entities": (room, table)})
    # Segmentation names each structure by its kind.
    assert (room.label, table.label) == ("room", "platform")
    # A robot stands on the room's floor, never on a table or the ceiling.
    assert floor_under(scene, 0, 0) == pytest.approx(structures.FLOOR_LIFT)
    assert floor_under(scene, 1, 1) == pytest.approx(structures.FLOOR_LIFT)
    # An arm's things stand on the table under them, up to the arm's own height.
    assert support_under(scene, 1, 1, below=0.8) == pytest.approx(0.75)
    assert support_under(scene, 1, 1, below=0.5) == pytest.approx(structures.FLOOR_LIFT)


def test_models_stand_on_a_rooms_floor_not_on_its_roof(tmp_path):
    store = AssetStore(tmp_path / "assets")
    spec = StructureSpec(size=(5, 4), height=2.6, thickness=0.15, ceiling=True)
    room = compose.structure_entity(store, "room", "room", spec, (0, 0, 0), 0, {})
    assert compose.support_height((room,), 0.5, 0.5) == pytest.approx(structures.FLOOR_LIFT)
    # The walls rise through the ceiling, so no seam lets light in along their tops.
    walls = [s for s in structures.solids("room", spec) if s.part == "walls"]
    assert min(s.points[:, 2].max() for s in walls) == pytest.approx(2.6 + 0.15)


def test_check_reports_overlaps_floating_props_and_uneven_starts(tmp_path):
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition

    store = AssetStore(tmp_path / "assets")
    a = compose.structure_entity(
        store, "a", "platform", StructureSpec(size=(1, 1), height=0.5), (0, 0, 0), 0, {}
    )
    b = compose.structure_entity(
        store, "b", "platform", StructureSpec(size=(1, 1), height=0.5), (0.5, 0, 0), 0, {}
    )
    floating = EntityDefinition(
        id="crate",
        name="Crate",
        shape="box",
        size=(0.3, 0.3, 0.3),
        position=(3, 3, 1.5),
        color="#aa8844",
        mass=2,
    )
    # Half on platform b's edge, half over the floor.
    robot = robot_definition("unitree_go2", "go2_1", (1.1, 0, 0.9))
    report = check(scene_with(a, b, floating, robot).model_copy(update={"next_robot": 2}))
    text = " ".join(report["problems"])
    assert "a and b overlap" in text
    assert "crate moved" in text and "dropped" in text
    assert "go2_1 starts on uneven ground" in text
    assert not report["ok"]
    assert report["budgets"]["entities"] == 5


def test_world_check_reports_internal_partition_contacts_and_flags_edited_parts(tmp_path):
    from types import SimpleNamespace

    from test_variety import variant

    source = variant(1, 6, (0, 0, 0.55)).source_environment
    part = compose.structure_entity(
        AssetStore(tmp_path / "assets"),
        "asset_0",
        "platform",
        StructureSpec(size=(1, 1), height=0.5),
        (0, 0, 0),
        0,
        {},
    )
    other = part.model_copy(update={"id": "asset_1", "position": (0.5, 0, 0)})
    original = SimpleNamespace(source=source, entities=(part, other))
    environments = SimpleNamespace(asset=lambda job, seed: original)
    scene = scene_with(part, other).model_copy(update={"source_environment": source})
    report = check(scene, 0.02, environments=environments)
    assert report["ok"] and any("original static layout" in note for note in report["notes"])
    moved = other.model_copy(update={"position": (0.4, 0, 0)})
    edited = scene.model_copy(update={"entities": (scene.entities[0], part, moved)})
    assert "asset_0 and asset_1 overlap" in " ".join(
        check(edited, 0.02, environments=environments)["problems"]
    )


def test_lamps_are_raised_to_daylight_exposure_and_spots_keep_their_lumens():
    point = LightDefinition(id="p", kind="point", intensity=800)
    narrow = LightDefinition(id="s", kind="spot", intensity=800, cutoff=20)
    wide = LightDefinition(id="w", kind="spot", intensity=800, cutoff=60)
    assert look.candela(point) == pytest.approx(800 / (4 * math.pi) * look.LAMP_GAIN)
    # The same lumens in a narrower cone are brighter along it.
    assert look.candela(narrow) > look.candela(wide) > look.candela(point)


def test_a_sky_cube_and_its_sun_come_from_the_equirectangular_image():
    height, width = 64, 128
    hdr = np.full((height, width, 3), 0.5, np.float32)
    # A small, very bright sun 30 degrees above the horizon, toward -y (u = 0.75).
    row, column = int((90 - 30) / 180 * height), int(0.75 * width)
    hdr[row - 1 : row + 1, column - 1 : column + 1] = 5000.0
    cross = sky.cube_cross(hdr, 16)
    assert cross.shape == (48, 64, 3)
    toward, irradiance = sky.find_sun(hdr, float(np.percentile(cross, 99.5)))
    assert irradiance > 0
    assert toward[2] == pytest.approx(math.sin(math.radians(30)), abs=0.1)
    assert toward[1] < -0.7


def test_catalog_conventions_scale_and_encode_like_the_blender_importer():
    # Objaverse files have no unit: the longest side becomes the catalog's.
    assert catalog_ratio(
        {"dimensions_m": [1, 2, 0.5], "exact_size": True}, np.array([10, 20, 5])
    ) == (pytest.approx(0.1))
    # Others only when grossly off in every direction.
    assert catalog_ratio({"dimensions_m": [1, 2, 0.5]}, np.array([1.1, 2.1, 0.6])) == 1.0
    assert catalog_ratio({"dimensions_m": [1, 2, 0.5]}, np.array([10, 20, 5])) == pytest.approx(0.1)
    assert linear_to_srgb(0.0) == 0 and linear_to_srgb(1.0) == pytest.approx(1.0)
    assert linear_to_srgb(0.18) == pytest.approx(0.461, abs=0.002)


def test_matter_is_read_from_names():
    assert matter_of("Sofa 02").name == "fabric"
    # A material word wins over a thing's; brands and colours say nothing.
    assert matter_of("Bottle Green Velvet Sofa").name == "fabric"
    assert matter_of("Stone & Beam Walnut Coffee Table").name == "wood"
    assert matter_of("Glass Bottle").name == "glass"
    assert matter_of("Ceramic Vase 01").name == "ceramic"
    assert matter_of("Wooden Crate").name == "wood"
    assert matter_of("Food Apple 01").name == "produce"
    assert matter_of("Mystery thing").name == "solid"
    with pytest.raises(ValueError, match="Unknown matter"):
        matter_of(name="cheese")


def test_views_stand_inside_walls_and_look_from_the_robot(tmp_path):
    from workshop.robots import robot_definition
    from workshop.scene import EntityState, Snapshot

    store = AssetStore(tmp_path / "assets")
    room = compose.structure_entity(
        store, "room", "room", StructureSpec(size=(6, 5), height=2.7), (0, 0, 0), 0, {}
    )
    robot = robot_definition("unitree_go2", "go2_1", (1.0, 0.5, 0.3))
    scene = scene_with(room, robot).model_copy(update={"next_robot": 2})
    snapshot = Snapshot(
        device="cpu",
        scene=scene,
        entities=(EntityState(id="go2_1", position=(1.0, 0.5, 0.3)),),
    )

    def walls(point, direction):
        # Rays end where they leave the room's inside.
        distances = []
        for axis, half in ((0, 3.0), (1, 2.5)):
            if abs(direction[axis]) > 1e-9:
                edge = half if direction[axis] > 0 else -half
                distances.append((edge - point[axis]) / direction[axis])
        return min(distances)

    found = {
        name: (eye, target)
        for name, eye, target, _ in views.cameras(
            snapshot, "go2_1", ["robot", "corner", "overview"], walls
        )
    }
    eye, target = found["robot"]
    assert eye[0] > 1.0 and target[0] > eye[0]  # In front of the robot, looking ahead.
    corner, _ = found["corner"]
    assert abs(corner[0]) < 3.0 and abs(corner[1]) < 2.5  # Inside the walls.
    overview, _ = found["overview"]
    assert overview[2] > 2.7
    with pytest.raises(ValueError, match="Unknown view"):
        views.cameras(snapshot, "go2_1", ["sideways"])


def test_language_world_tools_compose_a_lit_room(tmp_path):
    session = SimulationSession(engine_factory=TestEngine, assets=AssetStore(tmp_path / "assets"))
    session.submit("prepare").result(5)
    first = session.snapshot()
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "world"}),
            call(
                "add_structure",
                {
                    "scene_version": 0,
                    "id": "room",
                    "kind": "room",
                    "size": [5, 4],
                    "openings": [{"wall": "+x", "width": 1.0}],
                    "surfaces": {"floor": "#8a6f50", "walls": "#e8e2d8"},
                },
            ),
            call("set_surface", {"scene_version": 1, "target": "ground", "look": "#55663f"}),
            call(
                "add_light",
                {
                    "scene_version": 2,
                    "lights": [
                        {
                            "id": "ceiling",
                            "kind": "point",
                            "position": [0, 0, 2.4],
                            "intensity": 1500,
                        }
                    ],
                },
            ),
            call("set_atmosphere", {"scene_version": 3, "exposure": 0.5, "bloom": 0.1}),
            call(
                "set_surface",
                {"scene_version": 4, "target": "room", "part": "walls", "look": "#c0c8d0"},
            ),
            call(
                "add_object",
                {
                    "scene_version": 5,
                    "id": "crate",
                    "shape": "box",
                    "size": [0.4, 0.4, 0.4],
                    "position": [1, 1, 0.2],
                },
            ),
            call(
                "set_surface",
                {"scene_version": 6, "target": ["crate", "ground"], "look": "#8a6f50"},
            ),
            call("check_world", {}),
            call("list_objects", {}),
            AIMessage(content="The room is built and lit."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(
            LanguageRequest(
                scene_id=first.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Build a lit room.",
            )
        )
        wait_for(lambda: not runtime.working, timeout=60)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        scene = session.snapshot().scene
        room = next(e for e in scene.entities if e.id == "room")
        assert room.shape == "mesh" and len(room.mesh.colliders) >= 5
        assert json.loads(room.recipe)["surfaces"]["walls"]["look"] == "#c0c8d0"
        ground = next(e for e in scene.entities if e.shape == "plane")
        assert ground.mesh is not None and ground.mesh.surfaces
        assert [light.id for light in scene.look.lights] == ["ceiling"]
        assert scene.look.atmosphere.exposure == 0.5
        crate = next(e for e in scene.entities if e.id == "crate")
        assert crate.mesh.surfaces[0].tint[:3] == ground.mesh.surfaces[0].tint[:3]
        # Edits answer with a short receipt rather than the whole scene.
        receipt = record.stages[-3].result
        assert receipt["targets"] == ["crate", "ground"] and "scene" not in receipt
        assert {"id": "crate", "kind": "box"}.items() <= receipt["entities"][-1].items()
        report = record.stages[-2].result
        # The playground's drop cube and sphere hang in the air until physics drops them.
        assert any("cube moved" in problem for problem in report["problems"])
        # Every object with what it is, numbered as segmentation numbers its pixels.
        listed = record.stages[-1].result
        rows = {row["id"]: row for row in listed["objects"]}
        assert [row["value"] for row in listed["objects"]] == list(
            range(1, len(listed["objects"]) + 1)
        )
        assert rows["room"]["label"] == "room" and rows["room"]["kind"] == "structure:room"
        assert rows["crate"]["label"] == "box" and not rows["crate"]["movable"]
        assert rows["sphere"]["movable"] and rows["sphere"]["mass_kg"] == 0.5
        assert json.loads(Path(listed["file"]).read_text())["objects"] == listed["objects"]
    finally:
        runtime.close()
        session.close()


def test_hills_rise_beyond_a_flat_middle_and_hold_what_stands_on_them(tmp_path):
    from workshop.scene import drop_scene
    from workshop.terrain import add_world_geometry
    from workshop.worlds.hills import SUNK, hills_entity

    store = AssetStore(tmp_path / "assets")
    hills = hills_entity(store, "hills", "#6d7a4a", clear=10, height=5, reach=40, seed=3)
    # The default reach runs past the 64 m meshes may span; the heightfield may.
    from workshop.meshes import validate_geometry

    far_hills = hills_entity(store, "far", "#6d7a4a", reach=100)
    assert validate_geometry(far_hills.mesh).heightfield.half_size == (100.0, 100.0)
    assert hills.label == "hills" and hills.mesh.heightfield is not None
    # Under the flat middle the ground plane is the floor; far out the hills stand up.
    assert compose.support_height((hills,), 0, 0) == 0.0
    far = compose.support_height((hills,), 30, 5)
    assert 0.5 < far <= 5 + 1e-6
    field = hills.mesh.heightfield
    assert field.center[2] == pytest.approx(-SUNK, abs=1e-3)
    # A ball dropped far out comes to rest on the slope, at the height placement reads.
    scene = drop_scene().model_copy(update={"entities": (drop_scene().entities[0], hills)})
    spec = mujoco.MjSpec()
    add_world_geometry(spec, scene)
    body = spec.worldbody.add_body(pos=[30, 5, far + 1.0])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.2, 0, 0], mass=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(400):
        mujoco.mj_step(model, data)
    assert data.qpos[2] - 0.2 == pytest.approx(far, abs=0.35)
    # A rock set on the slope sits into the uphill side, as on real ground: no overlap.
    from workshop.worlds.check import check

    rock = compose.structure_entity(
        store, "rock", "platform", StructureSpec(size=(1, 1), height=0.6), (30, 5, far - 0.2), 0, {}
    )
    ground = drop_scene().entities[0]
    report = check(drop_scene().model_copy(update={"entities": (ground, hills, rock)}), 0.2)
    assert not any("overlap" in problem for problem in report["problems"]), report["problems"]
    # Views frame what stands in the flat middle, not the hills or the rock out on them,
    # and a corner view stands inside that middle.
    from workshop.scene import Snapshot
    from workshop.worlds.views import bounds, cameras

    benches = tuple(
        compose.structure_entity(
            store, f"bench{i}", "platform", StructureSpec(size=(1, 1), height=0.5), (x, y, 0), 0, {}
        )
        for i, (x, y) in enumerate(((9.5, 0), (-9.5, 0), (0, -9.5)))
    )
    world = drop_scene().model_copy(update={"entities": (ground, hills, rock, *benches)})
    low, high = bounds(world)
    assert np.all(np.abs(low[:2]) < 11) and np.all(high[:2] < 11)
    ((_, eye, _, _),) = cameras(Snapshot(device="cpu", scene=world, entities=()), None, ["corner"])
    # Not out on the rim, where the edge the hills meet the ground at fills the picture.
    assert math.hypot(eye[0], eye[1]) <= 10 - 1.5 + 1e-6 and eye[2] > 0.5


def test_a_model_on_a_slope_is_judged_from_the_base_it_stands_on(tmp_path):
    from workshop.scene import EntityDefinition, MeshGeometry, TriangleMesh
    from workshop.worlds.hills import hills_entity

    store = AssetStore(tmp_path / "assets")
    hills = hills_entity(store, "hills", "#6d7a4a", clear=10, height=5, reach=40, seed=3)
    slope = compose.support_height((hills,), 30, 5)
    assert slope > 0.5

    def tree(entity_id, z):
        # Its convex parts bulge 5 cm below its base, as a decomposed trunk's flare does.
        corners = [[x, y, h] for x in (-0.3, 0.3) for y in (-0.3, 0.3) for h in (-0.05, 3.0)]
        mesh = compose.collider(corners)
        part = TriangleMesh(vertices=mesh.vertices, faces=mesh.faces)
        return EntityDefinition(
            id=entity_id,
            name="Tree",
            shape="mesh",
            size=(0.6, 0.6, 3.0),
            position=(30, 5, z),
            color="#556b2f",
            mesh=MeshGeometry(visual=part, colliders=(part,)),
            source="test:tree",
            recipe=json.dumps({"model": "test:tree"}),
        )

    ground = drop_scene().entities[0]
    for entity, found in ((tree("standing", slope), []), (tree("high", slope + 0.5), ["floats"])):
        scene = drop_scene().model_copy(update={"entities": (ground, hills, entity)})
        problems = [p for p in check(scene, 0.2)["problems"] if p.startswith(entity.id)]
        assert [word for word in ("floats", "sunk") if any(word in p for p in problems)] == found


def test_a_flat_piece_of_a_model_becomes_a_thin_solid():
    from workshop.external.colliders import FLAT_HULL, hull_mesh

    # A board's top or a rug: four points in a plane enclose nothing until thickened.
    square = np.array([[x, y, 0.0] for x in (0, 1) for y in (0, 1)])
    mesh = hull_mesh(square)
    assert mesh.is_volume and np.ptp(mesh.vertices[:, 2]) == pytest.approx(FLAT_HULL)
    # A rod's points in a line are thickened both ways.
    assert hull_mesh(np.array([[x, 0.0, 0.0] for x in (0, 0.5, 1)])).is_volume


def test_a_thing_stands_on_the_lowest_top_it_fits_under(tmp_path):
    from workshop.scene import EntityDefinition, MeshGeometry, TriangleMesh

    def block(low, high):
        corners = [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
        mesh = compose.collider(corners)
        return TriangleMesh(vertices=mesh.vertices, faces=mesh.faces)

    # A counter run: the worktop at 0.9 m and wall cabinets from 1.4 m to 2.0 m over it.
    counter = EntityDefinition(
        id="counter",
        name="Counter",
        shape="mesh",
        size=(2, 0.6, 2),
        position=(0, 0, 0),
        color="#888888",
        mesh=MeshGeometry(
            visual=block((-1, -0.3, 0), (1, 0.3, 0.9)),
            colliders=(block((-1, -0.3, 0), (1, 0.3, 0.9)), block((-1, -0.3, 1.4), (1, 0.3, 2.0))),
        ),
    )
    assert compose.resting_height(counter, 0, 0, 0.3) == pytest.approx(0.9)
    # Too tall for the gap under the cabinets, it goes on top of them.
    assert compose.resting_height(counter, 0, 0, 0.6) == pytest.approx(2.0)
    assert compose.resting_height(counter, 3, 0, 0.3) == 0.0
    # Under a tree a thing stands on the ground, not on the canopy; a log still holds it.
    canopy = counter.model_copy(
        update={"id": "tree", "recipe": json.dumps({"model": "tree", "matter": "plant"})}
    )
    assert compose.support_height((canopy,), 0, 0) == 0.0
    log = canopy.model_copy(update={"recipe": json.dumps({"model": "log", "matter": "wood"})})
    assert compose.support_height((log,), 0, 0) == pytest.approx(2.0)
    table = EntityDefinition(
        id="table",
        name="Table",
        shape="box",
        size=(1, 1, 0.75),
        position=(2, 0, 0.375),
        color="#888888",
    )
    assert compose.box_top(table, 2.2, 0.1) == pytest.approx(0.75)
    assert compose.box_top(table, 0, 0) == 0.0


def test_check_takes_generated_hurdles_as_one_piece_of_ground():
    from workshop.scene import TerrainDefinition, drop_scene
    from workshop.worlds.check import check

    ground = drop_scene().entities[:1]
    terrain = TerrainDefinition(kind="hurdles", hurdle_height=0.25)
    report = check(drop_scene().model_copy(update={"terrain": terrain, "entities": ground}), 0.5)
    # The generator's bars meet at each ring's corners; that is no overlap to fix.
    assert report["ok"], report["problems"]


def test_plazas_and_beds_stand_up_from_the_ground_and_reach_into_it():
    from workshop.training.floors import SLAB

    for kind, spec in (
        ("plaza", StructureSpec(radius=5)),
        ("plaza", StructureSpec(shape="rect", size=(8, 6), curb=0.12)),
        ("bed", StructureSpec(radius=1.5, rise=0.2)),
        ("bed", StructureSpec(shape="rect", size=(4, 1), rise=0.02)),
    ):
        solids = structures.solids(kind, spec)
        top = max(float(s.points[:, 2].max()) for s in solids if s.part in ("paving", "soil"))
        assert top >= SLAB
        assert all(float(s.points[:, 2].min()) < 0 for s in solids)
    beds = structures.solids("bed", StructureSpec(radius=1.5, rise=0.2))
    soil = next(s for s in beds if s.part == "soil")
    assert float(soil.points[:, 2].max()) == pytest.approx(0.2)
    # The edging stands at least 5 cm above the soil all round.
    edges = [s for s in beds if s.part == "edging"]
    assert len(edges) == structures.EDGE_SEGMENTS
    assert min(float(s.points[:, 2].max()) for s in edges) == pytest.approx(0.25)


def test_a_model_stands_on_a_bed_s_soil(tmp_path):
    store = AssetStore(tmp_path / "assets")
    bed = compose.structure_entity(
        store, "bed", "bed", StructureSpec(radius=1.5, rise=0.2), (3.0, 0.0, 0.0), 0.0, {}
    )
    assert compose.support_height([bed], 3.0, 0.3) == pytest.approx(0.2, abs=1e-3)
    assert compose.support_height([bed], 6.0, 0.0) == 0.0


def test_the_check_names_the_largest_open_ground():
    from workshop.scene import EntityDefinition
    from workshop.worlds.check import open_ground

    def rock(name, x, y):
        return EntityDefinition(
            id=name, name=name, shape="box", size=(1, 1, 1), position=(x, y, 0.5), color="#777777"
        )

    corners = [rock(f"rock{i}", x, y) for i, (x, y) in enumerate(((-10, -10), (10, 10)))]
    scene = scene_with(*corners)
    ((x, y), radius), *_ = open_ground(scene, list(scene.entities))
    assert math.hypot(x, y) < 1.5 and radius == pytest.approx(10, abs=1.0)
    crowded = scene_with(*corners, rock("middle", 0, 0))
    ((x, y), smaller), *_ = open_ground(crowded, list(crowded.entities))
    assert smaller < radius and math.hypot(x, y) > 2
