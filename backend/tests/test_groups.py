"""Groups: one static model standing as many copies, each an object of its own."""

import json
import math

import pytest
import trimesh
from workshop.projects import create_project, open_project, save_project
from workshop.scene import (
    CopyPose,
    EntityDefinition,
    MeshGeometry,
    TriangleMesh,
    drop_scene,
    expanded,
)


def cube(side=0.4):
    box = trimesh.creation.box(extents=(side, side, side))
    box.apply_translation((0, 0, side / 2))  # Models stand on their base.
    return TriangleMesh(vertices=box.vertices.tolist(), faces=box.faces.tolist())


def group(copies, **changes):
    part = cube()
    return EntityDefinition(
        **{
            "id": "crates",
            "name": "Crate",
            "label": "crate",
            "shape": "mesh",
            "size": (0.4, 0.4, 0.4),
            "position": (0.0, 0.0, 0.0),
            "color": "#a0703c",
            "mesh": MeshGeometry(visual=part, colliders=(part,)),
            "copies": tuple(copies),
            **changes,
        }
    )


def test_a_group_expands_into_objects_with_their_own_ids_and_world_poses():
    turned = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # 90° about z.
    crates = group(
        [CopyPose(number=1, position=(1, 0, 0)), CopyPose(number=4, position=(0, 2, 0.5), yaw=90)],
        position=(10.0, 0.0, 0.0),
        quaternion=turned,
    )
    first, second = expanded([crates])
    assert (first.id, second.id) == ("crates#1", "crates#4")
    assert first.position == pytest.approx((10, 1, 0), abs=1e-9)
    assert second.position == pytest.approx((8, 0, 0.5), abs=1e-9)
    assert first.quaternion == pytest.approx(turned)
    assert second.quaternion == pytest.approx((0, 0, 0, 1), abs=1e-9)  # 180° about z.
    assert first.copies == () and first.mesh is crates.mesh and first.label == "crate"
    single = drop_scene().entities[0]
    assert expanded([single]) == [single]


@pytest.mark.parametrize(
    "changes",
    [
        {"mass": 2.0},
        {"copies": tuple(CopyPose(number=1, position=(x, 0, 0)) for x in (0, 1))},
    ],
)
def test_only_static_models_with_distinct_numbers_form_groups(tmp_path, changes):
    project = create_project(tmp_path, "Groups")
    scene = project.document.scene
    entity = group([CopyPose(number=1, position=(0, 0, 0))]).model_copy(update=changes)
    with pytest.raises(ValueError):
        save_project(project, scene.model_copy(update={"entities": (*scene.entities, entity)}))


def test_projects_with_groups_save_as_version_3_and_others_as_version_2(tmp_path):
    project = create_project(tmp_path, "Groups")
    scene = project.document.scene
    plain = save_project(project, scene)
    payload = json.loads(plain.file.read_text())
    assert payload["schema_version"] == 2
    assert all("copies" not in entity for entity in payload["scene"]["entities"])
    crates = group([CopyPose(number=n, position=(n, 0, 0)) for n in range(1, 4)])
    with_group = scene.model_copy(update={"entities": (*scene.entities, crates)})
    grouped = save_project(project, with_group)
    assert json.loads(grouped.file.read_text())["schema_version"] == 3
    assert open_project(grouped.file).document.scene.entities[-1].copies == crates.copies


def test_scenes_past_the_shape_budget_are_refused(tmp_path):
    from workshop.projects import MAX_SCENE_GEOMS

    project = create_project(tmp_path, "Groups")
    scene = project.document.scene
    # Each copy is a surface proxy and a collision shape: two shapes.
    many = group([CopyPose(number=n, position=(n % 40, n // 40, 0)) for n in range(1, 1001)])
    crowd = [
        many.model_copy(update={"id": f"crates_{i}"}) for i in range(MAX_SCENE_GEOMS // 2000 + 1)
    ]
    with pytest.raises(ValueError, match="shapes"):
        save_project(project, scene.model_copy(update={"entities": (*scene.entities, *crowd)}))


def test_scenes_hold_many_static_entities_but_fewer_movable_ones(tmp_path):
    from workshop.scene import MAX_MOVING_ENTITIES, MAX_SCENE_ENTITIES

    project = create_project(tmp_path, "Groups")
    scene = project.document.scene
    crate = group([CopyPose(number=1, position=(0, 0, 0))]).model_copy(update={"copies": ()})
    room = MAX_SCENE_ENTITIES - len(scene.entities)

    def crates(count, **changes):
        return [
            crate.model_copy(
                update={"id": f"crate_{i}", "position": (i % 20, i // 20, 0.1), **changes}
            )
            for i in range(count)
        ]

    save_project(project, scene.model_copy(update={"entities": (*scene.entities, *crates(room))}))
    with pytest.raises(ValueError, match=f"holds {MAX_SCENE_ENTITIES} entities.*one group"):
        save_project(
            project, scene.model_copy(update={"entities": (*scene.entities, *crates(room + 1))})
        )
    with pytest.raises(ValueError, match=f"holds {MAX_MOVING_ENTITIES} movable"):
        save_project(
            project,
            scene.model_copy(
                update={"entities": (*scene.entities, *crates(MAX_MOVING_ENTITIES, mass=1.0))}
            ),
        )


def world_with(*entities):
    scene = drop_scene()
    return scene.model_copy(update={"entities": (scene.entities[0], *entities)})


def test_copies_are_bodies_of_their_own_that_share_the_group_assets():
    import mujoco
    from workshop.terrain import add_world_geometry

    def compiled(count):
        spec = mujoco.MjSpec()
        crates = group([CopyPose(number=n, position=(n, 0, 0)) for n in range(1, count + 1)])
        add_world_geometry(spec, world_with(crates))
        return spec.compile()

    one, three = compiled(1), compiled(3)
    assert one.nmesh == three.nmesh  # The copies reuse the first copy's meshes.
    bodies = [three.body(i).name for i in range(three.nbody)]
    assert {"crates#1", "crates#2", "crates#3"} <= set(bodies)
    hull = three.geom("crates#3_collision_1")
    assert hull.contype == 1 and three.body(int(hull.bodyid[0])).name == "crates#3"
    assert three.body("crates#3").pos.tolist() == pytest.approx([3, 0, 0])


def test_ground_cover_groups_are_left_out_of_models_that_draw_nothing():
    import mujoco
    from workshop.terrain import add_world_geometry

    part = cube()
    flowers = group(
        [CopyPose(number=n, position=(n, 0, 0)) for n in range(1, 4)],
        id="flowers",
        mesh=MeshGeometry(visual=part),
    )
    spec = mujoco.MjSpec()
    add_world_geometry(spec, world_with(flowers))
    model = spec.compile()
    assert not any(model.body(i).name.startswith("flowers") for i in range(model.nbody))


def test_each_copy_is_a_list_objects_row_of_its_own():
    from workshop.scene import Snapshot
    from workshop.worlds.tools import objects_of

    crates = group([CopyPose(number=n, position=(n, 0, 0)) for n in (1, 2, 7)])
    scene = world_with(crates)
    rows = objects_of(Snapshot(device="cpu", scene=scene, entities=scene.initial_states()))
    assert [row["id"] for row in rows] == ["ground", "crates#1", "crates#2", "crates#7"]
    assert [row["value"] for row in rows] == [1, 2, 3, 4]
    assert rows[3]["group"] == "crates" and rows[3]["position"] == [7, 0, 0]
    assert rows[3]["label"] == "crate" and "group" not in rows[0]


def test_a_capture_gives_every_copy_its_own_segmentation_value():
    import io

    import numpy as np
    from PIL import Image
    from workshop.contracts import CaptureCamera
    from workshop.scene import CameraDefinition
    from workshop.session import SimulationSession

    crates = group(
        [CopyPose(number=n, position=(x, 0, 0)) for n, x in ((1, -0.7), (2, 0), (3, 0.7))]
    )
    # Looking straight down from 3 m: image right is world +x.
    top = CameraDefinition(
        id="top", position=(0, 0, 3), quaternion=(1, 0, 0, 0), fovy=60, width=128, height=96
    )
    scene = world_with(crates).model_copy(update={"cameras": (top,)})
    session = SimulationSession("cpu", scene=scene)
    try:
        session.submit("prepare").result(300)
        frame = session.submit(CaptureCamera(scene_version=0, camera_id="top")).result(120)
    finally:
        session.close()
    legend = {item["id"]: item for item in frame.objects}
    assert {legend[f"crates#{n}"]["label"] for n in (1, 2, 3)} == {"crate"}
    values = np.asarray(Image.open(io.BytesIO(frame.segmentation_png)))[48]
    seen = [int(v) for v in values[::4] if v and v != legend["ground"]["value"]]
    order = list(dict.fromkeys(seen))  # Left to right, each copy once.
    assert order == [legend[f"crates#{n}"]["value"] for n in (1, 2, 3)]


def test_things_stand_on_the_copy_under_them_and_nowhere_else():
    from workshop.worlds.compose import support_height

    crates = group([CopyPose(number=n, position=(2.0 * n, 0, 0)) for n in range(1, 4)])
    assert support_height([crates], 4.0, 0.1) == pytest.approx(0.4)
    assert support_height([crates], 3.0, 0.0) == 0.0
    # A copy's own check ignores itself, by its id or its group's.
    assert support_height([crates], 4.0, 0.0, ignore=("crates#2",)) == 0.0
    assert support_height([crates], 4.0, 0.0, ignore=("crates",)) == 0.0


def test_the_check_names_a_group_s_floating_copies():
    from workshop.worlds.check import check

    crates = group(
        [
            CopyPose(number=1, position=(0, 0, 0)),
            CopyPose(number=2, position=(2, 0, 0.1)),
            CopyPose(number=3, position=(4, 0, 0)),
        ],
        source="test_crate",
        recipe='{"model": "test_crate", "scale": 1.0, "matter": "wood", "yaw": 0}',
    )
    report = check(world_with(crates), seconds=0.1)
    (floating,) = [p for p in report["problems"] if "float" in p]
    assert "1 of 3 copies float" in floating and "crates#2" in floating and "10 cm" in floating
    assert report["budgets"]["objects"] == 4 and report["budgets"]["entities"] == 2


def test_plants_may_grow_into_each_other_but_rocks_may_not():
    from workshop.worlds.check import check

    def overlapping(matter):
        bushes = group(
            [CopyPose(number=1, position=(0, 0, 0)), CopyPose(number=2, position=(0.2, 0, 0))],
            recipe=f'{{"model": "m", "scale": 1.0, "matter": "{matter}", "yaw": 0}}',
        )
        return [p for p in check(world_with(bushes), seconds=0.1)["problems"] if "overlap" in p]

    assert overlapping("plant") == []
    assert overlapping("stone") == ["crates#1 and crates#2 overlap by 20 cm at the start."]


def test_copies_share_their_triangles_in_memory_and_are_each_drawn():
    from workshop.scene import AssetRef, MeshAppearance
    from workshop.worlds.check import check

    surface = MeshAppearance(
        mesh=AssetRef(sha256="a" * 64, size=100, media_type="model/obj"), triangles=1000
    )
    crates = group([CopyPose(number=n, position=(2.0 * n, 0, 0)) for n in range(1, 6)])
    crates = crates.model_copy(
        update={"mesh": crates.mesh.model_copy(update={"surfaces": (surface,)})}
    )
    budgets = check(world_with(crates), seconds=0.1)["budgets"]
    assert budgets["triangles"] == 1000 and budgets["triangles_drawn"] == 5000
    assert budgets["shapes"] >= 5 * 2


def test_an_arm_s_training_world_keeps_only_the_copies_within_its_reach():
    from workshop.training.service import beyond

    crates = group([CopyPose(number=n, position=(2.0 * n, 0, 0)) for n in range(1, 4)])
    near = beyond(crates, (2.0, 0.0, 0.5), reach=1.0)
    assert [copy.number for copy in near.copies] == [1]
    far = beyond(crates, (20.0, 0.0, 0.5), reach=1.0)
    assert far.copies == crates.copies and far.mesh.colliders == ()


def grouped_session(count=3):
    from test_session import TestEngine
    from workshop.session import SimulationSession

    crates = group([CopyPose(number=n, position=(2.0 * n, 0, 0)) for n in range(1, count + 1)])
    return SimulationSession(device="cpu", engine_factory=TestEngine, scene=world_with(crates))


def test_one_copy_can_be_removed_or_moved_and_the_others_keep_their_numbers():
    from workshop.contracts import RemoveObject, UpdateObject

    session = grouped_session()
    try:
        removed = session.submit(RemoveObject(scene_version=0, entity_id="crates#2")).result(5)
        (crates,) = [e for e in removed.scene.entities if e.id == "crates"]
        assert [c.number for c in crates.copies] == [1, 3]
        turned = (math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4))
        moved = session.submit(
            UpdateObject(
                scene_version=1, entity_id="crates#3", position=(1, 5, 0), quaternion=turned
            )
        ).result(5)
        (crates,) = [e for e in moved.scene.entities if e.id == "crates"]
        assert crates.copies[1].position == pytest.approx((1, 5, 0))
        assert crates.copies[1].yaw == pytest.approx(90)
        for object_id in ("crates#1", "crates#3"):
            last = session.submit(
                RemoveObject(scene_version=moved.scene.version, entity_id=object_id)
            )
            moved = last.result(5)
        assert "crates" not in {e.id for e in moved.scene.entities}
    finally:
        session.close()


def test_answers_count_copies_instead_of_listing_them():
    from workshop.agents.asset_tools import compact_snapshot
    from workshop.agents.world_tools import edit_receipt
    from workshop.contracts import RemoveObject

    session = grouped_session(count=300)
    try:
        before = session.snapshot()
        request = RemoveObject(scene_version=0, entity_id="crates#7")
        after = session.submit(request).result(5)
    finally:
        session.close()
    answer = edit_receipt(before, after, request)
    (changed,) = answer["changed"]
    assert changed["id"] == "crates" and changed["copies"] == 299
    assert "crates: crate ×299" in answer["objects"]
    assert len(json.dumps(answer)) < 4000
    observed = compact_snapshot(after)
    assert observed["groups"] == {"crates": 299}
    assert "copies" not in json.dumps(observed["scene"]["entities"])


def test_list_objects_answers_each_group_in_a_line_and_pages_its_copies(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from workshop.scene import Snapshot
    from workshop.worlds.tools import ObjectsRequest, list_objects

    monkeypatch.chdir(tmp_path)
    crates = group([CopyPose(number=n, position=(2.0 * n, 0, 0)) for n in range(1, 301)])
    scene = world_with(crates)
    snapshot = Snapshot(device="cpu", scene=scene, entities=scene.initial_states())
    runtime = SimpleNamespace(_observe=lambda: snapshot)
    answer = list_objects(runtime, ObjectsRequest())
    assert [row["id"] for row in answer["objects"]] == ["ground"]
    (summary,) = answer["groups"]
    assert summary["group"] == "crates" and summary["copies"] == 300
    assert summary["values"] == [2, 301]
    assert len(json.loads(open(answer["file"]).read())["objects"]) == 301
    page = list_objects(runtime, ObjectsRequest(group="crates", offset=100, limit=50))
    assert page["copies"] == 300 and len(page["objects"]) == 50
    assert page["objects"][0]["id"] == "crates#101"
