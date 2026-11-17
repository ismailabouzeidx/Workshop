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
