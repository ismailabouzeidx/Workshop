"""Spatial relationships that a render or a count of props cannot verify on its own."""

import json

import numpy as np
import pytest
from workshop.scene import EntityDefinition, MeshGeometry, expanded
from workshop.worlds import compose, structures
from workshop.worlds.check import check, seating_notes
from workshop.worlds.furnishing import Furnish, pieces
from workshop.worlds.tools import (
    PlacementFrame,
    Relative,
    instance_repeated,
    relative_place,
    rest_pose,
)


def model(name, size, position, *, parts=None, yaw=0):
    half = np.array(size) / 2
    parts = parts or [(np.array((-half[0], -half[1], 0)), np.array((*half[:2], size[2])))]
    hulls = tuple(compose.collider(structures.box(a, b, "body").points) for a, b in parts)
    return EntityDefinition(
        id=name,
        name=name,
        label=name,
        source=name,
        shape="mesh",
        size=size,
        position=position,
        quaternion=compose.yaw_quaternion(yaw),
        color="#888888",
        mesh=MeshGeometry(visual=hulls[0], colliders=hulls),
    )


def test_shelf_number_is_independent_of_prop_height():
    case = model(
        "case",
        (1, 0.4, 1),
        (1, 2, 0.1),
        yaw=63,
        parts=[
            ((-0.5, -0.2, 0), (0.5, 0.2, 0.04)),
            ((-0.5, -0.2, 0.04), (0.5, 0.2, 0.07)),
            ((-0.5, -0.2, 0.31), (0.5, 0.2, 0.37)),
            ((-0.5, -0.2, 0.92), (0.5, 0.2, 1)),
        ],
    )
    assert compose.resting_height(case, 1, 2, 0.25, 1) == 0
    assert compose.resting_height(case, 1, 2, 0.25, 2) == pytest.approx(0.47)
    assert compose.resting_height(case, 1, 2, 0.25, "top") == pytest.approx(1.1)


def test_gap_uses_the_rotated_furniture_and_resting_face():
    table = model("coffee_table", (1, 2, 0.45), (3, 4, 0.01), yaw=90)
    pos, yaw = relative_place(
        [table], Relative(id=table.id, ahead=1, edge_gap=0.3), 0, (0.6, 0.8, 1)
    )
    assert pos == pytest.approx((4.7, 4)) and yaw == pytest.approx(-90)
    assert PlacementFrame(origin=(3, 4), yaw=90).point((0, -1, 2)) == pytest.approx((4, 4, 2))
    q, offset, height = rest_pose((0.03, 0.04, 0.25), "back", 37)
    center = compose.quaternion_matrix(q) @ (0, 0, 0.125) + offset
    assert center == pytest.approx((0, 0, 0.02)) and height == pytest.approx(0.04)


def test_overhang_uses_the_bearing_plate_and_check_detects_lost_mount():
    from test_worlds import scene_with

    bench = model("bench", (1, 1, 0.8), (0, 0, 0))
    vise = model(
        "clamp",
        (0.2, 0.4, 0.32),
        (0, -0.49, 0),
        parts=[((-0.1, -0.04, 0.10), (0.1, 0.14, 0.25)), ((-0.02, -0.20, 0), (0.02, -0.16, 0.32))],
    )
    base = compose.contact_base(vise, bench)
    assert base == pytest.approx(0.7)

    def mounted(z):
        return vise.model_copy(
            update={
                "position": (0, -0.49, z),
                "recipe": json.dumps({"model": "clamp", "contact_support": "bench"}),
            }
        )

    assert check(scene_with(bench, mounted(base)), 0.2)["ok"]
    assert any(
        "lost contact" in p for p in check(scene_with(bench, mounted(base + 0.05)), 0.2)["problems"]
    )


def test_coffee_table_review_catches_the_lounge_regression():
    table = model("coffee_table", (0.6, 1.2, 0.39), (0, 0, 0))
    chair = model("lounge_chair", (0.8, 0.8, 1.0), (2, 0, 0), yaw=90)
    vase = model("vase", (0.2, 0.2, 0.69), (-0.2, 0, 0.39))
    notes = seating_notes([table, chair, vase])
    assert any("faces away" in n for n in notes)
    assert any("set down a cup" in n for n in notes)
    assert any("vase rises 0.69 m" in n for n in notes)
    nearby = chair.model_copy(
        update={"position": (1, 0, 0), "quaternion": compose.yaw_quaternion(-90)}
    )
    cup = model("cup", (0.1, 0.1, 0.08), (-0.2, 0, 0.39))
    assert not seating_notes([table, nearby, cup])


def test_stocking_orders_vary_and_book_copies_keep_their_poses():
    a, b = [
        pieces(Furnish(id="atlas", layout="reference_bookcase", scene_version=0, shelf_order=s))
        for s in ("reference", "lending")
    ]
    assert len(a) > len(b) > 100
    books = [
        model(f"vol_{n}", (0.04, 0.17, 0.23), (n * 0.04, 2, 0.75), yaw=81).model_copy(
            update={"recipe": "{}", "label": "reference book"}
        )
        for n in range(4)
    ]
    groups, _ = instance_repeated(books, [{"id": b.id} for b in books], "reference book")
    assert len(groups) == 1
    for before, after in zip(books, expanded(groups), strict=True):
        assert after.position == pytest.approx(before.position)
        assert after.quaternion == pytest.approx(before.quaternion)
        assert "#" in after.id


def test_sign_lettering_is_stored_with_the_physical_board(tmp_path):
    from PIL import Image
    from workshop.assets import AssetStore

    store = AssetStore(tmp_path)
    spec = structures.StructureSpec(
        width=0.65,
        height=1.18,
        thickness=0.032,
        sign=structures.SignText(title="TODAY", lines=("Espresso", "Croissant"), standing=True),
    )
    entity = compose.structure_entity(store, "menu", "sign", spec, (0, 0, 0), 18, {})
    surface = entity.mesh.surfaces[-1]
    with Image.open(store.path(surface.texture)) as lettering:
        assert lettering.width < lettering.height and len(lettering.getcolors(1000)) > 2
    assert len(entity.mesh.colliders) == 5 and surface.triangles == 2


def test_custom_tray_keeps_its_open_volume_finish_and_support(tmp_path):
    from types import SimpleNamespace

    from test_worlds import scene_with
    from workshop.assets import AssetStore
    from workshop.worlds.tools import AddStructure, SetSurface, add_structure, surfaced

    bench = model("bench", (1, 1, 0.8), (0, 0, 0))
    base = scene_with(bench)
    captures = []
    snapshot = SimpleNamespace(scene=base, episode=0)

    def edit(op):
        captures.append(op.add[0])
        return snapshot

    runtime = SimpleNamespace(
        environments=SimpleNamespace(assets=AssetStore(tmp_path)),
        _observe=lambda: snapshot,
        _edit=edit,
    )
    request = AddStructure(
        scene_version=base.version,
        id="tray",
        kind="fixture",
        on="bench",
        position=(0.2, 0, 0),
        fixture=dict(
            label="receiving tray",
            pieces=[
                dict(center=[0, 0, 0.005], size=[0.2, 0.2, 0.01], surface="lining"),
                dict(center=[-0.095, 0, 0.03], size=[0.01, 0.2, 0.06], copies=[[0.19, 0, 0]]),
            ],
        ),
    )
    add_structure(runtime, request)
    tray = captures[0]
    assert tray.position == pytest.approx((0.2, 0, 0.8))
    assert compose.resting_height(tray, 0.2, 0, 0.04) == pytest.approx(0.81)
    assert compose.resting_height(tray, 0.295, 0, 0.04) == pytest.approx(0.86)
    assert len(tray.mesh.colliders) == 3
    snapshot.scene = scene_with(bench, tray)
    changed = surfaced(
        runtime,
        snapshot,
        SetSurface(scene_version=0, target="tray", part="lining", look="#415952"),
        "tray",
    )
    assert json.loads(changed.recipe)["contact_support"] == "bench"
    assert check(scene_with(bench, changed))["ok"]
    with pytest.raises(ValueError, match="no supporting footprint"):
        add_structure(runtime, request.model_copy(update={"position": (5, 5, 0)}))


def test_reassigned_catalog_choices_group_by_role_and_open_pot_keeps_its_cavity(tmp_path):
    from workshop.assets import AssetStore
    from workshop.worlds.check import catalog_choices

    board = model("board", (0.1, 0.1, 0.01), (0, 0, 0)).model_copy(
        update={
            "name": "Wooden Cutting Board",
            "label": "glaze sample",
            "recipe": '{"model":"board"}',
        }
    )
    choices = catalog_choices([board, board.model_copy(update={"id": "board2"})])
    assert choices == [
        dict(catalog_model="Wooden Cutting Board", used_as="glaze sample", inspect="board", count=2)
    ]
    spec = structures.StructureSpec(
        fixture=dict(
            label="brush cup",
            pieces=[
                dict(shape="tube", wall=0.005, center=[0, 0, 0.06], size=[0.09, 0.09, 0.12]),
                dict(shape="cylinder", center=[0, 0, 0.003], size=[0.09, 0.09, 0.006]),
            ],
        )
    )
    entity = compose.structure_entity(
        AssetStore(tmp_path), "cup", "fixture", spec, (0, 0, 0.8), 0, {}
    )
    assert compose.resting_height(entity, 0, 0, 0.1) == pytest.approx(0.806)
    assert compose.resting_height(entity, 0.043, 0, 0.1) == pytest.approx(0.92)


def test_build_fixture_redraws_a_batch_under_the_original_ids(tmp_path):
    from types import SimpleNamespace

    from test_worlds import scene_with
    from workshop.agents.tools import TOOL_GROUPS
    from workshop.assets import AssetStore
    from workshop.session import composed
    from workshop.worlds.tools import BuildFixture, build_fixture

    first = model("first", (0.15, 0.15, 0.02), (0, 0, 0))
    second = first.model_copy(update={"id": "second"})
    scene = scene_with(first, second)
    snapshot = SimpleNamespace(scene=scene, episode=0)
    commits = []

    def commit(op):
        commits.append(op)
        snapshot.scene = scene.model_copy(update={"entities": composed(scene.entities, op)})
        return snapshot

    schema = next(t for t in TOOL_GROUPS["world"] if t.name == "build_fixture").input_schema()
    assert {"pieces", "label"} <= set(schema["required"])
    runtime = SimpleNamespace(
        _observe=lambda: snapshot,
        _edit=commit,
        environments=SimpleNamespace(assets=AssetStore(tmp_path)),
    )
    request = BuildFixture(
        scene_version=scene.version,
        id="first",
        position=(0, 0, 0),
        label="Ceramic tile",
        pieces=[dict(center=[0, 0, 0.01], size=[0.07, 0.09, 0.02])],
        repeat=[dict(id="second", position=[1, 0, 0], yaw=67)],
        replace_existing=True,
    )
    build_fixture(runtime, request)
    assert len(commits) == 1
    a, b = commits[0].replace
    assert a.id == "first" and b.id == "second" and a.mesh == b.mesh
    assert b.position == (1, 0, 0) and b.quaternion == pytest.approx(compose.yaw_quaternion(67))
    assert json.loads(b.recipe)["yaw"] == 67
