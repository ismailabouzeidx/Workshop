"""Arranging many copies at once: patterns, clearance, ground cover, and relative placement."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from test_session import TestEngine
from workshop.assets import AssetStore
from workshop.scene import EntityDefinition, drop_scene
from workshop.session import SimulationSession
from workshop.worlds.arrange import ArrangeModel, arrange_models
from workshop.worlds.structures import StructureSpec


def write_model(root, asset_id, boxes, single=False):
    """A catalog download of boxes (extents), each a root node (a set), in meters."""
    scene = trimesh.Scene()
    for index, extents in enumerate(boxes):
        box = trimesh.creation.box(extents=extents)
        offset = trimesh.transformations.translation_matrix((2.0 * index, extents[1] / 2, 0))
        scene.add_geometry(box, node_name=f"{asset_id}_{'abcdefgh'[index]}_LOD0", transform=offset)
    folder = root / "models" / asset_id
    folder.mkdir(parents=True)
    for name, data in scene.export(file_type="gltf").items():
        (folder / (f"{asset_id}_1k.gltf" if name == "model.gltf" else name)).write_bytes(data)
    gltf = json.loads((folder / f"{asset_id}_1k.gltf").read_text())
    (root_node,) = gltf["scenes"][0]["nodes"]
    gltf["scenes"][0]["nodes"] = gltf["nodes"][root_node].get("children", [])
    (folder / f"{asset_id}_1k.gltf").write_text(json.dumps(gltf))
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "id": asset_id,
                "kind": "models",
                "name": asset_id.replace("_", " ").title(),
                "license": "CC0-1.0",
                "source": f"https://polyhaven.com/a/{asset_id}",
                "files": {},
                "tags": ["plant"] if "flower" in asset_id or "bush" in asset_id else [],
            }
        )
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A session on an empty ground, with a bush (1 m box) and a two-flower set (15 cm tall)
    in the model cache."""
    cache = tmp_path / "cache"
    write_model(cache, "test_bush", [(1.0, 1.0, 1.0)])
    write_model(cache, "test_flowers", [(0.1, 0.15, 0.1), (0.12, 0.15, 0.12)])
    write_model(cache, "test_bench", [(1.4, 0.8, 0.5)])
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(cache))
    scene = drop_scene()
    scene = scene.model_copy(update={"entities": scene.entities[:1]})
    session = SimulationSession(
        device="cpu", engine_factory=TestEngine, scene=scene, assets=AssetStore(tmp_path / "assets")
    )
    runtime = SimpleNamespace(
        environments=None,
        environment=SimpleNamespace(session=session),
        _observe=session.snapshot,
        _edit=lambda operation: session.submit(operation).result(30),
    )
    yield runtime, session
    session.close()


def arrange(runtime, **fields):
    version = runtime._observe().scene.version
    return arrange_models(runtime, ArrangeModel(scene_version=version, **fields))


def copies(session, group):
    from workshop.scene import expanded

    entity = next(e for e in session.snapshot().scene.entities if e.id == group)
    return entity, expanded([entity])


def front(yaw):
    return np.array([math.sin(math.radians(yaw)), -math.cos(math.radians(yaw))])


def test_a_row_spaces_copies_evenly_and_faces_down_the_row(world):
    runtime, session = world
    answer = arrange(
        runtime,
        asset_id="test_bush",
        id="hedge",
        pattern="row",
        start=(0, 5),
        end=(10, 5),
        count=6,
        facing="along",
    )
    assert answer["placed"] == 6 and answer["groups"][0]["group"] == "hedge"
    entity, placed = copies(session, "hedge")
    xs = sorted(round(c.position[0], 6) for c in placed)
    assert xs == pytest.approx([0, 2, 4, 6, 8, 10])
    assert all(c.position[1] == pytest.approx(5) for c in placed)
    for copy_pose in entity.copies:
        assert front(copy_pose.yaw) == pytest.approx([1, 0], abs=1e-6)


def test_a_ring_around_an_object_faces_it(world):
    from workshop.contracts import ComposeWorld
    from workshop.worlds.compose import structure_entity

    runtime, session = world
    store = session.assets
    table = structure_entity(
        store, "table", "platform", StructureSpec(size=(1, 1), height=0.7), (3, 3, 0), 0, {}
    )
    runtime._edit(ComposeWorld(scene_version=0, add=(table,)))
    answer = arrange(
        runtime,
        asset_id="test_bush",
        id="chairs",
        pattern="ring",
        around="table",
        count=4,
        facing="center",
    )
    assert answer["placed"] == 4
    _, placed = copies(session, "chairs")
    for chair in placed:
        offset = np.array(chair.position[:2]) - (3, 3)
        assert np.linalg.norm(offset) > 0.7 + 0.5  # Clear of the table and of each other.
        w, _, _, z = chair.quaternion
        yaw = math.degrees(2 * math.atan2(z, w))
        assert front(yaw) @ (-offset / np.linalg.norm(offset)) == pytest.approx(1, abs=1e-6)


def test_flowers_spread_over_a_bed_as_ground_cover_one_group_per_member(world):
    from workshop.contracts import ComposeWorld
    from workshop.worlds.compose import structure_entity

    runtime, session = world
    bed = structure_entity(
        session.assets, "bed", "bed", StructureSpec(radius=1.5, rise=0.2), (-4, 2, 0), 0, {}
    )
    runtime._edit(ComposeWorld(scene_version=0, add=(bed,)))
    answer = arrange(
        runtime,
        asset_id="test_flowers",
        id="flowers",
        pattern="scatter",
        within="bed",
        spacing=0.25,
        seed=3,
    )
    groups = {g["group"]: g for g in answer["groups"]}
    assert set(groups) == {"flowers_a", "flowers_b"} and answer["placed"] > 40
    assert not any(g["collides"] for g in groups.values())  # Robots walk through them.
    for group in groups:
        _, placed = copies(session, group)
        for flower in placed:
            assert math.hypot(flower.position[0] + 4, flower.position[1] - 2) < 1.5
            assert flower.position[2] == pytest.approx(0.2, abs=1e-3)  # On the soil.
    rows = [p for group in groups for p in copies(session, group)[1]]
    gaps = [
        math.dist(a.position[:2], b.position[:2]) for i, a in enumerate(rows) for b in rows[i + 1 :]
    ]
    assert min(gaps) >= 0.25 * 0.999


def test_copies_keep_clear_of_what_stands_there_and_of_robots(world):
    from workshop.contracts import ComposeWorld, SpawnRobot

    runtime, session = world
    rock = EntityDefinition(
        id="rock", name="Rock", shape="box", size=(2, 2, 1), position=(5, 0, 0.5), color="#777777"
    )
    runtime._edit(ComposeWorld(scene_version=0, add=(rock,)))
    session.submit(SpawnRobot(scene_version=1, asset_id="unitree_go2")).result(30)
    answer = arrange(
        runtime,
        asset_id="test_bush",
        id="bushes",
        pattern="grid",
        center=(2, 0),
        size=(12, 6),
        spacing=1.0,
        facing="fixed",
    )
    _, placed = copies(session, "bushes")
    robot = next(e for e in session.snapshot().scene.entities if e.shape == "robot")
    for bush in placed:
        assert not (4 - 0.8 < bush.position[0] < 6 + 0.8 and abs(bush.position[1]) < 1 + 0.8)
        # Clear of the Go2's start and of the two meters ahead of it (+x).
        dx, dy = bush.position[0] - robot.position[0], bush.position[1] - robot.position[1]
        assert math.hypot(dx - min(max(dx, 0), 2), dy) > 1.0
    assert any(why.startswith("blocked by rock") for why in answer["skipped"])
    assert any("go2_1's way" in why for why in answer["skipped"])


def test_rows_line_both_edges_of_a_path(world):
    from workshop.contracts import ComposeWorld
    from workshop.worlds.compose import structure_entity

    runtime, session = world
    path = structure_entity(
        session.assets, "path", "floor", StructureSpec(size=(20, 2)), (0, 8, 0), 0, {}
    )
    runtime._edit(ComposeWorld(scene_version=0, add=(path,)))
    answer = arrange(
        runtime,
        asset_id="test_bush",
        id="edge",
        pattern="edges",
        along="path",
        offset=0.5,
        spacing=4,
        facing="center",
    )
    _, placed = copies(session, "edge")
    ys = sorted({round(p.position[1], 3) for p in placed})
    assert ys == pytest.approx([8 - 1.5, 8 + 1.5]) and answer["placed"] == 10


def test_a_model_placed_from_another_s_point_of_view(world):
    from workshop.worlds.tools import PlaceModels, place_models

    runtime, session = world
    place_models(
        runtime,
        PlaceModels(
            scene_version=0,
            models=[{"asset_id": "test_bench", "id": "sofa", "position": [2, 2], "yaw": 90}],
        ),
    )
    place_models(
        runtime,
        PlaceModels(
            scene_version=1,
            models=[
                {
                    "asset_id": "test_bush",
                    "id": "table",
                    "relative_to": {"id": "sofa", "ahead": 1.5},
                }
            ],
        ),
    )
    scene = session.snapshot().scene
    table = next(e for e in scene.entities if e.id == "table")
    # The sofa turned 90° faces +x, so 1.5 m ahead of it is +x; the table faces back at it.
    assert table.position[:2] == pytest.approx((3.5, 2.0), abs=1e-6)
    w, _, _, z = table.quaternion
    assert front(math.degrees(2 * math.atan2(z, w))) == pytest.approx([-1, 0], abs=1e-6)


def test_arranged_models_keep_four_shapes_and_ground_cover_none():
    from workshop.scene import MeshGeometry, TriangleMesh
    from workshop.worlds.arrange import ARRANGED_HULLS, arranged_mesh

    def cube(x):
        box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
        box.apply_translation((x, 0, 0.1))
        return TriangleMesh(vertices=box.vertices.tolist(), faces=box.faces.tolist())

    mesh = MeshGeometry(visual=cube(0), colliders=tuple(cube(x) for x in range(9)))
    assert len(arranged_mesh(mesh, (9, 0.2, 1.0)).colliders) == ARRANGED_HULLS
    assert arranged_mesh(mesh, (9, 0.2, 0.3)).colliders == ()
