"""Reflection probes: one per room the first spawn's probe cannot see."""

import pytest
from test_previews import red_ahead_blue_behind
from workshop.external.models import EnvironmentAsset
from workshop.external.rooms import reflection_probes
from workshop.scene import EntityDefinition


def box(name, center, size):
    """A slab as an imported scene has it: its shape only in its collision hull (in
    MuJoCo's hidden group 5), the visual mesh a stand-in, as the display file draws it."""
    import trimesh
    from workshop.meshes import triangle_mesh
    from workshop.scene import MeshGeometry

    hull = triangle_mesh(trimesh.creation.box(size))
    return EntityDefinition(
        id=name,
        name=name,
        shape="mesh",
        size=size,
        position=center,
        color="#888888",
        mesh=MeshGeometry(visual=stand_in(), colliders=(hull,)),
    )


def stand_in():
    import trimesh
    from workshop.meshes import triangle_mesh

    return triangle_mesh(trimesh.creation.box((0.05, 0.05, 0.05)))


CEILING = box("ceiling", (0.0, 0.0, 2.8), (8.0, 6.0, 0.2))
# A wall across the 8 x 6 m room at x = 1, with a 1 m doorway in the middle.
WALL = (
    box("wall_south", (1.0, -1.75, 1.35), (0.2, 2.5, 2.7)),
    box("wall_north", (1.0, 1.75, 1.35), (0.2, 2.5, 2.7)),
)


def room(tmp_path, *extra):
    asset = red_ahead_blue_behind(tmp_path)
    return EnvironmentAsset(
        source=asset.source.model_copy(
            update={
                "bounds": ((-4.0, -3.0, 0.0), (4.0, 3.0, 2.7)),
                "spawn_points": ((-2, -1, 0.55),),
            }
        ),
        entities=(*asset.entities, *extra),
    )


def owner(probes, x, y):
    rooms = probes["rooms"]
    i = int((x - rooms["origin"][0]) / rooms["step"])
    j = int((y - rooms["origin"][1]) / rooms["step"])
    return rooms["cells"][j * rooms["nx"] + i]


@pytest.mark.parametrize("extra", [(), (CEILING,)], ids=["open-sky", "one-room"])
def test_an_open_scene_or_one_room_keeps_the_one_probe_above_the_spawn(tmp_path, extra):
    asset = room(tmp_path, *extra)
    probes = reflection_probes(asset.entities, asset.source)
    assert probes == {"points": [[-2.0, -1.0, 1.55]], "rooms": None}


def test_a_room_behind_a_wall_gets_its_own_probe(tmp_path):
    asset = room(tmp_path, CEILING, *WALL)
    probes = reflection_probes(asset.entities, asset.source)
    points = probes["points"]
    assert len(points) == 2 and points[0] == [-2.0, -1.0, 1.55]
    assert points[1][0] > 1.1 and points[1][2] == pytest.approx(1.55)  # Beyond the wall.
    # Each side of the wall reflects its own room; the wall itself belongs to one.
    assert owner(probes, -3.0, 2.0) == 0 and owner(probes, -0.5, -2.5) == 0
    assert owner(probes, 3.0, 2.0) == 1 and owner(probes, 3.0, -2.5) == 1
    assert all(cell in (0, 1) for cell in probes["rooms"]["cells"])


def test_the_view_carries_an_environments_probes_found_once_per_variant(tmp_path, monkeypatch):
    from test_display import posed
    from workshop.desktop import display_scene
    from workshop.external import rooms
    from workshop.scene import SceneDefinition, drop_scene

    asset = room(tmp_path, CEILING, *WALL)
    scene = SceneDefinition(
        entities=(drop_scene().entities[0], *asset.entities), source_environment=asset.source
    )
    built, data = posed(scene)
    found = []
    real = rooms.reflection_probes
    monkeypatch.setattr(rooms, "reflection_probes", lambda *a: found.append(1) or real(*a))
    monkeypatch.setattr(display_scene, "_PROBES", {})
    display = {"glb": "workshop://asset/x.glb", "side": {}}
    first = display_scene.build_view_scene(built, data, display=display).payload["probes"]
    again = display_scene.build_view_scene(built, data, display=display).payload["probes"]
    assert len(first["points"]) == 2 and first["rooms"]["nx"] == 16 and again == first
    assert found == [1]  # Its rooms do not change: they are found once.
    # Without a display file the view draws MuJoCo's own render files and no probes.
    assert display_scene.build_view_scene(built, data).payload["probes"] is None
