"""A doorway, an editable work surface and the view that opens on it."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from workshop.assets import AssetStore
from workshop.desktop.render_model import compile_render_model
from workshop.projects import create_project, open_project, save_project
from workshop.scene import EntityDefinition, OpeningView, SceneLook, Snapshot
from workshop.worlds.check import physics_spec
from workshop.worlds.compose import structure_entity
from workshop.worlds.interiors import StageInterior, stage_interior
from workshop.worlds.interiors.access import check_access, doorways
from workshop.worlds.structures import StructureSpec

CUSTOM = Path(__file__).resolve().parents[2] / "resources/interiors/shortwave-repair.json"


def test_custom_drawing_preserves_support_ids_and_validates_selection():
    drawing = json.loads(CUSTOM.read_text())
    request = StageInterior(scene_version=0, design=drawing)
    assert request.design.stations[0].models[1].on == "bench"
    with pytest.raises(ValueError, match="Choose an example"):
        StageInterior(scene_version=0, setting="reading_room", design=drawing)
    drawing["stations"][1]["models"][0]["id"] = "bench"
    with pytest.raises(ValueError, match="unique ID"):
        StageInterior(scene_version=0, design=drawing)


def test_route_passes_through_the_actual_door_and_cannot_jump_a_partition(tmp_path):
    scene = create_project(tmp_path, "Work", "empty").document.scene
    size = (4, 4)
    doorway = ("-y", -0.7, 1.10, 2.1, 0, 0)
    threshold = next(doorways(size, [doorway]))
    entrance = (0.7, -1.45)
    approaches = {"bench": (0, 1.3)}
    room = structure_entity(
        AssetStore(tmp_path / "parts"),
        "room",
        "room",
        StructureSpec(size=size, openings=[dict(wall="-y", offset=-0.7, width=1.1)]),
        (0, 0, 0),
        0,
        {},
    )
    scene = scene.model_copy(update={"entities": (*scene.entities, room)})

    def route(*extra):
        return check_access(
            scene.model_copy(update={"entities": (*scene.entities, *extra)}),
            size,
            entrance,
            approaches,
            threshold=threshold,
        )["ok"]

    def barrier(id, pos, dims):
        return EntityDefinition(
            id=id, name=id, shape="box", position=pos, size=dims, color="#aaaaaa"
        )

    assert route()
    assert not route(barrier("cart", (0.7, -1.95, 0.4), (1.25, 0.12, 0.80)))
    assert not route(barrier("bench", (0, 0.4, 0.45), (3.3, 0.30, 0.90)))
    assert route(barrier("bench", (-0.44, 0.4, 0.45), (2.9, 0.30, 0.90)))


def test_hidden_indoor_horizon_keeps_floor_physics_and_saved_framing(tmp_path):
    project = create_project(tmp_path, "Inside", "empty")
    opening = OpeningView(eye=(2, -2, 1.5), target=(0, 1, 0.9), fovy=57)
    look = SceneLook(opening_view=opening, show_ground_plane=False)
    save_project(project, project.document.scene.model_copy(update={"look": look}))
    scene = open_project(project.file).document.scene
    assert scene.look.opening_view == opening
    assert physics_spec(scene).compile().geom("ground").contype
    model = compile_render_model(scene).model
    assert model.geom("ground").group == 3
    assert model.vis.global_.fovy == 57


@pytest.mark.parametrize("with_room", [False, True])
def test_training_foot_rays_can_hit_the_indoor_floor(tmp_path, with_room):
    import mujoco
    from workshop.robots import robot_definition
    from workshop.scene import SceneDefinition, drop_scene
    from workshop.training import templates
    from workshop.training.compile import compile_task

    ground = drop_scene().entities[0]
    robot = robot_definition("unitree_go2", "robot_1", (0, 0, 0.4))
    entities = [ground, robot]
    if with_room:
        room = structure_entity(
            AssetStore(tmp_path),
            "room",
            "room",
            StructureSpec(size=(4, 4)),
            (0, 0, 0.1),
            0,
            {},
        )
        entities.append(room)
    scene = SceneDefinition(entities=entities, look=SceneLook(show_ground_plane=False))
    cfg = compile_task(
        templates.load("walk"), asset_id=robot.asset_id, num_envs=4, seed=0, scene=scene
    )
    scan = next(s for s in cfg.scene.sensors if s.name == "foot_height_scan")
    spec = mujoco.MjSpec()
    cfg.scene.spec_fn(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mask = np.isin(np.arange(6), scan.include_geom_groups).astype(np.uint8)
    hit = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(model, data, [0, 0, 0.3], [0, 0, -1], mask, 1, -1, hit)
    assert distance > 0
    name = model.geom(hit[0]).name
    assert name.startswith("room_collision_") if with_room else name == "ground"


def test_printing_follows_the_packet_and_adds_no_contact_geometry(tmp_path):
    store = AssetStore(tmp_path)
    spec = StructureSpec(
        fixture=dict(
            label="Biscuit",
            mass=0.04,
            pieces=[dict(surface="wrap", center=(0, 0, 0.02), size=(0.10, 0.06, 0.04))],
            marks=[dict(title="COCOA", width=0.07, height=0.04, center=(0, 0, 0.0402))],
        )
    )
    packet = structure_entity(
        store, "packet", "fixture", spec, (0.6, 0.4, 1), 17, {"wrap": "#504569"}
    )
    assert len(packet.mesh.colliders) == 1 and len(packet.mesh.surfaces) == 2
    ink = packet.mesh.surfaces[-1]
    assert ink.texture and ink.triangles == 2 and packet.mass == 0.04
    points = [
        line.split()[1:]
        for line in store.read(ink.mesh).decode().splitlines()
        if line.startswith("v ")
    ]
    assert np.allclose(np.array(points, float)[:, 2], 0.0402)
    assert json.loads(packet.recipe)["spec"]["fixture"]["marks"][0]["title"] == "COCOA"


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Requires native Qt")
def test_native_camera_opens_on_activity_and_preserves_orbit_during_edits(qt_app, tmp_path):
    from test_session import TestEngine
    from workshop.desktop.window import WorkshopWindow
    from workshop.filament import free_camera
    from workshop.session import SimulationSession

    scene = create_project(tmp_path, "Desktop", "empty").document.scene
    view = OpeningView(eye=(1, -2, 1.6), target=(-0.3, 0.6, 1), fovy=52)
    scene = scene.model_copy(update={"look": SceneLook(opening_view=view)})
    snap = Snapshot(scene=scene, entities=scene.initial_states(), device="cpu")
    session = SimulationSession(scene=scene, engine_factory=TestEngine)
    editor = WorkshopWindow(session, remember_layout=False)
    widget = editor.view
    try:
        expected = free_camera(view.eye, view.target)
        np.testing.assert_allclose(widget.camera.lookat, expected.lookat)
        assert widget.camera.azimuth == pytest.approx(expected.azimuth)
        widget.camera.azimuth += 27
        widget.apply_snapshot(
            snap.model_copy(update={"scene": scene.model_copy(update={"version": 1})})
        )
        editor._render_model_changed()
        assert widget.camera.azimuth == pytest.approx(expected.azimuth + 27)
        widget.reset_camera()
        assert widget.camera.azimuth == pytest.approx(expected.azimuth)
    finally:
        editor.close()


def test_staging_rejects_a_stale_or_furnished_world_before_fetching(tmp_path):
    from types import SimpleNamespace

    scene = create_project(tmp_path, "Occupied", "go2_check").document.scene
    runtime = SimpleNamespace(_observe=lambda: SimpleNamespace(scene=scene))
    with pytest.raises(ValueError, match="empty, flat"):
        stage_interior(runtime, StageInterior(scene_version=scene.version, setting="cycle_service"))
    with pytest.raises(ValueError, match="scene changed"):
        stage_interior(
            runtime, StageInterior(scene_version=scene.version + 1, setting="cycle_service")
        )
