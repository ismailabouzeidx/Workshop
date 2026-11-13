"""Host-rendered environment previews and their thumbnails."""

import hashlib
import io
import json
import os

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_external import managed_asset
from workshop.assets import AssetStore
from workshop.external import previews, worker
from workshop.external.models import Preview
from workshop.meshes import triangle_mesh
from workshop.scene import EntityDefinition, MeshGeometry
from workshop.training.files import write_json

GL = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


def colored_box(entity_id, position, color):
    solid = triangle_mesh(trimesh.creation.box((0.6, 0.6, 0.6)))
    return EntityDefinition(
        id=entity_id,
        name=entity_id,
        shape="mesh",
        size=(0.6, 0.6, 0.6),
        position=position,
        color=color,
        mesh=MeshGeometry(visual=solid, colliders=(solid,)),
    )


def red_ahead_blue_behind(tmp_path):
    service, _, asset = managed_asset(tmp_path)
    service.close()
    # managed_asset spawns at the origin; the robot faces and walks along +X.
    entities = (
        *asset.entities,
        colored_box("ahead", (2.5, 0, 0.3), "#ff0000"),
        colored_box("behind", (-2.5, 0, 0.3), "#0000ff"),
    )
    return asset.model_copy(update={"entities": entities})


@pytest.mark.skipif(not GL, reason="Requires an OpenGL (EGL) context")
def test_previews_frame_the_world_and_look_where_the_robot_faces(tmp_path):
    os.environ.setdefault("MUJOCO_GL", "egl")
    images = previews.render_previews(red_ahead_blue_behind(tmp_path), AssetStore(tmp_path))
    assert set(images) == {"overview", "robot"}
    pixels = {}
    for view, data in images.items():
        with Image.open(io.BytesIO(data)) as image:
            assert image.format == "JPEG" and image.size == previews.PREVIEW_VIEWS[view]
            pixels[view] = np.asarray(image.convert("RGB")).astype(int)
    robot = pixels["robot"]
    red = ((robot[..., 0] > 150) & (robot[..., 1] < 80) & (robot[..., 2] < 80)).sum()
    blue = ((robot[..., 2] > 150) & (robot[..., 0] < 80) & (robot[..., 1] < 80)).sum()
    assert red > 500 and blue == 0
    overview = pixels["overview"]
    assert ((overview[..., 2] > 150) & (overview[..., 0] < 80)).sum() > 50  # Both boxes framed.


def asset_job(tmp_path):
    asset = red_ahead_blue_behind(tmp_path)
    directory = tmp_path / "job"
    variant_dir = directory / "variants" / "42"
    variant_dir.mkdir(parents=True)
    write_json(variant_dir / "asset.json", asset.model_dump(mode="json"))
    (directory / "blobs").mkdir()
    service, job, _ = managed_asset(tmp_path / "fixture")
    service.close()
    return directory, job.variants


def test_hosts_without_rendering_still_get_ready_jobs(tmp_path, monkeypatch):
    directory, variants = asset_job(tmp_path)

    def unavailable(asset, store):
        raise RuntimeError("No EGL display")

    monkeypatch.setattr(previews, "render_previews", unavailable)
    (rendered,) = worker.render_variant_previews(directory, list(variants), directory / "blobs")
    assert rendered.previews == () and "No EGL display" in rendered.preview_note
    with pytest.raises(ValueError, match="Unexpected previews"):
        worker.render_variant_previews(directory, list(variants), directory / "blobs")


def test_rendered_previews_are_recorded_and_served_by_hash(tmp_path, monkeypatch):
    image = Image.new("RGB", (16, 9), (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    data = buffer.getvalue()
    monkeypatch.setattr(
        previews, "render_previews", lambda asset, store: {"overview": data, "robot": data}
    )
    service, job, _ = managed_asset(tmp_path)
    try:
        directory = service.root / str(job.id)
        (directory / "blobs").mkdir(exist_ok=True)
        (rendered,) = worker.render_variant_previews(
            directory, list(job.variants), directory / "blobs"
        )
        assert [p.view for p in rendered.previews] == ["overview", "robot"]
        assert rendered.previews[0].sha256 == hashlib.sha256(data).hexdigest()
        service._update(job.model_copy(update={"variants": (rendered,)}))
        assert service.preview(job.id, 42, "robot") == data
        (directory / "previews" / "42-robot.jpg").write_bytes(b"altered")
        with pytest.raises(ValueError, match="recorded hash"):
            service.preview(job.id, 42, "robot")
    finally:
        service.close()


@pytest.mark.skipif(not GL, reason="Requires the native Qt desktop")
def test_environment_tab_shows_preview_thumbnails(qt_app, tmp_path):
    from PySide6.QtCore import Qt
    from test_session import TestEngine
    from workshop.desktop.environment_panel import EnvironmentPanel
    from workshop.session import SimulationSession

    service, job, _ = managed_asset(tmp_path)
    directory = service.root / str(job.id) / "previews"
    directory.mkdir()
    refs = []
    for view, size in previews.PREVIEW_VIEWS.items():
        buffer = io.BytesIO()
        Image.new("RGB", size, (200, 120, 40)).save(buffer, format="JPEG")
        (directory / f"42-{view}.jpg").write_bytes(buffer.getvalue())
        refs.append(
            Preview(
                view=view,
                file=f"42-{view}.jpg",
                sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                width=size[0],
                height=size[1],
            )
        )
    variant = job.variants[0].model_copy(update={"previews": tuple(refs)})
    service._update(job.model_copy(update={"variants": (variant,)}))
    session = SimulationSession(engine_factory=TestEngine)
    panel = EnvironmentPanel(service, session)
    try:
        panel.refresh()
        top = panel.jobs.topLevelItem(0)
        panel.jobs.setCurrentItem(top.child(0))
        for view in previews.PREVIEW_VIEWS:
            label = panel.previews[view]
            assert not label.pixmap().isNull() and label.pixmap().width() == 240
        assert panel.previews["robot"].accessibleName() == "Robot-eye preview"
        assert top.child(0).data(0, Qt.ItemDataRole.UserRole) == (job.id, 42)
    finally:
        panel.close_service()
        session.close()


def test_photo_cameras_look_from_the_robot_a_far_corner_and_a_cutaway_above(tmp_path):
    from workshop.external.models import EnvironmentAsset
    from workshop.external.previews import CUTAWAY_HEIGHT, photo_views

    asset = red_ahead_blue_behind(tmp_path)
    asset = EnvironmentAsset(
        source=asset.source.model_copy(
            update={
                "bounds": ((-4.0, -3.0, 0.0), (4.0, 3.0, 2.7)),
                "spawn_points": ((-2, -1, 0.55),),
            }
        ),
        entities=asset.entities,
    )
    views = dict((view, (camera, cutaway)) for view, camera, cutaway in photo_views(asset))
    robot, corner, wide = views["robot"], views["corner"], views["wide"]
    assert robot[0]["position"] == [-1.7, -1.0, 0.45] and robot[1] is None
    assert robot[0]["forward"][0] > 0.99 and robot[0]["fovy"] == 70  # Along +X, where it walks.
    # The corner across from the spawn, at a person's height, looking at the middle.
    assert corner[0]["position"] == pytest.approx([3.0, 2.25, 1.6])  # 1.25 m in from (4, 3).
    assert corner[0]["forward"][0] < 0 and corner[0]["forward"][1] < 0 and corner[1] is None
    # Nothing over the spawn: an overlook from the edge, low enough to keep the sky.
    assert wide[0]["position"][2] == pytest.approx(2.0) and -0.5 < wide[0]["forward"][2] < 0
    assert wide[1] is None
    from workshop.scene import EntityDefinition

    ceiling = EntityDefinition(
        id="ceiling",
        name="ceiling",
        shape="box",
        size=(8.0, 6.0, 0.2),
        position=(0.0, 0.0, 2.8),
        color="#ffffff",
    )
    roofed = asset.model_copy(update={"entities": (*asset.entities, ceiling)})
    views = dict((view, (camera, cutaway)) for view, camera, cutaway in photo_views(roofed))
    wide = views["wide"]
    assert wide[0]["position"][2] > 2.7 and wide[0]["forward"][2] < -0.5
    assert wide[1] == CUTAWAY_HEIGHT  # The roof comes off for the layout view.


def test_a_big_open_scene_is_photographed_around_its_spawn(tmp_path):
    import math

    from workshop.external.models import EnvironmentAsset
    from workshop.external.previews import CORNER_REACH, OPEN_SPAN, photo_views

    asset = red_ahead_blue_behind(tmp_path)
    forest = EnvironmentAsset(
        source=asset.source.model_copy(
            update={
                "bounds": ((-40.0, -40.0, 0.0), (40.0, 40.0, 20.0)),
                "spawn_points": ((0, 0, 0.55),),
            }
        ),
        entities=asset.entities,
    )
    views = dict((view, camera) for view, camera, _ in photo_views(forest))
    corner, wide = views["corner"], views["wide"]
    # Not the bare far corner 30 m out: a person's walk from the spawn, looking back at it.
    assert math.hypot(*corner["position"][:2]) == pytest.approx(CORNER_REACH)
    assert corner["position"][2] == pytest.approx(1.6)
    to_spawn = [-v for v in corner["position"][:2]]
    assert sum(a * b for a, b in zip(to_spawn, corner["forward"][:2])) > 0
    assert math.hypot(*wide["position"][:2]) == pytest.approx(0.6 * OPEN_SPAN * math.sqrt(2))


def test_photos_of_the_first_training_seed_are_rendered_recorded_and_served(tmp_path, monkeypatch):
    from test_external import managed_asset as fixture_asset

    directory, variants = asset_job(tmp_path)
    (directory / "variants" / "42" / "import").mkdir()
    (directory / "variants" / "42" / "import" / "environment.blend").write_bytes(b"BLENDER")
    requests = []

    class FakeProvider:
        def __init__(self, executable):
            self.executable = executable

        def command(self, workspace, kind="generate"):
            assert kind == "render" and (workspace / "source" / "environment.blend").is_file()
            return ["blender", str(workspace)]

    def fake_run(workspace, command, **kwargs):
        assert kwargs["activity"] == "photo" and (workspace / "entities.glb").stat().st_size > 0
        request = json.loads((workspace / "request.json").read_text())
        requests.append(request)
        Image.new("RGB", (request["width"], request["height"]), (90, 60, 30)).save(
            workspace / "photo.png"
        )
        (workspace / "render.json").write_text('{"device": "CPU"}')

    monkeypatch.setattr(worker, "BlenderProvider", FakeProvider)
    monkeypatch.setattr(worker, "run_blender", fake_run)
    (rendered,) = worker.render_variant_photos(
        directory, list(variants), directory / "blobs", "/opt/blender/blender"
    )
    assert [p.view for p in rendered.photos] == ["robot", "corner", "wide"]
    assert [r["cutaway"] for r in requests] == [None, None, None]  # No roof: an overlook.
    assert all(r["environment"] and r["samples"] == worker.PHOTO_SAMPLES for r in requests)
    assert not (directory / "photos" / "42-wide").exists()  # Workspaces are cleaned up.
    data = (directory / "photos" / "42-corner.jpg").read_bytes()
    assert rendered.photos[1].sha256 == hashlib.sha256(data).hexdigest()
    service, job, _ = fixture_asset(tmp_path / "served")
    try:
        import shutil

        shutil.copytree(directory / "photos", service.root / str(job.id) / "photos")
        service._update(job.model_copy(update={"variants": (rendered,)}))
        assert service.photo(job.id, 42, "corner") == data
        (service.root / str(job.id) / "photos" / "42-corner.jpg").write_bytes(b"altered")
        with pytest.raises(ValueError, match="recorded hash"):
            service.photo(job.id, 42, "corner")
        with pytest.raises(ValueError, match="no photos"):
            service.photo(job.id, 42, "overview")
    finally:
        service.close()

    # A host that cannot render still gets its job, with the reason on the variant.
    def failing(workspace, command, **kwargs):
        raise RuntimeError("Blender exceeded its photo budget")

    monkeypatch.setattr(worker, "run_blender", failing)
    shutil.rmtree(directory / "photos")
    (plain,) = worker.render_variant_photos(
        directory, list(variants), directory / "blobs", "/opt/blender/blender"
    )
    assert plain.photos == () and "photo budget" in plain.photo_note


def test_what_authoring_code_printed_comes_back_bounded(tmp_path):
    directory = tmp_path / "job"
    (directory / "variants" / "42").mkdir(parents=True)
    assert worker.script_output(directory, 42) == ""
    (directory / "variants" / "42" / "authoring.txt").write_text("x" * 3000 + "\nbench top 0.94\n")
    printed = worker.script_output(directory, 42)
    assert printed.endswith("bench top 0.94\n") and len(printed) == 2000
    (directory / "variants" / "42" / "authoring.txt").unlink()
    (directory / "variants" / "42" / "authoring.txt").symlink_to("/etc/hostname")
    assert worker.script_output(directory, 42) == ""  # Links out of the job are refused.


def walled(tmp_path, wall):
    """The 8 x 6 m test room with the robot at (-2, -1) and one more wall box."""
    import trimesh
    from workshop.external.models import EnvironmentAsset
    from workshop.meshes import triangle_mesh
    from workshop.scene import EntityDefinition, MeshGeometry

    asset = red_ahead_blue_behind(tmp_path)
    center, size = wall
    # As an imported scene has it: its shape only in its collision hull.
    hull = triangle_mesh(trimesh.creation.box(size))
    block = EntityDefinition(
        id="wall",
        name="wall",
        shape="mesh",
        size=size,
        position=center,
        color="#888888",
        mesh=MeshGeometry(
            visual=triangle_mesh(trimesh.creation.box((0.05, 0.05, 0.05))), colliders=(hull,)
        ),
    )
    return EnvironmentAsset(
        source=asset.source.model_copy(
            update={
                "bounds": ((-4.0, -3.0, 0.0), (4.0, 3.0, 2.7)),
                "spawn_points": ((-2, -1, 0.55),),
            }
        ),
        entities=(*asset.entities, block),
    )


@pytest.mark.parametrize(
    "wall",
    [
        # A castle's 1.5 m outer wall, where the far corner's eye would stand.
        ((3.25, 0.0, 1.35), (1.5, 6.0, 2.7)),
        # A wall splitting the scene in two rooms: the far corner sees only its own.
        ((1.0, 0.0, 1.35), (0.2, 6.0, 2.7)),
    ],
    ids=["inside-a-wall", "another-room"],
)
def test_the_corner_photo_stands_in_open_space_and_sees_the_robot(tmp_path, wall):
    from workshop.external.previews import photo_views
    from workshop.external.validation import Sightlines

    asset = walled(tmp_path, wall)
    views = dict((view, camera) for view, camera, _ in photo_views(asset))
    eye = views["corner"]["position"]
    assert eye != pytest.approx([3.0, 2.25, 1.6])  # Not the far corner any more.
    sight = Sightlines(asset.entities, asset.source)
    assert sight.open(eye) and sight.sees(eye, (-2, -1, 0.55))
    face = wall[0][0] - wall[1][0] / 2
    assert eye[0] < face - 0.3 and eye[2] == pytest.approx(1.6)  # The robot's side.
    # It looks at the robot.
    to_robot = [r - e for r, e in zip((-2, -1), eye[:2])]
    assert sum(a * b for a, b in zip(to_robot, views["corner"]["forward"][:2])) > 0
