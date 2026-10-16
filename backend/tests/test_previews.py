"""Host-rendered environment previews and their thumbnails."""

import hashlib
import io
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
