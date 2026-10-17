"""Photoreal stills: posed entities, matching camera, sandboxed Cycles and the dialog."""

import io
import json
import os
import time

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.desktop.render_model import compile_render_model
from workshop.external import photos
from workshop.external.photo_scene import Z_UP_TO_GLTF, entities_glb, photo_camera
from workshop.external.photos import PhotoCamera, PhotoRequest, PhotoService
from workshop.external.providers import BlenderProvider, ProviderRegistry, gpu_devices
from workshop.robots import robot_definition
from workshop.scene import SceneDefinition, drop_scene


def posed_scene():
    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (0.4, -0.3, 0.45))
    scene = SceneDefinition(entities=(*base.entities, robot), next_robot=2)
    built = compile_render_model(scene)
    data = mujoco.MjData(built.model)
    address = built.roots[robot.id]
    data.qpos[address : address + 7] = (*robot.position, *robot.quaternion)
    mujoco.mj_kinematics(built.model, data)
    return built, data


def test_entities_keep_their_exact_poses_and_colors():
    built, data = posed_scene()
    model = built.model
    scene = trimesh.load(io.BytesIO(entities_glb(model, data)), file_type="glb")
    from_gltf = np.linalg.inv(Z_UP_TO_GLTF)
    for geom in range(model.ngeom):
        name = f"{model.geom(geom).name or f'geom_{geom}'}_{geom}"
        if model.geom_group[geom] in (3, 5) or name not in scene.graph.nodes:
            continue
        pose = from_gltf @ scene.graph.get(name)[0]
        assert np.allclose(pose[:3, 3], data.geom_xpos[geom], atol=1e-6)
        assert np.allclose(pose[:3, :3], data.geom_xmat[geom].reshape(3, 3), atol=1e-6)
    names = list(scene.graph.nodes_geometry)
    assert any(name.startswith("ground") for name in names)  # The plane becomes a slab.
    ground = scene.geometry[scene.graph[next(n for n in names if n.startswith("ground"))][1]]
    assert np.allclose(ground.extents, (20, 20, 0.002))
    robot_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith("go2_1/")}
    skipped = trimesh.load(io.BytesIO(entities_glb(model, data, robot_bodies)), file_type="glb")
    assert len(skipped.graph.nodes_geometry) < len(names)


def test_photo_camera_matches_the_viewport_camera():
    built, data = posed_scene()
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.5, -0.2, 0.3)
    camera.distance, camera.azimuth, camera.elevation = 3.0, 140, -25
    scene = mujoco.MjvScene(built.model, maxgeom=2000)
    mujoco.mjv_updateScene(
        built.model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
    )
    view = photo_camera(camera, built.model.vis.global_.fovy)
    # MuJoCo keeps two stereo eyes; a mono image is taken from between them.
    eye = (scene.camera[0].pos + scene.camera[1].pos) / 2
    assert np.allclose(view["position"], eye, atol=1e-5)
    assert np.allclose(view["forward"], scene.camera[0].forward, atol=1e-5)
    assert view["fovy"] == pytest.approx(45)


def request(**update):
    values = dict(
        width=96,
        height=64,
        samples=4,
        camera=PhotoCamera(position=(3, 0, 1), forward=(-1, 0, 0), fovy=45),
        sun=(0.3, -0.3, -1),
    )
    return PhotoRequest(**{**values, **update})


def fake_blender(monkeypatch, behaviour):
    monkeypatch.setattr(BlenderProvider, "availability", lambda self: (True, ""))
    monkeypatch.setattr(BlenderProvider, "command", lambda self, directory, kind: ["true"])
    monkeypatch.setattr(photos, "run_blender", behaviour)


def wait(service, job):
    deadline = time.monotonic() + 10
    while service.get(job.id).active and time.monotonic() < deadline:
        time.sleep(0.01)
    return service.get(job.id)


def test_photo_service_keeps_checked_images_and_cancels(tmp_path, monkeypatch):
    def render(directory, command, **options):
        settings = json.loads((directory / "request.json").read_text())
        assert settings["environment"] and (directory / "source" / "environment.blend").is_file()
        assert (directory / "entities.glb").read_bytes() == b"glb"
        Image.new("RGB", (settings["width"], settings["height"])).save(directory / "photo.png")
        (directory / "render.json").write_text(json.dumps({"device": "GPU"}))

    fake_blender(monkeypatch, render)
    environment = tmp_path / "environment.blend"
    environment.write_bytes(b"blend")
    service = PhotoService(tmp_path / "photos", registry=ProviderRegistry((BlenderProvider(None),)))
    job = wait(service, service.start(request(), entities=b"glb", environment=environment))
    assert job.status == "ready" and job.device == "GPU" and "GPU" in job.message
    assert Image.open(service.image(job.id)).size == (96, 64)

    def stopped(directory, command, stop, **options):
        while not stop():
            time.sleep(0.01)
        raise RuntimeError("The render was cancelled.")

    monkeypatch.setattr(photos, "run_blender", stopped)
    job = service.start(request())
    with pytest.raises(ValueError, match="current photo"):
        service.start(request())
    service.cancel()
    assert wait(service, job).status == "cancelled"

    def wrong(directory, command, **options):
        Image.new("RGB", (10, 10)).save(directory / "photo.png")

    monkeypatch.setattr(photos, "run_blender", wrong)
    job = wait(service, service.start(request()))
    assert job.status == "failed" and "unexpected image" in job.message
    with pytest.raises(ValueError, match="finished"):
        service.image(job.id)
    service.close()


def test_gpu_rendering_needs_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("WORKSHOP_BLENDER_GPU", raising=False)
    assert gpu_devices() == []
    monkeypatch.setenv("WORKSHOP_BLENDER_GPU", "1")
    devices = gpu_devices()
    assert devices == [] or devices[:2] == ["/dev/nvidiactl", "/dev/nvidia-uvm"]


BLENDER = os.getenv("WORKSHOP_TEST_BLENDER") == "1"


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_real_cycles_photo_of_a_posed_robot(tmp_path):
    built, data = posed_scene()
    service = PhotoService(tmp_path / "photos")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.4, -0.3, 0.3)
    camera.distance, camera.azimuth, camera.elevation = 2.5, 150, -20
    try:
        job = service.start(
            request(camera=PhotoCamera(**photo_camera(camera, 45)), samples=8),
            entities=entities_glb(built.model, data),
        )
        deadline = time.monotonic() + 600
        while service.get(job.id).active and time.monotonic() < deadline:
            time.sleep(0.2)
        job = service.get(job.id)
        assert job.status == "ready", job.message
        pixels = np.asarray(Image.open(service.image(job.id)).convert("RGB"), dtype=float)
        assert pixels.std() > 5  # A lit scene, not an empty frame.
    finally:
        service.close()


GL = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


@pytest.mark.skipif(not GL, reason="Requires the native Qt desktop")
def test_photo_dialog_shows_and_saves_the_render(qt_app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from workshop.desktop.photo_dialog import PhotoDialog

    image = tmp_path / "photo.png"
    Image.new("RGB", (96, 64), (200, 100, 50)).save(image)
    job = photos.PhotoJob(request=request(), status="ready", message="Rendered in 3 s on the CPU.")

    class Photos:
        cancelled = False

        def get(self, job_id):
            return job

        def image(self, job_id):
            return image

        def cancel(self):
            self.cancelled = True

    started = []
    dialog = PhotoDialog(Photos(), lambda quality: started.append(quality) or job)
    dialog.start("preview")
    assert started == ["preview"] and not dialog.image.pixmap().isNull()
    assert dialog.status.text() == "Rendered in 3 s on the CPU."
    target = tmp_path / "saved.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    dialog.save_button.click()
    assert target.read_bytes() == image.read_bytes()
    dialog.final_button.click()
    assert started == ["preview", "final"]
    dialog.close()
