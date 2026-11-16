"""What Cycles photos of environments are made from: posed entities and a matching camera."""

import io

import mujoco
import numpy as np
import pytest
import trimesh
from workshop.desktop.render_model import compile_render_model
from workshop.external.photo_scene import Z_UP_TO_GLTF, entities_glb, photo_camera
from workshop.external.providers import gpu_devices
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


def test_gpu_rendering_needs_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("WORKSHOP_BLENDER_GPU", raising=False)
    assert gpu_devices() == []
    monkeypatch.setenv("WORKSHOP_BLENDER_GPU", "1")
    devices = gpu_devices()
    assert devices == [] or devices[:2] == ["/dev/nvidiactl", "/dev/nvidia-uvm"]
