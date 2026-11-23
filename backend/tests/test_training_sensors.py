import math
import os

import numpy as np
import pytest
from workshop.training import templates
from workshop.training.compile import compile_task


def task(sensors, terms=None):
    return templates.resolve(
        {
            "extends": "walk",
            "sensors": sensors,
            "observations": {group: {"terms": terms or {}} for group in ("actor", "critic")},
        }
    )


def cfg(spec, robot="unitree_go1", scene=None):
    return compile_task(spec, asset_id=robot, num_envs=2, seed=0, scene=scene)


@pytest.mark.parametrize(("robot", "base"), [("unitree_go1", "trunk"), ("unitree_go2", "base")])
def test_native_sensors_resolve_on_the_training_robot(robot, base):
    import mujoco
    from mjlab.scene import Scene

    mount = {"link": "{base}", "position": [0.1, 0, 0.2]}
    spec = task(
        {
            "imu": {"type": "mujoco", "sensor_type": "gyro", "mount": mount},
            "toe_load": {"type": "mujoco", "sensor_type": "touch", "attributes": {"site": "FL"}},
            "encoder": {
                "type": "mujoco",
                "sensor_type": "jointpos",
                "attributes": {"joint": "FL_hip_joint"},
            },
            "clock_reading": {"type": "mujoco", "sensor_type": "clock"},
            "inside": {
                "type": "mujoco",
                "sensor_type": "insidesite",
                "mount": mount,
                "attributes": {"objtype": "site", "objname": "FL", "enclosed": True},
            },
            "pose": {
                "type": "mujoco",
                "sensor_type": "framepos",
                "mount": mount,
                "attributes": {"reftype": "xbody", "refname": "{base}"},
            },
        },
        {"mounted_pose": {"expression": "sensor.pose"}},
    )
    scene = Scene(cfg(spec, robot).scene, device="cpu")
    model = scene.compile()
    site = model.site("robot/workshop_mount_imu")
    assert site.bodyid[0] == model.body(f"robot/{base}").id
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.sensor("robot/pose").data, mount["position"], atol=1e-6)
    assert {
        k: int(model.sensor(f"robot/{k}").dim[0])
        for k in spec.sensors
        if f"robot/{k}" in scene.sensors
    } == {
        "imu": 3,
        "toe_load": 1,
        "encoder": 1,
        "pose": 3,
        "clock_reading": 1,
        "inside": 1,
    }


@pytest.mark.parametrize(
    ("sensor", "message"),
    [
        ({"type": "lidar", "mount": {"link": "typo"}}, "typo.*trunk"),
        ({"type": "mujoco", "sensor_type": "jointpos", "mount": {"link": "trunk"}}, "jointpos"),
        (
            {"type": "mujoco", "sensor_type": "jointpos", "attributes": {"joint": "missing"}},
            "missing",
        ),
        (
            {
                "type": "mujoco",
                "sensor_type": "gyro",
                "mount": {"link": "trunk"},
                "attributes": {"site": "imu"},
            },
            "already supplies",
        ),
        ({"type": "mujoco", "sensor_type": "plugin"}, "sensor_type"),
    ],
)
def test_invalid_sensor_fails_during_task_validation(sensor, message):
    with pytest.raises(ValueError, match=message):
        cfg(task({"custom": sensor}))


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_go1_lidar_ranges_rotate_with_the_link_and_reach_both_networks():
    import torch
    from workshop.robots import robot_definition
    from workshop.scene import EntityDefinition, drop_scene
    from workshop.training.compile import environment

    wall = EntityDefinition(
        id="wall",
        name="wall",
        shape="box",
        position=(2.05, 0, 0.6),
        size=(0.1, 8, 1.2),
        color="#bbbbbb",
    )
    robot = robot_definition("unitree_go1", "go1", (0, 0, 0.38))
    scene = drop_scene()
    scene = scene.model_copy(update={"entities": (scene.entities[0], wall, robot)})
    spec = task(
        {"scan": {"type": "lidar", "mount": {"link": "trunk", "position": [0.1, 0, 0.15]}}},
        {"scan": {"expression": "distance.scan"}},
    )
    device = os.getenv("WORKSHOP_DEVICE", "cuda:0")
    env = environment(cfg(spec, scene=scene), device)
    try:
        env.reset()
        half = math.sqrt(0.5)
        poses = torch.tensor(
            [[0, 0, 0.38, 1, 0, 0, 0], [0, 0, 0.38, half, 0, 0, half]], device=device
        )
        env.scene["robot"].write_root_link_pose_to_sim(poses)
        env.sim.forward()
        env.sim.sense()
        distances = env.scene["scan"].data.distances
        assert distances.shape == (2, 360)
        np.testing.assert_allclose(
            distances[:, ::90].cpu(), [[1.9, -1, -1, -1], [-1, -1, -1, 2]], atol=1e-4
        )
        for group in ("actor", "critic"):
            term = env.observation_manager.get_term_cfg(group, "scan")
            torch.testing.assert_close(term.func(env, **term.params), distances)
    finally:
        env.close()
