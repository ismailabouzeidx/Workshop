"""Menagerie quadruped models prepared for mjlab, and RSL-RL PPO settings."""

from dataclasses import asdict

TASK_ID = "Workshop-Go2-Walk-v1"


def go2_spec():
    return learning_spec("unitree_go2")


def learning_spec(asset_id):
    import mujoco

    from ..robots import robot_spec

    spec = robot_spec(asset_id)
    for key in list(spec.keys):
        spec.delete(key)
    for index, geom in enumerate(spec.geoms):
        if geom.group == 3 and geom.name not in ("FL", "FR", "RL", "RR"):
            geom.name = f"collision_{index}"
    for leg in ("FL", "FR", "RL", "RR"):
        foot = spec.geom(leg)
        if leg not in {s.name for s in spec.sites}:
            foot.parent.add_site(name=leg, pos=foot.pos, size=[0.01, 0.01, 0.01], group=5)
    for name, kind in (
        ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
        ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(
        name="root_angmom",
        type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname="base" if asset_id == "unitree_go2" else "trunk",
    )
    return spec


def runner_cfg(iterations=1500, seed=42, request=None):
    from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg

    cfg = unitree_go1_ppo_runner_cfg()
    cfg.experiment_name = "workshop_go2_walk"
    cfg.max_iterations = iterations
    cfg.seed = seed
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.save_interval = 100
    if request:
        cfg.num_steps_per_env = request.rollout_steps
        cfg.algorithm.num_mini_batches = request.mini_batches
        cfg.algorithm.learning_rate = request.learning_rate
    return asdict(cfg)
