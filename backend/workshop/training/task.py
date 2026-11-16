"""Robot models prepared for mjlab training, and RSL-RL PPO settings."""

from dataclasses import asdict

TASK_ID = "Workshop-Go2-Walk-v1"


def go2_spec():
    return learning_spec("unitree_go2")


def learning_spec(asset_id):
    """The robot's own model with named feet, collision shapes and IMU sensors."""
    import mujoco

    from ..robots import robot_spec
    from .bodies import name_parts, plan

    body = plan(asset_id)
    spec = robot_spec(asset_id)
    # The task's physics settings own the solver options (MujocoCfg); attaching would drop
    # the robot's own with a warning. A new spec holds MuJoCo's defaults.
    defaults = mujoco.MjSpec().option
    for name in dir(defaults):
        if not name.startswith("_") and not callable(getattr(defaults, name)):
            setattr(spec.option, name, getattr(defaults, name))
    if body.foot_bodies:
        name_parts(spec, body)  # At the home pose, so before its keyframe goes.
    if "arm" in body.kinds:
        from .bodies import grasp_site

        grasp_site(spec, body)
        for key in list(spec.keys):
            spec.delete(key)
        return spec
    for key in list(spec.keys):
        spec.delete(key)
    if not body.foot_bodies:
        # Go2 and Go1 name their feet already; their other collision shapes are group 3.
        for index, geom in enumerate(spec.geoms):
            if geom.group == 3 and geom.name not in body.feet:
                geom.name = f"collision_{index}"
    for leg in body.feet:
        # MjSpec.geom() misses names changed after a compile in MuJoCo 3.8.1.
        foot = next(geom for geom in spec.geoms if geom.name == leg)
        if leg not in {s.name for s in spec.sites}:
            foot.parent.add_site(name=leg, pos=foot.pos, size=[0.01, 0.01, 0.01], group=5)
    for name, kind in (
        ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
        ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=body.imu)
    spec.add_sensor(
        name="root_angmom",
        type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=body.base,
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
