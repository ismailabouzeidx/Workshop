"""Go2 configuration for mjlab's velocity task and RSL-RL PPO (no custom RL)."""

from dataclasses import asdict

TASK_ID = "Workshop-Go2-Walk-v1"


def go2_spec():
    import mujoco

    from ..robots import robot_spec

    spec = robot_spec("unitree_go2")
    for key in list(spec.keys):
        spec.delete(key)
    for index, geom in enumerate(spec.geoms):
        if geom.group == 3 and geom.name not in ("FL", "FR", "RL", "RR"):
            geom.name = f"collision_{index}"
    for leg in ("FL", "FR", "RL", "RR"):
        foot = spec.geom(leg)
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
        objname="base",
    )
    return spec


def environment_cfg(num_envs=256, *, evaluation=False, seed=42):
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs.mdp import root_height_below_minimum
    from mjlab.managers import TerminationTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_flat_env_cfg
    from mjlab.tasks.velocity.mdp import illegal_contact

    from ..controller import MenageriePdActuatorCfg
    from ..robots import robot_asset, robot_spec

    cfg = unitree_go1_flat_env_cfg(play=evaluation)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=go2_spec,
            init_state=EntityCfg.InitialStateCfg(
                pos=(0, 0, 0.3),
                joint_pos={j.name: j.position for j in robot_asset("unitree_go2").home_joints},
                joint_vel={".*": 0.0},
            ),
            articulation=EntityArticulationInfoCfg(
                actuators=(
                    MenageriePdActuatorCfg(
                        target_names_expr=(".*_joint",),
                        stiffness=45.0,
                        damping=1.0,
                    ),
                ),
                soft_joint_pos_limit_factor=0.9,
            ),
        )
    }
    # Use mjlab's Go1 normalization recipe with Go2's actual source motors.
    # A unit policy offset requests 25% of a motor's static torque limit.
    source = robot_spec("unitree_go2").compile()
    stiffness = cfg.scene.entities["robot"].articulation.actuators[0].stiffness
    cfg.actions["joint_pos"].scale = {
        source.joint(int(source.actuator_trnid[i, 0])).name: 0.25
        * float(source.actuator_ctrlrange[i, 1])
        / stiffness
        for i in range(source.nu)
    }
    # Walking must improve on holding a pleasant pose. Keep the library reward
    # functions, with an explicit Go2 walking objective instead of Go1 defaults.
    cfg.rewards["track_linear_velocity"].weight = 4.0
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["pose"].weight = 0.5
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.rewards["air_time"].weight = 0.5
    cfg.rewards["air_time"].params["command_threshold"] = 0.05
    for reward in ("foot_clearance", "foot_swing_height"):
        cfg.rewards[reward].params["target_height"] = 0.05
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.primary = ContactMatch(
                mode="geom", pattern=("FL", "FR", "RL", "RR"), entity="robot"
            )
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="nonfoot_ground_contact",
            primary=ContactMatch(mode="geom", pattern="collision_.*", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            history_length=4,
        ),
    )
    cfg.terminations["nonfoot_contact"] = TerminationTermCfg(
        func=illegal_contact,
        params={"sensor_name": "nonfoot_ground_contact", "force_threshold": 10.0},
    )
    cfg.terminations["body_too_low"] = TerminationTermCfg(
        func=root_height_below_minimum,
        params={"minimum_height": 0.23},
    )
    for reward in ("upright", "body_ang_vel"):
        cfg.rewards[reward].params["asset_cfg"].body_names = ("base",)
    cfg.viewer.body_name = "base"
    cfg.curriculum.clear()
    twist = cfg.commands["twist"]
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.ranges.lin_vel_x = (0.5, 0.5)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    # Establish one measured forward gait before adding disturbances or a
    # broader command curriculum. Training/evaluation use source-model friction.
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode == "reset"}
    cfg.observations["actor"].enable_corruption = False
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 100
    cfg.sim.mujoco.disableflags = ("multiccd", "nativeccd")
    cfg.sim.nconmax = 64
    cfg.sim.njmax = 256
    if evaluation:
        cfg.episode_length_s = 30.0
        # Held-out episodes start from rest with small, independently sampled
        # pose offsets; eight exact copies would overstate evaluation coverage.
        cfg.events["reset_base"].params["pose_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.0, 0.01),
            "yaw": (-0.1, 0.1),
        }
        cfg.events["reset_robot_joints"].params["position_range"] = (-0.01, 0.01)
    return cfg


def runner_cfg(iterations=1500, seed=42):
    from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg

    cfg = unitree_go1_ppo_runner_cfg()
    cfg.experiment_name = "workshop_go2_walk"
    cfg.max_iterations = iterations
    cfg.seed = seed
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.save_interval = 100
    return asdict(cfg)
