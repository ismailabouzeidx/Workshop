"""Menagerie quadruped adapters for mjlab's velocity task and RSL-RL PPO."""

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


def environment_cfg(num_envs=256, *, evaluation=False, seed=42, asset_id="unitree_go2", scene=None):
    from functools import partial

    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs.mdp import root_height_below_minimum
    from mjlab.managers import TerminationTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.tasks.velocity.config.go1.env_cfgs import (
        unitree_go1_flat_env_cfg,
        unitree_go1_rough_env_cfg,
    )
    from mjlab.tasks.velocity.mdp import illegal_contact

    from ..controller import MenageriePdActuatorCfg
    from ..robots import robot_asset, robot_spec

    nonflat = scene is not None and (
        scene.terrain.kind != "flat" or scene.source_environment is not None
    )
    cfg = (unitree_go1_rough_env_cfg if nonflat else unitree_go1_flat_env_cfg)(play=evaluation)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=partial(learning_spec, asset_id),
            init_state=EntityCfg.InitialStateCfg(
                pos=(0, 0, 0.3),
                joint_pos={j.name: j.position for j in robot_asset(asset_id).home_joints},
                joint_vel={".*": 0.0},
            ),
            articulation=EntityArticulationInfoCfg(
                actuators=(
                    MenageriePdActuatorCfg(
                        target_names_expr=(".*_joint",),
                        stiffness=45.0,
                        damping=1.0,
                    )
                    if asset_id == "unitree_go2"
                    else XmlActuatorCfg(target_names_expr=(".*_joint",), command_field="position"),
                ),
                soft_joint_pos_limit_factor=0.9,
            ),
        )
    }
    # Use mjlab's Go1 normalization recipe with Go2's actual source motors.
    # A unit policy offset requests 25% of a motor's static torque limit.
    source = robot_spec(asset_id).compile()
    stiffness = 45 if asset_id == "unitree_go2" else 100
    cfg.actions["joint_pos"].scale = {
        source.joint(int(source.actuator_trnid[i, 0])).name: 0.25
        * float(
            (
                source.actuator_ctrlrange
                if asset_id == "unitree_go2"
                else source.actuator_forcerange
            )[i, 1]
        )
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
    cfg.scene.sensors = tuple(
        s
        for s in cfg.scene.sensors
        if s.name in ("feet_ground_contact", "terrain_scan", "foot_height_scan")
    )
    for name in ("self_collisions", "shank_collision", "trunk_head_collision"):
        cfg.rewards.pop(name, None)
    cfg.terminations.pop("illegal_contact", None)
    for sensor in cfg.scene.sensors:
        if (
            scene
            and scene.source_environment
            and sensor.name in ("terrain_scan", "foot_height_scan")
        ):
            sensor.include_geom_groups = (0, 5)
        if sensor.name == "feet_ground_contact":
            sensor.primary = ContactMatch(
                mode="geom", pattern=("FL", "FR", "RL", "RR"), entity="robot"
            )
            sensor.secondary = ContactMatch(mode="subtree", pattern="terrain")
        if sensor.name == "terrain_scan":
            sensor.frame.name = "base" if asset_id == "unitree_go2" else "trunk"
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="nonfoot_ground_contact",
            primary=ContactMatch(mode="geom", pattern="collision_.*", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="terrain"),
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
    if nonflat:
        # Absolute world Z is not clearance on elevated/negative terrain.
        # Library contact termination remains active; stairs evaluation checks
        # clearance above the generated platform explicitly.
        cfg.terminations.pop("body_too_low")
    for reward in ("upright", "body_ang_vel"):
        cfg.rewards[reward].params["asset_cfg"].body_names = (
            "base" if asset_id == "unitree_go2" else "trunk",
        )
    cfg.viewer.body_name = "base" if asset_id == "unitree_go2" else "trunk"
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
    if scene is not None:
        from ..terrain import add_world_geometry

        cfg.scene.terrain = None
        cfg.scene.spec_fn = partial(add_world_geometry, scene=scene)
        cfg.terminations.pop("out_of_terrain_bounds", None)
        definition = next(e for e in scene.entities if e.shape == "robot")
        cfg.scene.entities["robot"].init_state.pos = definition.position
        cfg.scene.entities["robot"].init_state.rot = definition.quaternion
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
