"""The mjlab adapter; GPU tensors and physical state stay inside this module."""

import math
import re

from .scene import BodyPose, EntityState, JointPose, SceneDefinition, expanded


def fixed_base(entity) -> bool:
    """Whether an entity is a robot bolted in place, such as an arm."""
    from .robots import robot_asset

    return entity.shape == "robot" and robot_asset(entity.asset_id).fixed


class MjlabEngine:
    def __init__(self, definition: SceneDefinition, device: str, timestep: float, *, assets=None):
        try:
            from mjlab.actuator import XmlActuatorCfg
            from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
            from mjlab.scene import Scene, SceneCfg
            from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        except ModuleNotFoundError as error:
            from .runtime_install import missing_message

            raise RuntimeError(missing_message()) from error

        from .cameras import camera_sensor_cfg
        from .controller import MenageriePdActuatorCfg, source_entity_cfg
        from .geometry import entity_spec
        from .robots import robot_asset
        from .terrain import add_world_geometry, warp_textured

        self.entities = definition.entities
        # Every object a camera's segmentation numbers: entities, groups as their copies.
        self.objects = expanded(definition.entities)
        entities = definition.entities
        self._missing: list[str] = []
        self.device = device
        self.timestep = timestep
        robots = [entity for entity in entities if entity.shape == "robot"]
        assets_in_scene = [robot_asset(r.asset_id) for r in robots]
        contact_budget = sum(max(64, asset.contact_capacity) for asset in assets_in_scene)
        constraint_budget = sum(max(256, asset.constraint_capacity) for asset in assets_in_scene)
        smallest_step = min(
            (a.source_timestep or timestep for a in assets_in_scene), default=timestep
        )
        self.substeps = max(1, math.ceil(timestep / smallest_step))
        self.physics_timestep = timestep / self.substeps
        robot_count = len(robots)
        arm_workcell = bool(robots) and all(fixed_base(robot) for robot in robots)
        # Contacts movable objects add: mujoco_warp writes up to four per convex shape
        # against a heightfield or a neighbour, and a box on a box makes eight.
        props = sum(
            8 * max(1, len(entity.mesh.colliders) if entity.mesh else 1)
            for entity in entities
            if entity.mass and entity.shape != "robot"
        )
        # Robot cameras see movable models on their own shapes too, so depth and
        # segmentation match what the editor draws.
        textured = assets is None or warp_textured(definition)
        configs = {}
        for entity in entities:
            if not entity.mass:
                continue
            if not textured and entity.mesh and any(s.texture for s in entity.mesh.surfaces):
                self._missing.append(entity.id)
            if entity.controller == "source_control":
                from functools import partial

                configs[entity.id] = source_entity_cfg(
                    robot_asset(entity.asset_id),
                    partial(entity_spec, entity, assets, placed=False),
                    {"pos": entity.position, "rot": entity.quaternion},
                    entity.initial_joints,
                )
                continue
            configs[entity.id] = EntityCfg(
                # mjlab bolts a fixed base under a mocap body at the robot's pose itself.
                spec_fn=lambda definition=entity: entity_spec(
                    definition, assets, placed=not fixed_base(definition), textured=textured
                ),
                init_state=EntityCfg.InitialStateCfg(
                    pos=entity.position,
                    rot=entity.quaternion,
                    joint_pos={joint.name: joint.position for joint in entity.initial_joints},
                ),
                articulation=EntityArticulationInfoCfg(
                    actuators=(
                        MenageriePdActuatorCfg(
                            target_names_expr=(".*_joint",), stiffness=45.0, damping=3.0
                        )
                        if entity.controller == "home_hold"
                        else XmlActuatorCfg(
                            target_names_expr=tuple(
                                re.escape(j.name) for j in entity.initial_joints
                            )
                        ),
                    )
                )
                if entity.shape == "robot"
                else None,
            )

        self.definition = definition
        self.scene = Scene(
            SceneCfg(
                num_envs=1,
                entities=configs,
                sensors=tuple(camera_sensor_cfg(camera) for camera in definition.cameras),
                spec_fn=lambda spec: self._missing.extend(
                    # Robot cameras render this model with mujoco_warp.
                    add_world_geometry(spec, definition, assets, renderer="warp")
                ),
            ),
            device,
        )
        self.sim = Simulation(
            num_envs=1,
            device=device,
            model=self.scene.compile(),
            cfg=SimulationCfg(
                njmax=64 + constraint_budget + 4 * props,
                nconmax=32 + contact_budget + props,
                mujoco=MujocoCfg(
                    timestep=self.physics_timestep,
                    integrator="implicitfast",
                    iterations=50 if robot_count else 20,
                    ls_iterations=40 if arm_workcell else 10,
                    cone="elliptic" if robot_count else "pyramidal",
                    impratio=100 if robot_count else 1,
                    # Preserve Go2 margins using MJWarp's supported legacy CCD.
                    disableflags=("multiccd", "nativeccd")
                    if robot_count and not arm_workcell
                    else (),
                ),
            ),
        )
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        if self.scene.sensor_context:
            self.sim.set_sensor_context(self.scene.sensor_context)
        # The compiled scene spec keeps its own copy of every mesh (1.4 GB in a park of
        # 3 M triangles), and nothing reads it once the simulation exists.
        self.scene._spec = None
        self.reset()

    def warmup(self) -> None:
        # CUDA graph capture happens during construction. Exercise controller
        # writes and the real step/readback path too, including on CPU where
        # there is no graph capture. None of this advances the session clock.
        self.step()
        self.snapshot()
        self.contacts()
        self.reset()

    def step(self, *, record_controls=None) -> list | None:
        entity = self.scene[record_controls] if record_controls else None
        controls = [] if entity is not None else None
        for _ in range(self.substeps):
            self.scene.write_data_to_sim()
            if entity is not None:
                controls.append(self.sim.data.ctrl[0, entity.indexing.ctrl_ids].cpu().tolist())
            self.sim.step()
            self.scene.update(self.physics_timestep)
        return controls

    def recording_channels(self, entity_id):
        entity = self.scene[entity_id]
        return {
            "joints": list(entity.joint_names),
            "actuators": [
                self.sim.mj_model.actuator(i).name.removeprefix(f"{entity_id}/")
                for i in entity.indexing.ctrl_ids.cpu().tolist()
            ],
        }

    def recording_state(self, entity_id):
        data = self.scene[entity_id].data
        return {
            "position": data.joint_pos[0].cpu().tolist(),
            "velocity": data.joint_vel[0].cpu().tolist(),
            "action": data.joint_pos_target[0].cpu().tolist(),
            "target_velocity": data.joint_vel_target[0].cpu().tolist(),
        }

    def reset(self) -> None:
        from .controller import reset_position_control

        self.sim.reset()
        self.scene.reset()
        for entity in self.scene.entities.values():
            if not entity.is_fixed_base:  # An arm's base stays bolted where it stands.
                entity.write_root_state_to_sim(entity.data.default_root_state)
            if entity.num_joints:
                entity.write_joint_state_to_sim(
                    entity.data.default_joint_pos, entity.data.default_joint_vel
                )
                entity.set_joint_position_target(entity.data.default_joint_pos)
        for definition in self.entities:
            if definition.controller == "home_hold":
                reset_position_control(self.scene[definition.id])
        self.sim.forward()

    def start_walk(self, request, step):
        from .walking import Go2Walker

        return Go2Walker(self.scene[request.entity_id], request, step)

    def start_joint_action(self, entity_id, joint_names) -> None:
        from .controller import enable_position_control

        if next(e for e in self.entities if e.id == entity_id).controller == "home_hold":
            enable_position_control(self.scene[entity_id], joint_names)

    def set_joint_targets(self, entity_id, names, positions, velocities) -> None:
        import torch

        entity = self.scene[entity_id]
        targets = dict(zip(names, zip(positions, velocities, strict=True), strict=True))
        positions, velocities = zip(*(targets[name] for name in entity.joint_names), strict=True)
        entity.set_joint_position_target(
            torch.tensor([positions], device=self.device, dtype=entity.data.joint_pos_target.dtype)
        )
        entity.set_joint_velocity_target(
            torch.tensor([velocities], device=self.device, dtype=entity.data.joint_vel_target.dtype)
        )

    def snapshot(self) -> tuple[EntityState, ...]:
        import torch

        # MJWarp's step leaves derived body transforms stale; forward refreshes them.
        self.sim.forward()
        if (
            not torch.isfinite(self.sim.data.qpos).all()
            or not torch.isfinite(self.sim.data.qvel).all()
        ):
            raise RuntimeError("Physics produced non-finite state. Reset before continuing.")
        result = []
        for definition in self.entities:
            if not definition.mass:
                result.append(
                    EntityState(
                        id=definition.id,
                        position=definition.position,
                        quaternion=definition.quaternion,
                    )
                )
                continue
            entity = self.scene[definition.id]
            data = entity.data
            joint_pos = data.joint_pos[0].detach().cpu().tolist()
            joint_vel = data.joint_vel[0].detach().cpu().tolist()
            target_pos = data.joint_pos_target[0].detach().cpu().tolist()
            target_vel = data.joint_vel_target[0].detach().cpu().tolist()
            body_pos = data.body_link_pos_w[0].detach().cpu().tolist()
            body_quat = data.body_link_quat_w[0].detach().cpu().tolist()
            result.append(
                EntityState(
                    id=definition.id,
                    position=tuple(data.root_link_pos_w[0].detach().cpu().tolist()),
                    quaternion=tuple(data.root_link_quat_w[0].detach().cpu().tolist()),
                    velocity=tuple(data.root_link_lin_vel_w[0].detach().cpu().tolist()),
                    joints=tuple(
                        JointPose(name=name, position=position, velocity=velocity)
                        for name, position, velocity in zip(
                            entity.joint_names, joint_pos, joint_vel, strict=True
                        )
                    ),
                    targets=tuple(
                        JointPose(name=name, position=position, velocity=velocity)
                        for name, position, velocity in zip(
                            entity.joint_names, target_pos, target_vel, strict=True
                        )
                    )
                    if definition.controller in ("source_position", "home_hold")
                    else (),
                    bodies=tuple(
                        BodyPose(name=name, position=position, quaternion=quaternion)
                        for name, position, quaternion in zip(
                            entity.body_names, body_pos, body_quat, strict=True
                        )
                    ),
                )
            )
        return tuple(result)

    def contacts(self) -> int:
        count = int(self.sim.data.nacon[0].item())
        if count >= self.sim.data.naconmax or int(self.sim.data.nefc.max()) >= self.sim.data.njmax:
            raise RuntimeError("Physics contact/constraint capacity exhausted.")
        return count

    def capture_camera(self, camera_id: str) -> dict:
        from .cameras import encode_camera

        return encode_camera(self.read_camera(camera_id))

    def read_camera(self, camera_id):
        """Copy synchronized sensor arrays before the next owner step reuses them."""
        import mujoco
        import numpy as np

        camera = next((c for c in self.definition.cameras if c.id == camera_id), None)
        if camera is None:
            raise ValueError("Unknown scene camera.")
        self.sim.forward()
        self.sim.sense()
        sensor = self.scene[camera.id]
        sensor.update(0)
        data = sensor.data
        segmentation = None
        if camera.segmentation and data.segmentation is not None:
            segmentation = self.instances(data.segmentation[0].cpu().numpy())
        index = sensor.camera_idx
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(
            quaternion, self.sim.data.cam_xmat[0, index].cpu().numpy().reshape(9).astype(float)
        )
        focal = camera.height / (2 * math.tan(math.radians(camera.fovy / 2)))
        return {
            "camera_id": camera.id,
            "width": camera.width,
            "height": camera.height,
            "position": self.sim.data.cam_xpos[0, index].cpu().tolist(),
            "quaternion": quaternion.tolist(),
            "intrinsics": (focal, 0, camera.width / 2, 0, focal, camera.height / 2, 0, 0, 1),
            "rgb": data.rgb[0].cpu().numpy().copy(),
            "depth": data.depth[0, :, :, 0].cpu().numpy().copy() if camera.depth else None,
            "segmentation": segmentation,
            "objects": self.legend() if segmentation is not None else None,
            # Robot-camera datasets must not be silently degraded by missing textures.
            "appearance_complete": not self._missing,
        }

    def legend(self) -> list[dict]:
        """What each segmentation value stands for: the scene's objects in order, from 1;
        0 is nothing (the sky)."""
        return [
            {"value": index + 1, "id": e.id, "label": e.label or e.shape, "name": e.name}
            for index, e in enumerate(self.objects)
        ]

    def instances(self, typed):
        """A camera's typed segmentation (MuJoCo object id and type per pixel) as each
        pixel's object, numbered as legend() does."""
        import mujoco
        import numpy as np

        model = self.sim.mj_model
        numbers = {e.id: index + 1 for index, e in enumerate(self.objects)}
        ground = next((e.id for e in self.entities if e.shape == "plane"), None)
        owners = np.zeros(model.ngeom + 1, np.uint16)
        for geom in range(model.ngeom):
            # Each object's geoms hang from bodies named after it (a group's copies from
            # bodies named by each copy's id); the ground's from mjlab's terrain.
            body = model.body(int(model.geom_bodyid[geom])).name.split("/", 1)[0]
            owners[geom] = numbers.get(ground if body == "terrain" else body, 0)
        ids, kinds = typed[..., 0], typed[..., 1]
        geoms = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0) & (ids < model.ngeom)
        out = np.zeros(ids.shape, np.uint16)
        out[geoms] = owners[ids[geoms]]
        return out

    def close(self) -> None:
        self.scene = None
        self.sim = None
