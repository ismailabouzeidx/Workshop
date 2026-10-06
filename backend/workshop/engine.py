"""The mjlab adapter; GPU tensors and physical state stay inside this module."""

from .scene import BodyPose, EntityState, JointPose, SceneDefinition


class MjlabEngine:
    def __init__(self, definition: SceneDefinition, device: str, timestep: float):
        from mjlab.actuator import XmlActuatorCfg
        from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        from .geometry import add_geometry, entity_spec

        self.entities = definition.entities
        entities = definition.entities
        self.device = device
        self.timestep = timestep
        robot_count = sum(entity.shape == "robot" for entity in entities)
        configs = {}
        for entity in entities:
            if not entity.mass:
                continue
            configs[entity.id] = EntityCfg(
                spec_fn=lambda definition=entity: entity_spec(definition),
                init_state=EntityCfg.InitialStateCfg(
                    pos=entity.position,
                    rot=entity.quaternion,
                    joint_pos={joint.name: joint.position for joint in entity.initial_joints},
                ),
                articulation=EntityArticulationInfoCfg(
                    actuators=(XmlActuatorCfg(target_names_expr=(".*_joint",)),)
                )
                if entity.shape == "robot"
                else None,
            )

        def add_ground(spec):
            for entity in entities:
                if entity.shape == "plane":
                    add_geometry(spec.worldbody, entity, name=entity.id)

        self.scene = Scene(SceneCfg(num_envs=1, entities=configs, spec_fn=add_ground), device)
        self.sim = Simulation(
            num_envs=1,
            device=device,
            model=self.scene.compile(),
            cfg=SimulationCfg(
                njmax=64 + 256 * robot_count,
                nconmax=32 + 64 * robot_count,
                mujoco=MujocoCfg(
                    timestep=timestep,
                    iterations=50 if robot_count else 20,
                    ls_iterations=10,
                    cone="elliptic" if robot_count else "pyramidal",
                    impratio=100 if robot_count else 1,
                    # Preserve Go2 margins using MJWarp's supported legacy CCD.
                    disableflags=("multiccd", "nativeccd") if robot_count else (),
                ),
            ),
        )
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        from .controller import HomeHoldController

        self.controllers = {
            entity.id: HomeHoldController(self.scene[entity.id], self.sim.mj_model)
            for entity in entities
            if entity.controller == "home_hold"
        }
        self.reset()

    def warmup(self) -> None:
        # CUDA graph capture happens during construction. Exercise controller
        # writes and the real step/readback path too, including on CPU where
        # there is no graph capture. None of this advances the session clock.
        self.step()
        self.snapshot()
        self.contacts()
        self.reset()

    def step(self) -> None:
        for definition in self.entities:
            if definition.shape != "robot":
                continue
            controller = self.controllers.get(definition.id)
            if controller:
                controller.apply()
            else:
                entity = self.scene[definition.id]
                entity.set_joint_effort_target(entity.data.default_joint_pos * 0)
        self.scene.write_data_to_sim()
        self.sim.step()
        self.scene.update(self.timestep)

    def reset(self) -> None:
        self.sim.reset()
        self.scene.reset()
        for entity in self.scene.entities.values():
            entity.write_root_state_to_sim(entity.data.default_root_state)
            if entity.num_joints:
                entity.write_joint_state_to_sim(
                    entity.data.default_joint_pos, entity.data.default_joint_vel
                )
        self.sim.forward()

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
                result.append(EntityState(id=definition.id, position=definition.position))
                continue
            entity = self.scene[definition.id]
            data = entity.data
            joint_pos = data.joint_pos[0].detach().cpu().tolist()
            joint_vel = data.joint_vel[0].detach().cpu().tolist()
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

    def close(self) -> None:
        self.controllers.clear()
        self.scene = None
        self.sim = None
