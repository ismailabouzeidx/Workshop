"""The only module that knows about mjlab, MuJoCo, and GPU tensors."""

from collections.abc import Callable

from .scene import Entity


class MjlabEngine:
    def __init__(self, entities: tuple[Entity, ...], device: str, timestep: float):
        import mujoco
        from mjlab.entity import EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        self.entities = entities
        self.device = device
        configs = {}
        for entity in entities:
            if not entity.mass:
                continue
            configs[entity.id] = EntityCfg(
                spec_fn=self._spec_factory(entity, mujoco),
                init_state=EntityCfg.InitialStateCfg(
                    pos=entity.position,
                    rot=entity.quaternion,
                ),
            )

        def add_ground(spec):
            spec.worldbody.add_geom(
                name="ground",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[10, 10, 0.1],
                friction=[0.8, 0.005, 0.0001],
            )

        self.scene = Scene(SceneCfg(num_envs=1, entities=configs, spec_fn=add_ground), device)
        self.sim = Simulation(
            num_envs=1,
            device=device,
            model=self.scene.compile(),
            cfg=SimulationCfg(
                njmax=64,
                nconmax=32,
                mujoco=MujocoCfg(timestep=timestep, iterations=20, ls_iterations=10),
            ),
        )
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.reset()

    @staticmethod
    def _spec_factory(entity: Entity, mujoco) -> Callable:
        def build():
            spec = mujoco.MjSpec()
            body = spec.worldbody.add_body(name="body")
            body.add_freejoint(name="root")
            is_box = entity.shape == "box"
            body.add_geom(
                name="visual",
                type=mujoco.mjtGeom.mjGEOM_BOX if is_box else mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[value / 2 for value in entity.size] if is_box else [entity.size[0], 0, 0],
                mass=entity.mass,
                friction=[0.8, 0.005, 0.0001],
            )
            return spec

        return build

    def step(self) -> None:
        self.sim.step()

    def reset(self) -> None:
        self.sim.reset()
        self.scene.reset()
        for entity in self.scene.entities.values():
            entity.write_root_state_to_sim(entity.data.default_root_state)
        self.sim.forward()

    def snapshot(self) -> tuple[Entity, ...]:
        # MJWarp's step leaves derived body transforms stale; forward refreshes them.
        self.sim.forward()
        result = []
        for definition in self.entities:
            if not definition.mass:
                result.append(definition)
                continue
            data = self.scene[definition.id].data
            result.append(
                definition.model_copy(
                    update={
                        "position": tuple(data.root_link_pos_w[0].detach().cpu().tolist()),
                        "quaternion": tuple(data.root_link_quat_w[0].detach().cpu().tolist()),
                        "velocity": tuple(data.root_link_lin_vel_w[0].detach().cpu().tolist()),
                    }
                )
            )
        return tuple(result)

    def close(self) -> None:
        self.scene = None
        self.sim = None
