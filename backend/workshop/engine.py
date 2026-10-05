"""The mjlab adapter; GPU tensors and physical state stay inside this module."""

from .scene import EntityState, SceneDefinition


class MjlabEngine:
    def __init__(self, definition: SceneDefinition, device: str, timestep: float):
        from mjlab.entity import EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        from .geometry import add_geometry, entity_spec

        self.entities = definition.entities
        entities = definition.entities
        self.device = device
        configs = {}
        for entity in entities:
            if not entity.mass:
                continue
            configs[entity.id] = EntityCfg(
                spec_fn=lambda definition=entity: entity_spec(definition),
                init_state=EntityCfg.InitialStateCfg(
                    pos=entity.position,
                    rot=entity.quaternion,
                ),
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
                njmax=64,
                nconmax=32,
                mujoco=MujocoCfg(timestep=timestep, iterations=20, ls_iterations=10),
            ),
        )
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.reset()

    def step(self) -> None:
        self.sim.step()

    def reset(self) -> None:
        self.sim.reset()
        self.scene.reset()
        for entity in self.scene.entities.values():
            entity.write_root_state_to_sim(entity.data.default_root_state)
        self.sim.forward()

    def snapshot(self) -> tuple[EntityState, ...]:
        # MJWarp's step leaves derived body transforms stale; forward refreshes them.
        self.sim.forward()
        result = []
        for definition in self.entities:
            if not definition.mass:
                result.append(EntityState(id=definition.id, position=definition.position))
                continue
            data = self.scene[definition.id].data
            result.append(
                EntityState(
                    id=definition.id,
                    position=tuple(data.root_link_pos_w[0].detach().cpu().tolist()),
                    quaternion=tuple(data.root_link_quat_w[0].detach().cpu().tolist()),
                    velocity=tuple(data.root_link_lin_vel_w[0].detach().cpu().tolist()),
                )
            )
        return tuple(result)

    def contacts(self) -> int:
        return int(self.sim.data.nacon[0].item())

    def close(self) -> None:
        self.scene = None
        self.sim = None
