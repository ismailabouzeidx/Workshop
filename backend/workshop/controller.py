"""Bind mjlab's PD implementation to unmodified Menagerie motor actuators."""

from dataclasses import dataclass

import torch
from mjlab.actuator import IdealPdActuator, IdealPdActuatorCfg
from mjlab.entity import Entity, EntityCfg

# Software servo gains; motor limits always come from the source model.
POSITION_STIFFNESS = 150.0
POSITION_DAMPING = 5.0


class ScopedBodyEntity(Entity):
    """Expose MJCF link paths such as wx250s/gripper_link to mjlab's body matchers."""

    @property
    def body_names(self):
        names = tuple(body.name for body in self.spec.bodies[1:])
        # Scene.attach prepends the entity name. The rest belongs to the source.
        return tuple(name.partition("/")[2] for name in names) if self.spec.parent else names


class ScopedBodyEntityCfg(EntityCfg):
    def build(self):
        return ScopedBodyEntity(self)


def enable_position_control(entity, joint_names):
    for actuator in entity.actuators:
        stiffness, damping = actuator.stiffness.clone(), actuator.damping.clone()
        for index, name in enumerate(actuator.target_names):
            if name in joint_names:
                stiffness[:, index] = POSITION_STIFFNESS
                damping[:, index] = POSITION_DAMPING
        actuator.set_gains(slice(None), stiffness, damping)


def reset_position_control(entity):
    for actuator in entity.actuators:
        actuator.set_gains(slice(None), actuator.default_stiffness, actuator.default_damping)


@dataclass(kw_only=True)
class MenageriePdActuatorCfg(IdealPdActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return MenageriePdActuator(self, entity, target_ids, target_names)


class MenageriePdActuator(IdealPdActuator):
    def edit_spec(self, spec, target_names):
        # The actuator extension hook normally creates new motors. Bind the
        # source motors instead, preserving their gears and limits.
        motors = {actuator.target: actuator for actuator in spec.actuators}
        self._mjs_actuators = [motors[name] for name in target_names]

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        ids = self.global_ctrl_ids.cpu().numpy()
        limits = torch.as_tensor(
            mj_model.actuator_ctrlrange[ids], device=device, dtype=self.stiffness.dtype
        )
        if not torch.allclose(limits[:, 0], -limits[:, 1]) or not (limits[:, 1] > 0).all():
            raise ValueError("This PD adapter requires symmetric, bounded source motors.")
        self.force_limit = limits[:, 1].expand_as(self.stiffness).clone()
        self.default_force_limit = self.force_limit.clone()


@dataclass(kw_only=True)
class SourceEntityCfg(EntityCfg):
    """A source-controlled entity with the full MJCF keyframe (including ball joints)."""

    home_qpos: tuple[float, ...]
    home_control: tuple[float, ...]
    saved_joints: dict[str, float]
    pid_asset: str | None

    def build(self):
        return SourceEntity(self)


class SourceEntity(ScopedBodyEntity):
    """Expose one control per original MuJoCo actuator, independent of transmission."""

    @property
    def is_actuated(self):
        return True

    @property
    def joint_names(self):
        names = tuple(j.name for j in self._non_free_joints)
        return tuple(name.partition("/")[2] for name in names) if self.spec.parent else names

    def _identify_joints(self):
        import mujoco

        super()._identify_joints()
        # Workshop joint readouts are scalar. Ball joints keep their full dynamics
        # and their links' quaternion poses appear in every snapshot.
        self._non_free_joints = tuple(
            j for j in self._non_free_joints if j.type != mujoco.mjtJoint.mjJNT_BALL
        )

    def _add_initial_state_keyframe(self):
        import numpy as np

        model = self.spec.compile()
        qpos = np.array(self.cfg.home_qpos)
        if self.is_fixed_base:
            self.root_body.pos[:] = self.cfg.init_state.pos
            self.root_body.quat[:] = self.cfg.init_state.rot
        else:
            qpos[:7] = (*self.cfg.init_state.pos, *self.cfg.init_state.rot)
        for name, pos in self.cfg.saved_joints.items():
            qpos[model.joint(name).qposadr[0]] = pos
        self.spec.add_key(name="init_state", qpos=qpos, ctrl=self.cfg.home_control)

    def _compute_indexing(self, model, device):
        indexing = super()._compute_indexing(model, device)
        ids = [j.id for j in self._non_free_joints]
        indexing.joint_q_adr = torch.as_tensor(model.jnt_qposadr[ids], device=device).long()
        indexing.joint_v_adr = torch.as_tensor(model.jnt_dofadr[ids], device=device).long()
        return indexing

    def initialize(self, mj_model, model, data, device):
        import mujoco

        super().initialize(mj_model, model, data, device)
        self.pid = None
        ids = self.indexing.ctrl_ids.cpu().numpy()
        ranges = mj_model.actuator_ctrlrange[ids]
        limited = mj_model.actuator_ctrllimited[ids]
        if self.cfg.pid_asset:
            from .robots import robot_spec
            from .source_pid import PluginForces

            source = robot_spec(self.cfg.pid_asset).compile()
            self.pid = PluginForces(source, mj_model.opt.timestep, data.nworld)
            self.pid_joints = [self.joint_names.index(name) for name in self.pid.joints]
            ranges, limited = source.actuator_ctrlrange, source.actuator_ctrllimited
        self.control_range = torch.as_tensor(ranges, device=device, dtype=torch.float)
        self.control_limited = torch.as_tensor(limited, device=device).bool()
        self.home_ctrl = torch.tensor(self.cfg.home_control, device=device, dtype=torch.float)
        # MuJoCo reset restores qpos0. Restore this robot's authored configuration
        # too, including passive spherical joints, for full and partial resets.
        addresses = [
            adr
            for j in self.spec.joints
            if j.type != mujoco.mjtJoint.mjJNT_FREE
            for adr in range(
                int(mj_model.jnt_qposadr[j.id]),
                int(mj_model.jnt_qposadr[j.id])
                + (4 if j.type == mujoco.mjtJoint.mjJNT_BALL else 1),
            )
        ]
        if self.pid:
            self.targets = self.home_ctrl.expand(data.nworld, -1).clone()
        self._pose_addresses = torch.tensor(addresses, device=device, dtype=torch.long)
        self._home_pose = torch.tensor(
            mj_model.key("init_state").qpos[addresses], device=device, dtype=torch.float
        )

    def set_source_control(self, controls):
        if self.pid:
            self.targets.copy_(controls)
        else:
            self.write_ctrl_to_sim(controls)

    def write_data_to_sim(self, env_ids=None):
        if self.pid and env_ids is None:
            forces = self.pid.compute(
                self.targets,
                self.data.joint_pos[:, self.pid_joints],
                self.data.joint_vel[:, self.pid_joints],
            )
            self.write_ctrl_to_sim(forces)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        if isinstance(rows, torch.Tensor):
            rows = rows[:, None]
        self.data.data.qpos[rows, self._pose_addresses] = self._home_pose
        if self.pid:
            selected = slice(None) if env_ids is None else env_ids
            self.pid.reset(
                selected.cpu().numpy() if isinstance(selected, torch.Tensor) else selected
            )
            self.targets[selected] = self.home_ctrl
        else:
            self.write_ctrl_to_sim(self.home_ctrl, env_ids=env_ids)


def source_entity_cfg(asset, spec_fn, state, joints):
    if asset.pid_plugin:
        from functools import partial

        from .source_pid import force_motor_spec

        spec_fn = partial(force_motor_spec, spec_fn)
    return SourceEntityCfg(
        spec_fn=spec_fn,
        pid_asset=asset.id if asset.pid_plugin else None,
        init_state=EntityCfg.InitialStateCfg(**state, joint_pos=None),
        home_qpos=asset.home_qpos,
        home_control=asset.home_control,
        saved_joints={j.name: j.position for j in joints},
    )
