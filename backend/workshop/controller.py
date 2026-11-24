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
