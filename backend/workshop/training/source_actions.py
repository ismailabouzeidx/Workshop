"""mjlab action term for the source model's ctrl vector, in MJCF actuator order."""

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg


@dataclass(kw_only=True)
class SourceActionCfg(ActionTermCfg):
    fractions: tuple[float, ...] = ()

    def build(self, env):
        return SourceAction(self, env)


class SourceAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        limits, bounded = self._entity.control_range, self._entity.control_limited
        home = self._entity.home_ctrl
        self.center = torch.where(bounded, home.clamp(limits[:, 0], limits[:, 1]), home)
        self.up = torch.where(bounded, limits[:, 1] - self.center, 1.0)
        self.down = torch.where(bounded, self.center - limits[:, 0], 1.0)
        if cfg.fractions:
            fractions = home.new_tensor(cfg.fractions)
            self.up *= fractions
            self.down *= fractions
        self._raw = home.new_zeros(env.num_envs, home.numel())
        self._control = self.center.expand_as(self._raw)

    @property
    def raw_action(self):
        return self._raw

    @property
    def action_dim(self):
        return self._raw.shape[1]

    def process_actions(self, actions):
        self._raw.copy_(actions)
        unit = actions.clamp(-1, 1)
        self._control = self.center + unit * torch.where(unit >= 0, self.up, self.down)

    def apply_actions(self):
        self._entity.set_source_control(self._control)
