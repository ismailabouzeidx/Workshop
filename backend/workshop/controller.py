"""A home-pose hold, applied as bounded torques; the base remains floating."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HomeHoldSettings:
    stiffness: float = 45.0  # N m / rad
    damping: float = 3.0  # N m s / rad


class HomeHoldController:
    def __init__(self, entity, model, settings: HomeHoldSettings = HomeHoldSettings()):
        import torch

        self.entity = entity
        self.settings = settings
        self.target = entity.data.default_joint_pos.clone()
        ctrl_ids = entity.indexing.ctrl_ids.cpu().numpy()
        limits = model.actuator_ctrlrange[ctrl_ids]
        self.lower = torch.as_tensor(limits[:, 0], device=self.target.device)
        self.upper = torch.as_tensor(limits[:, 1], device=self.target.device)

    def apply(self) -> None:
        data = self.entity.data
        torque = (
            self.settings.stiffness * (self.target - data.joint_pos)
            - self.settings.damping * data.joint_vel
        )
        self.entity.set_joint_effort_target(torque.clamp(self.lower, self.upper).float())
