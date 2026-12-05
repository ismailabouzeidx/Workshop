"""Apply a pinned flat-ground Go2 velocity policy to the live mjlab articulation."""

import math
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .locations import ROOT


class Velocity(BaseModel):
    """Body-frame commands. Positive values mean forward, left and counterclockwise."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["velocity"]
    forward_m_s: float = Field(default=0, ge=-1, le=1)
    left_m_s: float = Field(default=0, ge=-1, le=1)
    yaw_rad_s: float = Field(default=0, ge=-1, le=1)
    seconds: float = Field(gt=0, le=30)


class Waypoint(BaseModel):
    """A point in world coordinates at the end of an unobstructed segment."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["waypoint"]
    x: float
    y: float
    speed_m_s: float = Field(default=0.5, ge=0.4, le=0.8)


class WalkRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    motion: Annotated[Velocity | Waypoint, Field(discriminator="kind")]


class WalkGo2(WalkRequest):
    entity_id: str
    scene_id: str
    scene_version: int
    episode: int


class StopWalk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    walk_id: UUID


class WalkStatus(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: UUID = Field(default_factory=uuid4)
    entity_id: str
    start_step: int
    start_xy: tuple[float, float]
    xy: tuple[float, float]
    yaw: float
    elapsed: float = 0.0
    velocity_command: tuple[float, float, float] = (0, 0, 0)
    status: Literal["walking", "reached", "completed", "interrupted", "failed"] = "walking"
    message: str = ""


class Go2Walker:
    period = 0.02  # Isaac Lab used four physics substeps of 0.005 s per policy action.

    def __init__(self, robot, request, step):
        import torch

        self.robot = robot
        self.motion = request.motion
        d = robot.data
        device = d.joint_pos.device
        self.policy = torch.jit.load(
            str(ROOT / "assets/policies/go2-flat/policy.pt"), map_location=device
        )
        self.policy.eval()
        # Isaac Lab's articulation order is breadth-first. Menagerie orders joints by leg.
        joints = [
            f"{leg}_{joint}_joint"
            for joint in ("hip", "thigh", "calf")
            for leg in ("FL", "FR", "RL", "RR")
        ]
        self.indices = [robot.joint_names.index(name) for name in joints]
        self.home = d.joint_pos.new_tensor(
            [[0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]]
        )
        self.previous = torch.zeros_like(self.home)
        self.next_update = 0.0
        xy, yaw = self.pose()
        self.status = WalkStatus(
            entity_id=request.entity_id, start_step=step, start_xy=xy, xy=xy, yaw=yaw
        )
        self.last_distance = None
        self.last_progress = 0.0
        # Menagerie models passive joint damping. These servo gains were tested on its
        # unmodified Go2 with the source motor limits and the editor's physics timestep.
        for actuator in robot.actuators:
            actuator.set_gains(
                slice(None),
                torch.full_like(actuator.stiffness, 65.0),
                torch.full_like(actuator.damping, 0.5),
            )
        robot.set_joint_velocity_target(torch.zeros_like(d.joint_vel))

    def pose(self):
        d = self.robot.data
        w, x, y, z = d.root_link_quat_w[0].tolist()
        return tuple(d.root_link_pos_w[0, :2].tolist()), math.atan2(
            2 * (w * z + x * y), 1 - 2 * (y * y + z * z)
        )

    def stop(self, state, reason):
        from .controller import reset_position_control

        reset_position_control(self.robot)
        self.robot.set_joint_position_target(self.robot.data.joint_pos.clone())
        self.status = self.status.model_copy(update={"status": state, "message": reason})

    def update(self, elapsed):
        import torch

        if elapsed + 1e-9 < self.next_update:
            return
        self.next_update += self.period
        xy, yaw = self.pose()
        self.status = self.status.model_copy(update={"xy": xy, "yaw": yaw, "elapsed": elapsed})
        d = self.robot.data
        if float(d.projected_gravity_b[0, 2]) > -0.6:
            return self.stop("failed", "Go2 tipped over.")
        if isinstance(self.motion, Velocity):
            if elapsed >= self.motion.seconds:
                return self.stop("completed", "Command duration reached.")
            cmd = (self.motion.forward_m_s, self.motion.left_m_s, self.motion.yaw_rad_s)
        else:
            dx, dy = self.motion.x - xy[0], self.motion.y - xy[1]
            distance = math.hypot(dx, dy)
            if distance <= 0.18:
                return self.stop("reached", "Within 0.18 m of the waypoint.")
            if self.last_distance is None or distance < self.last_distance - 0.1:
                self.last_distance, self.last_progress = distance, elapsed
            if elapsed - self.last_progress > 8 or elapsed >= 45:
                return self.stop(
                    "failed", "Waypoint unreachable within the time or progress limit."
                )
            heading = math.atan2(dy, dx) - yaw
            heading = math.atan2(math.sin(heading), math.cos(heading))
            # The flat policy has a low-speed dead zone on the Menagerie model.
            speed = min(self.motion.speed_m_s, max(0.4, distance))
            cmd = (
                speed * math.cos(heading),
                speed * math.sin(heading),
                max(-1.0, min(1.0, 2 * heading)),
            )
        self.status = self.status.model_copy(update={"velocity_command": cmd})
        with torch.inference_mode():
            obs = torch.cat(
                (
                    d.root_link_lin_vel_b,
                    d.root_link_ang_vel_b,
                    d.projected_gravity_b,
                    self.home.new_tensor([cmd]),
                    d.joint_pos[:, self.indices] - self.home,
                    d.joint_vel[:, self.indices],
                    self.previous,
                ),
                dim=-1,
            )
            self.previous = self.policy(obs)
            self.robot.set_joint_position_target(
                self.home + 0.25 * self.previous, joint_ids=self.indices
            )
