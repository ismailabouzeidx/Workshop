"""What a task spec can say about a robot without naming its parts.

A body plan gives the roles a spec refers to as "{base}", "{feet}" or "{imu}", and
how the robot's motors are driven while learning. Specs list the kinds of body they
fit (for example "quadruped"), so a walking task never compiles for an arm.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BodyPlan:
    asset_id: str
    kinds: tuple[str, ...]
    base: str
    feet: tuple[str, ...]
    imu: str
    # "pd": Workshop's PD actuator with this stiffness and damping; "source": the
    # model's own position actuators. Action scales use the stiffness either way.
    actuators: Literal["pd", "source"]
    stiffness: float
    damping: float | None
    # Which motor bound sets one unit of action: control or force range.
    motor_limit: Literal["ctrlrange", "forcerange"]

    @property
    def roles(self):
        return {"base": self.base, "feet": list(self.feet), "imu": self.imu}


PLANS = {
    "unitree_go2": BodyPlan(
        asset_id="unitree_go2",
        kinds=("quadruped",),
        base="base",
        feet=("FL", "FR", "RL", "RR"),
        imu="imu",
        actuators="pd",
        stiffness=45.0,
        damping=1.0,
        motor_limit="ctrlrange",
    ),
    "unitree_go1": BodyPlan(
        asset_id="unitree_go1",
        kinds=("quadruped",),
        base="trunk",
        feet=("FL", "FR", "RL", "RR"),
        imu="imu",
        actuators="source",
        stiffness=100.0,
        damping=None,
        motor_limit="forcerange",
    ),
}


def plan(asset_id):
    try:
        return PLANS[asset_id]
    except KeyError:
        raise ValueError(
            f"No training body plan for {asset_id!r}; trainable robots: {', '.join(PLANS)}."
        ) from None
