"""What a task spec can say about a robot without naming its parts.

A body plan gives the roles a spec refers to, such as "{base}", "{feet}" or
"{upper_leg_joints}", and how the robot's motors are driven while learning. Specs
list the kinds of body they fit (for example "quadruped"), so a walking task never
compiles for an arm.

Go2 and Go1 keep the plans their walking recipe was tuned with. Any other robot's
plan is read from its own model at its home pose: the base is the root body, the
feet are the end bodies whose collision shapes reach the ground, and the motors are
the robot's own position actuators. The training model then names those feet, the
remaining collision shapes and the IMU the way the Go2's are (learning_spec), so a
quadruped task fits every quadruped.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

QUADRUPED_FEET = ("FL", "FR", "RL", "RR")
BIPED_FEET = ("left_foot", "right_foot")
# Collision shapes this close to the lowest one touch the ground at the home pose.
GROUND = 0.02


@dataclass(frozen=True)
class BodyPlan:
    asset_id: str
    kinds: tuple[str, ...]
    base: str
    feet: tuple[str, ...]
    imu: str
    # "pd": Workshop's PD actuator with this stiffness and damping; "source": the
    # model's own position actuators, whose gains set the action scale when the
    # stiffness is None.
    actuators: Literal["pd", "source"]
    stiffness: float | None
    damping: float | None
    # Which motor bound sets one unit of action; "none": a quarter radian.
    motor_limit: Literal["ctrlrange", "forcerange", "none"]
    # Regular expressions for the joints nearer the body and the knees.
    upper_leg_joints: str = ""
    lower_leg_joints: str = ""
    # Joints driven by the source actuators, as regular expressions.
    actuated: tuple[str, ...] = (".*_joint",)
    # Root height standing at the home pose; None keeps the walking recipe's 0.3 m.
    height: float | None = None
    # Below this root height a robot is crouching rather than walking.
    crouch_height: float = 0.23
    # Derived plans: the robot's own foot bodies, in the order of `feet`.
    foot_bodies: tuple[str, ...] = ()

    @property
    def roles(self):
        return {
            "base": self.base,
            "feet": list(self.feet),
            "imu": self.imu,
            "upper_leg_joints": self.upper_leg_joints,
            "lower_leg_joints": self.lower_leg_joints,
            "crouch_height": self.crouch_height,
        }


PLANS = {
    "unitree_go2": BodyPlan(
        asset_id="unitree_go2",
        kinds=("quadruped",),
        base="base",
        feet=QUADRUPED_FEET,
        imu="imu",
        actuators="pd",
        stiffness=45.0,
        damping=1.0,
        motor_limit="ctrlrange",
        upper_leg_joints=".*(FR|FL|RR|RL)_(hip|thigh)_joint.*",
        lower_leg_joints=".*(FR|FL|RR|RL)_calf_joint.*",
    ),
    "unitree_go1": BodyPlan(
        asset_id="unitree_go1",
        kinds=("quadruped",),
        base="trunk",
        feet=QUADRUPED_FEET,
        imu="imu",
        actuators="source",
        stiffness=100.0,
        damping=None,
        motor_limit="forcerange",
        upper_leg_joints=".*(FR|FL|RR|RL)_(hip|thigh)_joint.*",
        lower_leg_joints=".*(FR|FL|RR|RL)_calf_joint.*",
    ),
}


def trainable(asset_id):
    try:
        plan(asset_id)
    except ValueError:
        return False
    return True


def plan(asset_id):
    if asset_id in PLANS:
        return PLANS[asset_id]
    try:
        return derived(asset_id)
    except ValueError as error:
        raise ValueError(f"{asset_id} cannot be trained yet: {error}") from None


def home(model):
    """MjData at the model's home keyframe, or its reference pose."""
    import mujoco

    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    return data


def lowest(model, data, geom):
    """The lowest world height a geom reaches. Bounding boxes would overstate how far
    a tilted capsule reaches down and mistake a shin for a foot."""
    import mujoco
    import numpy as np

    kind, size = model.geom_type[geom], model.geom_size[geom]
    z, row = data.geom_xpos[geom][2], data.geom_xmat[geom].reshape(3, 3)[2]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(z - size[0])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(z - abs(row[2]) * size[1] - size[0])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(z - abs(row[2]) * size[1] - size[0] * np.sqrt(max(0.0, 1 - row[2] ** 2)))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(z - np.abs(row) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return float(z + (model.mesh_vert[start : start + count] @ row).min())
    center, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
    return float(z + row @ center - np.abs(row) @ half)


def footing(model, data):
    """End bodies whose collision shapes reach the ground, each with its lowest geom."""
    heights = {
        g: lowest(model, data, g)
        for g in range(model.ngeom)
        if model.geom_contype[g] or model.geom_conaffinity[g]
    }
    floor = min(heights.values())
    parents = set(model.body_parentid[1:].tolist())
    feet = {}
    for geom, height in heights.items():
        body = int(model.geom_bodyid[geom])
        if body in parents or height > floor + GROUND:
            continue
        if body not in feet or height < heights[feet[body]]:
            feet[body] = geom
    return feet, floor


@lru_cache(maxsize=64)
def derived(asset_id):
    """A body plan read from a robot's own model at its home pose."""
    import mujoco
    import numpy as np

    from ..robots import robot_spec

    model = robot_spec(asset_id).compile()
    if model.njnt == 0 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("only robots with a floating base train so far.")
    data = home(model)
    feet, floor = footing(model, data)
    # Each foot's place in the base frame: x forward, y to the left.
    rotation = data.xmat[1].reshape(3, 3)
    placed = {body: rotation.T @ (data.xpos[body] - data.xpos[1]) for body in feet}
    if len(feet) == 4:
        named = {
            ("F" if p[0] > 0 else "R") + ("L" if p[1] > 0 else "R"): body
            for body, p in placed.items()
        }
        if sorted(named) != sorted(QUADRUPED_FEET):
            raise ValueError("its four feet are not one at each corner of the body.")
        names, kinds = QUADRUPED_FEET, ("quadruped",)
    elif len(feet) == 2:
        named = {"left_foot" if p[1] > 0 else "right_foot": body for body, p in placed.items()}
        if len(named) != 2:
            raise ValueError("its two feet are not one on each side.")
        names, kinds = BIPED_FEET, ("biped",)
    else:
        raise ValueError(f"it stands on {len(feet)} parts; quadrupeds and bipeds train so far.")
    upper, lower = [], []
    for name in names:
        chain, body = [], named[name]
        while body > 1:
            chain += [
                model.joint(j).name
                for j in reversed(range(model.njnt))
                if model.jnt_bodyid[j] == body and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            ]
            body = int(model.body_parentid[body])
        chain.reverse()  # From the body outward.
        upper += chain[:-1]
        lower += chain[-1:]
    forces = model.actuator_forcerange[:, 1]
    sites = [model.site(i).name for i in range(model.nsite)]
    return BodyPlan(
        asset_id=asset_id,
        kinds=kinds,
        base=model.body(1).name,
        feet=names,
        imu="imu" if "imu" in sites else next((s for s in sites if "imu" in s), "imu"),
        actuators="source",
        stiffness=None,
        damping=None,
        motor_limit="forcerange" if bool(np.all(forces > 0)) else "none",
        upper_leg_joints="|".join(map(re.escape, upper)),
        lower_leg_joints="|".join(map(re.escape, lower)),
        actuated=tuple(
            re.escape(model.joint(int(model.actuator_trnid[i, 0])).name) for i in range(model.nu)
        ),
        height=float(data.xpos[1][2] - floor),
        # The Go2 walks at about 0.27 m and crouches below 0.23 m.
        crouch_height=round(0.8 * float(data.xpos[1][2] - floor), 3),
        foot_bodies=tuple(model.body(named[name]).name for name in names),
    )


def name_parts(spec, plan):
    """Name a derived robot's feet, collision shapes and IMU the way the Go2's are."""
    model = spec.compile()
    feet, _ = footing(model, home(model))
    lowest_geom = {model.body(body).name: geom for body, geom in feet.items()}
    for name, body in zip(plan.feet, plan.foot_bodies, strict=True):
        own = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(body).id]
        spec.body(body).geoms[own.index(lowest_geom[body])].name = name
    # A foot body's other collision shapes belong to the foot: compliant pads let a
    # shin brush the ground while standing, which is no fall.
    feet_of = {model.body(body).id: name for name, body in zip(plan.feet, plan.foot_bodies)}
    counts = {}
    for number, geom in enumerate(spec.geoms):
        if not (geom.contype or geom.conaffinity) or geom.name in plan.feet:
            continue
        foot = feet_of.get(int(model.geom_bodyid[number]))
        if foot is None:
            geom.name = f"collision_{number}"
        else:
            counts[foot] = counts.get(foot, 0) + 1
            geom.name = f"{foot}_{counts[foot]}"
    if plan.imu not in {site.name for site in spec.sites}:
        spec.body(plan.base).add_site(name=plan.imu, size=[0.01, 0.01, 0.01], group=5)
