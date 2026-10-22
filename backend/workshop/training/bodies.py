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

A compliant foot pad can sink until a harder shape of the same body touches down:
Spot's soft feet compress 1.5 cm standing still, and its shin meshes reach to 1.7 cm
above their lowest point. Such a shape is the foot's core, "{foot_cores}". Tasks let
a core touch the ground only while its own pad does, so a pad bottoming out is no
fall, but a robot sliding on its shins with its feet lifted is.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

QUADRUPED_FEET = ("FL", "FR", "RL", "RR")
BIPED_FEET = ("left_foot", "right_foot")
# Collision shapes this close to the lowest one touch the ground at the home pose.
GROUND = 0.02
# A shape this close above a foot's pad is level with it, a second sole, not a core.
LEVEL = 0.001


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
    # Regular expressions for the joints nearer the body and the knees, and for the
    # leg bodies between the base and the feet's own bodies (hips and thighs).
    upper_leg_joints: str = ""
    lower_leg_joints: str = ""
    upper_leg_bodies: str = ""
    # Actuated joints in no leg, such as a humanoid's waist and arms; none on the Go2.
    other_joints: str = ""
    # Joints driven by the source actuators, as regular expressions.
    actuated: tuple[str, ...] = (".*_joint",)
    # Root height standing at the home pose; None keeps the walking recipe's 0.3 m.
    height: float | None = None
    # Below this root height a robot is crouching rather than walking.
    crouch_height: float = 0.23
    # Derived plans: the robot's own foot bodies, in the order of `feet`.
    foot_bodies: tuple[str, ...] = ()
    # Each foot's core, or its pad for a foot without one; empty when no foot has one.
    foot_cores: tuple[str, ...] = ()
    # "body": every foot is a body of its own that stands on several shapes, such as
    # the four corner spheres under a humanoid's sole, and senses contact as that
    # body; "shape": each foot senses contact through its one lowest shape.
    foot_contact: Literal["shape", "body"] = "shape"

    @property
    def roles(self):
        return {
            "base": self.base,
            "feet": list(self.feet),
            "imu": self.imu,
            "upper_leg_joints": self.upper_leg_joints,
            "lower_leg_joints": self.lower_leg_joints,
            "upper_leg_bodies": self.upper_leg_bodies,
            "other_joints": self.other_joints,
            "crouch_height": self.crouch_height,
            "foot_cores": list(self.foot_cores),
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
        upper_leg_bodies="(FR|FL|RR|RL)_(hip|thigh)",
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
        upper_leg_bodies="(FR|FL|RR|RL)_(hip|thigh)",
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


def soles(model, data, feet):
    """Each foot's sole: the collision shapes of its body level with its lowest one,
    which it stands on together, the lowest first. Keyed by foot body, like `feet`."""
    found = {}
    for body, pad in feet.items():
        low = lowest(model, data, pad)
        found[body] = [pad] + [
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body
            and geom != pad
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])
            and lowest(model, data, geom) - low <= LEVEL
        ]
    return found


def cores(model, data, feet):
    """Each foot's core: the lowest other collision shape of its body that sits above
    the pad by less than the pad's compliance (its solimp width), so the pad
    bottoms out on it under load. Keyed by foot body, like `feet`."""
    found = {}
    for body, pad in feet.items():
        low, width = lowest(model, data, pad), float(model.geom_solimp[pad][2])
        rises = {
            geom: lowest(model, data, geom) - low
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body
            and geom != pad
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])
        }
        inside = [geom for geom, rise in rises.items() if LEVEL < rise < width]
        if inside:
            found[body] = min(inside, key=rises.get)
    return found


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
    upper, lower, limbs = [], [], []
    for name in names:
        chain, body = [], named[name]
        while body > 1:
            chain += [
                model.joint(j).name
                for j in reversed(range(model.njnt))
                if model.jnt_bodyid[j] == body and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            ]
            if body != named[name]:
                limbs.append(model.body(body).name)
            body = int(model.body_parentid[body])
        chain.reverse()  # From the body outward.
        upper += chain[:-1]
        lower += chain[-1:]
    forces = model.actuator_forcerange[:, 1]
    driven = [model.joint(int(model.actuator_trnid[i, 0])).name for i in range(model.nu)]
    sites = [model.site(i).name for i in range(model.nsite)]
    core = cores(model, data, feet)
    sole = soles(model, data, feet)
    shapes = {
        body: {
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and (model.geom_contype[g] or model.geom_conaffinity[g])
        }
        for body in feet
    }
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
        upper_leg_bodies="|".join(map(re.escape, limbs)),
        other_joints="|".join(re.escape(name) for name in driven if name not in {*upper, *lower}),
        actuated=tuple(map(re.escape, driven)),
        height=float(data.xpos[1][2] - floor),
        # The Go2 walks at about 0.27 m and crouches below 0.23 m.
        crouch_height=round(0.8 * float(data.xpos[1][2] - floor), 3),
        foot_bodies=tuple(model.body(named[name]).name for name in names),
        foot_cores=tuple(f"{name}_core" if named[name] in core else name for name in names)
        if core
        else (),
        foot_contact="body"
        if all(len(sole[body]) > 1 and set(sole[body]) == shapes[body] for body in feet)
        else "shape",
    )


def name_parts(spec, plan):
    """Name a derived robot's feet, their cores, collision shapes and IMU the way the
    Go2's are."""
    model = spec.compile()
    data = home(model)
    feet, _ = footing(model, data)
    core = cores(model, data, feet)
    sole = soles(model, data, feet)
    named = {*plan.feet, *plan.foot_cores}
    for name, body in zip(plan.feet, plan.foot_bodies, strict=True):
        number = model.body(body).id
        own = [g for g in range(model.ngeom) if model.geom_bodyid[g] == number]
        spec.body(body).geoms[own.index(feet[number])].name = name
        if number in core:
            spec.body(body).geoms[own.index(core[number])].name = f"{name}_core"
        # The rest of the sole is foot too, not a body part that may not touch down.
        for count, geom in enumerate(sole[number][1:], 2):
            spec.body(body).geoms[own.index(geom)].name = f"{name}_sole{count}"
            named.add(f"{name}_sole{count}")
    for number, geom in enumerate(spec.geoms):
        if (geom.contype or geom.conaffinity) and geom.name not in named:
            geom.name = f"collision_{number}"
    if plan.imu not in {site.name for site in spec.sites}:
        spec.body(plan.base).add_site(name=plan.imu, size=[0.01, 0.01, 0.01], group=5)
