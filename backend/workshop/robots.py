"""Bundled and verified downloaded Menagerie assets shared by physics and rendering."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict

from .scene import EntityDefinition, JointPose, Quaternion, Vector3

ASSET_ROOT = Path(__file__).resolve().parents[2] / "assets" / "menagerie"
ROBOT_FILES = {
    "unitree_go2": ("Unitree Go2", ASSET_ROOT / "unitree_go2" / "go2.xml"),
    "unitree_go1": ("Unitree Go1", ASSET_ROOT / "unitree_go1" / "go1.xml"),
}


class RobotAsset(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    mass: float
    size: Vector3
    home_joints: tuple[JointPose, ...]
    joint_limits: tuple["JointLimit", ...]
    bodies: int
    body_names: tuple[str, ...]
    spawn_height: float
    home_quaternion: Quaternion
    controller: str


class JointLimit(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    lower: float
    upper: float


def robot_spec(asset_id: str) -> mujoco.MjSpec:
    if asset_id in ROBOT_FILES:
        spec = mujoco.MjSpec.from_file(str(ROBOT_FILES[asset_id][1]))
    else:
        from .robot_library import installed_source

        _, path = installed_source(asset_id)
        spec = downloaded_spec(path)
    # Give the original unnamed free joint a stable identity in both models.
    free = [joint for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError("Robot assets must have one floating root.")
    free[0].name = "root"
    return spec


def downloaded_spec(path: Path) -> mujoco.MjSpec:
    """Admit only source position models this adapter can faithfully control today."""
    spec = mujoco.MjSpec.from_file(str(path))
    model = spec.compile()
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1 or model.jnt_bodyid[free[0]] != 1 or model.body_parentid[1] != 0:
        raise ValueError("This robot needs one floating root; fixed bases are not supported yet.")
    if sum(model.body_parentid[1:] == 0) != 1:
        raise ValueError("Robot packages must contain one root body and no world geometry.")
    if any(model.geom_bodyid == 0):
        raise ValueError("Robot packages must not contain a separate ground or scene.")
    joints = set(range(model.njnt)) - {int(free[0])}
    if (
        not joints
        or len(joints) > 64
        or any(
            model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
            or not model.jnt_limited[j]
            or not model.joint(j).name
            for j in joints
        )
    ):
        raise ValueError("This robot needs 1–64 named, limited hinge joints (radians).")
    if any(not model.body(i).name for i in range(1, model.nbody)):
        raise ValueError("Every robot body needs a source name for shared physical observations.")
    actuated = []
    for i in range(model.nu):
        gain, bias = model.actuator_gainprm[i], model.actuator_biasprm[i]
        if (
            model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT
            or model.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_NONE
            or model.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE
            or gain[0] <= 0
            or not np.isclose(bias[1], -gain[0])
            or not np.allclose(gain[1:], 0)
            or bias[0] != 0
            or not np.allclose(model.actuator_gear[i], (1, 0, 0, 0, 0, 0))
        ):
            raise ValueError(
                "This robot needs direct source position actuators; motor, tendon and mixed "
                "control need a dedicated adapter."
            )
        actuated.append(int(model.actuator_trnid[i, 0]))
    if len(actuated) != len(joints) or set(actuated) != joints:
        raise ValueError("Every robot joint needs exactly one source position actuator.")
    # The viewport and mjlab use visual/collision groups 2/3 consistently.
    if not np.any(model.geom_group == 2) or not np.any(
        (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    ):
        raise ValueError(
            "This robot needs source visual geometry in group 2 and collision geometry."
        )
    return spec


@lru_cache(maxsize=64)
def robot_asset(asset_id: str) -> RobotAsset:
    model = robot_spec(asset_id).compile()
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_kinematics(model, data)
    corners = np.array(list(product((-1, 1), repeat=3)))
    points = []
    for index in range(model.ngeom):
        if model.geom_group[index] != 2:
            continue
        center, half = model.geom_aabb[index].reshape(2, 3)
        local = center + corners * half
        points.extend(local @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index])
    bounds = np.array(points)
    return RobotAsset(
        id=asset_id,
        name=robot_name(asset_id),
        mass=float(model.body_mass.sum()),
        size=tuple((bounds.max(axis=0) - bounds.min(axis=0)).tolist()),
        home_joints=tuple(
            JointPose(name=model.joint(index).name, position=float(data.qpos[address]))
            for index, address in enumerate(model.jnt_qposadr)
            if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE
        ),
        joint_limits=tuple(
            JointLimit(
                name=model.joint(index).name,
                lower=float(model.jnt_range[index, 0]),
                upper=float(model.jnt_range[index, 1]),
            )
            for index in range(model.njnt)
            if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE
        ),
        bodies=model.nbody - 1,
        body_names=tuple(model.body(i).name for i in range(1, model.nbody)),
        spawn_height=max(0.55, float(data.qpos[2]) + 0.1),
        home_quaternion=tuple(data.qpos[3:7]),
        controller="home_hold" if asset_id == "unitree_go2" else "source_position",
    )


def robot_name(asset_id):
    if asset_id in ROBOT_FILES:
        return ROBOT_FILES[asset_id][0]
    from .robot_library import installed_source

    return installed_source(asset_id)[0]


@lru_cache(maxsize=32)
def body_shape(asset_id: str, body: str):
    """Convex pieces of a body's visible geometry in the body's own frame, as half-space
    equations, and their extent: where a camera mounted on that body would sit inside."""
    from scipy.spatial import ConvexHull

    model = robot_spec(asset_id).compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    index = model.body(body).id
    rotation, origin = data.xmat[index].reshape(3, 3), data.xpos[index]
    corners = np.array(list(product((-1, 1), repeat=3)))
    pieces = []
    for geom in np.flatnonzero((model.geom_bodyid == index) & (model.geom_group == 2)):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            local = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        else:
            center, half = model.geom_aabb[geom].reshape(2, 3)
            local = center + corners * half
        world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        pieces.append((world - origin) @ rotation)
    if not pieces:
        return (), None, None
    points = np.concatenate(pieces)
    hulls = tuple(ConvexHull(piece).equations for piece in pieces if len(piece) >= 4)
    return hulls, points.min(axis=0), points.max(axis=0)


def check_camera_mount(entity: EntityDefinition, camera) -> None:
    """Refuse a robot camera whose origin is inside the body it is mounted on."""
    hulls, low, high = body_shape(entity.asset_id, camera.body)
    point = np.asarray(camera.position)
    if not any((equations[:, :3] @ point + equations[:, 3] < -0.002).all() for equations in hulls):
        return
    x, y, z = (f"{a:.2f} to {b:.2f}" for a, b in zip(low, high, strict=True))
    hint = (
        f" (+X forward, +Z up). Place it outside, e.g. at ({high[0] + 0.02:.2f}, "
        f"{point[1]:.2f}, {point[2]:.2f}) to look forward from the front."
        if camera.body == robot_asset(entity.asset_id).body_names[0]
        else ". Place it outside that surface."
    )
    raise ValueError(
        f"Camera {camera.id} would sit inside {entity.id}'s {camera.body}, whose surface spans "
        f"x {x}, y {y}, z {z} m in that body's frame{hint}"
    )


def robot_catalog() -> tuple[RobotAsset, ...]:
    from .robot_library import manifests, read_install

    return tuple(
        robot_asset(asset_id)
        for asset_id in (*ROBOT_FILES, *(read_install(path).asset_id for path in manifests()))
    )


def robot_definition(asset_id: str, entity_id: str, position: Vector3) -> EntityDefinition:
    asset = robot_asset(asset_id)
    return EntityDefinition(
        id=entity_id,
        name=f"{asset.name} · {entity_id.rsplit('_', 1)[-1]}",
        shape="robot",
        size=asset.size,
        position=position,
        quaternion=asset.home_quaternion,
        color="#e0e1e4",
        mass=asset.mass,
        asset_id=asset.id,
        initial_joints=asset.home_joints,
        controller=asset.controller,
    )
