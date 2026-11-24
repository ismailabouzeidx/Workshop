"""Bundled and verified downloaded Menagerie assets shared by physics and rendering."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .scene import EntityDefinition, JointPose, Quaternion, Vector3
from .source_controls import prepare_mechanism, torque_response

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
    # Bolted to the world at its saved position (an arm on a table), not free to fall.
    fixed: bool = False
    source_timestep: float | None = Field(default=None, exclude=True)
    torque_rates: tuple[float, ...] = Field(default=(), exclude=True)
    contact_capacity: int = Field(default=0, exclude=True)
    constraint_capacity: int = Field(default=0, exclude=True)
    pid_plugin: bool = Field(default=False, exclude=True)
    actuator_names: tuple[str, ...] = ()
    home_control: tuple[float, ...] = ()
    home_qpos: tuple[float, ...] = Field(default=(), exclude=True)


class JointLimit(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    lower: float
    upper: float


def prepared_robot(asset_id: str):
    native = False
    if asset_id in ROBOT_FILES:
        spec = mujoco.MjSpec.from_file(str(ROBOT_FILES[asset_id][1]))
    else:
        from .robot_library import installed_source

        _, path = installed_source(asset_id)
        spec, native = prepare_download(path)
    # Give the original unnamed free joint a stable identity in both models; an arm's base
    # is bolted to the world and has none.
    free = [joint for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) > 1:
        raise ValueError("Robot assets have one floating root or a fixed base.")
    if free:
        free[0].name = "root"
    return spec, native


def robot_spec(asset_id: str) -> mujoco.MjSpec:
    return prepared_robot(asset_id)[0]


def coupled(model) -> dict[int, int]:
    """Joints a joint equality ties to another (a gripper's second finger follows its
    first), as {follower: leader}."""
    pairs = {}
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            pairs[int(model.eq_obj2id[i])] = int(model.eq_obj1id[i])
    return pairs


def adapt_grippers(spec: mujoco.MjSpec) -> None:
    """A position servo on a fixed tendon over fingers a joint equality keeps together (the
    Panda's "split") as the same servo on its first finger joint, as mjlab drives the YAM's
    gripper: with every finger at the same opening q, the tendon's length is q times the sum
    of its coefficients, so the gains scale by that sum squared and the control by its
    inverse, and the fingers feel the same force. Nothing else changes."""
    if not any(a.trntype == mujoco.mjtTrn.mjTRN_TENDON for a in spec.actuators):
        return
    model = spec.compile()
    followers = coupled(model)
    for actuator in list(spec.actuators):
        if actuator.trntype != mujoco.mjtTrn.mjTRN_TENDON:
            continue
        tendon = model.tendon(actuator.target)
        start, count = int(model.tendon_adr[tendon.id]), int(model.tendon_num[tendon.id])
        if any(model.wrap_type[start + k] != mujoco.mjtWrap.mjWRAP_JOINT for k in range(count)):
            continue
        joints = [int(model.wrap_objid[start + k]) for k in range(count)]
        coefficients = [float(model.wrap_prm[start + k]) for k in range(count)]
        leader = joints[0]
        if any(followers.get(j) != leader for j in joints[1:]):
            continue
        gain, bias = list(actuator.gainprm), list(actuator.biasprm)
        if (
            actuator.gaintype != mujoco.mjtGain.mjGAIN_FIXED
            or actuator.biastype != mujoco.mjtBias.mjBIAS_AFFINE
            or gain[0] <= 0
            or bias[1] >= 0
            or bias[0] != 0
        ):
            continue
        total = sum(coefficients)
        stiffness, damping = -bias[1], -bias[2]
        per_control = gain[0] / stiffness / total
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.target = model.joint(leader).name
        actuator.gainprm[0] = stiffness * total * total
        actuator.biasprm[0], actuator.biasprm[1] = 0.0, -stiffness * total * total
        actuator.biasprm[2] = -damping * total * total
        actuator.ctrlrange = [v * per_control for v in actuator.ctrlrange]
        actuator.forcerange = [v * total for v in actuator.forcerange]
        index = next(i for i, a in enumerate(spec.actuators) if a.name == actuator.name)
        for key in spec.keys:
            if len(key.ctrl) > index:
                key.ctrl[index] = key.ctrl[index] * per_control


def downloaded_spec(path: Path) -> mujoco.MjSpec:
    return prepare_download(path)[0]


def prepare_download(path):
    spec = mujoco.MjSpec.from_file(str(path))
    adapt_grippers(spec)
    try:
        validate_position_model(spec.compile())
    except ValueError:
        # The joint-target adapter is only valid for direct position servos.
        # Other mechanisms keep the original actuators and transmissions intact.
        return prepare_mechanism(path), True
    return spec, False


def validate_position_model(model):
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) > 1 or (
        len(free) == 1 and (model.jnt_bodyid[free[0]] != 1 or model.body_parentid[1] != 0)
    ):
        raise ValueError("This robot needs one floating root or a base fixed to the world.")
    if sum(model.body_parentid[1:] == 0) != 1:
        raise ValueError("Robot packages must contain one root body and no world geometry.")
    if any(model.geom_bodyid == 0):
        raise ValueError("Robot packages must not contain a separate ground or scene.")
    joints = set(range(model.njnt)) - {int(j) for j in free}
    if (
        not joints
        or len(joints) > 64
        or any(
            int(model.jnt_type[j])
            not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            or not model.jnt_limited[j]
            or not model.joint(j).name
            for j in joints
        )
    ):
        raise ValueError(
            "This robot needs 1–64 named, limited hinge or slide joints (radians, meters)."
        )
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
    followers = coupled(model)
    if (
        len(actuated) != len(set(actuated))
        or set(actuated) | {j for j, leader in followers.items() if leader in actuated} != joints
    ):
        raise ValueError(
            "Every robot joint needs exactly one source position actuator, or a joint "
            "equality to one."
        )
    # The viewport and mjlab use visual/collision groups 2/3 consistently.
    if not np.any(model.geom_group == 2) or not np.any(
        (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    ):
        raise ValueError(
            "This robot needs source visual geometry in group 2 and collision geometry."
        )


def home_data(model, *, first_key=False):
    """Start at the source home pose, within each hinge or slide joint's travel."""
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home < 0 and first_key and model.nkey:
        home = 0
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    # MJCF can omit a home pose and have a reference angle outside its own limits.
    limited = model.jnt_limited.astype(bool) & np.isin(
        model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    )
    addresses = model.jnt_qposadr[limited]
    low, high = model.jnt_range[limited].T
    data.qpos[addresses] = np.clip(data.qpos[addresses], low, high)
    mujoco.mj_forward(model, data)
    return data


def lowest(model, data, geom):
    """The lowest world height a geom reaches. Bounding boxes would overstate how far
    a tilted capsule reaches down and mistake a shin for a foot."""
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


def default_spawn_height(model, data, native, fixed, contacting):
    if fixed:
        return 0.0
    root_height = float(data.qpos[2])
    if not native:
        return max(0.55, root_height + 0.1)
    # Mount wheeled and legged bases just clear of the floor at their home pose.
    # For thrust vehicles the source keyframe specifies a flying altitude.
    floor = min(lowest(model, data, i) for i in np.flatnonzero(contacting))
    grounded = root_height - floor + 0.005
    if np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_SITE):
        return max(root_height, grounded)
    return grounded


@lru_cache(maxsize=64)
def robot_asset(asset_id: str) -> RobotAsset:
    spec, native = prepared_robot(asset_id)
    model = spec.compile()
    data = home_data(model, first_key=native)
    scalar = np.isin(model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE))
    fixed = not np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    corners = np.array(list(product((-1, 1), repeat=3)))
    points = []
    for index in range(model.ngeom):
        if model.geom_group[index] != 2:
            continue
        center, half = model.geom_aabb[index].reshape(2, 3)
        local = center + corners * half
        points.extend(local @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index])
    bounds = np.array(points)
    # Convex shapes can make a face manifold of up to eight contacts. Pyramidal
    # friction can expand each one into two rows per friction direction.
    contacting = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    contacts = 8 * int(contacting.sum()) if asset_id not in ROBOT_FILES else 0
    rows = max(1, 2 * (int(model.geom_condim.max()) - 1))
    timestep, torque_rates = torque_response(model, data) if native else (None, ())
    controller = "home_hold" if asset_id == "unitree_go2" else "source_position"
    return RobotAsset(
        id=asset_id,
        name=robot_name(asset_id),
        mass=float(model.body_mass.sum()),
        size=tuple((bounds.max(axis=0) - bounds.min(axis=0)).tolist()),
        home_joints=tuple(
            JointPose(name=model.joint(index).name, position=float(data.qpos[address]))
            for index, address in enumerate(model.jnt_qposadr)
            if scalar[index]
        ),
        joint_limits=tuple(
            JointLimit(
                name=model.joint(index).name,
                lower=float(model.jnt_range[index, 0]),
                upper=float(model.jnt_range[index, 1]),
            )
            for index in range(model.njnt)
            if scalar[index] and model.jnt_limited[index]
        ),
        bodies=model.nbody - 1,
        body_names=tuple(model.body(i).name for i in range(1, model.nbody)),
        # A fixed base stands where it is placed; a free one drops from just above.
        spawn_height=default_spawn_height(model, data, native, fixed, contacting),
        home_quaternion=(1.0, 0.0, 0.0, 0.0) if fixed else tuple(data.qpos[3:7]),
        controller="source_control" if native else controller,
        source_timestep=timestep,
        torque_rates=torque_rates,
        contact_capacity=contacts,
        constraint_capacity=contacts * rows + 6 * model.neq + model.nv if contacts else 0,
        pid_plugin=bool(np.any(model.actuator_plugin >= 0)),
        actuator_names=tuple(model.actuator(i).name for i in range(model.nu)) if native else (),
        home_control=tuple(data.ctrl.tolist()) if native else (),
        home_qpos=tuple(data.qpos.tolist()) if native else (),
        fixed=fixed,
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
        label="robot",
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
