"""Measure a staged arm's positional reach to named work in the saved scene."""

import re

from pydantic import BaseModel, ConfigDict, Field

from ..scene import Vector3, expanded, rotated


class ReachTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    object: str = Field(min_length=1, max_length=80)
    offset: Vector3 = Field(description="Gripper target in meters from the object's local origin.")


class ArmReach(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    robot: str
    targets: tuple[ReachTarget, ...] = Field(min_length=1, max_length=16)


def measure(scene, request):
    import mujoco
    import numpy as np
    from scipy.optimize import least_squares

    from ..training.bodies import plan
    from ..training.task import learning_spec

    objects = {e.id: e for e in expanded(scene.entities)}
    robot = objects.get(request.robot)
    body = plan(robot.asset_id) if robot and robot.shape == "robot" else None
    if body is None or "arm" not in body.kinds:
        raise ValueError(f"Choose a supported fixed-base arm for reach, got {request.robot!r}.")
    spec = learning_spec(robot.asset_id)
    spec.bodies[1].pos = robot.position
    spec.bodies[1].quat = robot.quaternion
    model = spec.compile()
    data = mujoco.MjData(model)
    for joint in robot.initial_joints:
        data.joint(joint.name).qpos[0] = joint.position
    joints = [j for j in range(model.njnt) if re.fullmatch(body.arm_joints, model.joint(j).name)]
    site = model.site(body.grasp).id
    addresses = model.jnt_qposadr[joints]
    columns = model.jnt_dofadr[joints]
    low, high = model.jnt_range[joints].T
    home = np.clip(data.qpos[addresses], low, high)
    jacobian = np.zeros((3, model.nv))

    def tip(q):
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        return data.site_xpos[site]

    def jac(q):
        tip(q)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        return jacobian[:, columns]

    measured = []
    for target in request.targets:
        item = objects.get(target.object)
        if item is None:
            raise ValueError(f"No scene object {target.object!r} for the reach check.")
        point = np.array(item.position) + rotated(item.quaternion, target.offset)
        best = np.inf
        for seed in (home, (low + high) / 2, 0.75 * low + 0.25 * high):
            solution = least_squares(
                lambda q: tip(q) - point, seed, jac=jac, bounds=(low, high), max_nfev=100
            )
            best = min(best, float(np.linalg.norm(solution.fun)))
            if best <= 0.01:
                break
        measured.append(
            {
                "object": item.id,
                "world_m": point.round(4).tolist(),
                "error_m": round(best, 5),
                "within_1cm": best <= 0.01,
            }
        )
    return {
        "robot": robot.id,
        "targets": measured,
        "method": "Joint-limited fingertip position at the starting layout. "
        "Orientation, collisions, trajectories and grasp success require a separate rollout.",
    }
