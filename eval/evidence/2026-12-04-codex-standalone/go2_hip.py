"""Settle the packet's Go2 on a flat floor, then move its front-right hip."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np


PACKET_MODEL = (
    Path(__file__).resolve().parent.parent
    / "work/workshop-human-baseline/unitree_go2/go2.xml"
)
TARGET_RAD = 0.12
BASE_SPEED_LIMIT = 0.05
HIP_ERROR_LIMIT = 0.03
TILT_LIMIT_DEG = 10.0
HIP_STOP_SPEED = 0.01
STABLE_FOR_S = 0.25


def run(model_path):
    spec = mujoco.MjSpec.from_file(str(model_path.resolve()))
    spec.worldbody.add_geom(
        name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1], friction=[0.8, 0.02, 0.01],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    # The packet actuators are torque motors. Apply joint-space PD control.
    motor_joint_ids = model.actuator_trnid[:, 0]
    motor_qpos = model.jnt_qposadr[motor_joint_ids]
    motor_qvel = model.jnt_dofadr[motor_joint_ids]
    joint = model.joint("FR_hip_joint")
    hip_qpos = model.jnt_qposadr[joint.id]
    hip_qvel = model.jnt_dofadr[joint.id]
    hip_motor = model.actuator("FR_hip").id
    base = model.body("base")
    base_dof = model.jnt_dofadr[model.body_jntadr[base.id]]

    desired = data.qpos[motor_qpos].copy()
    kp = np.full(model.nu, 140.0)
    kd = np.full(model.nu, 5.0)
    # The loaded hip needs more stiffness to track its target against ground contact.
    kp[hip_motor] = 720.0
    kd[hip_motor] = 10.0
    ctrl_min, ctrl_max = model.actuator_ctrlrange.T
    dt = model.opt.timestep

    def step():
        torque = kp * (desired - data.qpos[motor_qpos]) - kd * data.qvel[motor_qvel]
        data.ctrl[:] = np.clip(torque, ctrl_min, ctrl_max)
        mujoco.mj_step(model, data)

    def base_speed():
        # The first three velocities of the floating joint are linear.
        return float(np.linalg.norm(data.qvel[base_dof:base_dof + 3]))

    def hip_stopped():
        return abs(data.qvel[hip_qvel]) <= HIP_STOP_SPEED

    def hold_until_stable(condition, minimum_s):
        stable_steps = 0
        required_steps = math.ceil(STABLE_FOR_S / dt)
        for elapsed_steps in range(1, math.ceil(6.0 / dt) + 1):
            step()
            stable_steps = stable_steps + 1 if condition() else 0
            if stable_steps >= required_steps and elapsed_steps * dt >= minimum_s:
                return True
        return False

    def move_hip(start, end):
        steps = math.ceil(0.6 / dt)
        for i in range(1, steps + 1):
            u = i / steps
            desired[hip_motor] = start + (end - start) * u * u * (3 - 2 * u)
            step()

    def sample():
        return {
            "simulation_time_s": data.time,
            "base_speed_m_s": base_speed(),
            "hip_angle_rad": float(data.qpos[hip_qpos]),
            "hip_velocity_rad_s": float(data.qvel[hip_qvel]),
        }

    result = {
        "mujoco_version": mujoco.__version__,
        "joint": "FR_hip_joint",
        "commanded_target_rad": TARGET_RAD,
    }
    if not hold_until_stable(lambda: base_speed() <= BASE_SPEED_LIMIT and hip_stopped(), 1.0):
        result["error"] = "Base and hip did not settle before the six-second cutoff."
        result["last_sample"] = sample()
        return result

    before = sample()
    start_angle = before["hip_angle_rad"]
    move_hip(start_angle, TARGET_RAD)
    stopped_at_target = hold_until_stable(hip_stopped, 0.5)
    at_target = sample()

    move_hip(TARGET_RAD, start_angle)
    stopped_at_end = hold_until_stable(hip_stopped, 0.5)
    at_end = sample()
    mujoco.mj_forward(model, data)
    # The bottom-right rotation entry is body-up dot world-up.
    upright_cosine = float(np.clip(data.xmat[base.id, 8], -1.0, 1.0))
    tilt = math.degrees(math.acos(upright_cosine))
    at_end["body_tilt_from_vertical_deg"] = tilt

    target_error = abs(at_target["hip_angle_rad"] - TARGET_RAD)
    return_error = abs(at_end["hip_angle_rad"] - start_angle)
    result.update({
        "before_move": before,
        "at_target": at_target,
        "at_end": at_end,
        "target_error_rad": target_error,
        "return_error_rad": return_error,
        "pass": {
            "base_settled": before["base_speed_m_s"] <= BASE_SPEED_LIMIT,
            "target_angle": stopped_at_target and target_error <= HIP_ERROR_LIMIT,
            "return_angle": stopped_at_end and return_error <= HIP_ERROR_LIMIT,
            "final_tilt": tilt <= TILT_LIMIT_DEG,
        },
    })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PACKET_MODEL)
    args = parser.parse_args()
    measurements = run(args.model)
    print(json.dumps(measurements, indent=2, allow_nan=False))
    checks = measurements.get("pass", {})
    raise SystemExit(0 if checks and all(checks.values()) else 1)
