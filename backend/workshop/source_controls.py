"""Import source-native Menagerie mechanisms into a user-authored room."""

import mujoco
import numpy as np


def prepare_mechanism(path):
    spec = mujoco.MjSpec.from_file(str(path))
    if path.name == "scene.xml" and spec.modelname == "aloha_scene":
        # The SDK selects the dual-arm demo. Keep both arms at their relative
        # mounts and let Workshop supply the room instead of the demo table.
        world = spec.worldbody
        for element in (*world.geoms, *world.lights, *world.cameras):
            spec.delete(element)
        for texture in list(spec.textures):
            if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                spec.delete(texture)
    model = spec.compile()
    if not model.nu or model.nu > 128 or any(model.geom_bodyid == 0):
        raise ValueError("A robot needs 1–128 source actuators and robot-owned geometry.")
    if any(not model.body(i).name for i in range(1, model.nbody)):
        raise ValueError("Every robot body needs a source name.")
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) > 1 or (len(free) and model.jnt_bodyid[free[0]] != 1):
        raise ValueError("A robot can have one floating base.")
    for i, joint in enumerate(spec.joints):
        if not joint.name:
            joint.name = f"source_joint_{i}"
    for i, actuator in enumerate(spec.actuators):
        if not actuator.name:
            actuator.name = f"source_actuator_{i}"
    if 2 not in model.geom_group:
        visual_only = (model.geom_contype == 0) & (model.geom_conaffinity == 0)
        visible = (model.geom_group < 3) & visual_only
        if not visible.any():
            visible = model.geom_group < 3
        for i in np.flatnonzero(visible):
            spec.geoms[i].group = 2
    if not (model.geom_contype.any() or model.geom_conaffinity.any()):
        # Apollo ships foot-to-floor pairs in its demo scene. Enable its collision
        # primitives against the room. Dynamixel provides visual meshes alone.
        group = 3 if 3 in model.geom_group else 2
        for geom in spec.geoms:
            if geom.group == group:
                geom.conaffinity = 1
    roots = list(spec.worldbody.bodies)
    if len(roots) > 1:
        if len(free):
            for extra in roots[1:]:
                if extra.bodies or extra.joints or extra.geoms or extra.sites:
                    raise ValueError(
                        "Additional floating robot roots must be empty reference bodies."
                    )
                spec.delete(extra)
        else:
            # Preserve each fixed branch's transform under a common mounting frame.
            wrapped = mujoco.MjSpec()
            wrapped.option = spec.option
            wrapped.modelfiledir = spec.modelfiledir
            mount = wrapped.worldbody.add_body(name="assembly_mount")
            wrapped.attach(spec, prefix="", frame=mount.add_frame())
            spec = wrapped.copy()
    spec.compile()
    return spec


def torque_response(model, home):
    """Resolve source torque impulses on light links at the model's home pose.

    Map motor limits through their transmission gears, then solve with MuJoCo's
    factored mass matrix to include coupling between joints. Bound the first
    semi-implicit integration increment to 0.01 radians or 1 mm per substep.
    This retains the full motor range and the outer policy control period.
    """
    direct = (
        (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        & (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        & (model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE)
        & (model.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
        & (model.actuator_plugin < 0)
        & model.actuator_ctrllimited.astype(bool)
    )
    motors = np.flatnonzero(direct)
    joints = model.actuator_trnid[motors, 0]
    scalar = np.isin(model.jnt_type, (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE))
    motors, joints = motors[scalar[joints]], joints[scalar[joints]]
    if not len(motors):
        return model.opt.timestep, ()
    ranges = model.actuator_ctrlrange[motors]
    gain = np.abs(model.actuator_gainprm[motors, 0])
    force = np.abs(ranges).max(axis=1) * gain
    limited = model.actuator_forcelimited[motors].astype(bool)
    force[limited] = np.minimum(
        force[limited], np.abs(model.actuator_forcerange[motors[limited]]).max(axis=1)
    )
    # One unit of actuator force at a time. The solve gives the acceleration
    # on every joint, including joints coupled through the mechanism.
    torques = np.zeros((len(motors), model.nv))
    torques[np.arange(len(motors)), model.jnt_dofadr[joints]] = model.actuator_gear[motors, 0]
    acceleration = np.empty_like(torques)
    mujoco.mj_solveM(model, home, acceleration, torques)
    response = np.abs(acceleration[:, model.jnt_dofadr[scalar]])
    peak = (response * force[:, None]).sum(axis=0)
    slide = model.jnt_type[scalar] == mujoco.mjtJoint.mjJNT_SLIDE
    travel = np.where(slide, 0.001, 0.01)
    timestep = 1 / np.sqrt(max(1 / model.opt.timestep**2, np.max(peak / travel)))
    # For the stabilization baseline, measure how much one full-scale motor
    # changes joint velocity per second in units of 1 rad/s (or 0.1 m/s).
    rates = np.zeros(model.nu)
    center = np.clip(home.ctrl[motors], ranges[:, 0], ranges[:, 1])
    command_swing = np.abs(ranges - center[:, None]).max(axis=1) * gain
    rates[motors] = command_swing * (response / np.where(slide, 0.1, 1.0)).max(axis=1)
    return float(timestep), tuple(rates.tolist())
