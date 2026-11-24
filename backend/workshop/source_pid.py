"""Run MuJoCo's bundled PID actuator plugin for Warp, which cannot load plugins.

The CPU model evaluates actuator forces only. The editor or mjlab worker owns
all kinematics, contacts, integration of the mechanism and physical time.
"""

import mujoco
import numpy as np
import torch


def force_motor_spec(spec_fn):
    spec = spec_fn()
    for actuator in spec.actuators:
        if actuator.plugin.plugin_name != "mujoco.pid" or not actuator.plugin.active:
            raise ValueError("The PID adapter requires one MuJoCo PID plugin per actuator.")
        actuator.plugin.active = False
        actuator.actdim = -1
        actuator.set_to_motor()
        actuator.ctrlrange = actuator.forcerange
    for instance in list(spec.plugins):
        spec.delete(instance)
    return spec


class PluginForces:
    def __init__(self, source, dt, count):
        self.model = source
        source.opt.timestep = dt
        self.data = mujoco.MjData(source)
        if (
            np.any(source.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(source.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
            or np.any(source.actuator_actlimited)
        ):
            raise ValueError(
                "The PID bridge requires direct joint transmissions and plugin-owned activation."
            )
        self.gear = source.actuator_gear[:, 0]
        self.joints = [source.joint(i).name for i in source.actuator_trnid[:, 0]]
        self.activation = np.zeros((count, source.na))
        self.time = np.zeros(count)
        self.force = np.zeros((count, source.nu))

    def reset(self, rows):
        self.activation[rows] = 0
        self.time[rows] = 0

    def compute(self, controls, positions, velocities):
        state = torch.stack((controls, positions, velocities), dim=1).detach().cpu().numpy()
        for i, (ctrl, pos, vel) in enumerate(state):
            data = self.data
            data.time = self.time[i]
            data.ctrl[:] = ctrl
            data.act[:] = self.activation[i]
            data.actuator_length[:] = pos * self.gear
            data.actuator_velocity[:] = vel * self.gear
            mujoco.mj_fwdActuation(self.model, data)
            self.force[i] = data.actuator_force
            # The plugin returns derivatives for its integral and slew-limiter
            # states. Its MJCF uses the native Euler activation update.
            self.activation[i] += self.model.opt.timestep * data.act_dot
        self.time += self.model.opt.timestep
        return torch.as_tensor(self.force, device=controls.device, dtype=controls.dtype)
