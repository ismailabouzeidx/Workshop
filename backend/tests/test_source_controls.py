"""Native actuator units, the compiled PID plugin, and multi-axis joint rendering."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from workshop.source_pid import PluginForces, force_motor_spec

PID = """<mujoco><option timestep=".002"/>
<extension><plugin plugin="mujoco.pid"><instance name="controller">
<config key="kp" value="2.8"/><config key="ki" value="4"/><config key="kd" value=".03"/>
<config key="imax" value=".1"/><config key="slewmax" value="3.14"/>
</instance></plugin></extension><worldbody><body name="link"><joint name="axis"/>
<geom type="sphere" size=".1" pos=".1 0 0"/></body></worldbody>
<actuator><plugin name="drive" plugin="mujoco.pid" instance="controller" joint="axis"
ctrlrange="-1 1" forcerange="-.4 .5" actdim="2"/></actuator></mujoco>"""


def test_pid_bridge_matches_native_forces_across_independent_episode_resets():
    source = mujoco.MjModel.from_xml_string(PID)
    bridge = PluginForces(source, source.opt.timestep, 2)
    worlds = [mujoco.MjData(source) for _ in range(2)]
    for step in range(40):
        if step == 16:
            mujoco.mj_resetData(source, worlds[1])
            bridge.reset([1])
        for i, state in enumerate(worlds):
            state.ctrl[0] = np.sin(step * 0.7 + i)
        inputs = [
            torch.tensor(np.stack([getattr(d, field) for d in worlds]))
            for field in ("ctrl", "qpos", "qvel")
        ]
        forces = bridge.compute(*inputs).numpy().copy()
        for state in worlds:
            mujoco.mj_step(source, state)
        np.testing.assert_allclose(forces, [state.actuator_force for state in worlds], atol=1e-10)
    proxy = force_motor_spec(lambda: mujoco.MjSpec.from_string(PID)).compile()
    assert proxy.nplugin == 0 and proxy.nu == 1
    np.testing.assert_array_equal(proxy.actuator_forcerange, source.actuator_forcerange)


def test_rendered_ball_joint_uses_the_physical_link_orientation():
    from workshop.desktop.render_model import pose

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
    <body name="hand/base" euler="10 25 35"><geom size=".02"/>
    <body name="hand/tip" euler="30 0 20"><joint type="ball"/><geom size=".01"/></body>
    </body></worldbody></mujoco>""")
    native, rendered = mujoco.MjData(model), mujoco.MjData(model)
    native.qpos[:] = np.array([1.0, 0.4, 0.1, -0.3]) / np.linalg.norm([1.0, 0.4, 0.1, -0.3])
    mujoco.mj_kinematics(model, native)
    built = SimpleNamespace(
        model=model, roots={}, joints={"hand": {}}, ball_joints={"hand": [(0, "tip", "base", 2)]}
    )
    parts = [
        SimpleNamespace(name=name, quaternion=native.xquat[idx].copy())
        for idx, name in [(1, "base"), (2, "tip")]
    ]
    pose(
        built,
        rendered,
        SimpleNamespace(entities=[SimpleNamespace(id="hand", bodies=parts, joints=[])]),
    )
    assert rendered.qpos == pytest.approx(native.qpos)


@pytest.mark.parametrize(
    ("actuator", "fixed", "expected"),
    [
        ('<motor joint="wheel"/>', False, 0.025),
        ('<motor site="rotor" gear="0 0 1 0 0 0"/>', False, 1.2),
        ('<motor joint="wheel"/>', True, 0.0),
    ],
)
def test_spawn_clearance_distinguishes_ground_vehicles_aircraft_and_mounts(
    actuator, fixed, expected
):
    from workshop.robots import default_spawn_height, home_data

    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
    <body pos="0 0 1.2"><freejoint/><geom size=".02"/><site name="rotor"/>
    <body><joint name="wheel"/><geom size=".01"/></body></body></worldbody>
    <actuator>{actuator}</actuator></mujoco>""")
    data = home_data(model)
    assert default_spawn_height(model, data, True, fixed, model.geom_contype) == pytest.approx(
        expected
    )


def test_light_torque_driven_link_gets_finer_physics_with_original_force_range():
    from workshop.robots import home_data
    from workshop.source_controls import torque_response

    model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".002"/>
    <worldbody><body><joint name="wrist"/><inertial pos="0 0 0" mass=".01"
    diaginertia=".000002 .000002 .000002"/><geom size=".02"/></body></worldbody>
    <actuator><motor joint="wrist" gear="2" ctrlrange="-10 10" forcerange="-5 5"/></actuator>
    </mujoco>""")
    dt, rates = torque_response(model, home_data(model))
    assert rates == pytest.approx((10 * 2 / 0.000002,))
    assert dt == pytest.approx(np.sqrt(0.01 * 0.000002 / (5 * 2)))
    assert model.actuator_ctrlrange[0].tolist() == [-10, 10]
