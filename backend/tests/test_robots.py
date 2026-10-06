"""Menagerie integrity and real floating-base/contact regressions."""

import os

import mujoco
import numpy as np
import pytest
from workshop.engine import MjlabEngine
from workshop.robots import robot_asset, robot_definition, robot_spec
from workshop.scene import drop_scene


def test_catalog_reads_home_pose_and_rejects_arbitrary_files():
    asset = robot_asset("unitree_go2")
    assert asset.mass == pytest.approx(15.206408)
    assert len(asset.home_joints) == 12
    assert asset.bodies == 13
    assert asset.home_joints[2].position == -1.8
    with pytest.raises(ValueError, match="Unknown robot asset"):
        robot_spec("../../anything.xml")


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab"
)
@pytest.mark.parametrize("count", [1, 2, 4])
def test_go2_preserves_model_falls_onto_feet_and_resets(count):
    definition = drop_scene()
    robots = tuple(
        robot_definition("unitree_go2", f"go2_{index + 1}", (-1.25 + index * 2.5, 1.5, 0.55))
        for index in range(count)
    )
    definition = definition.model_copy(update={"entities": (*definition.entities, *robots)})
    engine = MjlabEngine(definition, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    source = robot_spec("unitree_go2").compile()
    try:
        model = engine.sim.mj_model
        assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        assert model.opt.impratio == 100
        for robot in robots:
            root = model.joint(f"{robot.id}/root").id
            assert model.jnt_type[root] == mujoco.mjtJoint.mjJNT_FREE
            for index in range(1, source.nbody):
                body = model.body(f"{robot.id}/{source.body(index).name}").id
                np.testing.assert_allclose(model.body_mass[body], source.body_mass[index])
                np.testing.assert_allclose(model.body_inertia[body], source.body_inertia[index])
            for index in range(1, source.njnt):
                joint = model.joint(f"{robot.id}/{source.joint(index).name}").id
                np.testing.assert_allclose(model.jnt_range[joint], source.jnt_range[index])
            geom_ids = np.flatnonzero(
                [
                    model.body(int(body)).name.startswith(f"{robot.id}/")
                    for body in model.geom_bodyid
                ]
            )
            np.testing.assert_allclose(model.geom_friction[geom_ids], source.geom_friction)
            np.testing.assert_allclose(model.geom_margin[geom_ids], source.geom_margin)
            np.testing.assert_allclose(model.geom_solimp[geom_ids], source.geom_solimp)
            ctrl_ids = engine.scene[robot.id].indexing.ctrl_ids.cpu().numpy()
            np.testing.assert_allclose(
                model.actuator_ctrlrange[ctrl_ids], source.actuator_ctrlrange
            )
            for attribute in (
                "actuator_gear",
                "actuator_gainprm",
                "actuator_biasprm",
                "actuator_dyntype",
                "actuator_gaintype",
                "actuator_biastype",
                "actuator_forcelimited",
                "actuator_forcerange",
                "actuator_ctrllimited",
            ):
                np.testing.assert_array_equal(
                    getattr(model, attribute)[ctrl_ids], getattr(source, attribute)
                )

        initial = engine.snapshot()
        for _ in range(24):
            engine.step()
        falling = engine.snapshot()
        for state in falling[-count:]:
            assert state.position[2] == pytest.approx(0.55 - 0.051094, abs=0.002)
            assert state.velocity[2] == pytest.approx(-0.981, abs=0.01)
        for step in range(696):
            engine.step()
            if step % 24 == 0:
                controls = engine.sim.data.ctrl[0].cpu().numpy()
                assert np.all(controls >= model.actuator_ctrlrange[:, 0] - 1e-5)
                assert np.all(controls <= model.actuator_ctrlrange[:, 1] + 1e-5)
        settled = engine.snapshot()
        contacts = engine.contacts()
        contact_geoms = engine.sim.data.contact.geom[:contacts].cpu().numpy()
        distances = engine.sim.data.contact.dist[:contacts].cpu().numpy()
        ground = model.geom("ground").id
        for robot, state in zip(robots, settled[-count:], strict=True):
            assert 0.23 < state.position[2] < 0.32
            assert np.linalg.norm(state.velocity) < 0.02
            assert abs(state.quaternion[0]) > 0.98
            assert len(state.joints) == 12 and len(state.bodies) == 13
            assert (
                max(
                    abs(j.position - home.position)
                    for j, home in zip(state.joints, robot.initial_joints, strict=True)
                )
                < 0.25
            )
            for foot in ("FL", "FR", "RL", "RR"):
                geom = model.geom(f"{robot.id}/{foot}").id
                matches = np.flatnonzero(np.any(contact_geoms == geom, axis=1))
                assert len(matches) == 1
                assert ground in contact_geoms[matches[0]]
                # Menagerie's rubber-foot solimp deliberately allows compression.
                assert -0.022 < distances[matches[0]] < 0.001
        engine.reset()
        reset = engine.snapshot()
        for before, after in zip(initial, reset, strict=True):
            assert after.position == pytest.approx(before.position)
            assert after.quaternion == pytest.approx(before.quaternion)
            assert [j.position for j in after.joints] == pytest.approx(
                [j.position for j in before.joints]
            )
    finally:
        engine.close()
