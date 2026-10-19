"""Body plans: the Go2 and Go1 as tuned, and any other robot read from its own model."""

import os

import pytest
from workshop.training import bodies, catalog, templates
from workshop.training.compile import compile_task
from workshop.training.task import learning_spec

LIBRARY = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_ROBOT_LIBRARY") != "1", reason="Downloaded Menagerie robots"
)
ANYMAL = "menagerie_anymal_c_feadf76d42f8"
SPOT = "menagerie_spot_feadf76d42f8"
G1 = "menagerie_g1_feadf76d42f8"


@pytest.fixture
def library(monkeypatch):
    monkeypatch.setenv("WORKSHOP_ROBOT_CACHE", os.environ["WORKSHOP_ROBOT_TEST_CACHE"])
    bodies.derived.cache_clear()
    yield
    bodies.derived.cache_clear()


def test_roles_name_joint_patterns_in_keys_too():
    go2 = bodies.plan("unitree_go2")
    std = {"{upper_leg_joints}": 0.3, "{lower_leg_joints}": 0.6, ".*": 1.0}
    assert catalog.substitute(std, go2.roles) == {
        ".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3,
        ".*(FR|FL|RR|RL)_calf_joint.*": 0.6,
        ".*": 1.0,
    }


@LIBRARY
@pytest.mark.parametrize(
    ("asset", "base", "feet", "height"),
    [
        (ANYMAL, "base", ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"), 0.63),
        (SPOT, "body", ("fl_lleg", "fr_lleg", "hl_lleg", "hr_lleg"), 0.46),
    ],
)
def test_quadrupeds_are_read_from_their_own_models(library, asset, base, feet, height):
    plan = bodies.plan(asset)
    assert plan.kinds == ("quadruped",) and plan.base == base and plan.foot_bodies == feet
    assert plan.height == pytest.approx(height, abs=0.02)
    # Crouching starts well below its own standing height, not the Go2's.
    assert plan.crouch_height == pytest.approx(0.8 * plan.height, abs=1e-3)
    # The training model names feet, sites, collision shapes and the IMU like the Go2's.
    model = learning_spec(asset).compile()
    for foot in bodies.QUADRUPED_FEET:
        assert model.geom(foot).id >= 0 and model.site(foot).id >= 0
    assert model.sensor("imu_ang_vel").id >= 0 and model.sensor("root_angmom").id >= 0
    names = [model.geom(i).name for i in range(model.ngeom)]
    assert any(name.startswith("collision_") for name in names)
    cfg = compile_task(templates.load("walk"), asset_id=asset, num_envs=4, seed=0)
    assert cfg.scene.entities["robot"].init_state.pos[2] == pytest.approx(height + 0.02, abs=0.02)
    posture = cfg.rewards["pose"].params["std_walking"]
    assert set(posture) == {plan.upper_leg_joints, plan.lower_leg_joints}


@LIBRARY
def test_bipeds_are_recognized_and_kept_off_quadruped_tasks(library):
    plan = bodies.plan(G1)
    assert plan.kinds == ("biped",) and plan.feet == bodies.BIPED_FEET
    assert plan.foot_bodies == ("left_ankle_roll_link", "right_ankle_roll_link")
    with pytest.raises(ValueError, match="is for quadruped robots; .* is a biped"):
        compile_task(templates.load("walk"), asset_id=G1, num_envs=4, seed=0)


@LIBRARY
@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Requires CUDA physics")
@pytest.mark.parametrize("asset", [ANYMAL, SPOT])
def test_quadruped_tasks_run_on_other_quadrupeds(library, asset):
    from workshop.training.models import PreflightRequest
    from workshop.training.preflight import preflight

    for task in ("walk", "turn"):
        report = preflight(
            PreflightRequest(spec=templates.load(task), asset_id=asset, device="cuda:0")
        )
        assert report.passed, report.problems
