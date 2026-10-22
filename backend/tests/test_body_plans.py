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


def test_settings_for_parts_a_robot_lacks_are_left_out():
    go2 = bodies.plan("unitree_go2")
    assert go2.other_joints == "" and go2.foot_contact == "shape"
    std = {"{upper_leg_joints}": 0.3, "{other_joints}": 0.15}
    assert catalog.substitute(std, go2.roles) == {".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3}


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
    # Upper legs are the bodies between the base and each foot's own body.
    assert upper_legs(asset, model) == 8


def upper_legs(asset, model):
    import re

    plan = bodies.plan(asset)
    found = [
        model.body(i).name
        for i in range(1, model.nbody)
        if re.fullmatch(plan.upper_leg_bodies, model.body(i).name)
    ]
    feet = {model.geom(foot).bodyid[0] for foot in plan.feet}
    for name in found:
        body = model.body(name).id
        assert body not in feet and body != 1
        below = [b for b in range(model.nbody) if model.body_parentid[b] == body]
        assert below, f"{name} holds no leg"
    return len(found)


def test_upper_legs_are_the_go2_hips_and_thighs():
    model = learning_spec("unitree_go2").compile()
    assert upper_legs("unitree_go2", model) == 8
    plan = bodies.plan("unitree_go2")
    assert catalog.substitute(["{base}", "{upper_leg_bodies}"], plan.roles) == [
        "base",
        "(FR|FL|RR|RL)_(hip|thigh)",
    ]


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


@LIBRARY
def test_a_humanoid_stands_on_its_whole_sole_and_holds_its_waist_and_arms(library):
    plan = bodies.plan(G1)
    # Four corner spheres under each sole: the foot is its ankle body, all four of them.
    assert plan.foot_contact == "body"
    names = {geom.name for geom in learning_spec(G1).geoms}
    assert {"left_foot", "left_foot_sole2", "left_foot_sole3", "left_foot_sole4"} <= names
    assert not any(name.startswith("collision_") and "foot" in name for name in names)
    # Its other joints are the waist and arms, in no leg.
    others = plan.other_joints.split("|")
    assert {"waist_yaw_joint", "left_elbow_joint", "right_wrist_yaw_joint"} <= set(others)
    assert not any(part in joint for joint in others for part in ("hip", "knee", "ankle"))
    walking = templates.resolve(
        {"extends": "walk", "id": "walk-on-two", "title": "Walk", "robots": ["biped"]}
    )
    cfg = compile_task(walking, asset_id=G1, num_envs=4, seed=0)
    sensed = {sensor.name: sensor for sensor in cfg.scene.sensors}
    feet = sensed["feet_ground_contact"].primary
    assert feet.mode == "body" and feet.pattern == plan.foot_bodies
    assert [frame.name for frame in sensed["foot_height_scan"].frame] == list(plan.feet)
    assert cfg.rewards["pose"].params["std_walking"][plan.other_joints] == 0.15
    assert bodies.plan(SPOT).foot_contact == "shape"


@LIBRARY
@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Requires CUDA physics")
def test_the_walking_task_runs_on_a_humanoid(library):
    from workshop.training.models import PreflightRequest
    from workshop.training.preflight import preflight

    walking = templates.resolve(
        {"extends": "walk", "id": "walk-on-two", "title": "Walk", "robots": ["biped"]}
    )
    report = preflight(PreflightRequest(spec=walking, asset_id=G1, device="cuda:0"))
    assert report.passed, report.problems
    # Standing at its home pose, on its feet, nothing ends the episode.
    ended = {t.name: t.high for t in report.terms if t.kind == "termination"}
    assert not any(ended.values()), ended


@LIBRARY
@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Requires CUDA physics")
def test_a_standing_humanoid_touches_nothing_but_its_soles(library):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import RecorderTermCfg
    from workshop.training.evaluation import Touching

    walking = templates.resolve(
        {"extends": "walk", "id": "walk-on-two", "title": "Walk", "robots": ["biped"]}
    )
    cfg = compile_task(walking, asset_id=G1, num_envs=2, seed=0, evaluation=True)
    cfg.recorders["touching"] = RecorderTermCfg(
        func=Touching, params={"feet": bodies.plan(G1).feet}
    )
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        hold = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        for _ in range(10):
            env.step(hold)
        recorder = Touching.of[env]
        recorder.record_pre_reset(torch.tensor([0], device=env.device))
        # Standing on all four corners of each sole is no body touching the ground.
        assert recorder.found[0] == ()
    finally:
        env.close()


@LIBRARY
def test_soft_feet_bottom_out_on_cores_that_touch_down_only_with_their_pads(library):
    spot, anymal = bodies.plan(SPOT), bodies.plan(ANYMAL)
    # Spot's shin meshes reach to 1.7 cm above pads that give 3.6 cm. ANYmal's shank
    # shapes sit 3.5 cm above pads that give 3 cm, so touching with them is a fall.
    assert spot.foot_cores == ("FL_core", "FR_core", "RL_core", "RR_core")
    assert anymal.foot_cores == ()
    walk = templates.load("walk")
    cfg = compile_task(walk, asset_id=SPOT, num_envs=4, seed=0)
    assert "core_without_pad" in cfg.terminations
    # Both contact sensors list their parts in model order, so the rule compares
    # each core with its own pad.
    model = learning_spec(SPOT).compile()

    def owners(names):
        return [model.geom(n).bodyid[0] for n in sorted(names, key=lambda n: model.geom(n).id)]

    assert owners(spot.foot_cores) == owners(spot.feet)
    # Spot's contacts have a 4 ms time constant, which MuJoCo would soften at 5 ms
    # steps; it steps at 2 ms and still acts at 50 Hz.
    assert cfg.sim.mujoco.timestep == pytest.approx(0.002) and cfg.decimation == 10
    # Robots whose feet have no cores train without the rule, as before.
    cfg = compile_task(walk, asset_id=ANYMAL, num_envs=4, seed=0)
    assert "core_without_pad" not in cfg.terminations
    assert "foot_core_contact" not in {sensor.name for sensor in cfg.scene.sensors}
    assert cfg.sim.mujoco.timestep == pytest.approx(0.005) and cfg.decimation == 4
