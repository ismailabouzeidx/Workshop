"""Task evaluation: measures aggregate per environment; requirements judge them."""

import os

import pytest
import torch
from test_expressions import environment
from workshop.training import templates
from workshop.training.compile import measures
from workshop.training.evaluation import Meter
from workshop.training.expressions import ExpressionError, compile_expression
from workshop.training.spec import Requirement, TaskSpec


def spec_measuring(measured, requirements=({"measure": "survival", "at_least": 0.5},)):
    data = templates.load("walk").model_dump(mode="json")
    data["evaluation"].update(
        seconds=1.0, warmup_seconds=0.04, measures=measured, requirements=list(requirements)
    )
    return TaskSpec.model_validate(data)


def test_measures_aggregate_over_steps_then_environments():
    spec = spec_measuring(
        {
            "height": {"title": "Height", "expression": "base.height"},
            "final": {"title": "Final", "expression": "base.height", "over": "final"},
            "change": {"title": "Change", "expression": "base.height", "over": "change"},
            "rise": {"title": "Rise", "expression": "base.height", "over": "rise"},
            "tall": {"title": "Tall", "expression": "base.height > 0.44", "over": "ever"},
            "taller": {"title": "Taller", "expression": "base.height > 0.48", "over": "ever"},
            "broken": {"title": "Broken", "expression": "log(base.height - 1)"},
        }
    )
    env = environment()
    programs, described = measures(spec, None)
    meter = Meter(spec, programs, env, described)
    meter.start()  # Heights 0.3 and 0.4 above each environment's origin.
    root = env.scene["robot"].data.root_link_pos_w
    heights = [(0.32, 1.45), (0.36, 1.50), (0.30, 1.38), (0.34, 1.40)]
    # The second environment fails on the second step; mjlab resets it at once.
    failures = [(False, False), (False, True), (False, False), (False, False)]
    for index, (z, failed) in enumerate(zip(heights, failures, strict=True)):
        root[:, 2] = torch.tensor(z)
        meter.step(index, torch.tensor(failed))
    values = meter.results()
    # The two-step warm-up leaves steps three and four in the mean.
    assert values["height"] == pytest.approx((0.32 + 0.39) / 2)
    assert values["final"] == pytest.approx((0.34 + 0.40) / 2)
    assert values["change"] == pytest.approx((0.04 + 0.0) / 2)
    assert values["rise"] == pytest.approx((0.06 + 0.1) / 2)
    # "ever" counts the first step's 0.45 m, not the 0.5 m reached as it failed.
    assert values["tall"] == 0.5 and values["taller"] == 0.0
    assert values["broken"] is None and values["survival"] == 0.5


def test_failures_keep_their_time_and_the_terminations_that_ended_them():
    spec = spec_measuring({"height": {"title": "Height", "expression": "base.height"}})
    env = environment()
    programs, described = measures(spec, None)
    meter = Meter(spec, programs, env, described)
    meter.start()
    t, no = torch.tensor, torch.tensor([False, False])
    meter.step(0, no, {"fell_over": no, "body_too_low": no})
    ended = {"fell_over": t([False, True]), "body_too_low": t([False, True])}
    meter.step(1, t([False, True]), ended, {1: ("base touched ground",)})
    # mjlab resets the failed robot at once; failing again does not replace its ending.
    meter.step(2, t([False, True]), {"fell_over": no, "body_too_low": t([False, True])})
    assert meter.endings == [
        {
            "environment": 1,
            "time": 0.04,
            "terminations": ("fell_over", "body_too_low"),
            "touching": ("base touched ground",),
        }
    ]
    assert meter.results()["survival"] == 0.5


def test_measures_across_feet_judge_each_foot_not_their_average():
    spec = spec_measuring(
        {
            "most": {"title": "Most", "expression": "not contact.feet.found", "across": "max"},
            "least": {"title": "Least", "expression": "not contact.feet.found", "across": "min"},
            "average": {"title": "Average", "expression": "mean(not contact.feet.found)"},
            "lifted": {
                "title": "Lifted",
                "expression": "not contact.feet.found",
                "over": "ever",
                "across": "min",
            },
        }
    )
    env = environment()
    programs = {n: compile_expression(m.expression) for n, m in spec.evaluation.measures.items()}
    meter = Meter(spec, programs, env, {})
    found = env.scene["feet"].data.found
    meter.start()
    # The first environment limps: its second foot is up for three of the four counted
    # steps while its first never lifts. The second environment steps with both.
    steps = [
        [[1, 1], [1, 1]],
        [[1, 1], [1, 1]],
        [[1, 0], [0, 0]],
        [[1, 0], [1, 0]],
        [[1, 0], [1, 1]],
        [[1, 1], [1, 1]],
    ]
    for index, contacts in enumerate(steps):
        found[:] = torch.tensor(contacts)
        meter.step(index, torch.tensor([False, False]))
    values = meter.results()
    assert values["most"] == pytest.approx((0.75 + 0.5) / 2)
    assert values["least"] == pytest.approx((0.0 + 0.25) / 2)
    # Averaged over the feet, the limp looked like a gait.
    assert values["average"] == pytest.approx(0.375)
    assert values["lifted"] == pytest.approx(0.5)
    flat = spec_measuring({"feet": {"title": "Feet", "expression": "not contact.feet.found"}})
    meter = Meter(flat, {"feet": compile_expression("not contact.feet.found")}, env, {})
    with pytest.raises(ExpressionError, match="or set across to keep its lowest or highest"):
        meter.start()


def test_requirements_hold_within_their_bounds():
    gait = Requirement(measure="feet_in_swing", above=0.1, below=0.8)
    assert gait.holds(0.489) and not gait.holds(0.1) and not gait.holds(0.8)
    assert not gait.holds(None)
    assert Requirement(measure="survival", at_least=0.875).holds(0.875)
    assert Requirement(measure="error", at_most=0.2).holds(0.2)
    with pytest.raises(ValueError, match="Bound a requirement"):
        Requirement(measure="survival")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"requirements": [{"measure": "speed", "above": 1}]}, "names measure 'speed'"),
        ({"requirements": []}, "at least 1 item"),
        ({"warmup_seconds": 20.0}, "warm-up must end"),
        (
            {"measures": {"survival": {"title": "S", "expression": "1"}}},
            "Workshop measures 'survival' itself",
        ),
        (
            {"commands": {"target": {"type": "velocity", "forward": [1, 1]}}},
            "replaces commands the task lacks",
        ),
    ],
)
def test_evaluation_settings_are_checked(change, message):
    data = templates.load("walk").model_dump(mode="json")
    data["evaluation"].update(change)
    with pytest.raises(ValueError, match=message):
        TaskSpec.model_validate(data)


def test_measures_may_only_read_what_the_task_provides():
    spec = spec_measuring({"top": {"title": "Top", "expression": "base.height > world.goal.z"}})
    with pytest.raises(ValueError, match="reads world.goal, which needs stairs terrain"):
        measures(spec, None)


def test_requirement_bounds_may_name_body_plan_roles():
    from workshop.training import bodies

    crouch = Requirement(measure="body_height", at_least="{crouch_height}")
    go2 = crouch.resolved(bodies.plan("unitree_go2").roles)
    assert go2.at_least == 0.23 and go2.holds(0.27) and not go2.holds(0.2)
    with pytest.raises(ValueError):
        Requirement(measure="body_height", at_least="crouch")


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_a_failing_robot_says_what_it_touched_besides_its_feet():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import RecorderTermCfg
    from workshop.training.compile import compile_task
    from workshop.training.evaluation import Touching

    cfg = compile_task(
        templates.load("walk"), asset_id="unitree_go2", num_envs=2, seed=0, evaluation=True
    )
    cfg.recorders["touching"] = RecorderTermCfg(
        func=Touching, params={"feet": ("FL", "FR", "RL", "RR")}
    )
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        touching = Touching.of[env].found
        robot = env.scene["robot"]
        pose = robot.data.root_link_pose_w.clone()
        # The first robot lies on its back on the ground.
        pose[0, 2] = 0.04
        pose[0, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        robot.write_root_link_pose_to_sim(pose)
        actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
        for _ in range(25):
            env.step(actions)
            if 0 in touching:
                break
        assert 1 not in touching
        assert any(contact.startswith("base touched ") for contact in touching[0]), touching
        assert not any(contact.split()[0] in ("FL", "FR", "RL", "RR") for contact in touching[0])
    finally:
        env.close()
