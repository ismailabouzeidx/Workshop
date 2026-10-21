"""Expression terms: the math they compute, and everything else they refuse."""

import math
import os
import time
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.string import resolve_matching_names
from workshop.training import templates
from workshop.training.compile import compile_task
from workshop.training.expressions import ExpressionError, ExpressionTerm, compile_expression
from workshop.training.spec import TaskSpec


class Robot:
    joint_names = ("FL_hip_joint", "FL_calf_joint", "FR_hip_joint", "FR_calf_joint")
    body_names = ("base", "FL_foot", "FR_foot")
    site_names = ("imu",)

    def __init__(self, data):
        self.data = data

    def find_joints(self, keys):
        return resolve_matching_names(keys, self.joint_names)

    def find_bodies(self, keys):
        return resolve_matching_names(keys, self.body_names)

    def find_sites(self, keys):
        return resolve_matching_names(keys, self.site_names)


class Scene(dict):
    env_origins = None


def environment():
    """Two environments; the second stands on an origin 5 m away and 1 m up."""
    t = torch.tensor
    data = SimpleNamespace(
        root_link_pos_w=t([[0.1, 0.2, 0.3], [5.0, 0.5, 1.4]]),
        root_link_quat_w=t([[1.0, 0.0, 0.0, 0.0]] * 2),
        root_link_lin_vel_b=t([[0.5, 0.0, 0.0], [-0.2, 0.1, 0.0]]),
        root_link_ang_vel_b=t([[0.0, 0.0, 1.0], [0.0, 0.0, -0.5]]),
        root_link_lin_vel_w=t([[0.5, 0.0, 0.0], [-0.2, 0.1, 0.0]]),
        root_link_ang_vel_w=t([[0.0, 0.0, 1.0], [0.0, 0.0, -0.5]]),
        projected_gravity_b=t([[0.0, 0.0, -1.0], [0.0, 0.6, -0.8]]),
        heading_w=t([0.0, 1.0]),
        joint_pos=t([[0.1, -1.0, 0.2, -1.2], [0.0, -0.8, 0.0, -0.9]]),
        default_joint_pos=t([[0.0, -1.0, 0.0, -1.0]] * 2),
        # Both robots start at their environment's origin.
        default_root_state=torch.zeros(2, 13),
        joint_vel=t([[1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 2.0]]),
        joint_acc=torch.zeros(2, 4),
        joint_torques=t([[3.0, -4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        body_link_pos_w=t(
            [
                [[0.1, 0.2, 0.3], [0.3, 0.1, 0.02], [0.3, 0.3, 0.1]],
                [[5.0, 0.5, 1.4], [5.2, 0.4, 1.0], [5.2, 0.6, 1.05]],
            ]
        ),
        body_link_lin_vel_w=torch.zeros(2, 3, 3),
        body_link_ang_vel_w=torch.zeros(2, 3, 3),
        site_pos_w=t([[[0.1, 0.2, 0.32]], [[5.0, 0.5, 1.42]]]),
    )
    feet = SimpleNamespace(
        found=t([[1, 0], [1, 1]]),
        force=torch.zeros(2, 2, 3),
        current_air_time=t([[0.0, 0.3], [0.0, 0.0]]),
        current_contact_time=t([[0.5, 0.0], [1.0, 2.0]]),
        last_air_time=t([[0.25, 0.0], [0.3, 0.2]]),
        last_contact_time=t([[0.25, 0.5], [0.1, 0.2]]),
    )
    # The second ray misses; ground is read from the nearest ray that hits.
    scan = SimpleNamespace(
        heights=t([[0.3, 0.32], [0.4, 0.38]]),
        distances=t([[0.5, -1.0]] * 2),
        hit_pos_w=t([[[0.1, 0.2, 0.05], [0.1, 0.2, 0.3]], [[5.0, 0.5, 1.1], [5.0, 0.5, 1.4]]]),
        pos_w=t([[0.1, 0.2, 0.3], [5.0, 0.5, 1.4]]),
    )
    ball = SimpleNamespace(
        root_link_pos_w=t([[0.6, 0.2, 0.1], [5.5, 0.4, 1.1]]),
        root_link_quat_w=t([[1.0, 0.0, 0.0, 0.0]] * 2),
        root_link_lin_vel_w=t([[0.4, 0.0, 0.0], [0.0, -0.1, 0.0]]),
        root_link_ang_vel_w=torch.zeros(2, 3),
    )
    scene = Scene(
        robot=Robot(data),
        feet=SimpleNamespace(data=feet),
        scan=SimpleNamespace(data=scan),
        ball=SimpleNamespace(data=ball),
    )
    scene.env_origins = t([[0.0, 0.0, 0.0], [5.0, 0.0, 1.0]])
    return SimpleNamespace(
        scene=scene,
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        episode_length_buf=t([10, 250]),
        command_manager=SimpleNamespace(
            get_command=lambda name: {"twist": t([[1.0, 0.0, 0.5], [0.0, 0.0, 0.0]])}[name]
        ),
        action_manager=SimpleNamespace(action=torch.ones(2, 4), prev_action=torch.zeros(2, 4)),
    )


def value(source, kind="reward", world=None):
    env = environment()
    term = ExpressionTerm(SimpleNamespace(params={"source": source, "kind": kind}), env)
    return term(env, source, kind, world)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("base.height", [0.3, 0.4]),
        ("base.pos.x + base.pos[1]", [0.3, 0.5]),
        ("exp(-square(base.height - 0.3) / 0.01)", [1.0, math.exp(-1)]),
        ("sum(abs(joint.offset))", [0.5, 0.3]),
        ('joint.pos["FL_hip_joint"]', [0.1, 0.0]),
        ('norm(joint.pos["FL_.*"])', [math.sqrt(1.01), 0.8]),
        ('body.height["FL_foot"]', [0.02, 0.0]),
        ('site.height["imu"]', [0.32, 0.42]),
        ("count(contact.feet.air_time > 0.2)", [1.0, 0.0]),
        ("max(contact.feet.contact_time)", [0.5, 2.0]),
        ("mean(contact.feet.last_air_time)", [0.125, 0.25]),
        ("max(contact.feet.last_contact_time)", [0.5, 0.2]),
        # A foot planted too long while moving is commanded; the second stands still.
        (
            "(norm(command.twist) > 0.1) * clamp(max(contact.feet.contact_time) - 0.4, 0, 2)",
            [0.1, 0.0],
        ),
        ("command.twist.x - base.lin_vel.x", [0.5, 0.2]),
        ("min(height.scan)", [0.3, 0.38]),
        ("sum(distance.scan > 0)", [1.0, 1.0]),
        ("where(base.height > 0.35, 1, -1)", [-1.0, 1.0]),
        ("2 if base.lin_vel.x > 0 else 0.5", [2.0, 0.5]),
        ("clamp(base.lin_vel.x, -0.1, 0.1)", [0.1, -0.1]),
        ("max(base.lin_vel.x, 0)", [0.5, 0.0]),
        ("sum(square(action - last_action))", [4.0, 4.0]),
        ("cos(pi) + 2", [1.0, 1.0]),
        ("-joint.torque[0] ** 2 % 5", [1.0, 0.0]),
        ("base.gravity.z", [-1.0, -0.8]),
        ("base.pos.z - ground.scan", [0.25, 0.3]),
        ("object.ball.pos.x - base.pos.x", [0.5, 0.5]),
        ("object.ball.height", [0.1, 0.1]),
        ("norm(object.ball.lin_vel)", [0.4, 0.1]),
    ],
)
def test_expressions_compute_per_environment_values(source, expected):
    result = value(source)
    assert result.shape == (2,) and result.dtype == torch.float32
    assert result.tolist() == pytest.approx(expected, abs=1e-6)


def test_positions_are_measured_from_where_the_robot_starts():
    env = environment()
    # The first robot starts 1 m ahead of and 2 m left of its environment's origin.
    env.scene["robot"].data.default_root_state[0, :2] = torch.tensor([1.0, 2.0])

    def read(source):
        term = ExpressionTerm(SimpleNamespace(params={"source": source, "kind": "reward"}), env)
        return term(env, source, "reward").tolist()

    assert read("base.pos.x") == pytest.approx([0.1 - 1.0, 0.0])
    assert read("object.ball.pos.y") == pytest.approx([0.2 - 2.0, 0.4])
    assert read('body.pos["FL_foot"].x') == pytest.approx([0.3 - 1.0, 0.2])
    # Heights stay above the ground.
    assert read("base.height") == pytest.approx([0.3, 0.4])


def test_terminations_are_true_or_false_and_observations_keep_their_width():
    assert value("time > 4", "termination").tolist() == [False, True]
    assert value("0.2 < base.height < 0.35", "termination").tolist() == [True, False]
    assert value("not any(contact.feet.found) or time > 4", "termination").tolist() == [
        False,
        True,
    ]
    assert value("joint.offset", "observation").shape == (2, 4)
    assert value("base.height", "observation").shape == (2, 1)
    assert value("1.5", "observation").tolist() == [[1.5], [1.5]]
    with pytest.raises(ExpressionError, match=r"gives \(4,\) values .* a reward needs one"):
        value("joint.pos")


def test_world_quantities_describe_the_training_world():
    world = {"bounds": [[-0.5, -0.5], [0.5, 0.4]], "goal": [2.0, 0.0, 1.2], "step_height": 0.08}
    assert value("world.inside", "termination", world).tolist() == [True, False]
    assert value("world.goal.z - base.height", world=world).tolist() == pytest.approx([0.9, 0.8])
    assert value("base.height / world.step_height", world=world).tolist() == pytest.approx(
        [3.75, 5.0]
    )


def test_huge_powers_overflow_instead_of_hanging():
    started = time.monotonic()
    assert value("9 ** 9 ** 9").tolist() == [math.inf, math.inf]
    assert time.monotonic() - started < 1


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("__import__('os').system('ls')", r"Unknown function __import__\('os'\).system;"),
        ("open('x')", "Unknown function open; allowed: abs, exp"),
        ("().__class__", "Attributes are only allowed on quantities"),
        ("base.__class__", "Unknown quantity base.__class__"),
        ("base.height.__class__", "Unknown quantity base.height.__class__"),
        ("lambda: 1", "Lambda is not allowed"),
        ("[x for x in base.pos]", "ListComp is not allowed"),
        ("(x := 1)", "NamedExpr is not allowed"),
        ("f'{1}'", "JoinedStr is not allowed"),
        ("'text'", "Only numbers are allowed"),
        ('joint.pos["(unclosed"]', "Bad name pattern"),
        ("base.pos[1:2]", "Index with a number"),
        ('base.pos["x"]', "Only joint, body and site quantities select parts"),
        ("exp(1, 2)", r"exp\(\) takes 1 arguments"),
        ("exp(x=1)", "plain arguments only"),
        ("base.height @ base.height", "Operator MatMult is not allowed"),
        ("base.height is 1", "Comparison Is is not allowed"),
        ("1 +", "Not a valid expression"),
        ("base.height; 1", "Not a valid expression"),
        ("base", "'base' needs a field, such as base.height"),
        ("speed", "Unknown name 'speed'"),
        ("contact.feet", "Unknown quantity contact.feet"),
        ("1" + " + 1" * 60, "nests deeper than 48 levels"),
        ("-" * 200 + "1", "nests deeper than 48 levels|too deeply nested"),
        ("(" * 300 + "1" + ")" * 300, "Not a valid expression"),
    ],
)
def test_expressions_refuse_anything_but_math_over_named_quantities(source, message):
    with pytest.raises(ExpressionError, match=message):
        compile_expression(source)


def test_parts_are_matched_with_mjlab_names_and_mistakes_list_the_real_ones():
    with pytest.raises(ExpressionError, match=r"No joint matches 'RL_.\*'; the robot has \["):
        value('sum(joint.pos["RL_.*"])')


def spec_with(**changes):
    data = templates.load("walk").model_dump(mode="json")
    for path, item in changes.items():
        group, name = path.split("__")
        data[group][name] = item
    return TaskSpec.model_validate(data)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("contact.paws.found", "reads contact sensor 'paws'; the task's contact sensors are"),
        ("height.feet_ground_contact", "reads height sensor 'feet_ground_contact'"),
        ("command.target.x", "reads command 'target'; the task has twist"),
        ("sum(contact.nonfoot_ground_contact.air_time)", "to track air time"),
        ("mean(contact.nonfoot_ground_contact.last_air_time)", "to track air time"),
        ("ground.feet_ground_contact", "reads ground sensor 'feet_ground_contact'"),
        ("world.goal.x", "reads world.goal, which needs stairs terrain"),
        ("world.inside", "reads world.inside, which needs terrain or a generated world"),
        ("object.ball.pos.x", "reads object 'ball'; the task's objects: none"),
    ],
)
def test_expressions_may_only_read_what_the_task_provides(expression, message):
    spec = spec_with(rewards__custom={"expression": expression, "weight": 1.0})
    with pytest.raises(ValueError, match=message):
        compile_task(spec, asset_id="unitree_go2", num_envs=4, seed=1)


def test_events_take_catalog_terms_only():
    spec = spec_with(events__nudge={"expression": "base.height", "mode": "reset"})
    with pytest.raises(ValueError, match="use catalog event terms"):
        compile_task(spec, asset_id="unitree_go2", num_envs=4, seed=1)


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_expression_terms_run_inside_every_mjlab_manager():
    from mjlab.envs import ManagerBasedRlEnv

    spec = spec_with(
        rewards__stand={"expression": "exp(-square(base.height - 0.3) / 0.01)", "weight": 1.0},
        observations__actor={
            **templates.load("walk").model_dump(mode="json")["observations"]["actor"],
            "terms": {
                **templates.load("walk").model_dump(mode="json")["observations"]["actor"]["terms"],
                "feet_up": {"expression": "contact.feet_ground_contact.air_time"},
            },
        },
        terminations__flipped={"expression": "base.gravity.z > 0"},
        metrics__clearance={"expression": "base.height", "reduce": "mean"},
    )
    cfg = compile_task(spec, asset_id="unitree_go2", num_envs=4, seed=1)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        manager = env.observation_manager
        terms = dict(
            zip(manager.active_terms["actor"], manager.group_obs_term_dim["actor"], strict=True)
        )
        assert terms["feet_up"] == (4,)
        observations, _ = env.reset()
        for _ in range(30):
            observations, reward, *_ = env.step(torch.zeros((4, 12), device="cuda:0"))
        assert observations["actor"].shape == (4, sum(d[0] for d in terms.values()))
        assert torch.isfinite(observations["actor"]).all() and torch.isfinite(reward).all()
        # Standing at the home pose sits near 0.3 m, so the custom reward accrues.
        assert bool((env.reward_manager._episode_sums["stand"] > 0).all())
        assert not env.termination_manager.get_term("flipped").any()
        assert bool(torch.isfinite(env.metrics_manager._episode_sums["clearance"]).all())
    finally:
        env.close()
