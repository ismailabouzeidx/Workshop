"""Success curricula: training moves to harder stages as its episodes succeed."""

import os
from types import SimpleNamespace

import pytest
import torch
from test_expressions import environment
from workshop.training.stages import SuccessStages


def test_stages_move_on_once_enough_recent_episodes_succeed():
    env = environment()
    # Robot 0 starts 0.1 m behind where it stands now; robot 1 has not moved.
    push = SimpleNamespace(weight=1.0, params={})
    ball = SimpleNamespace(params={"pose_range": {"x": (0.5, 0.5)}, "velocity_range": {}})
    env.reward_manager = SimpleNamespace(get_term_cfg={"push": push}.__getitem__)
    env.termination_manager = SimpleNamespace(get_term_cfg={}.__getitem__)
    env.event_manager = SimpleNamespace(get_term_cfg={"reset_ball": ball}.__getitem__)
    stages = [
        {
            "events": {"reset_ball": {"params": {"pose_range": {"x": (1.0, 1.0)}}}},
            "rewards": {"push": {"params": {}, "weight": 2.0}},
        },
        {"events": {"reset_ball": {"params": {"pose_range": {"x": (0.75, 0.75)}}}}},
    ]
    params = {"success": "base.pos.x > 0.05", "stages": stages, "advance": 0.5, "window": 4}
    term = SuccessStages(SimpleNamespace(params=params), env)
    # The first stage holds from the start.
    assert ball.params["pose_range"] == {"x": (1.0, 1.0)} and push.weight == 2.0
    both = torch.tensor([0, 1])
    # The first reset starts episodes and ends none.
    env.episode_length_buf = torch.tensor([0, 0])
    assert term(env, both) == {"stage": 0, "success": 0}
    # Half the episodes succeed: enough, once the window of four is full.
    env.episode_length_buf = torch.tensor([100, 100])
    assert term(env, both)["stage"] == 0
    assert term(env, both)["stage"] == 1
    # A stage that leaves a term alone gives it back the task's own settings.
    assert ball.params["pose_range"] == {"x": (0.75, 0.75)} and push.weight == 1.0
    term(env, both)
    assert term(env, both)["stage"] == 2
    # After the last stage, the task itself, as evaluation tests it.
    assert ball.params == {"pose_range": {"x": (0.5, 0.5)}, "velocity_range": {}}
    term(env, both)
    assert term(env, both) == {"stage": 2, "success": 0.5}


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_a_real_task_trains_its_first_stage_until_episodes_succeed():
    from mjlab.envs import ManagerBasedRlEnv
    from workshop.training import templates
    from workshop.training.compile import compile_task

    nearer = {"events": {"reset_ball": {"params": {"pose_range": {"x": [1.0, 1.0]}}}}}
    spec = templates.resolve(
        {
            "extends": "push-ball",
            "id": "push-farther",
            "title": "Push, from farther first",
            "curriculum": {"farther": {"success": "base.height > 0", "stages": [nearer]}},
        }
    )
    cfg = compile_task(spec, asset_id="unitree_go2", scene=None, num_envs=64, seed=0)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        ball = env.scene["ball"]

        def ahead():
            """How far each ball starts beyond where the task places it."""
            env.reset()
            placed = ball.data.default_root_state[:, :3] + env.scene.env_origins
            return ball.data.root_link_pos_w[:, :2] - placed[:, :2]

        # The first stage starts the ball a metre farther, without the task's sideways spread.
        assert torch.allclose(ahead(), torch.tensor([1.0, 0.0], device=env.device), atol=1e-3)
        # Every robot's episode succeeds: after one per robot, the task itself.
        env.episode_length_buf[:] = 100
        env.curriculum_manager.compute(env_ids=torch.arange(64, device=env.device))
        offset = ahead()
        assert torch.allclose(offset[:, 0], torch.zeros(64, device=env.device), atol=1e-3)
        assert offset[:, 1].abs().max() <= 0.1 and offset[:, 1].abs().max() > 0
    finally:
        env.close()
