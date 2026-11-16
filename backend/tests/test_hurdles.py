"""Hurdle terrain on mjlab's generator, and the curriculum that raises its bars."""

import os

import mujoco
import numpy as np
import pytest
from mjlab.terrains.terrain_generator import TerrainGenerator
from test_task_contract import scene, training_scene
from workshop.scene import TerrainDefinition
from workshop.terrain import last_hurdle, terrain_generator_cfg
from workshop.training import templates
from workshop.training.compile import compile_task
from workshop.training.models import TrainingRequest

PHYSICS = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)


def course(definition):
    generator = TerrainGenerator(terrain_generator_cfg(definition))
    spec = mujoco.MjSpec()
    generator.compile(spec)
    return generator, spec.compile()


def bars(model):
    return [g for g in range(model.ngeom) if model.geom_pos[g][2] > 0]


def test_rings_of_bars_surround_the_start_at_the_terrains_height():
    generator, model = course(TerrainDefinition(kind="hurdles", hurdle_height=0.15))
    assert generator.terrain_origins[0, 0] == pytest.approx((0, 0, 0))
    # Three rings of four bars, each as tall as the terrain says.
    assert len(bars(model)) == 12
    assert {round(2 * model.geom_size[g][2], 3) for g in bars(model)} == {0.15}
    # Walking off along +x meets a bar every 1.2 m; the last one ends 3.3 m out.
    across = sorted(model.geom_pos[g][0] for g in bars(model) if model.geom_size[g][0] < 0.1)
    assert [x for x in across if x > 0] == pytest.approx([0.85, 2.05, 3.25])
    assert last_hurdle(TerrainDefinition(kind="hurdles")) == pytest.approx(3.3)


def test_levels_raise_the_bars_patch_by_patch():
    generator, model = course(TerrainDefinition(kind="hurdles", levels=10))
    # Ten patches in a row along x, from about 3 cm to the terrain's 12 cm.
    assert generator.terrain_origins[:, 0, 0] == pytest.approx(np.arange(-36, 37, 8))
    tallest = {}
    for g in bars(model):
        patch = int((model.geom_pos[g][0] + 40) // 8)
        tallest[patch] = 2 * model.geom_size[g][2]
    heights = [tallest[patch] for patch in sorted(tallest)]
    assert heights == sorted(heights) and 0.03 <= heights[0] < 0.05 and heights[-1] <= 0.12


def test_hurdle_measures_read_the_course():
    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    from workshop.training.compile import world

    described = world(built)
    assert described["hurdle_height"] == 0.12 and described["last_hurdle"] == pytest.approx(3.3)
    # The levels lie along x, so the bounds cover all ten patches.
    assert described["bounds"] == [[-40, -4], [40, 4]]


@PHYSICS
def test_the_curriculum_moves_robots_that_got_through_to_taller_bars():
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    spec = templates.for_request(request, built)
    cfg = compile_task(spec, asset_id="unitree_go2", scene=built, num_envs=16, seed=0)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        # mjlab leaves levels alone on resets before the first step, so take one.
        env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
        terrain, robot = env.scene.terrain, env.scene["robot"]
        start = terrain.terrain_levels.clone()
        # Half the robots got 5 m out, past every bar; the rest stayed in the middle.
        pose = robot.data.root_link_pose_w.clone()
        pose[:8, 0] += 5.0
        robot.write_root_link_pose_to_sim(pose)
        env.sim.forward()
        env.reset()  # Resets run the curriculum on where each robot got to.
        levels = terrain.terrain_levels
        assert torch.equal(levels[:8], start[:8] + 1)
        assert torch.equal(levels[8:], torch.clamp(start[8:] - 1, min=0))
        # Each robot now starts at the middle of its new patch.
        expected = terrain.terrain_origins[levels, terrain.terrain_types]
        assert torch.allclose(env.scene.env_origins, expected)
    finally:
        env.close()


def test_evaluation_holds_the_course_at_its_full_height(tmp_path):
    from workshop.training.service import TrainingService

    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    held = TrainingService(tmp_path)._evaluation_scene(built)
    assert held.terrain.levels == 1 and held.terrain.hurdle_height == built.terrain.hurdle_height
    assert held.entities == built.entities
    # The bars stand on the ground plane, which rays see only as far as its drawn size:
    # it spans the ten 8 m patches and 12 m beyond them on every side.
    ground = next(e for e in built.entities if e.shape == "plane")
    assert ground.size == (104, 32, 0)


@PHYSICS
def test_hurdles_preflight_on_its_leveled_training_world():
    from workshop.training.models import PreflightRequest
    from workshop.training.preflight import preflight

    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    report = preflight(
        PreflightRequest(
            spec=templates.load("hurdles"), asset_id="unitree_go2", scene=built, device="cuda:0"
        )
    )
    assert report.passed, report.problems
