"""Training variety the person asks for: terrain patches drawn from ranges, and training
across a generated world's variants. Nothing varies that the request did not ask for."""

import os
from pathlib import Path
from uuid import UUID

import mujoco
import numpy as np
import pytest
from mjlab.terrains.terrain_generator import TerrainGenerator
from test_task_contract import scene, training_scene
from workshop.robots import robot_definition
from workshop.scene import (
    EntityDefinition,
    EnvironmentSource,
    SceneDefinition,
    TerrainDefinition,
    drop_scene,
)
from workshop.terrain import APPROACH, terrain_generator_cfg, variant_generator_cfg
from workshop.training import templates
from workshop.training.compile import compile_task
from workshop.training.models import TrainingRequest
from workshop.training.service import TrainingService


def grid(definition):
    generator = TerrainGenerator(terrain_generator_cfg(definition))
    spec = mujoco.MjSpec()
    generator.compile(spec)
    return generator, spec.compile()


def step_tops(model, definition, column):
    """The distinct heights of a stairs patch's step tops in one column of the grid."""
    size = definition.size
    low = -definition.patches * size / 2 + column * size
    tops = set()
    for g in range(model.ngeom):
        x, y, z = model.geom_pos[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and low < y < low + size:
            tops.add(round(float(z + model.geom_size[g][2]), 4))
    return sorted(t for t in tops if t > 1e-3)


def test_stair_patches_draw_their_rise_from_the_range_and_start_at_their_foot():
    stairs = TerrainDefinition(kind="stairs", patches=4, step_height_range=(0.08, 0.18))
    generator, model = grid(stairs)
    assert generator.terrain_origins.shape == (1, 4, 3)
    rises = []
    for column in range(4):
        tops = step_tops(model, stairs, column)
        rises.append(tops[0])  # The first step's top is one rise.
        # Every robot starts on the flat strip before its own patch's stairs.
        x, y, z = generator.terrain_origins[0, column]
        assert x == pytest.approx(-stairs.size / 2 + APPROACH / 2)
        assert y == pytest.approx(-2 * stairs.size + (column + 0.5) * stairs.size)
        assert z == 0
    assert all(0.08 - 1e-6 <= r <= 0.18 + 1e-6 for r in rises)
    assert len(set(rises)) == 4  # Drawn, not repeated.


def test_patches_without_ranges_all_keep_the_terrains_own_settings():
    stairs = TerrainDefinition(kind="stairs", patches=3, step_height=0.12)
    _, model = grid(stairs)
    assert {step_tops(model, stairs, c)[0] for c in range(3)} == {0.12}
    # Hurdle patches without a range keep their height; only a row of levels rises.
    hurdles = TerrainDefinition(kind="hurdles", patches=3, hurdle_height=0.15)
    _, model = grid(hurdles)
    bars = {
        round(2 * model.geom_size[g][2], 3) for g in range(model.ngeom) if model.geom_pos[g][2] > 0
    }
    assert bars == {0.15}


def test_rough_patches_draw_their_bumps_from_the_range():
    rough = TerrainDefinition(kind="rough", patches=4, roughness_range=(0.01, 0.1), size=4)
    _, model = grid(rough)
    spans = []
    for h in range(model.nhfield):
        rows, cols = model.hfield_nrow[h], model.hfield_ncol[h]
        start = model.hfield_adr[h]
        data = model.hfield_data[start : start + rows * cols] * model.hfield_size[h][2]
        spans.append(float(np.ptp(data)))
    assert len(spans) == 4 and all(s <= 0.2 + 1e-6 for s in spans)
    assert max(spans) > 2 * min(spans)  # Different patches, different bumps.


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"kind": "rough", "step_height_range": (0.1, 0.2)}, "for stairs terrain"),
        ({"kind": "stairs", "step_height_range": (0.2, 0.1)}, "low <= high"),
        ({"kind": "stairs", "step_height_range": (0.1, 0.3)}, "<= 0.25"),
        ({"kind": "flat", "patches": 4}, "no patches"),
    ],
)
def test_variety_settings_are_checked(settings, message):
    with pytest.raises(ValueError, match=message):
        TerrainDefinition(**settings)


def test_a_grid_starts_robots_on_their_patches_and_evaluation_on_one(tmp_path):
    stairs = TerrainDefinition(kind="stairs", patches=8, step_height_range=(0.06, 0.16))
    request = TrainingRequest(task="stairs", environment=stairs)
    built = training_scene(request, scene())
    robot = next(e for e in built.entities if e.shape == "robot")
    assert robot.position[:2] == (0.0, 0.0)  # Its patch's origin.
    ground = next(e for e in built.entities if e.shape == "plane")
    assert ground.size[1] >= 8 * stairs.size  # Under every patch.
    held = TrainingService(tmp_path)._evaluation_scene(built)
    assert held.terrain.patches == 1 and held.terrain.step_height_range is None
    robot = next(e for e in held.entities if e.shape == "robot")
    assert robot.position[0] == pytest.approx(-stairs.size / 2 - 0.6)


def test_training_terms_cannot_read_what_differs_between_patches():
    stairs = TerrainDefinition(kind="stairs", patches=4, step_height_range=(0.06, 0.16))
    built = training_scene(TrainingRequest(task="stairs", environment=stairs), scene())
    # The stairs task's evaluation reads world.goal and world.step_height: it tests one patch.
    stairs_task = templates.load("stairs")
    config = compile_task(stairs_task, asset_id="unitree_go2", num_envs=8, seed=1, scene=built)
    generator = config.scene.terrain.terrain_generator
    assert generator.num_cols == 4 and len(generator.sub_terrains) == 4
    rewarded = templates.resolve(
        {
            "extends": "stairs",
            "rewards": {"rise": {"expression": "base.pos.z / world.step_height", "weight": 1.0}},
        }
    )
    with pytest.raises(ValueError, match="differs between the training patches"):
        compile_task(rewarded, asset_id="unitree_go2", num_envs=8, seed=1, scene=built)


def variant(index, floor_size, spawn):
    source = EnvironmentSource(
        job_id=UUID("00000000-0000-4000-8000-000000000002"),
        seed=index,
        split="train",
        description="hall",
        content_sha256="a" * 64,
        manifest_sha256="b" * 64,
        spawn_points=(spawn,),
        bounds=((-floor_size / 2, -floor_size / 2, 0), (floor_size / 2, floor_size / 2, 2)),
    )
    floor = EntityDefinition(
        id="floor",
        name="Floor",
        shape="box",
        size=(floor_size, floor_size, 0.2),
        position=(0, 0, -0.1),
        color="#808080",
        mass=0,
    )
    return SceneDefinition(
        entities=(
            drop_scene().entities[0],
            floor,
            robot_definition("unitree_go2", "robot_1", spawn),
        ),
        source_environment=source,
    )


def test_world_variants_each_get_a_column_with_robots_at_their_spawn():
    worlds = (variant(0, 6, (1.0, 0.5, 0.55)), variant(1, 10, (-2.0, 1.0, 0.55)))
    generator = TerrainGenerator(variant_generator_cfg(worlds))
    spec = mujoco.MjSpec()
    generator.compile(spec)
    model = spec.compile()
    side = generator.cfg.size[0]
    assert side >= 10  # Wide enough for the larger world.
    floors = [model.body(f"variant{i}_floor").pos.copy() for i in range(2)]
    # Side by side along y, each centred in its own patch, never overlapping.
    assert abs(floors[1][1] - floors[0][1]) == pytest.approx(side)
    for i, (world, floor) in enumerate(zip(worlds, floors, strict=True)):
        spawn = np.array(world.source_environment.spawn_points[0])
        origin = generator.terrain_origins[0, i]
        assert origin[:2] == pytest.approx(floor[:2] + spawn[:2])
        assert origin[2] == pytest.approx(0)
    # The visual meshes stay out of training; boxes have none, and the floors collide.
    assert all(model.geom_contype[model.body(f"variant{i}_floor").geomadr[0]] for i in range(2))


def test_training_across_variants_compiles_one_grid_and_refuses_task_objects():
    worlds = (variant(0, 6, (1.0, 0.5, 0.55)), variant(1, 10, (-2.0, 1.0, 0.55)))
    walk = templates.load("walk-terrain")
    config = compile_task(
        walk, asset_id="unitree_go2", num_envs=8, seed=1, scene=worlds[0], variants=worlds[1:]
    )
    assert len(config.scene.terrain.terrain_generator.sub_terrains) == 2
    assert config.scene.entities["robot"].init_state.pos == (0.0, 0.0, 0.55)
    carrying = templates.resolve(
        {
            "extends": "walk-terrain",
            "objects": {
                "box": {
                    "shape": "box",
                    "size": [0.3, 0.3, 0.3],
                    "mass": 1,
                    "position": [1, 0, 0.15],
                }
            },
        }
    )
    with pytest.raises(ValueError, match="Task objects"):
        compile_task(
            carrying,
            asset_id="unitree_go2",
            num_envs=8,
            seed=1,
            scene=worlds[0],
            variants=worlds[1:],
        )


def test_the_service_trains_across_the_validated_train_variants_only():
    from types import SimpleNamespace

    worlds = {seed: variant(seed, 6 + seed, (float(seed), 0.0, 0.55)) for seed in (0, 1, 2)}
    validated = {0, 1}
    variants = [
        SimpleNamespace(seed=0, split="train"),
        SimpleNamespace(seed=1, split="train"),
        SimpleNamespace(seed=2, split="train"),
        SimpleNamespace(seed=9, split="evaluation"),
    ]

    class Environments:
        def get(self, job_id):
            return SimpleNamespace(id=job_id, variants=variants)

        def asset(self, job_id, seed):
            if seed not in validated:
                raise ValueError("Validate the variant first.")
            world = worlds[seed]
            return SimpleNamespace(
                source=world.source_environment,
                entities=tuple(e for e in world.entities if e.shape != "robot"),
            )

    environments = Environments()
    main = worlds[0]
    marker = main.entities[1].model_copy(update={"id": "staged-marker", "position": (4, 0, 0)})
    main = main.model_copy(update={"entities": (*main.entities, marker)})
    scenes = TrainingService.variant_scenes(TrainingRequest(world_variants=2), main, environments)
    assert [s.source_environment.seed for s in scenes] == [1]
    robot = next(e for e in scenes[0].entities if e.shape == "robot")
    assert robot.position == (1.0, 0.0, 0.55)  # At that variant's spawn point.
    assert marker in scenes[0].entities
    assert TrainingService.variant_scenes(TrainingRequest(), main, environments) == ()
    with pytest.raises(ValueError, match="Validate variant 2"):
        TrainingService.variant_scenes(TrainingRequest(world_variants=3), main, environments)
    with pytest.raises(ValueError, match="at most that"):
        TrainingService.variant_scenes(TrainingRequest(world_variants=5), main, environments)
    with pytest.raises(ValueError, match="generated world"):
        TrainingService.variant_scenes(TrainingRequest(world_variants=2), scene(), environments)


PHYSICS = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA training",
)


@PHYSICS
def test_a_real_job_trains_on_randomized_stair_patches_and_reports_its_variety(tmp_path):
    import sys
    from uuid import uuid4

    from test_agent import wait_for
    from test_training import world
    from workshop.training.report import report

    session = world()
    service = TrainingService(tmp_path / "runs", python=sys.executable)
    stairs = TerrainDefinition(kind="stairs", patches=4, step_height_range=(0.06, 0.12))
    request = TrainingRequest(
        task="stairs",
        environment=stairs,
        iterations=10,
        num_envs=32,
        spec={
            "extends": "stairs",
            "events": {
                "friction": {
                    "term": "dr.geom_friction",
                    "mode": "startup",
                    "params": {
                        "ranges": [0.5, 1.1],
                        "asset_cfg": {"entity": "robot", "geoms": [".*"]},
                    },
                }
            },
        },
    )
    try:
        job = service.start(request, session.snapshot(), "go2_1", uuid4())
        wait_for(lambda: not service.get(job.id).active, timeout=600)
        job = service.get(job.id)
        log = (Path(job.directory) / "worker.log").read_text()[-2000:]
        assert job.status == "succeeded", job.message + "\n" + log
        assert job.evaluation is not None and job.evaluation_scene.terrain.patches == 1
        found = report(job)["variety"]
        assert found["terrain"] == {
            "kind": "stairs",
            "patches": 4,
            "levels": 1,
            "step_height_range": [0.06, 0.12],
        }
        assert found["events"]["friction"]["params"]["ranges"] == [0.5, 1.1]
    finally:
        service.close()
        session.close()
