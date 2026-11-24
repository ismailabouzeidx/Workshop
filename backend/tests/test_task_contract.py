"""The training task contract: specs, catalog, expressions and the walking recipe's
complete configuration (tests/golden/training): the hand-written recipe the specs
replaced, plus the gait rewards added since."""

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from workshop.robots import robot_definition
from workshop.scene import (
    EntityDefinition,
    EnvironmentSource,
    SceneDefinition,
    Snapshot,
    TerrainDefinition,
    drop_scene,
)
from workshop.training import catalog, templates
from workshop.training.compile import compile_task
from workshop.training.describe import describe
from workshop.training.models import TrainingRequest
from workshop.training.service import TrainingService
from workshop.training.spec import TaskSpec

GOLDEN = Path(__file__).parent / "golden" / "training"
COSMETIC = {"viz", "debug_vis", "debug", "_tensor_cache"}


def semantic(value):
    """A description without display settings and with the scene object elided."""
    if isinstance(value, dict):
        if value.get("partial") == "workshop.terrain.add_world_geometry":
            return {"partial": value["partial"], "kwargs": {"scene": "<scene>"}}
        return {k: semantic(v) for k, v in value.items() if k not in COSMETIC}
    if isinstance(value, list):
        return [semantic(item) for item in value]
    return value


def scene(asset="unitree_go2", terrain=None, source=None):
    ground = drop_scene().entities[0]
    robot = robot_definition(asset, "robot_1", (0.4, -0.2, 0.55))
    box = EntityDefinition(
        id="crate",
        name="Crate",
        shape="box",
        size=(0.5, 0.5, 0.5),
        position=(2.0, 1.0, 0.25),
        color="#aa7744",
        mass=0,
    )
    ball = EntityDefinition(
        id="ball",
        name="Ball",
        shape="sphere",
        size=(0.1, 0.1, 0.1),
        position=(1.0, 2.0, 0.5),
        color="#3355aa",
        mass=1,
    )
    return SceneDefinition(
        entities=(ground, robot, box, ball),
        terrain=terrain or TerrainDefinition(),
        source_environment=source,
    )


def training_scene(request, definition):
    snapshot = Snapshot(
        device="cuda:0",
        scene=definition,
        entities=definition.initial_states(),
        ready=True,
        backend="mjlab",
    )
    return TrainingService.validate(request, snapshot, "robot_1")[0]


def cases():
    walk = TrainingRequest()
    stairs = TrainingRequest(task="stairs", environment=TerrainDefinition(kind="stairs"))
    source = EnvironmentSource.model_construct(
        job_id=UUID("00000000-0000-4000-8000-000000000001"),
        seed=42,
        split="train",
        description="golden",
        content_sha256="a" * 64,
        manifest_sha256="b" * 64,
        spawn_points=((0.0, 0.0, 0.55),),
        bounds=((-4.0, -4.0, 0.0), (4.0, 4.0, 2.0)),
        origin="generated",
    )
    return {
        "go2-flat": ("unitree_go2", walk, scene()),
        "go1-flat": ("unitree_go1", walk, scene("unitree_go1")),
        "go2-rough": ("unitree_go2", walk, scene(terrain=TerrainDefinition(kind="rough"))),
        "go2-stairs": ("unitree_go2", stairs, scene()),
        "go1-stairs": ("unitree_go1", stairs, scene("unitree_go1")),
        "go2-generated": ("unitree_go2", walk, scene(source=source)),
    }


def test_custom_stairs_task_uses_its_own_world_contract_and_approach():
    terrain = TerrainDefinition(kind="stairs")
    definition = scene()
    builtin = training_scene(TrainingRequest(task="stairs", environment=terrain), definition)
    custom = TrainingRequest(spec={"extends": "stairs", "id": "climb-flight"}, environment=terrain)
    assert training_scene(custom, definition) == builtin


def test_tool_validation_rejects_multiple_variants_in_an_authored_room():
    from workshop.agents.world_tools import invoke_extension

    runtime = SimpleNamespace(
        selected_id="robot_1",
        training=None,
        environments=None,
        _observe=lambda: SimpleNamespace(scene=scene(), backend="mjlab"),
    )
    with pytest.raises(ValueError, match="generated world's variants"):
        invoke_extension(runtime, "validate_training", {"world_variants": 2})


@pytest.mark.parametrize("case", sorted(cases()))
@pytest.mark.parametrize("mode", ["train", "eval"])
def test_walking_templates_compile_exactly_as_recorded(case, mode):
    asset, request, definition = cases()[case]
    built = training_scene(request, definition)
    spec = templates.for_request(request, built)
    options = dict(num_envs=256, seed=42) if mode == "train" else dict(num_envs=8, seed=1042)
    cfg = compile_task(spec, asset_id=asset, scene=built, evaluation=mode == "eval", **options)
    golden = json.loads((GOLDEN / f"{case}-{mode}.json").read_text())
    assert semantic(json.loads(json.dumps(describe(cfg)))) == semantic(golden)
    # Observation order is the policy's input layout; sensor order follows the recipe.
    orders = json.loads((GOLDEN / "orders.json").read_text())
    expected = orders[f"{'flat' if case.endswith('flat') else 'rough'}-{mode}"]
    assert {g: list(cfg.observations[g].terms) for g in cfg.observations} == expected[
        "observations"
    ]
    assert [s.name for s in cfg.scene.sensors] == expected["sensors"]


def test_without_a_scene_the_walk_template_uses_mjlab_flat_ground():
    cfg = compile_task(templates.load("walk"), asset_id="unitree_go2", num_envs=256, seed=42)
    golden = json.loads((GOLDEN / "go2-noscene-train.json").read_text())
    assert golden["scene"]["terrain"]["terrain_type"] == "plane"
    # mjlab reads the starting curriculum level only for generated terrain grids.
    golden["scene"]["terrain"]["max_init_terrain_level"] = None
    assert semantic(json.loads(json.dumps(describe(cfg)))) == semantic(golden)


def test_every_task_resets_robots_whose_physics_returns_nan():
    def detecting(cfg):
        return [n for n, t in cfg.terminations.items() if t.func.__name__ == "nan_detection"]

    walk = compile_task(templates.load("walk"), asset_id="unitree_go2", num_envs=8, seed=0)
    assert detecting(walk) == ["unstable_physics"]
    assert not walk.terminations["unstable_physics"].time_out
    # A task with its own NaN termination keeps that one alone.
    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    spec = templates.for_request(request, built)
    assert "unstable_physics" in spec.terminations
    hurdles = compile_task(spec, asset_id="unitree_go2", scene=built, num_envs=8, seed=0)
    assert detecting(hurdles) == ["unstable_physics"]


def test_the_catalog_reads_mjlab_terms_with_their_parameters():
    entries = catalog.catalog()
    assert len(entries) > 60
    upright = entries["velocity.upright"]
    assert upright.kind == "reward" and "std" in {p.name for p in upright.parameters}
    assert entries["mdp.time_out"].kind == "termination"
    assert entries["dr.geom_friction"].kind == "event"
    assert "upright" in upright.describe()["doc"].lower()
    with pytest.raises(ValueError, match="No term 'velocity.uprite'"):
        catalog.entry("velocity.uprite", "reward")
    with pytest.raises(ValueError, match="is a termination term, not a reward"):
        catalog.entry("mdp.time_out", "reward")
    found = catalog.entry("velocity.track_linear_velocity", "reward")
    with pytest.raises(ValueError, match="no parameter speed"):
        catalog.parameters(found, {"speed": 1, "std": 0.5, "command_name": "twist"}, {})
    with pytest.raises(ValueError, match="needs std"):
        catalog.parameters(found, {"command_name": "twist"}, {})
    converted = catalog.parameters(
        catalog.entry("velocity.upright", "reward"),
        {"std": 0.5, "asset_cfg": {"entity": "robot", "bodies": ["{base}"]}},
        {"base": "trunk"},
    )
    assert converted["asset_cfg"].body_names == ("trunk",)


def test_specs_extend_built_in_ones_with_merge_patches():
    assert templates.merge(
        {"a": 1, "b": {"c": 2, "d": 3}, "g": [1, 2]}, {"b": {"c": None, "e": 4}, "g": [3]}
    ) == {"a": 1, "b": {"d": 3, "e": 4}, "g": [3]}
    walk = templates.load("walk")
    spec = templates.resolve(
        {
            "extends": "walk",
            "id": "walk-gently",
            "title": "Walk gently",
            "rewards": {
                "pose": {"weight": 1.0},
                "air_time": None,
                "stand_tall": {"expression": "base.height", "weight": 0.5},
            },
            "observations": {"actor": {"terms": {"height": {"expression": "base.height"}}}},
        }
    )
    assert spec.id == "walk-gently" and spec.rewards["pose"].weight == 1.0
    assert spec.rewards["pose"].params == walk.rewards["pose"].params
    assert "air_time" not in spec.rewards and spec.rewards["stand_tall"].weight == 0.5
    # New observation terms join the end of the policy's input.
    assert list(spec.observations["actor"].terms) == [*walk.observations["actor"].terms, "height"]
    assert spec.observations["critic"] == walk.observations["critic"]
    for name in ("../walk", "nothing"):
        with pytest.raises(ValueError, match="not a built-in task"):
            templates.resolve({"extends": name, "id": "x", "title": "x"})
    with pytest.raises(ValueError, match="Give either a catalog term or an expression"):
        templates.resolve({"extends": "walk", "rewards": {"pose": {"expression": "base.height"}}})


@pytest.mark.parametrize("task", templates.available())
@pytest.mark.parametrize("asset", ["unitree_go2", "unitree_go1"])
def test_every_built_in_task_compiles_in_each_world_it_declares(task, asset):
    from workshop.training import bodies

    spec = templates.load(task)
    if not set(spec.robots) & set(bodies.plan(asset).kinds):
        pytest.skip(f"{task} is for {', '.join(spec.robots)} robots")  # test_arms covers arms
    sources = cases()["go2-generated"][2].source_environment
    for world in spec.worlds:
        definition = scene(
            asset,
            terrain=TerrainDefinition(kind="flat" if world == "generated" else world),
            source=sources if world == "generated" else None,
        )
        request = TrainingRequest(
            task=task, environment=None if world in ("flat", "generated") else definition.terrain
        )
        built = training_scene(request, definition)
        assert templates.for_request(request, built).id == task
        for evaluation in (False, True):
            compile_task(
                spec, asset_id=asset, num_envs=4, seed=0, scene=built, evaluation=evaluation
            )


def test_task_objects_join_every_environment_from_the_robots_start():
    built = training_scene(TrainingRequest(task="push-ball"), scene())
    spec = templates.load("push-ball")
    cfg = compile_task(spec, asset_id="unitree_go2", num_envs=4, seed=0, scene=built)
    ball = cfg.scene.entities["ball"]
    # The ball starts half a meter ahead of the robot's saved place.
    assert ball.init_state.pos == pytest.approx((0.9, -0.2, 0.1))
    assert describe(cfg)["scene"]["entities"]["ball"]["spec_fn"]["partial"].endswith("object_spec")
    # A pushed ball slows to a stop: MuJoCo's rolling friction is the resistance
    # times the ball's 0.1 m radius, and needs six-dimensional contacts.
    collider = next(g for g in ball.spec_fn().geoms if g.contype or g.conaffinity)
    assert collider.condim == 6 and collider.friction[2] == pytest.approx(0.05 * 0.1)
    # Contact sensors may count touches with an object; the robot feels the ball.
    touch = next(s for s in cfg.scene.sensors if s.name == "ball_contact")
    assert (touch.secondary.entity, touch.secondary.pattern) == ("ball", "body")
    data = spec.model_dump(mode="json")
    data["sensors"]["ball_contact"]["against"] = "crate"
    with pytest.raises(ValueError, match="counts contact with 'crate'; name 'terrain'"):
        TaskSpec.model_validate(data)
    data = spec.model_dump(mode="json")
    data["objects"]["feet_ground_contact"] = data["objects"]["ball"]
    with pytest.raises(ValueError, match="Objects need names of their own"):
        TaskSpec.model_validate(data)


def test_replays_show_the_tasks_objects_where_the_frames_put_them():
    from workshop.training.replay import policy_scene, policy_snapshot

    built = training_scene(TrainingRequest(task="push-ball"), scene())
    spec = templates.load("push-ball")
    job = SimpleNamespace(
        spec=spec, training_scene=built, evaluation_scene=None, entity_id="robot_1", device="cpu"
    )
    shown = policy_scene(job, evaluation=True)
    assert [e.id for e in shown.entities][-1] == "ball"
    robot = next(e for e in built.entities if e.id == "robot_1")
    frame = {
        "time": 1.0,
        "position": robot.position,
        "quaternion": (1, 0, 0, 0),
        "joints": [],
        "bodies": [],
        "objects": [{"id": "ball", "position": (2.0, 0.0, 0.1), "quaternion": (1, 0, 0, 0)}],
    }
    states = {s.id: s for s in policy_snapshot(job, shown, frame).entities}
    assert tuple(states["ball"].position) == (2.0, 0.0, 0.1)


def test_bound_prop_and_fixture_use_their_editor_physics_and_pose():
    from workshop.training.compile import object_definitions
    from workshop.training.replay import policy_scene
    from workshop.worlds.compose import yaw_quaternion

    room = scene()
    ground, robot, fixture, ball = room.entities
    fixture = fixture.model_copy(update={"quaternion": yaw_quaternion(90)})
    ball = ball.model_copy(
        update={"friction": (0.36, 0.002, 0.008), "quaternion": yaw_quaternion(30)}
    )
    spare = ball.model_copy(update={"id": "spare"})
    room = room.model_copy(update={"entities": (ground, robot, fixture, ball, spare)})
    goal = {
        "type": "place",
        "object": "parcel",
        "scene_target": {"entity": "crate", "offset": [0.1, 0, 0.25]},
        "start": {"x": [0.1, 1]},
    }
    request = TrainingRequest(
        spec={
            "extends": "walk",
            "scene_objects": {"parcel": "ball"},
            "commands": {"target": goal},
            "rewards": {
                "delivery": {
                    "expression": "exp(-norm(object.parcel.pos - command.target))",
                    "weight": 1,
                }
            },
        }
    )
    spec = templates.resolve(request.spec)
    built = training_scene(request, room)
    assert [e.id for e in built.entities] == [ground.id, robot.id, "crate", "ball"]
    assert object_definitions(spec, built)["parcel"] == ball.model_copy(update={"id": "parcel"})
    for evaluation in (False, True):
        cfg = compile_task(
            spec, asset_id=robot.asset_id, num_envs=4, seed=1, scene=built, evaluation=evaluation
        )
        parcel = cfg.scene.entities["parcel"]
        assert set(cfg.scene.entities) == {"robot", "parcel"}
        assert parcel.init_state.pos == ball.position and parcel.init_state.rot == ball.quaternion
        collider = next(g for g in parcel.spec_fn().geoms if g.contype)
        assert collider.friction == pytest.approx(ball.friction)
        assert collider.mass == pytest.approx(ball.mass)
        target = cfg.commands["target"]
        assert target.object_pose_range is None
        assert target.target_position_range.x == pytest.approx((2, 2))
        assert target.target_position_range.y == pytest.approx((1.1, 1.1))
        assert target.target_position_range.z == pytest.approx((0.5, 0.5))
    job = SimpleNamespace(spec=spec, training_scene=built, evaluation_scene=None)
    replay = policy_scene(job, evaluation=True)
    assert [e.id for e in replay.entities] == [ground.id, robot.id, "crate", "parcel"]
    randomized = templates.resolve(
        templates.merge(request.spec, {"commands": {"target": {"randomize_scene_start": True}}})
    )
    cfg = compile_task(randomized, asset_id=robot.asset_id, num_envs=4, seed=1, scene=built)
    assert cfg.commands["target"].object_pose_range.x == pytest.approx((0.5, 1.4))


def test_bound_prop_replaces_inherited_object_without_loading_its_model():
    request = TrainingRequest(
        spec={"extends": "push-ball", "scene_objects": {"ball": "other_ball"}}
    )
    room = scene()
    other = room.entities[-1].model_copy(update={"id": "other_ball", "position": (2.0, 1.0, 0.6)})
    room = room.model_copy(update={"entities": (*room.entities, other)})
    built = training_scene(request, room)
    assert "ball" not in {e.id for e in built.entities}
    cfg = compile_task(
        templates.resolve(request.spec), asset_id="unitree_go2", num_envs=1, seed=0, scene=built
    )
    assert cfg.scene.entities["ball"].init_state.pos == other.position
    assert templates.resolve(request.spec).object_names == ("ball",)


@pytest.mark.parametrize("source", ["missing", "crate", "robot_1"])
def test_scene_object_needs_a_movable_prop(source):
    request = TrainingRequest(spec={"extends": "walk", "scene_objects": {"parcel": source}})
    with pytest.raises(ValueError, match="needs a movable scene prop"):
        training_scene(request, scene())


def test_scene_object_names_cannot_shadow_or_bind_a_prop_twice():
    request = TrainingRequest(spec={"extends": "walk", "scene_objects": {"crate": "ball"}})
    with pytest.raises(ValueError, match="hide another scene entity"):
        training_scene(request, scene())
    with pytest.raises(ValueError, match="only once"):
        TrainingRequest(spec={"extends": "walk", "scene_objects": {"a": "ball", "b": "ball"}})


@pytest.mark.parametrize("source", ["missing", "ball", "robot_1"])
def test_a_fixture_target_must_be_static(source):
    from workshop.training.compile import command

    spec = templates.resolve(
        {"extends": "place", "commands": {"target": {"scene_target": {"entity": source}}}}
    )
    with pytest.raises(ValueError, match="must be a static scene fixture"):
        command(spec.commands["target"], scene(), {})


def test_sensors_on_parts_a_robot_lacks_are_left_out_with_their_readers():
    from workshop.training import bodies
    from workshop.training.compile import fitted

    data = templates.load("walk").model_dump(mode="json")
    data["evaluation"]["measures"]["core_touch"] = {
        "title": "Core touch",
        "expression": "any(contact.foot_core_contact.found)",
    }
    data["evaluation"]["requirements"].append({"measure": "core_touch", "at_most": 0.0})
    spec = TaskSpec.model_validate(data)
    # The Go2's feet have no cores, so "{foot_cores}" is empty.
    go2 = fitted(spec, bodies.plan("unitree_go2"))
    assert "foot_core_contact" not in go2.sensors and "core_without_pad" not in go2.terminations
    assert "core_touch" not in go2.evaluation.measures
    assert [r.measure for r in go2.evaluation.requirements] == [
        r.measure for r in templates.load("walk").evaluation.requirements
    ]
    assert go2.rewards == spec.rewards and go2.observations == spec.observations
    # A spec with nothing to leave out is used as it is.
    data["sensors"].pop("foot_core_contact")
    data["terminations"].pop("core_without_pad")
    data["evaluation"]["measures"].pop("core_touch")
    data["evaluation"]["requirements"].pop()
    plain = TaskSpec.model_validate(data)
    assert fitted(plain, bodies.plan("unitree_go2")) is plain


def test_curricula_train_hurdles_up_levels_and_evaluate_at_full_height():
    request = TrainingRequest(task="hurdles", environment=TerrainDefinition(kind="hurdles"))
    built = training_scene(request, scene())
    # Training gets ten patches rising to the terrain's own hurdle height; the robot
    # starts in the middle of the rings of bars.
    assert built.terrain.levels == 10
    assert next(e for e in built.entities if e.shape == "robot").position[:2] == (0, 0)
    # An agent asking for fewer, coarser levels still gets ten.
    coarse = TerrainDefinition(kind="hurdles", hurdle_height=0.25, levels=4)
    assert (
        training_scene(request.model_copy(update={"environment": coarse}), scene()).terrain.levels
        == 10
    )
    spec = templates.load("hurdles")
    cfg = compile_task(spec, asset_id="unitree_go2", scene=built, num_envs=16, seed=0)
    assert list(cfg.curriculum) == ["terrain_levels"]
    terrain = cfg.scene.terrain
    assert terrain.terrain_generator.num_rows == 10 and terrain.max_init_terrain_level == 0
    # mjlab's terrain entity owns the terrain; the world hook adds only the rest.
    assert cfg.scene.spec_fn.keywords["terrain"] is False
    # Evaluation holds the task at the terrain's own height, without curricula.
    single = built.model_copy(update={"terrain": built.terrain.model_copy(update={"levels": 1})})
    cfg = compile_task(
        spec, asset_id="unitree_go2", scene=single, num_envs=8, seed=1, evaluation=True
    )
    assert cfg.curriculum == {} and cfg.scene.terrain is None
    # Without levels the terrain curriculum has nowhere to move robots.
    with pytest.raises(ValueError, match="it needs stairs, rough or hurdles terrain"):
        compile_task(spec, asset_id="unitree_go2", scene=single, num_envs=8, seed=1)
    data = spec.model_dump(mode="json")
    data["curriculum"]["push"] = {"expression": "base.height"}
    with pytest.raises(ValueError, match="use a catalog term, or success with stages"):
        TaskSpec.model_validate(data)


def test_curricula_reschedule_rewards_as_training_runs():
    walk = templates.resolve(
        {
            "extends": "walk",
            "id": "walk-later-air",
            "title": "Walk, lifting feet more later",
            "curriculum": {
                "more_air": {
                    "term": "mdp.reward_curriculum",
                    "params": {
                        "reward_name": "air_time",
                        "stages": [{"step": 0, "weight": 0.5}, {"step": 24000, "weight": 1.0}],
                    },
                }
            },
        }
    )
    cfg = compile_task(walk, asset_id="unitree_go2", scene=None, num_envs=16, seed=0)
    stages = cfg.curriculum["more_air"].params["stages"]
    assert stages[1] == {"step": 24000, "weight": 1.0}


def test_success_curricula_compile_their_stages_from_easy_to_hard():
    from workshop.training.stages import SuccessStages

    def pushing(stages, success="object.ball.pos.x > 2"):
        return templates.resolve(
            {
                "extends": "push-ball",
                "id": "push-nearer",
                "title": "Push, from nearer first",
                "curriculum": {"nearer": {"success": success, "stages": stages}},
            }
        )

    # The ball starts farther ahead, and pushing pays more, while training is easy.
    spec = pushing(
        [
            {
                "events": {"reset_ball": {"params": {"pose_range": {"x": [1.0, 1.0]}}}},
                "rewards": {"ball_forward": {"weight": 2.0}},
            },
            {"events": {"reset_ball": {"params": {"pose_range": {"x": [0.5, 0.5]}}}}},
        ]
    )
    cfg = compile_task(spec, asset_id="unitree_go2", scene=None, num_envs=16, seed=0)
    term = cfg.curriculum["nearer"]
    assert term.func is SuccessStages
    assert term.params["advance"] == 0.8 and term.params["window"] == 64
    first, second = term.params["stages"]
    assert first["events"]["reset_ball"] == {"params": {"pose_range": {"x": (1.0, 1.0)}}}
    assert first["rewards"]["ball_forward"] == {"params": {}, "weight": 2.0}
    assert set(second) == {"events"}
    # Evaluation tests the task itself.
    evaluated = compile_task(
        spec, asset_id="unitree_go2", scene=None, num_envs=8, seed=0, evaluation=True
    )
    assert not evaluated.curriculum
    for stages, message in (
        ([{"rewards": {"nope": {"weight": 1}}}], "changes reward 'nope'; the task's rewards"),
        ([{"rewards": {"ball_ahead": {"params": {"x": 1}}}}], "an expression's settings"),
        ([{"events": {"reset_ball": {"params": {"speed": 1}}}}], "has no parameter speed"),
    ):
        with pytest.raises(ValueError, match=message):
            compile_task(pushing(stages), asset_id="unitree_go2", scene=None, num_envs=16, seed=0)
    with pytest.raises(ValueError, match="reads object 'goal'"):
        compile_task(
            pushing([{"rewards": {"ball_forward": {"weight": 2.0}}}], "object.goal.pos.x > 1"),
            asset_id="unitree_go2",
            scene=None,
            num_envs=16,
            seed=0,
        )


def test_spec_digests_cover_what_a_spec_states_not_later_defaults():
    walk = templates.load("walk")
    assert TaskSpec.model_validate(walk.model_dump()).sha256 == walk.sha256
    # A job recorded before a field existed still matches its digest.
    recorded = walk.model_dump(mode="json", exclude_defaults=True)
    assert "objects" not in recorded
    assert TaskSpec.model_validate(recorded).sha256 == walk.sha256
    changed = walk.model_copy(update={"episode_seconds": 21.0})
    assert changed.sha256 != walk.sha256
