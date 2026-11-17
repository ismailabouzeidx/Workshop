"""Scene transactions, focused language discovery and bounded training configuration."""

import os
import threading
import time
from uuid import uuid4

import numpy as np
import pytest
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call
from test_session import TestEngine
from workshop.actions import JointTarget, MoveJoints
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import LanguageRequest
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import AddCamera, AddObject, CreateEnvironment, RemoveObject, SpawnRobot
from workshop.projects import ProjectDocument
from workshop.robots import robot_spec
from workshop.scene import CameraDefinition, TerrainDefinition
from workshop.session import SimulationSession
from workshop.training.models import TrainingJob, TrainingRequest
from workshop.training.service import TrainingService
from workshop.training.task import learning_spec, runner_cfg


def test_owned_scene_edits_and_robot_rebinding_in_language(tmp_path):
    session = SimulationSession(engine_factory=TestEngine)
    session.submit("prepare").result(5)
    first = session.snapshot()
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "robots"}),
            call("list_robots"),
            call("spawn_robot", {"asset_id": "unitree_go1", "scene_version": 0}),
            call("discover_tools", {"group": "world"}),
            call(
                "add_object",
                {
                    "scene_version": 1,
                    "id": "block",
                    "shape": "box",
                    "size": [0.4, 0.4, 0.4],
                    "position": [1, 0, 0.2],
                },
            ),
            call("create_environment", {"scene_version": 2, "terrain": {"kind": "stairs"}}),
            call("discover_tools", {"group": "training"}),
            call(
                "validate_training",
                {"task": "stairs", "iterations": 10, "num_envs": 32, "minibatch_size": 192},
            ),
            AIMessage(
                content="The stair task configuration is validated; no training was started."
            ),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(
            LanguageRequest(
                scene_id=first.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Make stairs, spawn Go1 and inspect the training settings.",
            )
        )
        wait_for(lambda: not runtime.working, timeout=30)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert record.current_identity.entity_id == "go1_1"
        assert record.current_identity.scene_version == 3 and record.current_identity.episode == 3
        assert record.request.scene_version == 0 and record.request.entity_id == "world"
        assert session.snapshot().steps == 0
        assert record.stages[-1].result["minibatch_size"] == 192
        assert tuple(record.stages[-1].result["excluded_entities"]) == ("cube", "sphere")
        assert "add_object" not in model.bindings[1]
        assert "spawn_robot" in model.bindings[1]
        assert "add_object" in model.bindings[4]
    finally:
        runtime.close()
        session.close()


def test_duplicate_object_id_is_returned_to_model_with_existing_ids():
    session = SimulationSession(engine_factory=TestEngine)
    initial = session.submit("prepare").result(5)
    box = {"scene_version": 0, "shape": "box", "size": [0.6, 0.6, 0.6], "position": [1, 0, 0.3]}
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "world"}),
            call("add_object", {**box, "id": "cube"}),
            call("add_object", {**box, "id": "cube_2"}),
            AIMessage(content="Added cube_2."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(
            LanguageRequest(
                scene_id=initial.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Add a box.",
            )
        )
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed", record.message
        assert [s.status for s in record.stages] == ["succeeded", "rejected", "succeeded"]
        assert "'cube' already exists" in record.stages[1].message
        assert "ground, cube, sphere" in record.stages[1].message
        assert session.snapshot().scene.entities[-1].id == "cube_2"
    finally:
        runtime.close()
        session.close()


def test_unchanged_terrain_is_rejected_without_a_rebuild():
    session = SimulationSession(engine_factory=TestEngine)
    try:
        initial = session.submit("prepare").result(5)
        with pytest.raises(ValueError, match="already uses this terrain"):
            session.submit(
                CreateEnvironment(scene_version=0, terrain=initial.scene.terrain)
            ).result(5)
        assert session.snapshot().scene == initial.scene
        assert session.snapshot().episode == initial.episode
    finally:
        session.close()


def test_stopping_during_accepted_scene_edit_retains_its_receipt():
    entered, release = threading.Event(), threading.Event()

    class SlowBuild(TestEngine):
        def __init__(self, definition, device, timestep):
            if definition.version == 1:
                entered.set()
                assert release.wait(10)
            super().__init__(definition, device, timestep)

    session = SimulationSession(engine_factory=SlowBuild)
    state = session.submit("prepare").result(5)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "world"}),
            call(
                "add_object",
                {
                    "scene_version": 0,
                    "id": "block",
                    "shape": "box",
                    "size": [1, 1, 1],
                    "position": [2, 0, 0.5],
                },
            ),
            AIMessage(content="Created block."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(
            LanguageRequest(
                scene_id=state.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Create a block.",
            )
        )
        assert entered.wait(10)
        runtime.cancel()
        time.sleep(0.1)  # Let the async graph cancel while the owner is still building.
        release.set()
        wait_for(lambda: not runtime.working, timeout=15)
        record = runtime.snapshot()
        assert record.status == "cancelled", record.message
        assert record.current_identity.scene_version == 1 and record.request.scene_version == 0
        stage = next(s for s in record.stages if s.title == "add_object")
        assert stage.status == "succeeded" and stage.result["scene_version"] == 1
        # A receipt, not the whole scene: the object in full, the rest in a line each.
        assert [e["id"] for e in stage.result["changed"]] == ["block"]
        assert "scene" not in stage.result and "block: box" in stage.result["objects"]
        assert session.snapshot().scene.version == 1 and session.snapshot().steps == 0
    finally:
        release.set()
        runtime.close()
        session.close()


def test_bad_world_edits_preserve_identity_and_camera_links():
    session = SimulationSession(engine_factory=TestEngine)
    try:
        state = session.submit(SpawnRobot(asset_id="unitree_go1", scene_version=0)).result(5)
        state = session.submit(
            AddCamera(
                scene_version=1,
                camera=CameraDefinition(id="front", entity_id="go1_1", body="trunk"),
            )
        ).result(5)
        for operation in (
            AddObject(
                scene_version=2, id="invalid", shape="box", size=(-1, 1, 1), position=(0, 0, 0)
            ),
            AddCamera(
                scene_version=2,
                camera=CameraDefinition(id="other", entity_id="go1_1", body="missing"),
            ),
            CreateEnvironment(scene_version=1, terrain=TerrainDefinition(kind="stairs")),
        ):
            with pytest.raises(ValueError):
                session.submit(operation).result(5)
            assert (
                session.snapshot().scene == state.scene
                and session.snapshot().episode == state.episode
            )
        # A camera inside the robot would only see the inside of its shell.
        inside = CameraDefinition(
            id="inside", entity_id="go1_1", body="trunk", position=(0.25, 0, 0)
        )
        with pytest.raises(
            ValueError, match=r"inside go1_1's trunk, whose surface spans x -0.13 to 0.30"
        ):
            session.submit(AddCamera(scene_version=2, camera=inside)).result(5)
        assert session.snapshot().scene == state.scene
        outside = inside.model_copy(update={"position": (0.32, 0, 0)})
        assert (
            session.submit(AddCamera(scene_version=2, camera=outside)).result(5).scene.cameras[-1]
            == outside
        )
        state = session.snapshot()
        removed = session.submit(RemoveObject(scene_version=3, entity_id="go1_1")).result(5)
        assert not removed.scene.cameras
        ProjectDocument.supported_scene(removed.scene)
    finally:
        session.close()


def test_the_editor_draws_scene_cameras_but_not_robot_file_cameras():
    from workshop.desktop.render_model import compile_render_model
    from workshop.robots import robot_definition
    from workshop.scene import drop_scene

    ground = drop_scene().entities[0]
    go1 = robot_definition("unitree_go1", "go1_1", (0, 0, 0.55))
    scene = drop_scene().model_copy(
        update={
            "entities": (ground, go1),
            "cameras": (
                CameraDefinition(id="front", entity_id="go1_1", body="trunk"),
                CameraDefinition(id="overhead", position=(0, 0, 3), quaternion=(1, 0, 0, 0)),
            ),
        }
    )
    model = compile_render_model(scene).model
    # go1.xml brings its own "tracking" camera; only the scene's two are drawn.
    assert sorted(model.camera(i).name for i in range(model.ncam)) == [
        "camera/front",
        "camera/overhead",
    ]
    front = model.camera("camera/front")
    assert model.body(int(front.bodyid[0])).name == "go1_1/trunk"
    assert np.allclose(front.pos, (0.3, 0, 0.1)) and front.fovy[0] == 60


def test_training_batches_and_original_go1_physics():
    request = TrainingRequest(num_envs=128, rollout_steps=24, minibatch_size=1024)
    assert request.rollout_batch == 3072 and request.mini_batches == 3
    cfg = runner_cfg(request=request)
    assert cfg["algorithm"]["num_mini_batches"] == 3
    for kwargs in (
        {"minibatch_size": 1000},
        {"algorithm": "sac"},
        {"num_envs": 33, "rollout_steps": 9},
    ):
        with pytest.raises(ValueError):
            TrainingRequest.model_validate(kwargs)
    source = robot_spec("unitree_go1").compile()
    training = learning_spec("unitree_go1").compile()
    for field in (
        "body_mass",
        "body_inertia",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "actuator_ctrlrange",
        "dof_damping",
    ):
        np.testing.assert_array_equal(getattr(source, field), getattr(training, field))


def test_terrain_first_spawns_use_distinct_approaches():
    session = SimulationSession(engine_factory=TestEngine)
    try:
        state = session.submit(
            CreateEnvironment(scene_version=0, terrain=TerrainDefinition(kind="stairs"))
        ).result(5)
        for _ in range(4):
            state = session.submit(
                SpawnRobot(asset_id="unitree_go1", scene_version=state.scene.version)
            ).result(5)
        positions = [e.position for e in state.scene.entities if e.shape == "robot"]
        assert len(set(positions)) == 4
        assert all(p[0] == -4.6 and p[2] == 0.55 for p in positions)
    finally:
        session.close()


def test_a_robot_first_spawns_in_the_middle_of_hurdle_rings():
    session = SimulationSession(engine_factory=TestEngine)
    try:
        state = session.submit(
            CreateEnvironment(scene_version=0, terrain=TerrainDefinition(kind="hurdles"))
        ).result(5)
        for _ in range(2):
            state = session.submit(
                SpawnRobot(asset_id="unitree_go2", scene_version=state.scene.version)
            ).result(5)
        positions = [e.position[:2] for e in state.scene.entities if e.shape == "robot"]
        # Not on a ring's bars: the first in the middle platform, the next outside the rings.
        assert positions[0] == (0.0, 0.0) and positions[1][0] == -4.6
    finally:
        session.close()


def test_training_scene_copies_static_geometry_and_reports_exclusions():
    session = SimulationSession(engine_factory=TestEngine)
    try:
        state = session.submit(SpawnRobot(asset_id="unitree_go1", scene_version=0)).result(5)
        state = session.submit(
            AddObject(scene_version=1, id="wall", shape="box", size=(1, 1, 1), position=(2, 0, 0.5))
        ).result(5)
        state = session.submit(
            AddCamera(
                scene_version=2,
                camera=CameraDefinition(id="front", entity_id="go1_1", body="trunk"),
            )
        ).result(5)
        with pytest.raises(ValueError, match="Stair training needs stairs"):
            TrainingService.validate(TrainingRequest(task="stairs"), state, "go1_1")
        with pytest.raises(ValueError, match="Use task='stairs'"):
            TrainingService.validate(
                TrainingRequest(environment=TerrainDefinition(kind="stairs")), state, "go1_1"
            )
        scene, excluded = TrainingService.validate(
            TrainingRequest(environment=TerrainDefinition(kind="rough")), state, "go1_1"
        )
        assert {e.id for e in scene.entities} == {"ground", "wall", "go1_1"}
        assert set(excluded) == {"cube", "sphere", "front"} and not scene.cameras
        assert next(e.position for e in scene.entities if e.id == "go1_1") == (-3.4, 0, 0.3)
        ProjectDocument.supported_scene(scene)
        from workshop.training.replay import policy_scene, policy_snapshot

        job = TrainingJob(
            entity_id="go1_1",
            asset_id="unitree_go1",
            agent_run_id=uuid4(),
            scene_id=scene.id,
            scene_version=scene.version,
            episode=state.episode,
            request=TrainingRequest(),
            training_scene=scene,
            directory="pending",
            device="cuda:0",
        )
        frame = next(s for s in scene.initial_states() if s.id == "go1_1").model_dump()
        rendered = policy_snapshot(job, policy_scene(job), {"time": 0, **frame})
        assert {e.id for e in rendered.entities} == {"ground", "wall", "go1_1"}
        assert state.scene.terrain.kind == "flat" and session.snapshot() == state
    finally:
        session.close()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Real mjlab required")
def test_go1_position_action_settles_and_reaches_through_source_actuators():
    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))
    try:
        session.submit(SpawnRobot(asset_id="unitree_go1", scene_version=0)).result(120)
        session.submit("play").result(5)
        wait_for(lambda: session.snapshot().steps >= 480, timeout=60)
        before = session.submit("pause").result(5)
        assert before.contacts >= 4 and before.entities[-1].position[2] > 0.23
        session.submit(
            MoveJoints(
                scene_id=before.scene.id,
                scene_version=before.scene.version,
                episode=before.episode,
                entity_id="go1_1",
                targets=(JointTarget(name="FR_hip_joint", position=-0.02),),
            )
        ).result(5)
        session.submit("play").result(5)
        wait_for(lambda: not session.snapshot().action.active, timeout=60)
        result = session.submit("pause").result(5)
        assert result.action.status == "succeeded", result.action.message
        measured = next(j for j in result.entities[-1].joints if j.name == "FR_hip_joint")
        assert measured.position == pytest.approx(-0.02, abs=0.03) and abs(measured.velocity) <= 0.1
        assert result.scene == before.scene and result.contacts >= 4
    finally:
        session.close()
