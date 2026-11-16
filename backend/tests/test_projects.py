import json

import pytest
from test_session import TestEngine
from workshop.contracts import RemoveRobot, SpawnRobot
from workshop.projects import create_project, open_project, save_project
from workshop.session import SimulationSession


def test_agent_template_saves_original_go2_starting_pose(tmp_path):
    from workshop.robots import robot_asset

    project = create_project(tmp_path, "Go2 check", "go2_check")
    loaded = open_project(project.file)
    scene = loaded.document.scene
    assert scene == project.document.scene and scene.next_robot == 2
    assert len(scene.entities) == 2 and scene.entities[0].shape == "plane"
    robot = scene.entities[1]
    assert robot.id == "go2_1" and robot.controller == "home_hold"
    assert robot.initial_joints == robot_asset("unitree_go2").home_joints
    assert robot.position == (0, 0, 0.55)


def test_create_save_and_reopen_scene_without_runtime_state(tmp_path):
    project = create_project(tmp_path, "Robot lab")
    session = SimulationSession(
        device="cpu", engine_factory=TestEngine, scene=project.document.scene
    )
    try:
        spawned = session.submit(SpawnRobot(asset_id="unitree_go2", scene_version=0)).result(5)
        session.submit("step").result(5)
        saved = save_project(project, session.snapshot().scene)
        assert open_project(saved.file.parent) == saved
        assert open_project(saved.file).document.scene == spawned.scene
        restored = SimulationSession(
            device="cpu", engine_factory=TestEngine, scene=saved.document.scene
        )
        try:
            assert restored.snapshot().steps == 0
            assert restored.snapshot().entities == spawned.scene.initial_states()
            removed = restored.submit(RemoveRobot(entity_id="go2_1", scene_version=1)).result(5)
            save_project(saved, removed.scene)
            reopened = open_project(saved.file)
            assert reopened.document.scene.next_robot == 2
        finally:
            restored.close()
    finally:
        session.close()


def test_create_never_replaces_existing_project_and_rejects_path_names(tmp_path):
    project = create_project(tmp_path, "Robot lab", "empty")
    before = project.file.read_bytes()
    assert len(project.document.scene.entities) == 1
    with pytest.raises(FileExistsError):
        create_project(tmp_path, "Robot lab")
    assert project.file.read_bytes() == before
    for name in ("../escape", "", ".", ".."):
        with pytest.raises(ValueError):
            create_project(tmp_path, name)


@pytest.mark.parametrize(
    "mutation", ["version", "missing_format", "missing_schema", "duplicate", "asset", "nonfinite"]
)
def test_open_rejects_unsupported_or_invalid_scenes(tmp_path, mutation):
    project = create_project(tmp_path, "Invalid")
    payload = json.loads(project.file.read_text())
    if mutation == "version":
        payload["schema_version"] = 99
    elif mutation == "missing_format":
        del payload["format"]
    elif mutation == "missing_schema":
        del payload["schema_version"]
    elif mutation == "duplicate":
        payload["scene"]["entities"].append(payload["scene"]["entities"][0])
    elif mutation == "asset":
        payload["scene"]["entities"][1]["asset_id"] = "unknown"
    else:
        payload["scene"]["entities"][1]["position"][2] = float("nan")
    project.file.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        open_project(project.file)


def test_failed_atomic_save_preserves_the_previous_file(tmp_path, monkeypatch):
    from workshop import projects

    project = create_project(tmp_path, "Atomic")
    before = project.file.read_bytes()

    def unavailable(*args):
        raise OSError("Disk unavailable")

    monkeypatch.setattr(projects.os, "replace", unavailable)
    scene = project.document.scene.model_copy(update={"version": 1})
    with pytest.raises(OSError, match="Disk unavailable"):
        save_project(project, scene)
    assert project.file.read_bytes() == before
    assert not list(project.file.parent.glob("*.tmp"))


def test_environments_saved_with_display_files_still_load():
    from workshop.scene import EnvironmentSource

    saved = {
        "job_id": "00000000-0000-0000-0000-000000000001",
        "seed": 0,
        "split": "train",
        "description": "a yard",
        "content_sha256": "0" * 64,
        "manifest_sha256": "0" * 64,
        "spawn_points": [[0, 0, 0.55]],
        "bounds": [[-2, -2, 0], [2, 2, 3]],
    }
    glb = {"sha256": "1" * 64, "size": 10, "media_type": "model/gltf-binary"}
    side = {"sha256": "2" * 64, "size": 10, "media_type": "application/json"}
    old = EnvironmentSource.model_validate({**saved, "display": {"glb": glb, "side": side}})
    assert old == EnvironmentSource.model_validate(saved)


def test_robot_sizes_saved_under_another_mujoco_still_load():
    from pydantic import ValidationError
    from workshop.projects import ProjectDocument
    from workshop.robots import robot_definition
    from workshop.scene import drop_scene

    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (0, 0, 0.4))

    def document(size):
        entity = robot.model_copy(update={"size": size})
        scene = base.model_copy(update={"entities": (*base.entities, entity), "next_robot": 2})
        return ProjectDocument(format="workshop-project", schema_version=2, name="x", scene=scene)

    # MuJoCo 3.8 and 4.0 differ in a robot's bounds in the ninth digit.
    document(tuple(v + 1e-9 for v in robot.size))
    with pytest.raises(ValidationError, match="physical metadata"):
        document(tuple(v * 1.01 for v in robot.size))
