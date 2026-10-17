"""Thin adapters for discoverable scene, sensor and training-setup tools."""

from ..cameras import save_capture
from ..contracts import (
    AddCamera,
    AddObject,
    CaptureCamera,
    CreateEnvironment,
    RemoveCamera,
    RemoveObject,
    SpawnRobot,
    UpdateObject,
)
from ..locations import data_root
from ..robots import robot_catalog
from ..training.models import TrainingRequest
from ..training.service import TrainingService
from .asset_tools import compact_snapshot
from .models import CaptureRequest, SelectRobotRequest

EDIT_TYPES = {
    "create_environment": CreateEnvironment,
    "add_object": AddObject,
    "update_object": UpdateObject,
    "remove_object": RemoveObject,
    "spawn_robot": SpawnRobot,
    "add_camera": AddCamera,
    "remove_camera": RemoveCamera,
}


def invoke_extension(runtime, name, arguments):
    snapshot = runtime._observe()
    if name in EDIT_TYPES:
        request = EDIT_TYPES[name].model_validate(arguments)
        if name == "remove_object" and request.entity_id == runtime.selected_id:
            raise ValueError("Select another robot or world before removing the selected robot.")
        snapshot = runtime._edit(request)
        return compact_snapshot(snapshot)
    if name == "select_robot":
        request = SelectRobotRequest.model_validate(arguments)
        runtime.environment.capabilities(request.entity_id)
        with runtime._context:
            runtime._adopt(snapshot, request.entity_id)
        return {
            "selected_entity_id": runtime.selected_id,
            "snapshot": compact_snapshot(snapshot),
        }
    if name == "capture_camera":
        request = CaptureRequest.model_validate(arguments)
        frame = runtime._submit(
            CaptureCamera(
                scene_version=snapshot.scene.version,
                camera_id=request.camera_id,
            )
        )
        root = (
            runtime.training.root.parent / "captures"
            if runtime.training
            else data_root() / "captures"
        )
        return save_capture(root, frame).model_dump(mode="json")
    if name == "validate_training":
        request = TrainingRequest.model_validate(arguments)
        scene, excluded = TrainingService.validate(request, snapshot, runtime.selected_id)
        entity = next(e for e in scene.entities if e.id == runtime.selected_id)
        return {
            "valid": True,
            "asset_id": entity.asset_id,
            "robot_start": entity.position,
            "task": request.task,
            "environment": scene.terrain.model_dump(mode="json"),
            "static_objects": [e.id for e in scene.entities if not e.mass],
            "excluded_entities": excluded,
            "algorithm": request.algorithm,
            "rollout_batch": request.rollout_batch,
            "mini_batches": request.mini_batches,
            "minibatch_size": request.rollout_batch // request.mini_batches,
            "configuration": request.model_dump(mode="json"),
        }
    if arguments:
        raise ValueError("This catalog tool takes no arguments.")
    if name == "list_cameras":
        return {"cameras": [c.model_dump(mode="json") for c in snapshot.scene.cameras]}
    if name == "list_robots":
        return {"robots": [r.model_dump(mode="json") for r in robot_catalog()]}
    if name == "list_training_tasks":
        return {
            "robots": ["unitree_go2", "unitree_go1"],
            "tasks": [
                {
                    "task": "walk",
                    "environments": ["flat", "rough"],
                    "evaluation": "velocity tracking, survival, gait and body support",
                },
                {
                    "task": "stairs",
                    "environments": ["stairs"],
                    "evaluation": "reach platform with foot support, survival and measured ascent",
                },
            ],
            "algorithms": ["ppo"],
            "verified_policy": "Go2 flat walking; other tasks require measured evaluation",
            "configuration_schema": TrainingRequest.model_json_schema(),
        }
    raise ValueError("Unknown extension tool.")
