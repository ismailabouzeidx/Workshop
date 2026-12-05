"""Thin adapters for discoverable scene, sensor and training-setup tools."""

from pathlib import Path
from typing import get_args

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
from ..scene import group_of
from ..training import bodies, catalog, templates
from ..training.compile import compile_task
from ..training.expressions import guide
from ..training.models import TaskQuery, TermQuery, TrainingRequest
from ..training.service import TrainingService
from ..training.spec import NativeSensorType
from . import approval
from .asset_tools import compact_snapshot
from .models import AskUser, CaptureRequest, SelectRobotRequest

EDIT_TYPES = {
    "create_environment": CreateEnvironment,
    "add_object": AddObject,
    "update_object": UpdateObject,
    "remove_object": RemoveObject,
    "spawn_robot": SpawnRobot,
    "add_camera": AddCamera,
    "remove_camera": RemoveCamera,
}


def edit_receipt(before, after, request):
    """An edit's answer: the scene's version for the next edit, every object or camera it
    added or changed in full, what it removed, and every object in a line. The whole scene
    after each edit filled a model's context (64 KB in a park of 65 objects); observe and
    list_objects read it when needed."""
    scene = after.scene
    touched = getattr(request, "id", None) or getattr(request, "entity_id", None)
    entities = {e.id: e for e in before.scene.entities}
    cameras = {c.id: c for c in before.scene.cameras}
    kept = {e.id for e in scene.entities}, {c.id for c in scene.cameras}
    return {
        "scene_version": scene.version,
        "revision": after.revision,
        "status": after.status,
        "ready": after.ready,
        "episode": after.episode,
        "error": after.error,
        "changed": [
            {
                **e.model_dump(mode="json", exclude={"mesh", "copies"}),
                **({"copies": len(e.copies)} if e.copies else {}),
            }
            for e in scene.entities
            if e.id == touched or group_of(touched or "") == e.id or entities.get(e.id) != e
        ]
        + [c.model_dump(mode="json") for c in scene.cameras if cameras.get(c.id) != c],
        "removed": [i for i in entities if i not in kept[0]]
        + [i for i in cameras if i not in kept[1]],
        "objects": [
            f"{e.id}: {e.label or e.shape}" + (f" ×{len(e.copies)}" if e.copies else "")
            for e in scene.entities
        ],
        "cameras": [c.id for c in scene.cameras],
    }


def task_summary(spec, roles=None):
    """A task as an agent chooses it: what it is, where it trains, and what passing needs;
    with a robot's `roles`, bounds such as "{crouch_height}" are that robot's numbers."""
    evaluation = spec.evaluation
    requirements = [r.resolved(roles) if roles else r for r in evaluation.requirements]
    return {
        "task": spec.id,
        "title": spec.title,
        "description": spec.description,
        "robots": list(spec.robots),
        "worlds": list(spec.worlds),
        "rewards": list(spec.rewards),
        "passes_when": [requirement(r, evaluation.measures) for r in requirements],
    }


def requirement(r, measures):
    """A pass requirement in words, in its measure's unit."""
    measure = measures.get(r.measure)
    return r.words(*((measure.title, measure.unit) if measure else ("survival",)))


def filmed(runtime, snapshot, frame, artifact):
    """Redraw a capture's color with the person's renderer (Filament) from the same camera,
    so what a robot sees looks like the editor; the sensor's own frame (mujoco_warp, which
    vision training renders) is kept beside it, and its depth stays the measurement."""
    from ..worlds.tools import assets_of
    from ..worlds.views import draw

    try:
        store = assets_of(runtime)
        robot = runtime.selected_id if runtime.selected_id != "world" else None
        ((_, image),) = draw(
            snapshot, robot, [f"camera:{frame.camera_id}"], store.root, (frame.width, frame.height)
        )
    except Exception as error:  # The sensor's own frame stands.
        artifact.metadata["filament"] = f"not redrawn: {error}"
        return
    import io

    from PIL import Image

    folder = Path(artifact.rgb_path).parent
    (folder / "rgb_sensor.png").write_bytes(frame.rgb_png)
    with Image.open(io.BytesIO(image)) as picture:
        picture.convert("RGB").save(artifact.rgb_path)
    artifact.metadata["renderer"] = "filament"
    artifact.metadata["sensor_rgb_path"] = str(folder / "rgb_sensor.png")
    from ..training.files import write_json

    write_json(Path(artifact.metadata_path), artifact.model_dump(mode="json"))


def seen(artifact):
    """Which objects a capture's segmentation shows and how much of the picture each
    fills, with pixel boxes and previews beside the capture's files."""
    if not artifact.segmentation_path:
        return
    import numpy as np
    from PIL import Image, ImageDraw

    from ..training.files import write_json

    with Image.open(artifact.segmentation_path) as image:
        values = np.asarray(image)
    legend = {item["value"]: item for item in artifact.metadata.get("objects") or ()}
    counts = np.bincount(values.ravel(), minlength=len(legend) + 1)
    visible = []
    present = (v for v in legend if 0 < v < len(counts) and counts[v])
    for value in sorted(present, key=lambda v: -counts[v]):
        left, top, right, bottom = Image.fromarray(values == value).getbbox()
        obj = legend[value]
        visible.append(
            {
                "id": obj["id"],
                "label": obj["label"],
                "share": round(float(counts[value] / values.size), 4),
                "bbox": [left, top, right - left, bottom - top],
            }
        )
    artifact.metadata["visible"] = visible
    from ..cameras import instance_colors

    preview = Path(artifact.segmentation_path).with_name("segmentation_preview.png")
    instance_colors(values).save(preview)
    artifact.metadata["segmentation_preview_path"] = str(preview)
    # A mask can be inspected on its own. Overlay only its corresponding sensor RGB.
    sensor_rgb = Path(artifact.metadata.get("sensor_rgb_path") or artifact.rgb_path)
    if visible and sensor_rgb.is_file():
        with Image.open(sensor_rgb) as image:
            boxed = image.convert("RGB")
        draw = ImageDraw.Draw(boxed)
        for obj in visible:
            left, top, width, height = obj["bbox"]
            draw.rectangle(
                (left, top, left + width - 1, top + height - 1), outline="#27ddff", width=2
            )
        preview = preview.with_name("bounding_boxes.png")
        boxed.save(preview)
        artifact.metadata["bbox_preview_path"] = str(preview)
    write_json(Path(artifact.metadata_path), artifact.model_dump(mode="json"))


def invoke_extension(runtime, name, arguments):
    from .tools import DATASET_CONTRACTS

    snapshot = runtime._observe()
    for contract in DATASET_CONTRACTS:
        if name == contract.name:
            request = contract.request_model.model_validate(arguments)
            result = runtime._submit(request)
            if name == "export_dataset" and not runtime.hosted:
                # Return a usable artifact to this chat turn. External MCP clients can
                # poll the same job independently without holding the shared tool lock.
                from ..collection.models import CollectionStatus

                with runtime.waiting():
                    while result.export.status == "exporting":
                        runtime._cancel.wait(0.25)
                        result = runtime._submit(CollectionStatus())
            return result.model_dump(mode="json")
    if name == "search_robots":
        from ..robot_library import SearchRobots, search

        return search(SearchRobots.model_validate(arguments))
    if name == "download_robot":
        from ..robot_library import DownloadRobot, description, download
        from .runtime import RunCancelled

        request = DownloadRobot.model_validate(arguments)
        choices = {}
        for key in request.candidates:
            item = description(key)
            label = f"{item.maker or ''} {item.robot}".strip()
            if label in choices:
                label = key
            choices[label] = key
        answer = runtime.ask(
            AskUser(
                question="Which robot should I download? The first download caches a large "
                "Menagerie snapshot. Compatibility is checked before installation.",
                options=(*choices, "Cancel"),
            )
        )
        chosen = choices.get(answer)
        # Free text must also identify an offered robot exactly. A model's arguments
        # or a previous chat turn are never treated as the person's selection.
        if answer in request.candidates:
            chosen = answer
        if chosen is None:
            return {
                "status": "not_downloaded",
                "reason": "No offered robot was selected.",
                "answer": answer,
            }
        bundled = {"go1_mj_description": "unitree_go1", "go2_mj_description": "unitree_go2"}
        if chosen in bundled:
            return {
                "status": "already_installed",
                "asset_id": bundled[chosen],
                "scene_changed": False,
            }
        try:
            record = download(chosen, runtime._cancel)
        except InterruptedError as error:
            raise RunCancelled(str(error)) from error
        return {
            "status": "installed",
            "asset_id": record.asset_id,
            "description_id": record.description_id,
            "commit": record.commit,
            "license": record.license,
            "scene_changed": False,
            "training_supported": bodies.trainable(record.asset_id),
            "next": "Use list_robots for source limits, then spawn_robot with this asset_id "
            "if requested. No trained policy comes with it.",
        }
    from ..worlds import tools as world

    if name == "stage_interior":
        from ..worlds.interiors import StageInterior, stage_interior

        return stage_interior(runtime, StageInterior.model_validate(arguments))
    if name == "furnish":
        from ..worlds.furnishing import Furnish, furnish

        return furnish(runtime, Furnish.model_validate(arguments))
    if name in ("plan_arm_motion", "pick_place"):
        from ..actions import ArmPose, PickPlace
        from ..arm_planning import pick_place, plan_arm_motion

        if name == "plan_arm_motion":
            return plan_arm_motion(runtime, ArmPose.model_validate(arguments))
        return pick_place(runtime, PickPlace.model_validate(arguments))
    if name in world.HANDLERS:
        model, handler = world.HANDLERS[name]
        return handler(runtime, model.model_validate(arguments))
    if name in ("look", "critique"):
        request = (
            world.CritiqueRequest if name == "critique" else world.LookRequest
        ).model_validate(arguments)
        shown, frames = world.look(runtime, request)
        result = {
            "views": [view for view, _ in frames],
            "scene_version": shown.scene.version,
            "frames": frames,
        }
        if name == "critique":
            from ..worlds.check import check
            from ..worlds.critic import critique

            review = check(shown.scene, environments=runtime.environments)
            result["composition"] = review["composition"]
            result["catalog_choices"] = review["catalog_choices"]
            prompt = request.request or runtime.snapshot().request.prompt
            result.update(
                critique(
                    runtime,
                    prompt,
                    frames,
                    [*review["problems"], *review["composition"]],
                    review["catalog_choices"],
                )
            )
        return result
    if name in EDIT_TYPES:
        request = EDIT_TYPES[name].model_validate(arguments)
        if name == "remove_object" and request.entity_id == runtime.selected_id:
            raise ValueError("Select another robot or world before removing the selected robot.")
        if name == "remove_object":
            approval.removal(runtime, request.entity_id)
        return edit_receipt(snapshot, runtime._edit(request), request)
    if name == "select_robot":
        request = SelectRobotRequest.model_validate(arguments)
        runtime.environment.capabilities(request.entity_id)
        with runtime._context:
            runtime._adopt(snapshot, request.entity_id)
        return {
            "selected_entity_id": runtime.selected_id,
            "snapshot": compact_snapshot(snapshot),
        }
    if name == "walk_go2":
        from ..walking import StopWalk, WalkGo2, WalkRequest

        motion = WalkRequest.model_validate(arguments).motion
        command = WalkGo2(
            entity_id=runtime.selected_id,
            scene_id=snapshot.scene.id,
            scene_version=snapshot.scene.version,
            episode=snapshot.episode,
            motion=motion,
        )
        started = runtime._submit(command)
        runtime.keep_playing = False
        try:
            result = runtime._wait(
                lambda state: (
                    state.walk is None
                    or state.walk.id != started.walk.id
                    or state.walk.status != "walking"
                ),
                timeout=240,
            ).walk
        except Exception:
            runtime.environment.submit(StopWalk(walk_id=started.walk.id)).result(timeout=5)
            raise
        if result is None or result.id != started.walk.id:
            raise ValueError("The walk was interrupted by a change to the scene.")
        return result.model_dump(mode="json")
    if name == "capture_camera":
        request = CaptureRequest.model_validate(arguments)
        if not any(camera.id == request.camera_id for camera in snapshot.scene.cameras):
            raise ValueError(f"No scene camera named {request.camera_id!r}. Call list_cameras.")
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
        artifact = save_capture(root, frame)
        filmed(runtime, snapshot, frame, artifact)
        # Every object's pose at the captured step, so each capture is its own ground truth.
        from ..worlds.tools import objects_of

        poses = {row["id"]: row for row in objects_of(runtime._observe())}
        for item in artifact.metadata.get("objects") or ():
            row = poses.get(item["id"])
            if row:
                item.update(position=row["position"], quaternion=row["quaternion"])
        seen(artifact)
        answer = artifact.model_dump(mode="json")
        # capture.json keeps every object's legend; the answer names those in the picture.
        shown = {item["id"] for item in answer["metadata"].get("visible") or ()}
        legend = answer["metadata"].get("objects") or []
        answer["metadata"]["objects"] = [item for item in legend if item["id"] in shown]
        answer["metadata"]["objects_in_scene"] = len(legend)
        return answer
    if name == "describe_training_task":
        return templates.load(TaskQuery.model_validate(arguments).task).model_dump(mode="json")
    if name == "list_training_terms":
        request = TermQuery.model_validate(arguments)
        found = catalog.search(request.kind, request.query)
        return {
            "terms": [entry.summary() for entry in found[: request.limit]],
            "matched": len(found),
            "expressions": guide(),
        }
    if name == "preflight_training":
        request = TrainingRequest.model_validate(arguments)
        report = runtime.training.preflight(request, snapshot, runtime.selected_id)
        return report.model_dump(mode="json")
    if name == "validate_training":
        request = TrainingRequest.model_validate(arguments)
        scene, excluded = TrainingService.validate(request, snapshot, runtime.selected_id)
        variants = TrainingService.variant_scenes(
            request,
            scene,
            runtime.training.environments if runtime.training else runtime.environments,
        )
        entity = next(e for e in scene.entities if e.id == runtime.selected_id)
        spec = templates.for_request(request, scene)
        # Term names, parameters and expressions are checked without the GPU.
        compile_task(
            spec,
            asset_id=entity.asset_id,
            num_envs=request.num_envs,
            seed=request.seed,
            scene=scene,
            variants=variants,
        )
        return {
            "valid": True,
            "asset_id": entity.asset_id,
            "robot_start": entity.position,
            "task": task_summary(spec, bodies.plan(entity.asset_id).roles),
            "environment": scene.terrain.model_dump(mode="json"),
            "static_objects": [e.id for e in scene.entities if not e.mass],
            "excluded_entities": excluded,
            "scene_objects": spec.scene_objects,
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
        return {
            "robots": [
                {
                    **r.model_dump(mode="json"),
                    "training_supported": bodies.trainable(r.id),
                }
                for r in robot_catalog()
            ]
        }
    if name == "list_training_tasks":
        robots = {
            robot.id: list(bodies.plan(robot.id).kinds)
            for robot in robot_catalog()
            if bodies.trainable(robot.id)
        }
        tasks = [templates.load(task) for task in templates.available()]
        actor = next((e for e in snapshot.scene.entities if e.id == runtime.selected_id), None)
        selected = None
        if actor and actor.shape == "robot":
            kinds = robots.get(actor.asset_id, [])
            world = (
                "generated" if snapshot.scene.source_environment else snapshot.scene.terrain.kind
            )
            selected = {
                "asset_id": actor.asset_id,
                "kinds": kinds,
                "world": world,
                "tasks_here": [
                    task.id
                    for task in tasks
                    if kinds
                    and (not task.robots or set(kinds).intersection(task.robots))
                    and world in task.worlds
                ],
            }
        return {
            "selected_robot": selected,
            "robots": robots,
            "tasks": [task_summary(task) for task in tasks],
            "algorithms": ["ppo"],
            "training_sensors": {
                "lidar": {
                    "type": "lidar",
                    "mount": {"link": "{base}"},
                    "beams": 360,
                    "max_distance": 10,
                },
                "mujoco": {"type": "mujoco", "sensor_type": "gyro", "mount": {"link": "{base}"}},
                "sensor_types": get_args(NativeSensorType),
                "mount": "Use a link from list_robots.body_names, optional local position (m) "
                "and quaternion (wxyz). Native attributes can also name robot sites, joints, "
                "actuators or other MJCF targets.",
                "observations": "Add an expression to actor and critic terms using distance.<name> "
                "for LiDAR or sensor.<name> for a MuJoCo sensor.",
            },
            "custom_tasks": "Pass spec instead of task: {'extends': '<task>', ...changes} "
            "patches a built-in task as a JSON merge patch (null removes an entry). "
            "describe_training_task shows a task's exact names; list_training_terms finds "
            "mjlab terms. Rewards, observations, terminations and evaluation measures may "
            "instead be {'expression': ...}; every spec states requirements for passing. "
            "Bind a saved movable prop by ID with scene_objects: {'item': '<prop ID>'}. "
            "For a place command set scene_target: {'entity': '<static fixture ID>', "
            "'offset': [x, y, z]} in fixture-local meters.",
            "configuration_schema": TrainingRequest.model_json_schema(),
        }
    raise ValueError("Unknown extension tool.")
