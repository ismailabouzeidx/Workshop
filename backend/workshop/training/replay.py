"""A training job's world and recorded poses as editor scenes and snapshots.

The native replay and live views and the worker's evaluation video share these, so
every one of them shows the same world: the job's training or evaluation scene with
its task's movable objects, posed from recorded frames.
"""

from ..robots import robot_definition
from ..scene import EntityDefinition, EntityState, SceneDefinition, Snapshot


def policy_scene(job=None, *, evaluation=False):
    """The world a job trained or evaluated in, with its task's movable objects."""
    scene = base_scene(job, evaluation)
    if job and job.spec and job.spec.object_names:
        from .compile import object_definitions

        placed = object_definitions(job.spec, scene).values()
        sources = set(job.spec.scene_objects.values())
        scene = scene.model_copy(
            update={"entities": (*(e for e in scene.entities if e.id not in sources), *placed)}
        )
    return scene


def base_scene(job, evaluation):
    if job and evaluation and job.evaluation_scene:
        return job.evaluation_scene
    if job and job.training_scene:
        return job.training_scene
    return SceneDefinition(
        entities=(
            EntityDefinition(
                id="ground",
                name="Ground",
                shape="plane",
                size=(60, 60, 0),
                position=(0, 0, 0),
                color="#444444",
            ),
            robot_definition("unitree_go2", "go2_1", (0, 0, 0.3)),
        )
    )


def policy_snapshot(job, scene, frame):
    entity_id = job.entity_id if job.training_scene else "go2_1"
    # Training samples and evaluation frames carry the task's movable objects.
    moved = {item["id"]: item for item in frame.get("objects", ())}
    return Snapshot(
        scene=scene,
        ready=True,
        status="paused",
        device=job.device,
        time=frame["time"],
        timestep=0.005,
        entities=(
            *(
                state.model_copy(update=moved[state.id]) if state.id in moved else state
                for state in scene.initial_states()
                if state.id != entity_id
            ),
            EntityState.model_validate(
                {
                    "id": entity_id,
                    **{key: frame[key] for key in ("position", "quaternion", "joints", "bodies")},
                }
            ),
        ),
    )
