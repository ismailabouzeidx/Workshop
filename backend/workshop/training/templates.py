"""Workshop's built-in task specs, in resources/training/tasks."""

from functools import lru_cache
from pathlib import Path

from .spec import TaskSpec

FOLDER = Path(__file__).resolve().parents[3] / "resources" / "training" / "tasks"


def available():
    return tuple(sorted(path.stem for path in FOLDER.glob("*.json")))


@lru_cache(maxsize=32)
def load(task_id):
    path = FOLDER / f"{task_id}.json"
    if not path.is_file():
        raise ValueError(f"No built-in task {task_id!r}; built in: {', '.join(available())}.")
    return TaskSpec.model_validate_json(path.read_text())


def for_request(request, scene):
    """The built-in spec a request's task trains on its training scene: walking over
    anything but flat ground reads the terrain ahead with a height scan."""
    uneven = scene is not None and (
        scene.terrain.kind != "flat" or scene.source_environment is not None
    )
    if request.task in ("walk", "stairs"):
        return load("walk-terrain" if uneven else "walk")
    return load(request.task)
