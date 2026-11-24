"""Workshop's built-in task specs, in resources/training/tasks, and specs built on them.

A spec document may name a built-in spec in "extends"; the rest of the document is
then an RFC 7396 merge patch onto it: objects merge key by key, null removes an
entry, and any other value replaces. The patch rules are a dozen lines, so no
library is needed.
"""

import json
from functools import lru_cache
from pathlib import Path

from .spec import TaskSpec

FOLDER = Path(__file__).resolve().parents[3] / "resources" / "training" / "tasks"
DEPTH = 4  # Built-in specs extend at most a few levels.


def available():
    return tuple(sorted(path.stem for path in FOLDER.glob("*.json")))


def merge(base, patch):
    """`patch` applied to `base` as an RFC 7396 JSON merge patch."""
    if not isinstance(patch, dict):
        return patch
    merged = dict(base) if isinstance(base, dict) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = merge(merged.get(key), value)
    return merged


def expand(document, depth=0):
    """A spec document with its "extends" chain applied, as plain JSON."""
    if not isinstance(document, dict) or "extends" not in document:
        return document
    if depth >= DEPTH:
        raise ValueError(f"Specs may extend at most {DEPTH} levels deep.")
    name, patch = document["extends"], {k: v for k, v in document.items() if k != "extends"}
    if not isinstance(name, str) or name not in available():
        raise ValueError(f"{name!r} is not a built-in task; built in: {', '.join(available())}.")
    base = json.loads((FOLDER / f"{name}.json").read_text())
    return merge(expand(base, depth + 1), patch)


def resolve(document):
    """A validated TaskSpec from a spec document, which may extend a built-in one."""
    return TaskSpec.model_validate(expand(document))


@lru_cache(maxsize=32)
def load(task_id):
    if task_id not in available():
        raise ValueError(f"No built-in task {task_id!r}; built in: {', '.join(available())}.")
    return resolve(json.loads((FOLDER / f"{task_id}.json").read_text()))


def for_request(request, scene, asset_id=None):
    """The spec a request trains on its training scene: its custom spec, or a built-in
    one. Walking over anything but flat ground reads the terrain ahead with a scan."""
    if request.spec is not None:
        return resolve(request.spec)
    task = request.task
    if task is None:
        from . import bodies

        if asset_id is None and scene is not None:
            asset_id = next((e.asset_id for e in scene.entities if e.shape == "robot"), None)
        kinds = bodies.plan(asset_id).kinds if asset_id else ()
        if "source-actuated" in kinds:
            return load("stabilize")
        if "fixed-base" in kinds or "arm" in kinds:
            return load("joint-pose")
        if "biped" in kinds:
            return load("biped-walk")
        task = "walk"
    uneven = scene is not None and (
        scene.terrain.kind != "flat" or scene.source_environment is not None
    )
    if task == "walk":
        return load("walk-terrain" if uneven else "walk")
    return load(task)
