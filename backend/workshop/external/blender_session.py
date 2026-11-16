"""Trusted live-editing runner, executed by Blender ONLY inside the external-tool sandbox.

Keeps one scene in memory for an agent's whole session. Each edit runs in one persistent
namespace, prepared exactly as generation prepares authoring code (an empty scene, `bpy`,
`seed`, and `random` seeded with it), so the edits replayed in order rebuild this scene:
the host keeps them, and a build runs them through ordinary generation.

Commands arrive as JSON files in /workspace/inbox and answers leave in /workspace/outbox.
"""

import contextlib
import io
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# The authoring helpers (workshop_blender) sit beside this runner in the sandbox, as they do
# for generation; edits import them by name.
sys.path.insert(0, "/opt/workshop")
request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
workspace = Path("/workspace")
inbox, outbox = workspace / "inbox", workspace / "outbox"
outbox.mkdir(exist_ok=True)
seed = int(request["seed"])
# As blender_export.py prepares each seed before running authoring code.
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.unit_settings.system = "METRIC"
bpy.context.scene.unit_settings.scale_length = 1
random.seed(seed)
namespace = {"bpy": bpy, "seed": seed, "random": random, "__name__": "__authoring__"}
edits = 0


def respond(name, payload):
    temporary = outbox / f"{name}.tmp"
    temporary.write_text(json.dumps(payload))
    temporary.replace(outbox / f"{name}.json")


def visible(obj):
    return not obj.hide_render


def summary():
    """What the scene holds now, cheaply: counts, triangles before modifiers, bounds."""
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    objects = [o for o in scene.objects if visible(o)]
    kinds, triangles, per_mesh = {}, 0, {}
    low, high = [math.inf] * 3, [-math.inf] * 3
    for obj in objects:
        kinds[obj.type] = kinds.get(obj.type, 0) + 1
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        if mesh.name not in per_mesh:
            totals = np.empty(len(mesh.polygons), np.int32)
            mesh.polygons.foreach_get("loop_total", totals)
            per_mesh[mesh.name] = int((totals - 2).sum())
        triangles += per_mesh[mesh.name]
        for corner in obj.bound_box:
            point = obj.matrix_world @ Vector(corner)
            low = [min(a, b) for a, b in zip(low, point)]
            high = [max(a, b) for a, b in zip(high, point)]
    models, movable = {}, {}
    for obj in scene.objects:
        if obj.get("workshop_asset") and obj.parent is None:
            models[str(obj["workshop_asset"])] = models.get(str(obj["workshop_asset"]), 0) + 1
        mass = obj.get("workshop_mass")
        if mass and len(movable) < 32:
            # Kilograms, shown as tagged; the build checks them.
            movable[obj.name] = mass if isinstance(mass, (int, float)) else str(mass)[:40]
    spawns = [
        [round(v, 3) for v in obj.location]
        for obj in sorted(scene.objects, key=lambda o: o.name)
        if obj.name.startswith("workshop_spawn")
    ]
    world = scene.world
    return {
        "objects": kinds,
        "triangles_before_modifiers": triangles,
        "bounds": [[round(v, 2) for v in low], [round(v, 2) for v in high]]
        if objects and low[0] != math.inf
        else None,
        "placed_models": models,
        "movable": movable,
        "spawn_points": spawns,
        "lights": sorted(o.data.type for o in objects if o.type == "LIGHT"),
        "sky": str(world["workshop_sky"]) if world and "workshop_sky" in world else None,
    }


def short_traceback(error):
    """The error and the frames of the edit and the helpers, not this runner's."""
    report = traceback.TracebackException.from_exception(error)
    report.stack = traceback.StackSummary.from_list(
        [frame for frame in report.stack if frame.filename != "/runner.py"]
    )
    return "".join(report.format())[-3000:]


def edit(code):
    global edits
    edits += 1
    printed = io.StringIO()
    started = time.monotonic()
    error = None
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(code, f"edit {edits}", "exec"), namespace)
    except Exception as raised:
        error = short_traceback(raised)
    return {
        "edit": edits,
        "ok": error is None,
        "output": printed.getvalue()[-6000:],
        "error": error,
        "seconds": round(time.monotonic() - started, 2),
        "scene": summary(),
    }


respond("ready", {"blender": bpy.app.version_string})
while True:
    pending = sorted(inbox.glob("*.json"))
    if not pending:
        time.sleep(0.05)
        continue
    for path in pending:
        command = json.loads(path.read_text())
        path.unlink()
        if command["kind"] == "close":
            respond(path.stem, {"closed": True})
            sys.exit(0)
        try:
            if command["kind"] == "edit":
                answer = edit(command["code"])
            else:
                answer = {"scene": summary()}
        except Exception as error:  # A summary that failed; the scene is intact.
            answer = {"failed": short_traceback(error)}
        respond(path.stem, answer)
