"""Trusted live-editing runner, executed by Blender ONLY inside the external-tool sandbox.

Keeps one scene in memory for an agent's whole session. Each edit runs in one persistent
namespace, prepared exactly as generation prepares authoring code (an empty scene, `bpy`,
`seed`, and `random` seeded with it), so the edits replayed in order rebuild this scene:
the host keeps them, and a build runs them through ordinary generation. A look renders
quick Cycles views from any camera with a Go2 standing at the spawn for scale; whatever a
look adds or changes is removed or restored before the next edit runs.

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

sys.path.insert(0, "/opt/workshop")
from blender_common import one_tile  # noqa: E402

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
VIEWS = ("robot", "corner", "wide")
# As previews.CUTAWAY_HEIGHT: what hangs wholly above this over the floor is a roof.
CUTAWAY_HEIGHT = 2.2
# As previews.OPEN_SPAN and CORNER_REACH: big open scenes are framed around the spawn.
OPEN_SPAN, CORNER_REACH = 36.0, 12.0
PREFIX = "workshop_look_"
QUALITY = {"quick": (640, 360, 16), "fine": (960, 540, 64)}
# Spawn points are about this far above the floor; the Go2 stands with its base this high.
SPAWN_HEIGHT, ROBOT_HEIGHT = 0.55, 0.27


def respond(name, payload):
    temporary = outbox / f"{name}.tmp"
    temporary.write_text(json.dumps(payload))
    temporary.replace(outbox / f"{name}.json")


def visible(obj):
    return not obj.hide_render and not obj.name.startswith(PREFIX)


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


def robot_collection():
    """The Go2 for scale, in a collection of its own that a look links for its renders."""
    name = PREFIX + "robot"
    collection = bpy.data.collections.get(name)
    if collection is not None:
        return collection
    glb = workspace / "robot.glb"
    if not glb.is_file():
        return None
    kinds = ("objects", "meshes", "materials", "images")
    before = {kind: set(getattr(bpy.data, kind)) for kind in kinds}
    bpy.ops.import_scene.gltf(filepath=str(glb))
    collection = bpy.data.collections.new(name)
    rig = bpy.data.objects.new(PREFIX + "robot_rig", None)
    collection.objects.link(rig)
    for kind in kinds:
        for block in set(getattr(bpy.data, kind)) - before[kind]:
            # Its own names, so an edit's bpy.data.materials.new("Metal") stays "Metal".
            if not block.name.startswith(PREFIX):
                block.name = PREFIX + block.name
            if kind == "objects":
                for owner in list(block.users_collection):
                    owner.objects.unlink(block)
                collection.objects.link(block)
                if block.parent is None and block != rig:
                    block.parent = rig
    collection.use_fake_user = True
    return collection


def floor_under(x, y, default):
    """The lowest upward-facing surface under (x, y), as previews.ground_of reads sculpted
    ground: the ground beneath canopies, roofs and tables, so eyes stand on the hills."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin, down = Vector((x, y, 10_000.0)), Vector((0.0, 0.0, -1.0))
    lowest = None
    for _ in range(64):
        hit, location, normal, _, obj, _ = bpy.context.scene.ray_cast(depsgraph, origin, down)
        if not hit:
            break
        if normal.z > 0.3 and visible(obj):
            lowest = location.z
        origin = location + down * 1e-3
    return default if lowest is None else lowest


def default_cameras(info, names):
    """The photos' cameras (previews.photo_views): the robot's eye at the first spawn, a
    person's eye in the far corner, and a layout view, a cutaway from above under a roof
    or an overlook from the edge of an open scene."""
    bounds = info["bounds"] or [[-5, -5, 0], [5, 5, 3]]
    (x0, y0, z0), (x1, y1, z1) = bounds
    floor = 0.0 if z0 <= 0 <= z1 else z0

    def ground(x, y):
        return floor_under(x, y, floor)

    sx, sy, _ = (info["spawn_points"] or [[0.0, 0.0, SPAWN_HEIGHT]])[0]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(x1 - x0, y1 - y0, 2.0)
    covered = False
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and visible(obj):
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            if (
                min(c.z for c in corners) > floor + CUTAWAY_HEIGHT
                and min(c.x for c in corners) <= sx <= max(c.x for c in corners)
                and min(c.y for c in corners) <= sy <= max(c.y for c in corners)
            ):
                covered = True
                break
    corner = (x1 if sx < cx else x0, y1 if sy < cy else y0)
    diagonal = math.hypot(cx - corner[0], cy - corner[1])
    inward = max(1.2, 0.25 * diagonal) / max(diagonal, 1e-6)
    eyes = {
        "robot": (
            (sx + 0.3, sy, ground(sx + 0.3, sy) + 0.45),
            (sx + 4.0, sy, ground(sx + 4.0, sy) + 0.2),
            70.0,
            None,
        ),
        "corner": (
            (
                corner[0] + inward * (cx - corner[0]),
                corner[1] + inward * (cy - corner[1]),
                ground(corner[0] + inward * (cx - corner[0]), corner[1] + inward * (cy - corner[1]))
                + 1.6,
            ),
            (cx, cy, ground(cx, cy) + 0.7),
            80.0,
            None,
        ),
        "wide": (
            (cx - 0.7 * span, cy - 0.7 * span, floor + 0.8 * span),
            (cx, cy, floor + 0.3),
            50.0,
            floor + CUTAWAY_HEIGHT,
        )
        if covered
        else (
            (cx - 0.6 * span, cy - 0.6 * span, floor + 0.25 * span),
            (cx, cy, floor + 0.05 * span),
            50.0,
            None,
        ),
    }
    if not covered and span > OPEN_SPAN:
        eye = eyes["corner"][0]
        dx, dy = eye[0] - sx, eye[1] - sy
        scale = min(1.0, CORNER_REACH / max(math.hypot(dx, dy), 1e-6))
        ex, ey = sx + dx * scale, sy + dy * scale
        tx, ty = sx + 0.15 * dx * scale, sy + 0.15 * dy * scale
        eyes["corner"] = (
            (ex, ey, ground(ex, ey) + 1.6),
            (tx, ty, ground(tx, ty) + 0.5),
            80.0,
            None,
        )
        eyes["wide"] = (
            (sx - 0.6 * OPEN_SPAN, sy - 0.6 * OPEN_SPAN, floor + 0.25 * OPEN_SPAN),
            (sx, sy, floor + 0.05 * OPEN_SPAN),
            50.0,
            None,
        )
    return [(name, *eyes[name]) for name in names]


@contextlib.contextmanager
def restored(*pairs):
    """Put each (owner, attribute) back as it was, whatever a look set."""
    saved = [(owner, name, getattr(owner, name)) for owner, name in pairs]
    try:
        yield
    finally:
        for owner, name, value in saved:
            try:
                setattr(owner, name, value)
            except (AttributeError, TypeError, ReferenceError):
                pass


def look(command):
    scene = bpy.context.scene
    info = summary()
    cameras = default_cameras(info, command.get("views", VIEWS))
    for index, extra in enumerate(command.get("cameras", ()), 1):
        cameras.append((f"camera {index}", extra["position"], extra["look_at"], extra["fov"], None))
    width, height, samples = QUALITY[command.get("quality", "quick")]
    render, cycles = scene.render, scene.cycles
    added = []
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new(PREFIX + "sky")
        tree = world.node_tree
        tree.nodes.clear()
        sky = tree.nodes.new("ShaderNodeTexEnvironment")
        folder = Path(bpy.utils.system_resource("DATAFILES", path="studiolights/world"))
        sky.image = bpy.data.images.load(str(folder / f"{request['sky']}.exr"))
        background = tree.nodes.new("ShaderNodeBackground")
        output = tree.nodes.new("ShaderNodeOutputWorld")
        tree.links.new(sky.outputs["Color"], background.inputs["Color"])
        tree.links.new(background.outputs["Background"], output.inputs["Surface"])
        scene.world = world
        added.append(("world", world))
    if not any(o.type == "LIGHT" and visible(o) for o in scene.objects):
        light = bpy.data.lights.new(PREFIX + "sun", "SUN")
        light.energy, light.angle = 3.0, math.radians(1.5)
        sun = bpy.data.objects.new(PREFIX + "sun", light)
        scene.collection.objects.link(sun)
        sun.rotation_euler = Vector(request["sun"]).to_track_quat("-Z", "Y").to_euler()
        added.append(("light", sun))
    robot = robot_collection()
    if robot is not None:
        spawn = (info["spawn_points"] or [[0.0, 0.0, SPAWN_HEIGHT]])[0]
        rig = robot.objects[PREFIX + "robot_rig"]
        rig.location = (spawn[0], spawn[1], spawn[2] - SPAWN_HEIGHT)
        scene.collection.children.link(robot)
    shots, timings = [], []
    try:
        with restored(
            (render, "engine"),
            (render, "resolution_x"),
            (render, "resolution_y"),
            (render, "resolution_percentage"),
            (render, "film_transparent"),
            (render, "filepath"),
            (render.image_settings, "file_format"),
            (cycles, "device"),
            (cycles, "samples"),
            (cycles, "use_adaptive_sampling"),
            (cycles, "use_denoising"),
            (cycles, "denoiser"),
            (cycles, "tile_size"),
            (scene.view_settings, "view_transform"),
            (scene, "camera"),
        ):
            render.engine = "CYCLES"
            render.resolution_x, render.resolution_y = width, height
            render.resolution_percentage = 100
            one_tile(scene, width, height)
            render.film_transparent = False
            render.image_settings.file_format = "PNG"
            # Kept between looks: Cycles then updates only what an edit changed.
            render.use_persistent_data = True
            cycles.device = "CPU"
            cycles.samples = samples
            cycles.use_adaptive_sampling = True
            cycles.use_denoising = True
            cycles.denoiser = "OPENIMAGEDENOISE"
            scene.view_settings.view_transform = "AgX"
            for view, eye, target, fovy, cutaway in cameras:
                lens = bpy.data.cameras.new(PREFIX + "lens")
                lens.sensor_fit = "VERTICAL"
                lens.angle_y = math.radians(fovy)
                lens.clip_start, lens.clip_end = 0.01, 2000.0
                camera = bpy.data.objects.new(PREFIX + "camera", lens)
                scene.collection.objects.link(camera)
                forward = Vector(target) - Vector(eye)
                camera.location = eye
                camera.rotation_euler = (
                    forward.to_track_quat("-Z", "Y").to_euler()
                    if abs(forward.normalized().z) < 0.999
                    else forward.to_track_quat("-Z", "X").to_euler()
                )
                scene.camera = camera
                hidden = []
                if cutaway is not None:
                    for obj in scene.objects:
                        if obj.type == "MESH" and visible(obj):
                            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                            if min(c.z for c in corners) > cutaway:
                                obj.hide_render = True
                                hidden.append(obj)
                file = outbox / f"look-{len(shots) + 1}.png"
                render.filepath = str(file)
                started = time.monotonic()
                try:
                    bpy.ops.render.render(write_still=True)
                finally:
                    for obj in hidden:
                        obj.hide_render = False
                    bpy.data.objects.remove(camera)
                    bpy.data.cameras.remove(lens)
                timings.append(round(time.monotonic() - started, 1))
                shots.append({"view": view, "file": file.name})
    finally:
        if robot is not None and robot.name in scene.collection.children:
            scene.collection.children.unlink(robot)
        for kind, block in added:
            if kind == "world":
                scene.world = None
                bpy.data.worlds.remove(block)
            else:
                data = block.data
                bpy.data.objects.remove(block)
                bpy.data.lights.remove(data)
    return {"shots": shots, "seconds": timings, "width": width, "height": height}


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
            elif command["kind"] == "look":
                answer = look(command)
            else:
                answer = {"scene": summary()}
        except Exception as error:  # A look or summary that failed; the scene is intact.
            answer = {"failed": short_traceback(error)}
        respond(path.stem, answer)
