"""Trusted photo renderer, executed by Blender ONLY inside the external-tool sandbox.

Opens the environment's own scene when one exists (an import's packed copy or a
generated variant), adds Workshop's entities at their current poses from a GLB,
places the viewport camera and renders with Cycles. Scenes without their own
lighting get one of Blender's bundled CC0 skies and a sun matching the editor's.
"""

import json
import math
import resource
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, "/opt/workshop")
from blender_common import one_tile  # noqa: E402

request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
workspace = Path("/workspace")
environment = workspace / "source" / "environment.blend"
if request.get("environment") and environment.is_file():
    # The file's own Python (startup scripts, registered text blocks) never runs.
    bpy.ops.wm.open_mainfile(filepath=str(environment), load_ui=False, use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
cutaway = request.get("cutaway")
if cutaway is not None:
    # A dollhouse view: ceilings, roofs and anything else hanging wholly above the cut
    # are left out of the render, so the layout shows from above.
    for obj in scene.objects:
        if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT") and not obj.hide_render:
            lowest = min((obj.matrix_world @ Vector(corner)).z for corner in obj.bound_box)
            if lowest > float(cutaway):
                obj.hide_render = True
if (workspace / "entities.glb").is_file():
    bpy.ops.import_scene.gltf(filepath=str(workspace / "entities.glb"))

lit = any(o.type == "LIGHT" and not o.hide_render for o in scene.objects)
if not lit or scene.world is None:
    world = scene.world or bpy.data.worlds.new("Workshop sky")
    scene.world = world
    tree = world.node_tree
    tree.nodes.clear()
    sky = tree.nodes.new("ShaderNodeTexEnvironment")
    folder = Path(bpy.utils.system_resource("DATAFILES", path="studiolights/world"))
    sky.image = bpy.data.images.load(str(folder / f"{request['sky']}.exr"))
    background = tree.nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = 1.0
    output = tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    if not lit:
        light = bpy.data.lights.new("Workshop sun", "SUN")
        light.energy, light.angle = 3.0, math.radians(1.5)
        sun = bpy.data.objects.new("Workshop sun", light)
        scene.collection.objects.link(sun)
        sun.rotation_euler = Vector(request["sun"]).to_track_quat("-Z", "Y").to_euler()

view = request["camera"]
lens = bpy.data.cameras.new("Workshop view")
lens.sensor_fit = "VERTICAL"
lens.angle_y = math.radians(view["fovy"])
lens.clip_start, lens.clip_end = 0.01, 2000.0
camera = bpy.data.objects.new("Workshop view", lens)
scene.collection.objects.link(camera)
camera.location = view["position"]
camera.rotation_euler = (
    Vector(view["forward"]).to_track_quat("-Z", "Y").to_euler()
    if abs(view["forward"][2]) < 0.999
    else Vector(view["forward"]).to_track_quat("-Z", "X").to_euler()
)
scene.camera = camera

render = scene.render
render.engine = "CYCLES"
render.resolution_x, render.resolution_y = request["width"], request["height"]
render.resolution_percentage = 100
one_tile(scene, request["width"], request["height"])
render.film_transparent = False
render.image_settings.file_format = "PNG"
render.filepath = str(workspace / "photo.png")
cycles = scene.cycles
cycles.device = "CPU"
if request.get("gpu"):
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = kind
            preferences.get_devices()
        except TypeError:
            continue
        devices = [d for d in preferences.devices if d.type == kind]
        if devices:
            for device in preferences.devices:
                device.use = device.type == kind
            cycles.device = "GPU"
            break
cycles.samples = request["samples"]
cycles.use_adaptive_sampling = True
cycles.use_denoising = True
cycles.denoiser = "OPENIMAGEDENOISE"
scene.view_settings.view_transform = "AgX"
bpy.ops.render.render(write_still=True)
usage = resource.getrusage(resource.RUSAGE_SELF)
(workspace / "render.json").write_text(
    json.dumps(
        {
            "device": cycles.device,
            "blender": bpy.app.version_string,
            "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 2),
        }
    )
)
