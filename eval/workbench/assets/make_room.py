"""Build eval/workbench/assets/workbench-room.glb with Blender (5.2.1):
blender --background --factory-startup --python eval/workbench/assets/make_room.py
A 6 x 5 m room: floor, four 2.5 m walls (a 1.2 m door gap in the -x wall) and a table."""

from pathlib import Path

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)


def box(name, size, location):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return obj


box("floor", (6.0, 5.0, 0.1), (0.0, 0.0, -0.05))
box("wall_north", (6.0, 0.15, 2.5), (0.0, 2.5, 1.25))
box("wall_south", (6.0, 0.15, 2.5), (0.0, -2.5, 1.25))
box("wall_east", (0.15, 5.0, 2.5), (3.0, 0.0, 1.25))
# The west wall leaves a 1.2 m door in its middle.
box("wall_west_a", (0.15, 1.9, 2.5), (-3.0, 1.55, 1.25))
box("wall_west_b", (0.15, 1.9, 2.5), (-3.0, -1.55, 1.25))
box("table", (1.4, 0.7, 0.75), (1.8, 1.6, 0.375))

out = Path(__file__).with_name("workbench-room.glb")
bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB")
print("wrote", out)
