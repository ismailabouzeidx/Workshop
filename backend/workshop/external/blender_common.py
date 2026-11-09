"""Helpers shared by Workshop's trusted Blender runners, ONLY inside the sandbox."""

import bpy

BAKE_SIZE = 512
# Cycles' largest tile. It caches the tiles of larger images in Blender's temp folder
# (the sandbox's scratch folder on disk, providers.SCRATCH).
MAX_TILE = 8192
# A bake larger than this is made in tiles cached on disk: as one tile, a 4096² bake holds
# its 26 floats of passes per texel (Cycles' log lists them) at full size, 1.7 GB.
BAKE_TILE = 2048


def one_tile(scene, width, height=0):
    """Render or bake the whole image as one Cycles tile, whatever tile size the scene
    was authored with."""
    scene.cycles.tile_size = min(MAX_TILE, max(int(width), int(height), 8))


def srgb(linear):
    """Blender stores scene-linear color; MuJoCo colors and hex colors are sRGB."""
    channels = []
    for value in linear[:3]:
        value = max(0.0, min(1.0, float(value)))
        channels.append(12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055)
    return channels


def hex_color(linear):
    return "#" + "".join(f"{round(value * 255):02x}" for value in srgb(linear))


def bake_swatch(material, path, size):
    """Bake a procedural Base Color over one unit square of its texture coordinates.

    Workshop makes the swatch tile seamlessly and repeats it across surfaces when
    it imports the environment.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    bpy.ops.mesh.primitive_plane_add(size=1)
    plane = bpy.context.object
    swatch = material.copy()
    plane.data.materials.append(swatch)
    image = bpy.data.images.new(path.stem, size, size, alpha=False)
    target = swatch.node_tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    swatch.node_tree.nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    plane.select_set(True)
    bpy.context.view_layer.objects.active = plane
    try:
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=0, use_clear=True)
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.objects.remove(plane, do_unlink=True)
        bpy.data.materials.remove(swatch)
        bpy.data.images.remove(image)
