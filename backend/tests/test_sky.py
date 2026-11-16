"""The world that lit a scene becomes the editor's skybox."""

import os

import mujoco
import numpy as np
import pytest
from PIL import Image
from workshop.desktop.render_model import apply_look, sky_horizon
from workshop.external.importer import SKY_LAYOUT, sky_texture

COLORS = {
    "U": (250, 250, 250),
    "D": (10, 10, 10),
    "L": (200, 0, 0),
    "F": (0, 200, 0),
    "R": (0, 0, 200),
    "B": (200, 200, 0),
}


def faces(folder, size=64):
    names = {}
    for letter, color in COLORS.items():
        pixels = np.zeros((size, size, 3), np.uint8)
        pixels[:] = color
        pixels[:, -4:] = (255, 0, 255)  # A marker down each face's right edge.
        Image.fromarray(pixels).save(folder / f"sky-{letter}.png")
        names[letter] = f"sky-{letter}.png"
    return {"faces": names, "size": size, "name": "forest_slope", "poly_haven": True}


def test_six_face_renders_become_a_mirrored_cube_cross(tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    ref = sky_texture(tmp_path, faces(tmp_path), blobs)
    assert (ref.width, ref.height, ref.license) == (256, 192, "CC0-1.0")
    assert ref.source == "Sky: forest_slope"
    cross = np.asarray(Image.open(blobs / f"{ref.sha256}.png").convert("RGB"))
    for index, letter in enumerate(SKY_LAYOUT):
        row, column = divmod(index, 4)
        tile = cross[row * 64 : (row + 1) * 64, column * 64 : (column + 1) * 64]
        if letter == ".":
            assert not tile.any()
            continue
        assert tuple(tile[32, 32]) == COLORS[letter]
        # Mirrored: the face's right-edge marker is on the tile's left.
        assert tuple(tile[32, 1]) == (255, 0, 255) and tuple(tile[32, 62]) == COLORS[letter]


def test_a_sky_that_is_not_what_the_runner_writes_is_left_out(tmp_path):
    sky = faces(tmp_path)
    assert sky_texture(tmp_path, {**sky, "faces": {"U": "sky-U.png"}}, tmp_path) is None
    assert sky_texture(tmp_path, {**sky, "size": 128}, tmp_path) is None
    escape = {**sky["faces"], "U": "../sky-U.png"}
    assert sky_texture(tmp_path, {**sky, "faces": escape}, tmp_path) is None
    assert sky_texture(tmp_path, None, tmp_path) is None


def test_a_blender_scenes_own_sky_lights_and_backs_the_view(tmp_path):
    from uuid import uuid4

    from workshop.assets import AssetStore
    from workshop.scene import EnvironmentSource, drop_scene

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    ref = sky_texture(tmp_path, faces(tmp_path), blobs)
    png = (blobs / f"{ref.sha256}.png").read_bytes()
    horizon = sky_horizon(png)
    # The eye-level band crosses the four side faces and their mirrored markers.
    assert 0.3 < horizon[0] < 0.6 and horizon[1] > 0.2
    source = EnvironmentSource(
        job_id=uuid4(),
        seed=1,
        split="train",
        description="Sky test",
        content_sha256="0" * 64,
        manifest_sha256="0" * 64,
        spawn_points=((0, 0, 0.5),),
        bounds=((-1, -1, 0), (1, 1, 1)),
        sky=ref,
    )
    scene = drop_scene().model_copy(update={"source_environment": source})
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 1])
    apply_look(spec, scene, AssetStore(blobs))
    model = spec.compile()
    sky = model.texture("workshop_dome")
    assert model.tex_type[sky.id] == mujoco.mjtTexture.mjTEXTURE_SKYBOX
    assert model.tex_width[sky.id] == 64  # One face; MuJoCo stacks the six.
    light = model.light("workshop_dome_light")
    assert model.light_type[light.id] == mujoco.mjtLightType.mjLIGHT_IMAGE
    assert model.light_intensity[light.id] > 0


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_BLENDER") != "1", reason="Requires installed Blender and Bubblewrap"
)
def test_real_blender_records_the_authored_world_as_the_sky(tmp_path):
    import time

    from workshop.assets import AssetStore
    from workshop.external.models import EnvironmentAsset, GenerateEnvironment
    from workshop.external.service import EnvironmentService

    code = (
        "import bpy\nfrom workshop_blender import box\n"
        "box('ground', (6, 6, 0.2), (0, 0, -0.1))\n"
        "world = bpy.data.worlds.new('dusk')\nbpy.context.scene.world = world\n"
        "nodes, links = world.node_tree.nodes, world.node_tree.links\nnodes.clear()\n"
        "background = nodes.new('ShaderNodeBackground')\n"
        "background.inputs['Color'].default_value = (0.8, 0.4, 0.2, 1)\n"
        "output = nodes.new('ShaderNodeOutputWorld')\n"
        "links.new(background.outputs['Background'], output.inputs['Surface'])\n"
    )
    service = EnvironmentService(tmp_path / "external")
    try:
        job = service.start(
            GenerateEnvironment(description="Dusk", authoring_code=code, draft=True)
        )
        while service.get(job.id).active:
            time.sleep(0.5)
        assert service.get(job.id).status == "ready", service.get(job.id).message
        folder = service.root / str(job.id)
        asset = EnvironmentAsset.model_validate_json(
            (folder / "variants" / "42" / "asset.json").read_bytes()
        )
        sky = asset.source.sky
        assert sky is not None and (sky.width, sky.height) == (2048, 1536)
        assert sky.license == "Scene's own" and sky.source == "Sky: dusk"
        horizon = sky_horizon(AssetStore(folder / "blobs").read(sky))
        assert horizon[0] > horizon[1] > horizon[2]  # The dusk color, through AgX.
    finally:
        service.close()
