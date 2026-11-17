"""Content-addressed render assets, project v2 and the textured compile path."""

import hashlib
import io
import json
import os

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.assets import AssetStore, MissingAsset
from workshop.desktop.render_model import compile_render_model
from workshop.meshes import triangle_mesh
from workshop.projects import create_project, open_project, save_project
from workshop.scene import (
    AssetRef,
    EntityDefinition,
    MeshAppearance,
    MeshGeometry,
    TextureRef,
    drop_scene,
)
from workshop.terrain import add_world_geometry

# A unit quad on top of a thin tile. Image quadrants: top-left red, top-right
# green, bottom-left blue, bottom-right yellow, with OBJ's v=1 at the image top.
TILE_OBJ = """v -0.5 -0.5 0.011
v 0.5 -0.5 0.011
v 0.5 0.5 0.011
v -0.5 0.5 0.011
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
"""
QUADRANTS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}


def quadrant_png(size=64):
    image = np.zeros((size, size, 3), np.uint8)
    half = size // 2
    image[:half, :half] = QUADRANTS["red"]
    image[:half, half:] = QUADRANTS["green"]
    image[half:, :half] = QUADRANTS["blue"]
    image[half:, half:] = QUADRANTS["yellow"]
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def store_bytes(store, tmp_path, data, media_type, **extra):
    digest = hashlib.sha256(data).hexdigest()
    source = tmp_path / f"source-{digest[:8]}"
    source.write_bytes(data)
    kind = TextureRef if media_type.startswith("image/") else AssetRef
    ref = kind(sha256=digest, size=len(data), media_type=media_type, **extra)
    store.ingest(source, ref)
    return ref


def textured_tile(store, tmp_path, entity_id="tile"):
    mesh = store_bytes(store, tmp_path, TILE_OBJ.encode(), "model/obj")
    texture = store_bytes(
        store,
        tmp_path,
        quadrant_png(),
        "image/png",
        width=64,
        height=64,
        source="test/quadrants",
        license="CC0-1.0",
    )
    solid = triangle_mesh(trimesh.creation.box((1, 1, 0.02)))
    return EntityDefinition(
        id=entity_id,
        name="Tile",
        shape="mesh",
        size=(1, 1, 0.02),
        position=(0, 0, 0.01),
        color="#808080",
        mesh=MeshGeometry(
            visual=solid,
            colliders=(solid,),
            surfaces=(MeshAppearance(mesh=mesh, triangles=2, texture=texture),),
        ),
    )


def tile_scene(entity):
    base = drop_scene()
    return base.model_copy(update={"entities": (base.entities[0], entity)})


def test_asset_store_ingests_once_and_rejects_altered_files(tmp_path):
    store = AssetStore(tmp_path / "assets")
    ref = store_bytes(store, tmp_path, b"v 0 0 0\n", "model/obj")
    path = store.path(ref)
    assert path.name == f"{ref.sha256}.obj" and store.read(ref) == b"v 0 0 0\n"
    assert store.ingest(tmp_path / f"source-{ref.sha256[:8]}", ref) == path  # idempotent
    wrong = tmp_path / "wrong"
    wrong.write_bytes(b"v 1 1 1\n")
    with pytest.raises(ValueError, match="does not match"):
        store.ingest(wrong, ref)
    path.write_bytes(b"v 9 9 9\n")  # Same size, different content.
    os.utime(path, ns=(1, 1))
    with pytest.raises(MissingAsset, match="hash"):
        store.read(ref)
    path.unlink()
    with pytest.raises(MissingAsset, match="missing"):
        store.read(ref)
    path.symlink_to(wrong)
    with pytest.raises(MissingAsset, match="symbolic"):
        store.read(ref)


def test_textured_appearance_compiles_and_missing_files_fall_back(tmp_path):
    store = AssetStore(tmp_path / "assets")
    scene = tile_scene(textured_tile(store, tmp_path))
    built = compile_render_model(scene, store)
    model = built.model
    assert built.missing == ()
    surface = model.geom("tile")
    assert model.mesh_texcoordnum[surface.dataid] > 0
    texture = int(model.mat_texid[int(surface.matid[0]), mujoco.mjtTextureRole.mjTEXROLE_RGB])
    assert texture >= 0 and model.tex_type[texture] == mujoco.mjtTexture.mjTEXTURE_2D
    assert (model.tex_width[texture], model.tex_height[texture]) == (64, 64)
    # The geom color stays default so both renderers use the material and texture.
    np.testing.assert_allclose(model.geom_rgba[surface.id], (0.5, 0.5, 0.5, 1))

    store.path(scene.entities[1].mesh.surfaces[0].texture).unlink()
    fallback = compile_render_model(scene, AssetStore(tmp_path / "assets"))
    assert fallback.missing == ("tile",)
    proxy = fallback.model.geom("tile")
    assert fallback.model.mesh_texcoordnum[proxy.dataid] == 0
    np.testing.assert_allclose(fallback.model.geom_rgba[proxy.id][:3], [128 / 255] * 3)


def test_shared_surfaces_compile_beside_attached_robots(tmp_path):
    from workshop.robots import robot_definition

    store = AssetStore(tmp_path / "assets")
    first = textured_tile(store, tmp_path, "tile")
    second = first.model_copy(update={"id": "tile2", "position": (2, 0, 0.01)})
    robot = robot_definition("unitree_go2", "go2_1", (-2, 0, 0.45))
    base = drop_scene()
    scene = base.model_copy(
        update={"entities": (base.entities[0], first, second, robot), "next_robot": 2}
    )
    model = compile_render_model(scene, store).model
    # Both tiles share one texture and one material, even after a robot is attached.
    assert model.geom("tile").matid == model.geom("tile2").matid
    assert sum(model.tex_type == mujoco.mjtTexture.mjTEXTURE_2D) >= 1


def test_robot_cameras_past_their_texture_budget_keep_every_shape(tmp_path, monkeypatch):
    import workshop.terrain as terrain
    from workshop.geometry import entity_spec

    store = AssetStore(tmp_path / "assets")
    tile = textured_tile(store, tmp_path)
    scene = tile_scene(tile)
    monkeypatch.setattr(terrain, "WARP_TEXELS", 0)
    spec = mujoco.MjSpec()
    # Drawn without its texture, which is reported, but on its own surface rather than
    # its proxy, so a camera's depth and segmentation match the editor's picture.
    assert add_world_geometry(spec, scene, store, renderer="warp") == ("tile",)
    model = spec.compile()
    surface = model.geom("tile")
    assert model.ntex == 0 and model.mesh_texcoordnum[surface.dataid] > 0
    np.testing.assert_allclose(model.mat_rgba[int(surface.matid[0])][:3], [128 / 255] * 3)
    # Movable models too.
    loose = entity_spec(tile.model_copy(update={"mass": 0.5}), store, textured=False).compile()
    assert loose.ntex == 0 and loose.mesh_texcoordnum[loose.geom("visual").dataid] > 0


def test_physics_only_compiles_never_load_appearance(tmp_path):
    store = AssetStore(tmp_path / "assets")
    scene = tile_scene(textured_tile(store, tmp_path))
    spec = mujoco.MjSpec()
    assert add_world_geometry(spec, scene) == ()  # Training and validation pass no store.
    model = spec.compile()
    assert model.ntex == 0 and int(model.mesh_texcoordnum.sum()) == 0
    collider = model.geom("tile_collision_1")
    assert (collider.contype, collider.conaffinity, collider.group) == (1, 1, 5)


def test_v1_projects_open_and_save_as_v2_with_texture_limits(tmp_path):
    project = create_project(tmp_path, "Upgrade")
    payload = json.loads(project.file.read_text())
    assert payload["schema_version"] == 2
    payload["schema_version"] = 1
    project.file.write_text(json.dumps(payload))
    opened = open_project(project.file)
    assert opened.document.schema_version == 1
    store = opened.assets()
    tiles = [textured_tile(store, tmp_path, f"tile{i}") for i in range(2)]
    scene = opened.document.scene.model_copy(
        update={"entities": (*opened.document.scene.entities, *tiles)}
    )
    saved = save_project(opened, scene)
    assert json.loads(saved.file.read_text())["schema_version"] == 2
    assert open_project(saved.file).document.scene.entities[-1].mesh.surfaces
    tile = textured_tile(store, tmp_path, "many")
    # Twenty-six 2048² textures (each with its own occlusion-roughness-metal image counting
    # too) exceed the 96 million texels the renderer keeps.
    textures = [
        tile.mesh.surfaces[0].texture.model_copy(
            update={
                "sha256": hashlib.sha256(str(index).encode()).hexdigest(),
                "width": 2048,
                "height": 2048,
            }
        )
        for index in range(26)
    ]
    surfaces = tuple(
        tile.mesh.surfaces[0].model_copy(update={"texture": a, "orm": b})
        for a, b in zip(textures[::2], textures[1::2], strict=True)
    )
    heavy = tile.model_copy(update={"mesh": tile.mesh.model_copy(update={"surfaces": surfaces})})
    with pytest.raises(ValueError, match="96 million texels"):
        save_project(saved, scene.model_copy(update={"entities": (scene.entities[0], heavy)}))


def quadrant_colors(image):
    """Classify the four image quadrants by their dominant color."""
    height, width = image.shape[:2]
    names = {}
    for label, rows, cols in (
        ("top-left", slice(0, height // 2), slice(0, width // 2)),
        ("top-right", slice(0, height // 2), slice(width // 2, width)),
        ("bottom-left", slice(height // 2, height), slice(0, width // 2)),
        ("bottom-right", slice(height // 2, height), slice(width // 2, width)),
    ):
        mean = image[rows, cols].reshape(-1, 3).mean(0)
        names[label] = min(
            QUADRANTS, key=lambda name: np.linalg.norm(np.array(QUADRANTS[name]) / 255 - mean / 255)
        )
    return names


EXPECTED = {
    "top-left": "red",
    "top-right": "green",
    "bottom-left": "blue",
    "bottom-right": "yellow",
}


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Requires an OpenGL (EGL) context"
)
def test_classic_renderer_maps_texture_quadrants_upright(tmp_path):
    os.environ.setdefault("MUJOCO_GL", "egl")
    store = AssetStore(tmp_path / "assets")
    scene = tile_scene(textured_tile(store, tmp_path))
    spec = mujoco.MjSpec()
    add_world_geometry(spec, scene, store)
    # Image right is world +X and image up is world +Y, looking straight down.
    spec.worldbody.add_camera(name="top", pos=[0, 0, 1.2], xyaxes=[1, 0, 0, 0, 1, 0], fovy=40)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 96, 96)
    try:
        renderer.update_scene(data, camera="top")
        image = renderer.render()
    finally:
        renderer.close()
    assert quadrant_colors(image[24:72, 24:72]) == EXPECTED


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_PHYSICS") != "1", reason="Requires CUDA physics")
def test_robot_camera_maps_texture_quadrants_upright(tmp_path):
    from workshop.contracts import CaptureCamera
    from workshop.scene import CameraDefinition
    from workshop.session import SimulationSession

    store = AssetStore(tmp_path / "assets")
    scene = tile_scene(textured_tile(store, tmp_path)).model_copy(
        update={
            "cameras": (
                CameraDefinition(
                    id="top", position=(0, 0, 1.2), quaternion=(1, 0, 0, 0), fovy=40, depth=False
                ),
            )
        }
    )
    session = SimulationSession("cuda:0", scene=scene, assets=store)
    try:
        session.submit("prepare").result(300)
        frame = session.submit(CaptureCamera(scene_version=0, camera_id="top")).result(60)
    finally:
        session.close()
    assert frame.appearance_complete
    image = np.asarray(Image.open(io.BytesIO(frame.rgb_png)).convert("RGB"))
    height, width = image.shape[:2]
    crop = image[height // 4 : 3 * height // 4, width // 2 - height // 4 : width // 2 + height // 4]
    assert quadrant_colors(crop) == EXPECTED


def test_physical_validation_ignores_appearance(tmp_path):
    from test_external import managed_asset
    from workshop.external.validation import validate_asset

    service, _, asset = managed_asset(tmp_path)
    try:
        store = AssetStore(tmp_path / "assets")
        surfaces = textured_tile(store, tmp_path).mesh.surfaces
        floor = asset.entities[0]
        textured = asset.model_copy(
            update={
                "entities": (
                    floor.model_copy(
                        update={"mesh": floor.mesh.model_copy(update={"surfaces": surfaces})}
                    ),
                )
            }
        )
        assert validate_asset(textured) == validate_asset(asset)
    finally:
        service.close()
