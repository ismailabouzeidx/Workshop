"""Task objects with real looks: primitives that wear a model, and movable meshes."""

import os

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.assets import AssetStore
from workshop.desktop.render_model import compile_render_model
from workshop.external import polyhaven
from workshop.geometry import entity_spec
from workshop.scene import EntityDefinition, SceneDefinition, drop_scene
from workshop.training import objects, templates
from workshop.training.compile import compile_task, object_definitions
from workshop.training.spec import TaskObject, TaskSpec


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    """A textured 0.4 × 0.2 × 0.3 m crate as Poly Haven would deliver it: glTF, Y-up."""
    crate = trimesh.creation.box(extents=(0.4, 0.3, 0.2))  # glTF: y is up.
    texture = Image.new("RGB", (64, 64), (200, 150, 90))
    uv = (crate.vertices[:, [0, 2]] - crate.vertices[:, [0, 2]].min(0)) / 0.4
    crate.visual = trimesh.visual.TextureVisuals(uv=uv, image=texture)
    folder = tmp_path / "models" / "test_crate"
    folder.mkdir(parents=True)
    for name, data in trimesh.Scene(crate).export(file_type="gltf").items():
        (folder / ("test_crate_1k.gltf" if name == "model.gltf" else name)).write_bytes(data)
    # Every download leaves its manifest beside the files.
    (folder / "manifest.json").write_text(
        '{"id": "test_crate", "kind": "models", "name": "Test Crate", "license": "CC0-1.0", '
        '"source": "https://polyhaven.com/a/test_crate", "files": {}}'
    )
    monkeypatch.setattr(polyhaven, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(polyhaven, "fetch", lambda model, http=None: None)
    return tmp_path


def test_models_convert_once_to_z_up_geometry_with_textured_surfaces(model_cache):
    looks = objects.geometry("test_crate")
    assert objects.extent("test_crate") == pytest.approx((0.4, 0.2, 0.3), abs=1e-3)
    assert len(looks.surfaces) == 1 and looks.surfaces[0].texture.media_type == "image/jpeg"
    assert len(looks.colliders) == 1
    assert (objects.folder("test_crate") / "1.0000-look.json").is_file()
    fitted = objects.fitted("test_crate", "box", (0.2, 0.2, 0.2))
    vertices = np.array(fitted.visual.vertices)
    assert (vertices.max(0) - vertices.min(0)).max() == pytest.approx(0.2, abs=1e-3)


def test_a_model_is_downloaded_before_its_converted_files_go_beside_it(model_cache, monkeypatch):
    folder = model_cache / "models" / "test_crate"
    download = model_cache / "download"
    folder.rename(download)
    (download / "manifest.json").write_text("{}")

    def fetch(model, http=None):
        # As Poly Haven's fetch does: the finished download replaces the folder,
        # which fails once anything else is inside it.
        if not (folder / "manifest.json").is_file():
            os.replace(download, folder)

    monkeypatch.setattr(polyhaven, "fetch", fetch)
    assert objects.geometry("test_crate").surfaces
    assert (folder / "manifest.json").is_file() and (
        objects.folder("test_crate") / "blobs"
    ).is_dir()


def test_a_primitive_wears_its_model_only_when_drawn(model_cache, tmp_path):
    looks = objects.fitted("test_crate", "box", (0.4, 0.2, 0.3))
    crate = EntityDefinition(
        id="crate",
        name="Crate",
        shape="box",
        size=(0.4, 0.2, 0.3),
        position=(0, 0, 0.15),
        color="#aa7744",
        mass=2.0,
        mesh=looks,
    )
    # Physics: exactly the box, whatever the look.
    physics = entity_spec(crate).compile()
    assert physics.ngeom == 1 and physics.geom_type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert physics.body_mass[1] == pytest.approx(2.0)
    store = AssetStore(tmp_path / "assets")
    objects.publish("test_crate", looks, store)
    scene = SceneDefinition(entities=(drop_scene().entities[0], crate))
    drawn = compile_render_model(scene, store).model
    box = drawn.geom("crate/visual").id
    assert drawn.geom_group[box] == 3 and drawn.geom("crate/visual_look").matid >= 0


def test_movable_meshes_collide_as_their_parts_and_weigh_their_mass(model_cache):
    parts = objects.geometry("test_crate", colliding=True)
    crate = EntityDefinition(
        id="crate",
        name="Crate",
        shape="mesh",
        size=(0.4, 0.2, 0.3),
        position=(0, 0, 0.5),
        color="#aa7744",
        mass=3.0,
        mesh=parts,
    )
    spec = entity_spec(crate)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    model = spec.compile()
    data = mujoco.MjData(model)
    assert model.body_mass[1] == pytest.approx(3.0)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    # It falls and comes to rest on its 0.3 m height.
    assert data.qpos[2] == pytest.approx(0.15, abs=0.01)


def test_task_objects_name_a_shape_for_physics():
    with pytest.raises(ValueError, match="mesh object needs a model"):
        TaskObject(shape="mesh", mass=1, position=(0.5, 0, 0.1))
    with pytest.raises(ValueError, match="need a size"):
        TaskObject(shape="sphere", model="dirty_football", mass=1, position=(0.5, 0, 0.1))
    spec = templates.load("push-ball").model_dump(mode="json")
    spec["objects"]["crate"] = {
        "shape": "mesh",
        "model": "test_crate",
        "mass": 2.0,
        "position": [1.0, 0.0, 0.15],
    }
    assert TaskSpec.model_validate(spec).objects["crate"].scale == 1.0


def test_object_definitions_place_models_by_shape(model_cache):
    data = templates.load("push-ball").model_dump(mode="json")
    data["objects"] = {
        "crate": {"shape": "mesh", "model": "test_crate", "mass": 2.0, "position": [1, 0, 0.15]},
        "box": {
            "shape": "box",
            "size": [0.2, 0.2, 0.2],
            "model": "test_crate",
            "mass": 1.0,
            "position": [-1, 0, 0.1],
        },
    }
    data["observations"]["actor"]["terms"].pop("ball")
    data["observations"]["critic"]["terms"].pop("ball")
    data["observations"]["critic"]["terms"].pop("ball_velocity")
    data["rewards"] = {k: v for k, v in data["rewards"].items() if "ball" not in k}
    data["terminations"].pop("lost_ball")
    data["sensors"].pop("ball_contact")
    data["events"].pop("reset_ball")
    data["evaluation"]["events"].pop("reset_ball")
    data["evaluation"]["measures"] = {}
    data["evaluation"]["requirements"] = [{"measure": "survival", "at_least": 0.5}]
    placed = object_definitions(TaskSpec.model_validate(data), None)
    assert placed["crate"].size == pytest.approx((0.4, 0.2, 0.3), abs=1e-3)
    assert len(placed["crate"].mesh.colliders) >= 1
    assert placed["box"].shape == "box" and placed["box"].mesh.surfaces


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1" or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires CUDA physics",
)
def test_rolling_resistance_brings_a_ball_to_rest_unless_pushed():
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    speeds = {}
    for rolling in (0.0, 0.05):
        data = templates.load("push-ball").model_dump(mode="json")
        data["objects"]["ball"].update(model=None, rolling=rolling)
        spec = TaskSpec.model_validate(data)
        cfg = compile_task(spec, asset_id="unitree_go2", num_envs=1, seed=0)
        cfg.terminations = {name: t for name, t in cfg.terminations.items() if t.time_out}
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        try:
            env.reset()
            ball = env.scene["ball"]
            pose = ball.data.root_link_pose_w.clone()
            pose[:, 0] += 1.0  # Out of the standing robot's reach.
            ball.write_root_link_pose_to_sim(pose)
            # Rolling at 0.5 m/s without slipping: 5 rad/s about y for a 0.1 m radius.
            ball.write_root_link_velocity_to_sim(
                torch.tensor([[0.5, 0.0, 0.0, 0.0, 5.0, 0.0]], device="cuda:0")
            )
            hold = torch.zeros((1, env.action_manager.total_action_dim), device="cuda:0")
            for _ in range(100):  # Two seconds.
                env.step(hold)
            speeds[rolling] = ball.data.root_link_lin_vel_w[0, 0].item()
        finally:
            env.close()
    # Without resistance the ball rolls on for ever, so a robot could kick it once and
    # follow it. A solid ball at 0.05 slows at 0.05 g / 1.4 and stops within 1.5 s.
    assert speeds[0.0] == pytest.approx(0.5, abs=0.02)
    assert abs(speeds[0.05]) < 0.01
