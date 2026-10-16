"""Shared classic-render look: sky, matte finish and focused sun shadows (no OpenGL)."""

from types import SimpleNamespace

import mujoco
import numpy as np
from workshop.desktop.render_model import compile_render_model
from workshop.render_look import SUN_DISTANCE, focus_shadows
from workshop.robots import robot_definition
from workshop.scene import drop_scene


def editor_scene():
    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (-1.25, 1.5, 0.55))
    return base.model_copy(update={"entities": (*base.entities, robot), "next_robot": 2})


def test_render_model_uses_gradient_sky_and_matte_primitives():
    model = compile_render_model(editor_scene()).model
    sky = [i for i in range(model.ntex) if model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    assert len(sky) == 1
    matte = model.material("workshop_matte").id
    for name in ("cube/visual", "sphere/visual", "ground"):
        geom = model.geom(name)
        assert geom.matid == matte
        # The material keeps MuJoCo's default color so each geom's own color wins.
        assert not np.allclose(model.geom_rgba[geom.id], model.mat_rgba[matte])
    # Robot meshes keep their source materials.
    robot_mats = {
        int(model.geom_matid[i])
        for i in range(model.ngeom)
        if model.body(int(model.geom_bodyid[i])).name.startswith("go2_1/")
        and model.geom_group[i] != 3
    }
    assert robot_mats - {matte}


def test_sun_shadows_follow_the_camera_focus_and_planes_cast_none():
    model = compile_render_model(editor_scene()).model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    sun = model.light("workshop_sun").id
    assert np.linalg.norm(data.light_xdir[sun]) > 0.99  # placed, not left at the origin
    scene = mujoco.MjvScene(model, maxgeom=1024)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (3, -2, 0.5)
    camera.distance = 6
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
    )
    context = SimpleNamespace(shadowClip=0.0)
    focus_shadows(scene, context, camera.lookat, camera.distance)
    assert context.shadowClip == 1.1 * 6
    light = next(scene.lights[i] for i in range(scene.nlight) if not scene.lights[i].headlight)
    expected = np.array(camera.lookat) - np.array(light.dir) * SUN_DISTANCE
    np.testing.assert_allclose(light.pos, expected, atol=1e-5)
    categories = {
        int(g.type): int(g.category) for g in scene.geoms[: scene.ngeom] if g.objtype == 5
    }
    assert categories[mujoco.mjtGeom.mjGEOM_PLANE] == mujoco.mjtCatBit.mjCAT_DECOR
    assert categories[mujoco.mjtGeom.mjGEOM_BOX] != mujoco.mjtCatBit.mjCAT_DECOR
    close = SimpleNamespace(shadowClip=0.0)
    focus_shadows(scene, close, camera.lookat, 0.5)
    assert close.shadowClip == 2.5  # A close camera keeps a minimum shadow area.


def test_generated_worlds_get_a_daylight_sky(tmp_path):
    from test_external import managed_asset

    service, _, asset = managed_asset(tmp_path)
    service.close()
    base = drop_scene()
    outdoor = base.model_copy(
        update={"entities": (base.entities[0], *asset.entities), "source_environment": asset.source}
    )

    def sky(scene):
        model = compile_render_model(scene).model
        index = next(
            i for i in range(model.ntex) if model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX
        )
        start, size = model.tex_adr[index], model.tex_width[index] * model.tex_height[index] * 3
        return model.tex_data[start : start + size].reshape(-1, 3).mean(axis=0)

    studio, daylight = sky(editor_scene()), sky(outdoor)
    assert daylight[2] > studio[2] + 60  # Brighter and bluer than the studio backdrop.
