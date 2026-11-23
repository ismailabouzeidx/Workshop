"""The render model's own look: its sky, matte finish and sun (no OpenGL)."""

import mujoco
import numpy as np
import pytest
from workshop.desktop.render_model import compile_render_model
from workshop.robots import robot_definition
from workshop.scene import drop_scene


def editor_scene():
    base = drop_scene()
    robot = robot_definition("unitree_go2", "go2_1", (-1.25, 1.5, 0.55))
    return base.model_copy(update={"entities": (*base.entities, robot), "next_robot": 2})


def test_render_model_uses_the_studio_dome_and_matte_primitives():
    from workshop.worlds import look

    model = compile_render_model(editor_scene()).model
    sky = [i for i in range(model.ntex) if model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    # The background, then a small copy that lights the world, so that rough surfaces
    # reflect a blur of the sky rather than its clouds.
    assert [model.texture(i).name for i in sky] == ["workshop_dome", "workshop_dome_light"]
    assert model.tex_width[sky[1]] == look.LIGHT_SIDE < model.tex_width[sky[0]]
    dome = model.light("workshop_dome_light").id
    assert model.light_type[dome] == mujoco.mjtLightType.mjLIGHT_IMAGE
    assert model.light_texid[dome] == sky[1]
    assert model.light_intensity[model.light("workshop_sun").id] == look.STUDIO_SUN_LUX
    assert model.vis.headlight.active == 0  # Filament's fill is the dome, not a headlight.
    matte = model.material("workshop_matte").id
    for name in ("cube/visual", "sphere/visual"):
        geom = model.geom(name)
        assert geom.matid == matte
        # The material keeps MuJoCo's default color so each geom's own color wins.
        assert not np.allclose(model.geom_rgba[geom.id], model.mat_rgba[matte])
    ground = model.geom("ground")
    assert ground.matid == model.material("workshop_ground").id
    assert model.mat_roughness[ground.matid] > 0.9  # Rough, so it never mirrors the sky.
    names = [model.numeric(i).name for i in range(model.nnumeric)]
    assert "filament.cg.exposure" in names and "filament.fog.density" in names
    # Robot meshes keep their source materials.
    robot_mats = {
        int(model.geom_matid[i])
        for i in range(model.ngeom)
        if model.body(int(model.geom_bodyid[i])).name.startswith("go2_1/")
        and model.geom_group[i] != 3
    }
    assert robot_mats - {matte}


def test_the_scene_sun_is_placed_by_kinematics():
    model = compile_render_model(editor_scene()).model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    sun = model.light("workshop_sun").id
    assert np.linalg.norm(data.light_xdir[sun]) > 0.99  # placed, not left at the origin


@pytest.mark.parametrize("patches", [1, 4])
def test_stair_render_draws_the_ground_once_and_keeps_the_raised_treads(patches):
    from workshop.scene import TerrainDefinition
    from workshop.worlds.check import physics_spec

    scene = drop_scene().model_copy(
        update={"terrain": TerrainDefinition(kind="stairs", patches=patches)}
    )
    physical = physics_spec(scene).compile()
    drawn = compile_render_model(scene).model
    boxes = [
        i
        for i in range(physical.ngeom)
        if physical.body(int(physical.geom_bodyid[i])).name == "terrain"
        and physical.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    borders = []
    for i in boxes:
        geom = drawn.geom(physical.geom(i).name)
        if abs(physical.geom_pos[i, 2] + physical.geom_size[i, 2]) < 1e-8:
            borders.append(i)
            assert geom.group == 3
            assert physical.geom_contype[i]
        else:
            assert geom.group == 0
    assert len(borders) == 4 * patches and len(boxes) > len(borders)
    assert drawn.geom("ground").group == 0


def test_a_composed_worlds_look_brings_its_own_lights_and_air():
    from workshop.scene import Atmosphere, LightDefinition, SceneLook
    from workshop.worlds import look

    lamp = LightDefinition(
        id="lamp",
        kind="spot",
        position=(0, 0, 2.5),
        direction=(0, 0, -1),
        intensity=1000,
        cutoff=40,
    )
    sun = LightDefinition(id="sun", kind="sun", direction=(0.2, 0.1, -1), intensity=80000)
    scene = editor_scene().model_copy(
        update={"look": SceneLook(lights=(lamp, sun), atmosphere=Atmosphere(exposure=-1, fog=0.01))}
    )
    model = compile_render_model(scene).model
    names = [model.light(i).name for i in range(model.nlight)]
    assert "workshop_sun" not in names  # The world's own lights replace the studio sun.
    spot = model.light("light/lamp").id
    assert model.light_type[spot] == mujoco.mjtLightType.mjLIGHT_SPOT
    assert model.light_intensity[spot] == pytest.approx(look.candela(lamp))
    assert model.light_intensity[model.light("light/sun").id] == pytest.approx(80000 * 1.42)
    # Without a sky, a dim dome fills the shadows.
    assert "workshop_dome_light" in names
    exposure = next(
        i for i in range(model.nnumeric) if model.numeric(i).name == "filament.cg.exposure"
    )
    assert model.numeric_data[model.numeric_adr[exposure]] == -1
