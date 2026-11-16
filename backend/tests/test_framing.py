"""Framing keeps the framed robot in sight: the camera swings off scenery that hides it."""

from types import SimpleNamespace

import mujoco
import numpy as np
from workshop.desktop.framing import clearance, forward, keep_in_sight
from workshop.desktop.render_model import compile_render_model
from workshop.robots import robot_definition
from workshop.scene import EntityDefinition, drop_scene

AT = (0.0, 0.0, 0.3)


def walled(*walls):
    """A Go2 among static walls, each (position, full size), posed as a view poses it."""
    ground = drop_scene().entities[0]
    robot = robot_definition("unitree_go2", "go2_1", AT)
    boxes = tuple(
        EntityDefinition(
            id=f"wall_{index}",
            name="Wall",
            shape="box",
            size=size,
            position=position,
            color="#888888",
        )
        for index, (position, size) in enumerate(walls)
    )
    scene = drop_scene().model_copy(update={"entities": (ground, robot, *boxes)})
    built = compile_render_model(scene)
    data = mujoco.MjData(built.model)
    for state in scene.initial_states():
        if (address := built.roots.get(state.id)) is not None:
            data.qpos[address : address + 7] = (*state.position, *state.quaternion)
    mujoco.mj_kinematics(built.model, data)
    return built.model, data, built.roots["go2_1"], robot.size


def camera(azimuth, elevation=-20.0, distance=2.0):
    return SimpleNamespace(
        lookat=np.array(AT), distance=distance, azimuth=azimuth, elevation=elevation
    )


def seen(world, view):
    way = -forward(view.azimuth, view.elevation)
    return clearance(*world, view.lookat, [way], view.distance)[0]


def eye(view):
    return view.lookat - view.distance * forward(view.azimuth, view.elevation)


def test_a_camera_behind_a_wall_swings_to_the_nearest_clear_view():
    # The wall stands between the robot and a camera looking along +X.
    world = walled(((-1.2, 0, 1.5), (0.2, 6, 3)))
    view = camera(0)
    assert seen(world, view) < 1.2
    keep_in_sight(*world, view)
    # Up over the wall's near side, or around it, nearly as far out as it was.
    assert eye(view)[0] > -1.1 + 0.15
    assert seen(world, view) == view.distance >= 0.85 * 2.0


def test_a_clear_view_is_left_alone_and_a_follow_only_moves_when_blocked():
    world = walled(((-1.2, 0, 1.5), (0.2, 6, 3)))
    clear = camera(180, -24)
    keep_in_sight(*world, clear)
    assert (clear.azimuth, clear.elevation, clear.distance) == (180, -24, 2.0)
    blocked = camera(0)
    keep_in_sight(*world, blocked, search=False)
    assert eye(blocked)[0] > -1.1 and seen(world, blocked) == blocked.distance


def test_a_camera_comes_closer_where_no_way_is_clear_at_its_distance():
    # A ring of walls 1.5 m out on every side and a roof over it.
    ring = [
        ((x, y, 1.5), (0.2 if x else 3.4, 0.2 if y else 3.4, 3))
        for x, y in ((-1.5, 0), (1.5, 0), (0, -1.5), (0, 1.5))
    ]
    world = walled(*ring, ((0, 0, 3.1), (3.4, 3.4, 0.2)))
    view = camera(0, distance=3.0)
    keep_in_sight(*world, view)
    assert view.distance < 3.0 and seen(world, view) == view.distance
    x, y, z = eye(view)
    assert max(abs(x), abs(y)) < 1.4 and z < 3.0


def test_a_camera_that_no_way_shows_the_robot_from_stays_where_it_is():
    box = [
        ((x, y, 0.5), (0.1 if x else 1.0, 0.1 if y else 1.0, 1.0))
        for x, y in ((-0.45, 0), (0.45, 0), (0, -0.45), (0, 0.45))
    ]
    world = walled(*box, ((0, 0, 1.05), (1.0, 1.0, 0.1)))
    view = camera(30)
    keep_in_sight(*world, view)
    assert (view.azimuth, view.elevation, view.distance) == (30, -20.0, 2.0)
