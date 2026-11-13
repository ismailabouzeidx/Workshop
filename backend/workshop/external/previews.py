"""Previews of generated variants, rendered with Workshop's own MuJoCo renderer.

They show exactly what the editor will draw (same compile path, textures and look),
so a vision model judges the imported result rather than Blender's own rendering.
"""

import io
import math

PREVIEW_VIEWS = {"overview": (768, 432), "robot": (480, 360)}


def render_previews(asset, store) -> dict[str, bytes]:
    """JPEG bytes per view: a framed overview and the view from the first spawn point."""
    import mujoco
    from PIL import Image

    from ..desktop.render_model import compile_render_model
    from ..render_look import focus_shadows, scene_flags
    from ..robots import robot_definition
    from ..scene import SceneDefinition, drop_scene

    spawn = asset.source.spawn_points[0]
    (x0, y0, z0), (x1, y1, z1) = asset.source.bounds
    span = max(x1 - x0, y1 - y0, 2.0)
    floor = 0.0 if z0 <= 0 <= z1 else z0
    robot = robot_definition("unitree_go2", "go2_1", spawn)
    images = {}
    for view, (width, height) in PREVIEW_VIEWS.items():
        # The robot gives scale in the overview; the robot-eye view looks past it.
        entities = (drop_scene().entities[0], *asset.entities)
        if view == "overview":
            entities = (*entities, robot)
        scene = SceneDefinition(entities=entities, source_environment=asset.source, next_robot=2)
        built = compile_render_model(scene, store)
        model = built.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        data = mujoco.MjData(model)
        if view == "overview":
            address = built.roots[robot.id]
            data.qpos[address : address + 7] = (*robot.position, *robot.quaternion)
            for joint in robot.initial_joints:
                data.qpos[built.joints[robot.id][joint.name]] = joint.position
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)
        camera = mujoco.MjvCamera()
        if view == "overview":
            camera.lookat[:] = ((x0 + x1) / 2, (y0 + y1) / 2, floor)
            camera.distance = 1.15 * span
            camera.azimuth, camera.elevation = 135, -35
        else:
            # Free-camera forward is (cos az, sin az) horizontally: azimuth 0 looks
            # along +X, the direction a spawned robot faces and walks.
            model.vis.global_.fovy = 70
            eye = (spawn[0] + 0.3, spawn[1], max(spawn[2] - 0.1, floor + 0.25))
            camera.distance = 2.0
            camera.azimuth, camera.elevation = 0, -8
            pitch = math.radians(camera.elevation)
            camera.lookat[:] = (
                eye[0] + camera.distance * math.cos(pitch),
                eye[1],
                eye[2] + camera.distance * math.sin(pitch),
            )
        option = mujoco.MjvOption()
        option.geomgroup[3] = option.geomgroup[5] = 0
        renderer = mujoco.Renderer(model, height, width)
        try:
            renderer.update_scene(data, camera, option)
            scene_flags(renderer.scene)
            focus_shadows(
                renderer.scene,
                renderer._mjr_context,
                camera.lookat,
                camera.distance,
                built.baked,
            )
            pixels = renderer.render()
        finally:
            renderer.close()
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=88)
        images[view] = buffer.getvalue()
    return images


PHOTO_SIZE = (960, 540)
PHOTO_VIEWS = ("robot", "corner", "wide")
# Meshes whose lowest point is above this height over the floor are left out of the
# cutaway: ceilings, roofs and joists, not walls or trees.
CUTAWAY_HEIGHT = 2.2
# An open scene wider than this is framed around its first spawn, where it was built:
# the corner eye stands within CORNER_REACH of it and the overlook frames OPEN_SPAN.
OPEN_SPAN = 36.0
CORNER_REACH = 12.0
# Where the corner eye stands instead when its spot is inside a wall or cannot see the
# robot: this many directions around the robot, at these distances, farthest first.
EYE_DIRECTIONS = 24
EYE_DISTANCES = (10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0)
EYE_HEIGHT = 1.6


def open_eye(sight, preferred, target, bounds, ground, toward):
    """The `preferred` eye when it stands in open space and sees `target`. Otherwise the
    farthest open spot around the target, within `bounds`, that does: of equally far
    ones, the one facing most from `toward` (the far corner, as the preferred eye would).
    None when no spot sees the target."""
    if sight.open(preferred) and sight.sees(preferred, target):
        return preferred
    (x0, y0), (x1, y1) = bounds
    tx, ty, _ = target
    heading = math.atan2(toward[1] - ty, toward[0] - tx)
    best = None
    for k in range(EYE_DIRECTIONS):
        angle = 2 * math.pi * k / EYE_DIRECTIONS
        for distance in EYE_DISTANCES:
            x, y = tx + distance * math.cos(angle), ty + distance * math.sin(angle)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            eye = (x, y, ground(x, y) + EYE_HEIGHT)
            if sight.open(eye) and sight.sees(eye, target):
                score = distance + math.cos(angle - heading)
                if best is None or score > best[0]:
                    best = (score, eye)
                break
    return best[1] if best else None


def roofed(asset, point, floor):
    """Whether something hangs wholly above the cutaway height over `point` (x, y): a
    ceiling or roof the layout view takes off. An open scene keeps its sky instead."""
    px, py = point
    for entity in asset.entities:
        if entity.mesh is not None:
            shapes = [
                [tuple(v + p for v, p in zip(vertex, entity.position)) for vertex in c.vertices]
                for c in entity.mesh.colliders
            ]
        elif entity.shape == "box":
            half = [s / 2 for s in entity.size]
            shapes = [
                [
                    tuple(p - h for p, h in zip(entity.position, half)),
                    tuple(p + h for p, h in zip(entity.position, half)),
                ]
            ]
        else:
            continue
        for points in shapes:
            low = [min(v[i] for v in points) for i in range(3)]
            high = [max(v[i] for v in points) for i in range(3)]
            if (
                low[2] > floor + CUTAWAY_HEIGHT
                and low[0] <= px <= high[0]
                and low[1] <= py <= high[1]
            ):
                return True
    return False


def ground_of(asset, floor):
    """The height of the asset's sculpted ground at (x, y), or `floor` off it: eyes stand
    over the hills rather than inside them."""
    import numpy as np

    from ..meshes import field_heights, grid_heights

    fields = [
        (entity.position, entity.mesh.heightfield)
        for entity in asset.entities
        if entity.mesh is not None and entity.mesh.heightfield is not None
    ]

    def height(x, y):
        best = None
        for position, field in fields:
            left = position[0] + field.center[0] - field.half_size[0]
            front = position[1] + field.center[1] - field.half_size[1]
            u = (x - left) / (2 * field.half_size[0]) * (field.columns - 1)
            v = (y - front) / (2 * field.half_size[1]) * (field.rows - 1)
            if 0 <= u <= field.columns - 1 and 0 <= v <= field.rows - 1:
                z = float(grid_heights(field_heights(field), np.array(u), np.array(v)))
                z += position[2] + field.center[2]
                best = z if best is None else max(best, z)
        return floor if best is None else best

    return height


def photo_views(asset):
    """Cameras for a variant's Cycles photos: the robot's eye at the first spawn, a
    person's eye in the corner across from it, and a layout view: a cutaway from above
    with the roof removed when the spawn is under one, or an overlook from the edge of
    an open scene, which keeps the sky and the far ground in the picture instead of
    showing a patch floating in space. Returns (view, camera, cutaway height)."""
    (x0, y0, z0), (x1, y1, z1) = asset.source.bounds
    floor = 0.0 if z0 <= 0 <= z1 else z0
    ground = ground_of(asset, floor)
    sx, sy, _ = asset.source.spawn_points[0]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(x1 - x0, y1 - y0, 2.0)
    covered = roofed(asset, (sx, sy), floor)
    # The corner of the bounds farthest from the spawn, so the robot is in the picture.
    corner = (x1 if sx < cx else x0, y1 if sy < cy else y0)
    # The eye stands well inside that corner, clear of the walls the bounds include.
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
        # A far corner of a big open scene is usually bare ground: look from a person's
        # walk away from the spawn, back at it, and overlook the ground around it.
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
    # The corner eye must stand in open space and see the robot: a castle's far corner
    # lies inside its walls, and a house's can be another room. Moved, it looks at the robot.
    from .validation import Sightlines

    robot = asset.source.spawn_points[0]
    sight = Sightlines(asset.entities, asset.source)
    eye = open_eye(sight, eyes["corner"][0], robot, ((x0, y0), (x1, y1)), ground, corner)
    if eye is not None and eye != eyes["corner"][0]:
        eyes["corner"] = (eye, (sx, sy, ground(sx, sy) + 0.4), 80.0, None)
    views = []
    for view in PHOTO_VIEWS:
        eye, target, fovy, cutaway = eyes[view]
        forward = [t - e for t, e in zip(target, eye)]
        length = math.sqrt(sum(v * v for v in forward))
        camera = {
            "position": [float(v) for v in eye],
            "forward": [float(v / length) for v in forward],
            "fovy": fovy,
        }
        views.append((view, camera, cutaway))
    return views
