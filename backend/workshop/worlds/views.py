"""The agent's looks at a scene: Filament frames from the same render model and settings as
the editor's view, so what the agent judges is what the person sees.

Frames are drawn in a child process (`python -m workshop.worlds.views request.json`), as
training videos are, so no GL context enters the MCP server or the editor's other threads.
Views: "robot" (the selected robot's eye, looking ahead), "close" (a three-quarter view of
the robot), "corner" (a person's eye from a corner of the world), "overview" (high above the
world, ceilings cut away), "camera:<id>" (a scene camera), or any {"name", "eye", "target",
"fovy"}.
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

STANDARD = ("robot", "close", "corner", "overview")
SIZE = (1280, 720)


def bounds(scene, ignore_robots=True):
    """The extent of everything static and placed, robots and ground aside; at least 4 m
    across. Hills are ground, and what stands on them past their flat middle is backdrop:
    counted, a corner view would stand out on the hills."""
    from ..scene import expanded

    middles = flat_middles(scene)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for entity in expanded(scene.entities):
        ground = entity.shape == "plane" or (entity.mesh is not None and entity.mesh.heightfield)
        backdrop = any(
            np.linalg.norm(np.asarray(entity.position[:2], float) - center) > clear
            for center, clear in middles
        )
        if ground or backdrop or (ignore_robots and entity.shape == "robot"):
            continue
        half = np.asarray(entity.size, float) / 2
        center = np.asarray(entity.position, float)
        if entity.shape == "mesh":
            center = center + np.array([0.0, 0.0, half[2]])  # Models stand on their base.
        reach = float(np.linalg.norm(half[:2]))
        low = np.minimum(low, center - [reach, reach, half[2]])
        high = np.maximum(high, center + [reach, reach, half[2]])
    if not np.isfinite(low).all():
        low, high = np.array([-2.0, -2.0, 0.0]), np.array([2.0, 2.0, 1.0])
    middle = (low + high) / 2
    span = np.maximum(high - low, [4.0, 4.0, 1.0])
    low, high = middle - span / 2, middle + span / 2
    low[2] = max(low[2], 0.0)
    return low, high


def grounds(scene):
    """The heightfield entities, hills and imported ground, that views stand on."""
    return [e for e in scene.entities if e.mesh is not None and e.mesh.heightfield]


def flat_middles(scene):
    """Each hills entity's flat middle: (its center, the radius the hills rise from)."""
    return [
        (np.asarray(e.position[:2], float), json.loads(e.recipe)["hills"]["clear"])
        for e in grounds(scene)
        if e.recipe and '"hills"' in e.recipe
    ]


def robot_frame(snapshot, entity_id):
    """Where the robot stands and which way it faces (its base position and heading)."""
    state = next((e for e in snapshot.entities if e.id == entity_id), None)
    definition = next((e for e in snapshot.scene.entities if e.id == entity_id), None)
    if state is None or definition is None:
        return None
    w, x, y, z = state.quaternion
    heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.asarray(state.position, float), heading, np.asarray(definition.size, float)


def clear_eye(ray, target, eye, skip=0.0, margin=0.3):
    """`eye`, or the point nearest it along the line from `target` that nothing hides
    from `target`: a corner camera inside a room stands inside its walls. The first `skip`
    meters are not tested, so the robot or table at the target hides nothing."""
    if ray is None:
        return eye
    offset = eye - target
    distance = float(np.linalg.norm(offset))
    if distance <= skip + 1e-6:
        return eye
    way = offset / distance
    hit = ray(target + way * skip, way)
    if 0 <= hit < distance - skip:
        return target + way * max(skip + hit - margin, skip + 0.3 * hit)
    return eye


def focused_camera(item, built, data, aspect, ray=None):
    """Fit the visible geometry of the requested entities in a perspective frustum."""
    import mujoco
    from trimesh.bounds import corners

    requested = set(item["focus"])
    found, clouds = set(), []
    for index, owner in built.geom_entities.items():
        keys = requested.intersection((owner, owner.split("#")[0]))
        if not keys or built.model.geom_group[index] in (3, 5):
            continue
        if built.model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError("Focus on finite objects, excluding the infinite ground plane.")
        center, half = built.model.geom_aabb[index].reshape(2, 3)
        local = corners([center - half, center + half])
        clouds.append(local @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index])
        found.update(keys)
    if missing := requested - found:
        raise ValueError(f"No visible scene geometry for {', '.join(sorted(missing))}.")
    points = np.concatenate(clouds)
    target = (points.min(axis=0) + points.max(axis=0)) / 2
    el = math.radians(item["elevation"])
    offset = points - target
    half = np.ptp(points, axis=0) / 2
    half_angle = np.tan(np.radians(item["fovy"] / 2))
    best_ratio, best_eye = -1, None
    # If the requested eye is outside a wall, orbit the subject before cutting in
    # so close that its top or bottom leaves the frame.
    for turn in (0, 20, -20, 45, -45, 75, -75, 110, -110, 150, -150, 180):
        az = math.radians(item["azimuth"] + turn)
        back = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0])
        up = np.cross(back, right)
        extent = np.maximum(abs(offset @ right) / aspect, abs(offset @ up))
        distance = max(0.1, float(np.max(offset @ back + 1.14 * extent / half_angle)))
        skip = min(half / np.maximum(np.abs(back), 1e-9)) + 0.005
        eye = clear_eye(ray, target, target + back * distance, skip, margin=0.08)
        ratio = np.linalg.norm(eye - target) / distance
        if ratio > best_ratio:
            best_ratio, best_eye = ratio, eye
        if ratio >= 0.999:
            break
    return item["name"], best_eye, target, item["fovy"]


def cameras(snapshot, entity_id, names, ray=None, focus=None):
    """(name, eye, target, fovy) for each requested view; `ray(point, direction)` gives how
    far a ray travels before it hits the scene (-1 for nothing), to keep cameras in the open."""
    scene = snapshot.scene
    low, high = bounds(scene)
    middle = (low + high) / 2
    robot = robot_frame(snapshot, entity_id) if entity_id else None
    found = []
    for item in names:
        if isinstance(item, dict):
            if "focus" in item:
                found.append(focus(item))
                continue
            found.append(
                (
                    str(item.get("name", "view"))[:40],
                    np.asarray(item["eye"], float),
                    np.asarray(item["target"], float),
                    float(item.get("fovy", 55)),
                )
            )
            continue
        if item.startswith("camera:"):
            found.append((item, None, None, None))
            continue
        if item in ("robot", "close") and robot is None:
            # Without a robot these look at the world's middle instead.
            item = "corner" if item == "robot" else "overview"
        if item == "robot":
            position, heading, size = robot
            ahead = np.array([math.cos(heading), math.sin(heading), 0.0])
            eye = position + ahead * (0.55 * size[0]) + [0, 0, 0.35 * size[2]]
            target = eye + ahead * 4.0 - [0, 0, 0.5]
            found.append(("robot", eye, target, 70.0))
        elif item == "close":
            position, heading, size = robot
            reach = max(1.2, 2.2 * float(max(size)))
            target = position + [0, 0, 0.1 * size[2]]
            turn = heading + math.radians(140)
            eye = position + [reach * math.cos(turn), reach * math.sin(turn), 0.45 * reach]
            skip = 0.6 * float(max(size))
            found.append(("close", clear_eye(ray, target, eye, skip), target, 45.0))
        elif item == "corner":
            # A person's eye toward the scene's -x, -y corner, inside any walls on the way,
            # and within hills' flat middle: from their rim the edge where they meet the
            # ground fills the picture.
            from .compose import support_height

            target = np.array([*middle[:2], 0.5])
            corner = low[:2].copy()
            for center, clear in flat_middles(scene):
                offset = corner - center
                inside = max(clear - 1.5, 0.5)
                if np.linalg.norm(offset) > inside:
                    corner = center + offset * inside / np.linalg.norm(offset)
            ground = support_height(grounds(scene), *corner)
            eye = np.array([*corner, ground + min(1.6, 0.6 * high[2] + 0.4)])
            found.append(("corner", clear_eye(ray, target, eye, 1.0), target, 70.0))
        elif item == "overview":
            span = float(np.linalg.norm(high[:2] - low[:2]))
            target = np.array([*middle[:2], 0.0])
            eye = target + np.array([0.3 * span, -0.55 * span, 0.7 * span + high[2]])
            found.append(("overview", eye, target, 40.0))
        else:
            raise ValueError(
                f"Unknown view {item!r}: use robot, close, corner, overview, camera:<id>, or "
                "{name, eye, target, fovy}."
            )
    return found


def render(request: dict) -> list[str]:
    """Draw the views a request names; returns the JPEG paths written."""
    import mujoco
    from PIL import Image

    from ..assets import AssetStore
    from ..desktop.render_model import compile_render_model
    from ..filament import Frames, free_camera
    from ..scene import Snapshot
    from ..training.video import pose

    snapshot = Snapshot.model_validate(request["snapshot"])
    assets = AssetStore(Path(request["assets"])) if request.get("assets") else None
    built = compile_render_model(snapshot.scene, assets)
    model = built.model
    data = mujoco.MjData(model)
    pose(built, data, snapshot)
    width, height = request.get("size") or SIZE
    options = mujoco.MjvOption()
    options.geomgroup[3] = options.geomgroup[5] = 0
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    def ray(point, direction, cutaway=False):
        geom = np.zeros(1, np.int32)
        # Robots and decorations aside: only static and placed scenery (groups 0-2) hides.
        groups = np.array([1, not cutaway, 1, 0, 0, 0], np.uint8)
        return mujoco.mj_ray(
            model, data, np.asarray(point, float), np.asarray(direction, float), groups, 1, -1, geom
        )

    frames = Frames(model)
    written = []
    try:
        views = cameras(
            snapshot,
            request.get("robot"),
            request["views"],
            ray,
            lambda item: focused_camera(
                item,
                built,
                data,
                width / height,
                lambda point, direction: ray(point, direction, item["elevation"] >= 65),
            ),
        )
        cutaways = {
            i["name"]
            for i in request["views"]
            if isinstance(i, dict) and "focus" in i and i["elevation"] >= 65
        }
        for name, eye, target, fovy in views:
            if name.startswith("camera:"):
                camera_id = name.split(":", 1)[1]
                index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"camera/{camera_id}")
                if index < 0:
                    raise ValueError(f"There is no scene camera {camera_id!r}.")
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                camera.fixedcamid = index
                fovy = float(model.cam_fovy[index])
            else:
                camera = free_camera(eye, target)
            # From above, ceilings (geom group 1) are left out to show inside rooms.
            options.geomgroup[1] = 0 if name == "overview" or name in cutaways else 1
            # Rendered at twice the size and shrunk: Filament's edges alias otherwise.
            pixels = frames.render(
                data, camera, (2 * width, 2 * height), fovy=fovy, option=options
            ).copy()
            image = Image.fromarray(pixels).resize((width, height), Image.LANCZOS)
            path = out / f"{len(written):02d}-{name.replace(':', '-')}.jpg"
            image.save(path, quality=88)
            written.append(str(path))
    finally:
        frames.close()
    return written


def draw(snapshot, robot, views, assets_root, size=SIZE, timeout=180):
    """Draw `views` of `snapshot` in a child process; returns [(name, jpeg bytes)]."""
    from ..training.service import worker_environment

    with tempfile.TemporaryDirectory(prefix="workshop-look-") as folder:
        folder = Path(folder)
        request = {
            "snapshot": snapshot.model_dump(mode="json"),
            "robot": robot,
            "views": list(views),
            "assets": str(assets_root) if assets_root else None,
            "size": list(size),
            "out": str(folder / "frames"),
        }
        (folder / "request.json").write_text(json.dumps(request))
        result = subprocess.run(
            [sys.executable, "-m", "workshop.worlds.views", str(folder / "request.json")],
            env=worker_environment(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        written = folder / "frames" / "written.json"
        if result.returncode != 0 or not written.is_file():
            lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
            errors = [line for line in lines if "Error" in line or "error" in line]
            raise RuntimeError(
                f"Drawing the views failed: {(errors or lines or ['no output'])[-1]}"
            )
        paths = json.loads(written.read_text())
        return [(Path(p).stem.split("-", 1)[1], Path(p).read_bytes()) for p in paths]


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    written = render(request)
    # Filament logs to the standard streams, so the result goes to a file.
    (Path(request["out"]) / "written.json").write_text(json.dumps(written))


if __name__ == "__main__":
    main()
