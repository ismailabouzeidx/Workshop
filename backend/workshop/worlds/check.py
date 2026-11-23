"""A composed world checked by physics rather than by pictures.

The scene's static parts and movable objects are compiled on the CPU (MuJoCo, the same
geometry the engine and training collide with) and stepped for a few seconds with the robots
left out. The report names what overlaps at the start, what moved or fell while settling,
static models hanging in the air or sunk into what they stand on, robots whose start is
blocked or not level, and the scene's texture and triangle budgets.
"""

import json
import math
import re

import mujoco
import numpy as np

from ..projects import MAX_SCENE_GEOMS, MAX_TEXELS, geom_count, scene_textures
from ..scene import SceneDefinition, expanded, group_of
from .compose import objects_near, quaternion_matrix, recipe_matter, support_height

# Movement while settling that counts as falling, and tilt that counts as toppled.
MOVED = 0.05
TILTED = 15.0
# Interpenetration at the start that counts as overlapping, in meters.
OVERLAP = 0.01
# Gaps under a static model that count as floating or sunk.
FLOATING = 0.03
SUNK = 0.04
# Overlapping pairs listed by name; the rest are counted.
MAX_LISTED = 12
# Open ground: the grid it is found on, the narrowest patch reported (meters across), and how
# many patches are named.
OPEN_CELL = 0.5
OPEN_ACROSS = 4.0
OPEN_LISTED = 3
# Triangles of distinct models (copies share theirs), which memory holds once, and
# triangles drawn every frame, every copy counted: past it the editor's view drops below
# about 30 frames a second (29 ms at 20 M on the RTX 3060, scripts/measure_density.py).
TRIANGLE_BUDGET = 3_000_000
DRAWN_TRIANGLES = 20_000_000


def physics_spec(scene: SceneDefinition):
    """The scene without robots as one MuJoCo model: static geometry in the world, each
    movable object a free body (prefixed with its id)."""
    from ..geometry import entity_spec
    from ..terrain import add_world_geometry

    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    without = scene.model_copy(
        update={"entities": tuple(e for e in scene.entities if e.shape != "robot")}
    )
    add_world_geometry(spec, without, None)
    for entity in without.entities:
        if entity.mass:
            frame = spec.worldbody.add_frame()
            spec.attach(entity_spec(entity), prefix=f"{entity.id}/", frame=frame)
    return spec


def owner(model, geom):
    """The scene entity a compiled geom belongs to."""
    body = model.body(int(model.geom_bodyid[geom])).name
    if "/" in body:
        return body.split("/", 1)[0]
    if body in ("world", "terrain", ""):
        name = model.geom(geom).name
        if re.fullmatch(r"terrain_\d+", name):
            return "terrain"  # Generated terrain's pieces (hurdle bars meeting at corners).
        return name.split("_collision")[0] if name else "ground"
    return body


def overlaps(model, data, grounds=(), plants=(), support_gaps=None):
    """Entities pressed into one another at the start, with the deepest overlap. MuJoCo
    computes no contacts between two static geoms, so those pairs are measured directly
    (mj_geomDistance) where their bounding boxes meet. Things set into the ground or into
    `grounds` (hills) are not overlaps: on a slope a rock or a tree sits into it; nor are
    two `plants` growing into each other."""
    found = {}
    if support_gaps is None:
        support_gaps = {}
    grounds = {"ground", *grounds}
    plants = set(plants)

    def note(a, b, depth):
        if a == b or grounds & {a, b} or depth <= OVERLAP or {a, b} <= plants:
            return
        key = tuple(sorted((a, b)))
        found[key] = max(found.get(key, 0.0), depth)

    for contact in data.contact[: data.ncon]:
        note(owner(model, contact.geom1), owner(model, contact.geom2), -float(contact.dist))
    static = [
        g
        for g in range(model.ngeom)
        if model.body_weldid[model.geom_bodyid[g]] == 0
        and (model.geom_contype[g] or model.geom_conaffinity[g])
        and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
    ]
    owners = {g: owner(model, g) for g in static}
    centers = np.array([data.geom_xpos[g] for g in static]).reshape(-1, 3)
    radii = np.array([model.geom_rbound[g] for g in static])
    for i, a in enumerate(static):
        near = np.flatnonzero(
            np.linalg.norm(centers[i + 1 :] - centers[i], axis=1)
            < radii[i + 1 :] + radii[i] + FLOATING
        )
        for j in near + i + 1:
            b = static[j]
            if owners[a] == owners[b]:
                continue
            pair = tuple(sorted((owners[a], owners[b])))
            limit = FLOATING + 0.001 if pair in support_gaps else 0.0
            distance = mujoco.mj_geomDistance(model, data, a, b, limit, None)
            if pair in support_gaps:
                support_gaps[pair] = min(distance, support_gaps[pair])
            note(owners[a], owners[b], -float(distance))
    return found


def check(scene: SceneDefinition, seconds: float = 2.0, *, environments=None) -> dict:
    problems, notes = [], []
    statics = [e for e in scene.entities if not e.mass and e.shape not in ("plane", "robot")]
    movables = [e for e in scene.entities if e.mass and e.shape != "robot"]
    robots = [e for e in scene.entities if e.shape == "robot"]
    model = physics_spec(scene).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hills = {e.id for e in scene.entities if e.mesh is not None and e.mesh.heightfield}
    objects = expanded(scene.entities)
    plants = {o.id for o in objects if recipe_matter(o.recipe) == "plant"}
    mounts = {
        e.id: support
        for e in objects
        if e.recipe and '"contact_support"' in e.recipe
        if (support := json.loads(e.recipe).get("contact_support"))
    }
    gaps = {tuple(sorted((item, support))): math.inf for item, support in mounts.items()}
    found = overlaps(model, data, hills, plants, gaps)
    source = scene.source_environment
    if found and source and environments is not None:
        try:
            authored = environments.asset(source.job_id, source.seed)
        except (OSError, ValueError):
            authored = None  # Portable projects may lack the original generation job.
        if authored and authored.source.content_sha256 == source.content_sha256:
            originals = {e.id: e for e in authored.entities if e.shape == "mesh" and not e.mass}
            untouched = {e.id for e in statics if originals.get(e.id) == e}
            internal = [pair for pair in found if untouched.issuperset(pair)]
            if internal:
                # The importer splits a single static assembly at geometry budget boundaries.
                # Upholstery, walls and trim can meet across two such partitions.
                deepest = max(found.pop(pair) for pair in internal)
                notes.append(
                    f"Contacts within the original static layout reach {100 * deepest:.0f} cm."
                )
    for (a, b), depth in sorted(found.items(), key=lambda item: -item[1])[:MAX_LISTED]:
        problems.append(f"{a} and {b} overlap by {100 * depth:.0f} cm at the start.")
    if len(found) > MAX_LISTED:
        problems.append(f"…and {len(found) - MAX_LISTED} more overlapping pairs.")
    start = {}
    for entity in movables:
        body = model.body(f"{entity.id}/body")
        start[entity.id] = (data.xpos[body.id].copy(), data.xmat[body.id].reshape(3, 3).copy())
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    settled = []
    for entity in movables:
        body = model.body(f"{entity.id}/body")
        position, rotation = data.xpos[body.id], data.xmat[body.id].reshape(3, 3)
        before, turned = start[entity.id]
        moved = float(np.linalg.norm(position - before))
        tilt = math.degrees(math.acos(np.clip((turned[:, 2] @ rotation[:, 2]), -1, 1)))
        fell = float(before[2] - position[2])
        if not np.isfinite(position).all():
            problems.append(f"{entity.id}'s physics blew up while settling (NaN).")
        elif moved > MOVED or tilt > TILTED:
            why = []
            if fell > MOVED:
                why.append(f"dropped {100 * fell:.0f} cm (it floated, or stood on something)")
            if tilt > TILTED:
                why.append(f"tipped {tilt:.0f}°")
            if not why:
                why.append("slid (a slope, or pushed out of an overlap)")
            playground = (entity.id, entity.name) in (("cube", "Drop cube"), ("sphere", "Sphere"))
            problems.append(
                f"{entity.id} moved {100 * moved:.0f} cm while settling: {', '.join(why)}."
                + (" It is the editor's playground prop: remove it." if playground else "")
            )
        settled.append({"id": entity.id, "moved_m": round(moved, 3), "tilt_deg": round(tilt, 1)})
    floating, sunk = {}, {}
    for entity in expanded(statics):
        if not entity.source or entity.mesh is None:
            continue
        if entity.source.startswith("structure:") and entity.source != "structure:fixture":
            continue
        if entity.mesh.heightfield is not None:
            continue  # Ground itself: it rises and falls, but nothing holds it up.
        if entity.id in mounts:
            support = mounts[entity.id]
            if gaps[tuple(sorted((entity.id, support)))] > 0.01:
                problems.append(f"{entity.id} has lost contact with its support {support}.")
            continue
        base = base_height(entity)
        x, y = entity.position[:2]
        under = support_height(scene.entities, x, y, below=base + 0.02, ignore=(entity.id,))
        gap = base - under
        if gap > FLOATING:
            floating.setdefault(group_of(entity.id), []).append((gap, entity))
        # A book resting on this book, or a shelf overhead, is not something it sank
        # into. Look for a solid crossing the base itself.
        top = support_height(
            scene.entities, x, y, below=base + 5, ignore=(entity.id,), crossing=base - 0.001
        )
        height = abs(quaternion_matrix(entity.quaternion)[2]) @ entity.size
        if SUNK < top - base < height:
            sunk.setdefault(group_of(entity.id), []).append((top - base, entity))
    groups = {e.id: len(e.copies) for e in scene.entities if e.copies}
    for group, found in floating.items():
        gap, entity = max(found, key=lambda item: item[0])
        if group in groups:
            problems.append(
                f"{group} ({entity.name}): {len(found)} of {groups[group]} copies float, "
                f"{entity.id} most, {100 * gap:.0f} cm above what is under it."
            )
        else:
            problems.append(
                f"{entity.id} ({entity.name}) floats {100 * gap:.0f} cm above what is under it "
                "(fine for a wall or ceiling fixture; otherwise lower it or stand it on=…)."
            )
    for group, found in sunk.items():
        depth, entity = max(found, key=lambda item: item[0])
        if group in groups:
            problems.append(
                f"{group} ({entity.name}): {len(found)} of {groups[group]} copies are sunk, "
                f"{entity.id} most, {100 * depth:.0f} cm into what is under it."
            )
        else:
            problems.append(
                f"{entity.id} ({entity.name}) is sunk {100 * depth:.0f} cm into what is under it."
            )
    for robot in robots:
        problems += spawn_problems(scene, robot)
    textures = scene_textures(scene)
    texels = sum(t.width * t.height for t in textures.values())
    # Copies share their model's surfaces (one mesh per file); every copy is drawn.
    distinct = {
        s.mesh.sha256: s.triangles for e in scene.entities if e.mesh for s in e.mesh.surfaces
    }
    triangles = sum(distinct.values())
    drawn = sum(
        s.triangles * max(len(e.copies), 1)
        for e in scene.entities
        if e.mesh
        for s in e.mesh.surfaces
    )
    shapes = geom_count(scene)
    if texels > MAX_TEXELS:
        problems.append(
            f"Textures take {texels / 1e6:.0f} M texels; the budget is {MAX_TEXELS / 1e6:.0f} M."
        )
    if triangles > TRIANGLE_BUDGET:
        problems.append(
            f"{triangles:,} triangles in distinct models; keep a world under "
            f"{TRIANGLE_BUDGET:,} (place heavy models, such as trees, with fewer triangles=; "
            "copies of one model count once)."
        )
    if drawn > DRAWN_TRIANGLES:
        notes.append(
            f"{drawn:,} triangles are drawn every frame, every copy counted; past "
            f"{DRAWN_TRIANGLES:,} the view slows (use fewer copies of the heaviest models, or "
            "fewer triangles= for them)."
        )
    patches = open_ground(scene, objects)
    if patches:
        notes.append(
            "Open ground with nothing on it: "
            + "; ".join(
                f"{2 * radius:.0f} m across at ({x:.1f}, {y:.1f})" for (x, y), radius in patches
            )
            + ". Check these against the planned aisle, approach or clearing."
        )
    if not scene.look and not any(
        s.lighting == "baked" for e in statics if e.mesh for s in e.mesh.surfaces
    ):
        notes.append("No lights or sky set: the studio look applies (add_light, set_sky).")
    return {
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "composition": seating_notes(objects),
        "catalog_choices": catalog_choices(scene.entities),
        "movable": settled,
        "budgets": {
            "textures": len(textures),
            "texels_million": round(texels / 1e6, 1),
            "texel_budget_million": round(MAX_TEXELS / 1e6, 1),
            "triangles": triangles,
            "triangle_budget": TRIANGLE_BUDGET,
            "triangles_drawn": drawn,
            "shapes": shapes,
            "shape_budget": MAX_SCENE_GEOMS,
            "entities": len(scene.entities),
            "objects": len(objects),
        },
        "open_ground": [
            {"center": [round(x, 2), round(y, 2)], "across_m": round(2 * radius, 1)}
            for (x, y), radius in patches
        ],
    }


def catalog_choices(entities):
    """Show the source mesh beside its assigned role when their names share no word.

    A ceramic vase can make a brush pot. Whether its mouth, size and styling suit that
    use is a visual question. Group repeated choices so a reviewer can inspect one.
    """

    def words(name):
        return {w.rstrip("s") for w in re.findall(r"[a-z]+", name.lower())}

    choices = {}
    for entity in entities:
        if not entity.label or not entity.recipe or '"model"' not in entity.recipe:
            continue
        if words(entity.label) & words(entity.name):
            continue
        key = (entity.name, entity.label)
        if key not in choices:
            choices[key] = {
                "catalog_model": entity.name,
                "used_as": entity.label,
                "inspect": entity.id,
                "count": 0,
            }
        choices[key]["count"] += len(entity.copies) or 1
    return sorted(choices.values(), key=lambda item: -item["count"])[:24]


def seating_notes(objects):
    """Advisory measurements for recognizable lounge seating. A seat can intentionally
    face a window or another activity, so these are review questions, not physics failures."""
    models = [e for e in objects if e.mesh and e.source and not e.source.startswith("structure:")]

    def words(e):
        return f"{e.label} {e.name} {e.source}".replace("_", " ").lower()

    tables = [e for e in models if "coffee table" in words(e)]
    if not tables:
        return []
    notes = []
    for seat in models:
        if not any(
            word in words(seat)
            for word in ("armchair", "arm chair", "lounge chair", "sofa", "accent chair")
        ):
            continue
        here = np.asarray(seat.position[:2])
        table = min(tables, key=lambda t: np.linalg.norm(t.position[:2] - here))
        delta = table.position[:2] - here
        distance = np.linalg.norm(delta)
        if not 0.01 < distance <= 2.6 or abs(table.position[2] - seat.position[2]) > 0.25:
            continue
        toward = delta / distance
        seat_axes = quaternion_matrix(seat.quaternion)[:2, :2]
        table_axes = quaternion_matrix(table.quaternion)[:2, :2]
        gap = (
            distance
            - (abs(toward @ seat_axes) @ seat.size[:2] + abs(toward @ table_axes) @ table.size[:2])
            / 2
        )
        if gap > 0.65:
            notes.append(
                f"{seat.id} is at least {gap:.2f} m from the edge of {table.id}. "
                "Check whether a seated reader can set down a cup."
            )
        if (-seat_axes[:, 1]) @ toward < 0:
            notes.append(f"{seat.id} faces away from {table.id}. Check its intended view.")
    for table in tables:
        rotation = quaternion_matrix(table.quaternion)
        for prop in models:
            if prop is table:
                continue
            local = (np.asarray(prop.position) - table.position) @ rotation
            if np.any(np.abs(local[:2]) > np.asarray(table.size[:2]) / 2):
                continue
            if abs(local[2] - table.size[2]) > 0.05:
                continue
            height = abs(quaternion_matrix(prop.quaternion)[2]) @ prop.size
            if height > 0.45:
                notes.append(
                    f"{prop.id} rises {height:.2f} m above {table.id}. "
                    "Check the sightline between seated people and the remaining work surface."
                )
    return notes[:MAX_LISTED]


def open_ground(scene, objects):
    """The largest circles of the world's open floor or ground with nothing on them,
    ((x, y), radius), at least OPEN_ACROSS meters across, largest first. The world is the
    extent views frame (inside hills' flat middle); a model covers the circle its size spans,
    a structure its shapes (a room its walls, not its floor; paths, plazas and beds are
    designed space), and a robot's start and the 2 m ahead of it are kept clear."""
    from scipy import ndimage

    from .views import bounds, flat_middles

    low, high = bounds(scene)
    shape = np.maximum(np.ceil((high[:2] - low[:2]) / OPEN_CELL).astype(int), 1)
    xs = low[0] + (np.arange(shape[0]) + 0.5) * OPEN_CELL
    ys = low[1] + (np.arange(shape[1]) + 0.5) * OPEN_CELL
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    free = np.ones(shape, bool)
    for center, clear in flat_middles(scene):
        free &= np.hypot(gx - center[0], gy - center[1]) <= clear
    for entity in objects:
        if entity.shape == "plane" or (entity.mesh is not None and entity.mesh.heightfield):
            continue
        if entity.shape == "robot":
            heading = math.atan2(
                2 * (entity.quaternion[0] * entity.quaternion[3]),
                1 - 2 * entity.quaternion[3] ** 2,
            )
            for step in np.linspace(0, 2.0, 5):
                x = entity.position[0] + step * math.cos(heading)
                y = entity.position[1] + step * math.sin(heading)
                free &= np.hypot(gx - x, gy - y) > 0.8
            continue
        if entity.source and entity.source.startswith("structure:") and entity.mesh:
            rotation = quaternion_matrix(entity.quaternion)
            for mesh in entity.mesh.colliders:
                points = np.asarray(mesh.vertices, float) @ rotation.T + entity.position
                if entity.source == "structure:room" and points[:, 2].max() < 0.1:
                    continue  # A room's floor is open floor.
                (x0, y0), (x1, y1) = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
                free &= ~((gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1))
            continue
        radius = 0.5 * math.hypot(entity.size[0], entity.size[1])
        if entity.shape == "sphere":
            radius = entity.size[0]
        free &= np.hypot(gx - entity.position[0], gy - entity.position[1]) > radius
    found = []
    for _ in range(OPEN_LISTED):
        if not free.any():
            break
        # The world's edge bounds a patch as an object does.
        padded = np.pad(free, 1, constant_values=False)
        distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * OPEN_CELL
        i, j = np.unravel_index(int(np.argmax(distance)), distance.shape)
        radius = float(distance[i, j])
        if 2 * radius < OPEN_ACROSS:
            break
        found.append(((float(xs[i]), float(ys[j])), radius))
        free &= np.hypot(gx - xs[i], gy - ys[j]) > radius
    return found


def base_height(entity):
    """The lowest point of a static mesh entity's collision shapes, in the world. An upright
    catalog model stands on its base at its position: convex parts that bulge a few
    centimeters past it do not lower it, or on a slope the ground it stands on would be
    taken for something above it."""
    rotation = quaternion_matrix(entity.quaternion)
    lowest = math.inf
    for mesh in entity.mesh.colliders or (entity.mesh.visual,):
        points = np.asarray(mesh.vertices, float) @ rotation.T + entity.position
        lowest = min(lowest, float(points[:, 2].min()))
    if abs(rotation[2, 2] - 1) < 1e-6 and entity.recipe and '"model"' in entity.recipe:
        lowest = max(lowest, float(entity.position[2]))
    return lowest


# Half the width of an arm's base, the footprint it stands on.
ARM_BASE = 0.12


def spawn_problems(scene, robot):
    """A robot's start blocked by anything static, or on ground that is not level."""
    from ..robots import robot_asset

    found = []
    x, y = robot.position[:2]
    asset = robot_asset(robot.asset_id)
    size = np.asarray(asset.size, float)
    # An arm stands on its base alone; its size spans the reach of its links.
    reach = ARM_BASE if asset.fixed else 0.5 * float(max(size[0], size[1]))
    heights = [
        support_height(scene.entities, x + dx, y + dy, below=robot.position[2])
        for dx, dy in ((reach, 0), (-reach, 0), (0, reach), (0, -reach), (0, 0))
    ]
    if max(heights) - min(heights) > 0.08:
        found.append(
            f"{robot.id} starts on uneven ground ({100 * (max(heights) - min(heights)):.0f} cm "
            "of rise under it); move it to level floor."
        )
    for entity in objects_near(scene.entities, x, y):
        if entity.mass or entity.shape in ("plane", "robot") or entity.mesh is None:
            continue
        rotation = quaternion_matrix(entity.quaternion)
        for mesh in entity.mesh.colliders:
            points = np.asarray(mesh.vertices, float) @ rotation.T + entity.position
            low, high = points.min(axis=0), points.max(axis=0)
            if (
                low[0] < x + reach
                and high[0] > x - reach
                and low[1] < y + reach
                and high[1] > y - reach
                and low[2] < robot.position[2] + 0.3
                and high[2] > max(heights) + 0.05
            ):
                found.append(f"{robot.id}'s start is blocked by {entity.id}.")
                break
    return found
