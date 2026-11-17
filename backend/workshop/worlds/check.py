"""A composed world checked by physics rather than by pictures.

The scene's static parts and movable objects are compiled on the CPU (MuJoCo, the same
geometry the engine and training collide with) and stepped for a few seconds with the robots
left out. The report names what overlaps at the start, what moved or fell while settling,
static models hanging in the air or sunk into what they stand on, robots whose start is
blocked or not level, and the scene's texture and triangle budgets.
"""

import math
import re

import mujoco
import numpy as np

from ..projects import MAX_TEXELS, scene_textures
from ..scene import SceneDefinition
from .compose import quaternion_matrix, support_height

# Movement while settling that counts as falling, and tilt that counts as toppled.
MOVED = 0.05
TILTED = 15.0
# Interpenetration at the start that counts as overlapping, in meters.
OVERLAP = 0.01
# Gaps under a static model that count as floating or sunk.
FLOATING = 0.03
SUNK = 0.04
TRIANGLE_BUDGET = 3_000_000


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


def overlaps(model, data, grounds=()):
    """Entities pressed into one another at the start, with the deepest overlap. MuJoCo
    computes no contacts between two static geoms, so those pairs are measured directly
    (mj_geomDistance) where their bounding boxes meet. Things set into the ground or into
    `grounds` (hills) are not overlaps: on a slope a rock or a tree sits into it."""
    found = {}
    grounds = {"ground", *grounds}

    def note(a, b, depth):
        if a == b or grounds & {a, b} or depth <= OVERLAP:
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
            np.linalg.norm(centers[i + 1 :] - centers[i], axis=1) < radii[i + 1 :] + radii[i]
        )
        for j in near + i + 1:
            b = static[j]
            if owners[a] == owners[b]:
                continue
            distance = mujoco.mj_geomDistance(model, data, a, b, 0.0, None)
            note(owners[a], owners[b], -float(distance))
    return found


def check(scene: SceneDefinition, seconds: float = 2.0) -> dict:
    problems, notes = [], []
    statics = [e for e in scene.entities if not e.mass and e.shape not in ("plane", "robot")]
    movables = [e for e in scene.entities if e.mass and e.shape != "robot"]
    robots = [e for e in scene.entities if e.shape == "robot"]
    model = physics_spec(scene).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hills = {e.id for e in scene.entities if e.mesh is not None and e.mesh.heightfield}
    for (a, b), depth in sorted(overlaps(model, data, hills).items(), key=lambda item: -item[1]):
        problems.append(f"{a} and {b} overlap by {100 * depth:.0f} cm at the start.")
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
    for entity in statics:
        if not entity.source or entity.source.startswith("structure:") or entity.mesh is None:
            continue
        if entity.mesh.heightfield is not None:
            continue  # Ground itself: it rises and falls, but nothing holds it up.
        base = base_height(entity)
        x, y = entity.position[:2]
        under = support_height(scene.entities, x, y, below=base + 0.02, ignore=(entity.id,))
        gap = base - under
        if gap > FLOATING:
            problems.append(
                f"{entity.id} ({entity.name}) floats {100 * gap:.0f} cm above what is under it "
                "(fine for a wall or ceiling fixture; otherwise lower it or stand it on=…)."
            )
        top = support_height(scene.entities, x, y, below=base + 5, ignore=(entity.id,))
        if top - base > SUNK and top - base < entity.size[2]:
            problems.append(
                f"{entity.id} ({entity.name}) is sunk {100 * (top - base):.0f} cm into what "
                "is under it."
            )
    for robot in robots:
        problems += spawn_problems(scene, robot)
    textures = scene_textures(scene)
    texels = sum(t.width * t.height for t in textures.values())
    triangles = sum(s.triangles for e in scene.entities if e.mesh for s in e.mesh.surfaces)
    if texels > MAX_TEXELS:
        problems.append(
            f"Textures take {texels / 1e6:.0f} M texels; the budget is {MAX_TEXELS / 1e6:.0f} M."
        )
    if triangles > TRIANGLE_BUDGET:
        problems.append(
            f"{triangles:,} triangles; keep a world under {TRIANGLE_BUDGET:,} (place heavy "
            "models, such as trees, with fewer triangles=)."
        )
    if not scene.look:
        notes.append("No lights or sky set: the studio look applies (add_light, set_sky).")
    return {
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "movable": settled,
        "budgets": {
            "textures": len(textures),
            "texels_million": round(texels / 1e6, 1),
            "texel_budget_million": round(MAX_TEXELS / 1e6, 1),
            "triangles": triangles,
            "triangle_budget": TRIANGLE_BUDGET,
            "entities": len(scene.entities),
        },
    }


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
    for entity in scene.entities:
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
