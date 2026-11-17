"""Many copies of a model at once, in a pattern, as groups (EntityDefinition.copies): rows
along a path or a wall, rings around a table or a fountain, grids, natural scatter in an area
or on an object's top (flowers in a bed, things on a console), and both edges of a path.

Each copy stands on whatever is under it (support_height), keeps clear of the collision shapes
already there below 2 m (trunks and benches block; canopies don't), of the robots' starts, and
of the other copies by `spacing`. A model set's members (eight gazania flowers) are spread over
the copies, one group each, for variety. Arranged models keep at most ARRANGED_HULLS collision
shapes, and ground cover (under GROUND_COVER tall) none: robots walk through flowers, which
stay objects of their own in every camera's segmentation. Scatter samples with scipy's
Poisson disk, so copies never crowd and never line up.
"""

import json
import math
from collections import Counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..scene import MAX_GROUP_COPIES, CopyPose, expanded

ID = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"
Point = tuple[float, float]
# Collision shapes an arranged model keeps, and the height under which a model is ground
# cover, which collides with nothing.
ARRANGED_HULLS = 4
GROUND_COVER = 0.4
# What blocks a copy: collision shapes reaching below this height above their base.
BLOCKING_HEIGHT = 2.0
# Groups one call may make (one per member and scale), and copies in all.
MAX_GROUPS = 8
MAX_COPIES = 2000
# Kept clear around a robot's start, and ahead of it.
ROBOT_CLEAR, ROBOT_AHEAD = 1.0, 2.0


class ArrangeModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scene_version: int = Field(ge=0)
    asset_id: str = Field(description="A model fetched with fetch_asset.")
    id: str | None = Field(
        default=None,
        pattern=ID,
        description="The group's id (with several members, each member's group adds its "
        "name); made up if unset.",
    )
    pattern: Literal["row", "ring", "grid", "scatter", "edges"] = Field(
        description="row: from start to end. ring: around center or an object (around=), "
        "radius, over arc. grid: center and size, at spacing. scatter: natural spread in a "
        "circle (center, radius), a rectangle (center, size, yaw) or on an object's top "
        "(within=: a bed, plaza, lawn or table). edges: along both sides of a path or "
        "other long object (along=), offset from it."
    )
    start: Point | None = None
    end: Point | None = None
    center: Point | None = None
    around: str | None = Field(default=None, description="An object to ring (ring).")
    radius: float | None = Field(default=None, gt=0, le=60)
    arc: tuple[float, float] = Field(
        default=(0.0, 360.0), description="Ring degrees, counterclockwise from +x."
    )
    size: tuple[float, float] | None = Field(default=None, description="Grid or scatter x, y.")
    within: str | None = Field(default=None, description="Scatter on this object's top.")
    along: str | None = Field(default=None, description="Edges of this object (a path).")
    offset: float = Field(default=0.6, ge=0, le=20, description="Edges: meters out from it.")
    side: Literal["both", "left", "right"] = "both"
    count: int | None = Field(default=None, ge=1, le=MAX_COPIES)
    spacing: float | None = Field(
        default=None,
        gt=0.02,
        le=60,
        description="Meters between copies; from the model's size if unset (crowns just touching).",
    )
    density: float | None = Field(default=None, gt=0, le=200, description="Scatter: per m².")
    facing: Literal["random", "center", "outward", "along", "fixed"] = Field(
        default="random",
        description="random; center or outward (toward or away from the ring's or area's "
        "middle, or a path); along (down the row or path); fixed (yaw).",
    )
    yaw: float = Field(default=0.0, description="Degrees, for facing=fixed.")
    scale: float = Field(default=1.0, ge=0.05, le=20)
    members: tuple[str, ...] | None = Field(
        default=None,
        max_length=MAX_GROUPS,
        description="Which members of a model set to spread over the copies; all if unset.",
    )
    triangles: int = Field(
        default=250_000,
        ge=1_000,
        le=1_500_000,
        description="The most triangles the model keeps. Every copy is drawn: a world draws "
        "20,000,000 smoothly, so 100 trees want 100,000 or fewer each.",
    )
    matter: str | None = None
    label: str | None = Field(default=None, max_length=60)
    clearance: float = Field(
        default=0.3, ge=0, le=10, description="Meters kept from other objects' shapes."
    )
    seed: int = 0

    @model_validator(mode="after")
    def enough(self):
        needs = {
            "row": self.start is not None and self.end is not None,
            "ring": (self.center is not None or self.around is not None)
            and (self.radius is not None or self.around is not None),
            "grid": self.center is not None and self.size is not None,
            "scatter": self.within is not None
            or (self.center is not None and (self.radius is not None or self.size is not None)),
            "edges": self.along is not None,
        }
        if not needs[self.pattern]:
            raise ValueError(
                {
                    "row": "A row needs start and end.",
                    "ring": "A ring needs center and radius, or around=<object>.",
                    "grid": "A grid needs center and size.",
                    "scatter": "Scatter needs within=<object>, or center with radius or size.",
                    "edges": "Edges need along=<object>.",
                }[self.pattern]
            )
        return self


def arrange_models(runtime, request: ArrangeModel):
    from types import SimpleNamespace

    from .compose import model_entity
    from .convert import convert, members
    from .tools import assets_of, edit, fresh_id, prepare

    snapshot = runtime._observe()
    scene = snapshot.scene
    chosen = list(request.members or [m["member"] for m in members(request.asset_id)] or [None])
    if len(chosen) > MAX_GROUPS:
        chosen = chosen[:MAX_GROUPS]
    prepare(
        [
            SimpleNamespace(
                asset_id=request.asset_id,
                scale=request.scale,
                triangles=request.triangles,
                member=member,
            )
            for member in chosen
        ]
    )
    converted = {
        member: convert(request.asset_id, request.scale, triangles=request.triangles, member=member)
        for member in chosen
    }
    sizes = np.array([c.size for c in converted.values()])
    crown = 0.5 * float(np.hypot(sizes[:, 0], sizes[:, 1]).max())
    body = max(body_radius(c.geometry) for c in converted.values())
    spacing = request.spacing or max(1.6 * crown, 0.05)
    objects = expanded(scene.entities)
    named = {o.id: o for o in objects}
    targets = [i for i in (request.within, request.around, request.along) if i]
    for target in targets:
        if target not in named:
            raise ValueError(f"There is no object {target!r}.")
    rng = np.random.default_rng(request.seed)
    points = candidates(request, named, spacing, crown, rng)
    blockers = outlines(objects, set(targets), request.clearance)
    robots = [o for o in objects if o.shape == "robot"]
    level = lowest_top(named[request.within]) if request.within else None
    kept, skipped = [], Counter()
    most = min(MAX_COPIES, MAX_GROUP_COPIES * len(chosen))
    for x, y, yaw in points:
        if len(kept) >= most:
            skipped["the most copies one call places"] += 1
            continue
        # Patterns space their copies by construction, scatter by its Poisson disk.
        reason = blocked(x, y, body, blockers, robots)
        if (
            reason is None
            and request.within
            and not on_top(named[request.within], x, y, body, level)
        ):
            reason = f"off {request.within}'s top"
        if reason:
            skipped[reason] += 1
            continue
        kept.append((x, y, yaw))
    if not kept:
        reasons = ", ".join(f"{n} {why}" for why, n in skipped.most_common(4)) or "no points"
        raise ValueError(f"No copy could be placed ({reasons}). Nothing was placed.")
    from .compose import support_height

    stem = request.id or fresh_id(scene, request.asset_id.removeprefix("obj_")[:24], ())
    order = rng.permutation(len(kept))
    store = assets_of(runtime)
    groups, answer, taken = [], [], []
    for index, member in enumerate(chosen):
        mine = [kept[i] for i in order[index :: len(chosen)]]
        if not mine:
            continue
        group_id = stem if len(chosen) == 1 else f"{stem}_{member}"
        if group_id in {e.id for e in scene.entities} or group_id in taken:
            group_id = fresh_id(scene, group_id, taken)
        taken.append(group_id)
        entity, model = model_entity(
            store,
            group_id,
            request.asset_id,
            (0.0, 0.0, 0.0),
            0.0,
            scale=request.scale,
            triangles=request.triangles,
            member=member,
            matter=request.matter,
            label=request.label,
        )
        middle = np.mean([(x, y) for x, y, _ in mine], axis=0)
        copies = tuple(
            CopyPose(
                number=n + 1,
                position=(
                    float(x - middle[0]),
                    float(y - middle[1]),
                    float(support_height(scene.entities, x, y)),
                ),
                yaw=float(yaw),
            )
            for n, (x, y, yaw) in enumerate(mine)
        )
        recipe = json.loads(entity.recipe)
        recipe["arranged"] = request.pattern
        groups.append(
            entity.model_copy(
                update={
                    "position": (float(middle[0]), float(middle[1]), 0.0),
                    "copies": copies,
                    "mesh": arranged_mesh(entity.mesh, model.size),
                    "recipe": json.dumps(recipe),
                }
            )
        )
        answer.append(
            {
                "group": group_id,
                **({"member": member} if member else {}),
                "copies": len(copies),
                "size_m": [round(v, 3) for v in model.size],
                "collides": bool(groups[-1].mesh.colliders),
            }
        )
    receipt = edit(runtime, snapshot, request.scene_version, add=tuple(groups))
    return {
        "groups": answer,
        "placed": sum(g["copies"] for g in answer),
        "spacing_m": round(spacing, 3),
        "skipped": dict(skipped.most_common()),
        **receipt,
    }


def body_radius(geometry):
    """How far an arranged model's collision shapes reach from its middle, below
    BLOCKING_HEIGHT: a tree's trunk, not its crown."""
    reach = 0.0
    for mesh in geometry.colliders:
        points = np.asarray(mesh.vertices, float)
        low = points[points[:, 2] <= BLOCKING_HEIGHT]
        if len(low):
            reach = max(reach, float(np.hypot(low[:, 0], low[:, 1]).max()))
    return reach


def arranged_mesh(mesh, size):
    """An arranged model's shapes: none for ground cover, at most ARRANGED_HULLS others,
    neighbouring pieces merged (convert.neighbours) so each stays where its parts are."""
    from ..external.colliders import hull_mesh, thin
    from ..geometry import volume
    from ..scene import TriangleMesh
    from .convert import neighbours

    if size[2] < GROUND_COVER:
        return mesh.model_copy(update={"colliders": ()})
    if len(mesh.colliders) <= ARRANGED_HULLS:
        return mesh
    pieces = [(np.asarray(c.vertices, float), volume(c)) for c in mesh.colliders]
    hulls = neighbours(pieces, ARRANGED_HULLS)
    merged = []
    for hull in hulls:
        solid = hull_mesh(thin(*hull)[0])
        merged.append(TriangleMesh(vertices=solid.vertices.tolist(), faces=solid.faces.tolist()))
    return mesh.model_copy(update={"colliders": tuple(merged)})


def candidates(request, named, spacing, crown, rng):
    """Where copies may go, (x, y, yaw in degrees), before anything is checked."""
    pattern = request.pattern
    if pattern == "row":
        start, end = np.asarray(request.start, float), np.asarray(request.end, float)
        length = float(np.linalg.norm(end - start))
        count = request.count or max(1, int(length / spacing) + 1)
        steps = np.linspace(0, 1, count) if count > 1 else np.array([0.5])
        heading = math.degrees(math.atan2(*(end - start)[::-1])) if length else 0.0
        middle = (start + end) / 2
        found = []
        for t in steps:
            point = start + t * (end - start)
            found.append((*point, turn(request, rng, heading, middle, point)))
        return found
    if pattern == "ring":
        middle, radius = ring_frame(request, named, crown)
        a0, a1 = request.arc
        full = abs((a1 - a0) % 360) < 1e-6
        span = math.radians((a1 - a0) % 360 or 360)
        count = request.count or max(1, int(radius * span / spacing))
        angles = np.linspace(0, span, count, endpoint=not full) + math.radians(a0)
        found = []
        for angle in angles:
            point = middle + radius * np.array([math.cos(angle), math.sin(angle)])
            tangent = math.degrees(angle) + 90
            found.append((*point, turn(request, rng, tangent, middle, point)))
        return found
    if pattern == "grid":
        middle = np.asarray(request.center, float)
        sx, sy = request.size
        xs = np.arange(-sx / 2, sx / 2 + 1e-9, spacing)
        ys = np.arange(-sy / 2, sy / 2 + 1e-9, spacing)
        xs, ys = xs - xs.mean(), ys - ys.mean()
        c, s = math.cos(math.radians(request.yaw)), math.sin(math.radians(request.yaw))
        found = []
        for x in xs:
            for y in ys:
                point = middle + np.array([c * x - s * y, s * x + c * y])
                found.append((*point, turn(request, rng, request.yaw, middle, point)))
        return found[: request.count] if request.count else found
    if pattern == "scatter":
        return scatter(request, named, spacing, rng)
    return edges(request, named[request.along], spacing, rng)


def turn(request, rng, heading, middle, point):
    """A copy's yaw: models face -y at yaw 0."""
    if request.facing == "random":
        return float(rng.uniform(0, 360))
    if request.facing == "fixed":
        return request.yaw
    if request.facing == "along":
        return heading + 90  # Its front, (sin, -cos) of the yaw, down the row.
    toward = np.asarray(middle, float) - np.asarray(point, float)
    if np.linalg.norm(toward) < 1e-9:
        return request.yaw
    yaw = math.degrees(math.atan2(toward[0], -toward[1]))  # Front (sin, -cos) toward it.
    return yaw if request.facing == "center" else yaw + 180


def ring_frame(request, named, crown):
    """A ring's middle and radius: around an object, just clear of its widest reach."""
    if request.around is None:
        return np.asarray(request.center, float), float(request.radius)
    target = named[request.around]
    middle = np.asarray(request.center or target.position[:2], float)
    reach = 0.5 * math.hypot(target.size[0], target.size[1])
    return middle, float(request.radius or reach + crown + 0.1)


def scatter(request, named, spacing, rng):
    """Natural spread: Poisson-disk points at least `spacing` apart over the area, as many
    as `count` or `density` asks (all that fit otherwise)."""
    from scipy.stats import qmc

    circle = rotation = None
    if request.within is not None:
        low, high = footprint(named[request.within])  # In the world.
        middle = (low + high) / 2
    else:
        middle = np.asarray(request.center, float)
        if request.size is not None:
            half = np.asarray(request.size, float) / 2
        else:
            half = np.full(2, float(request.radius))
            circle = float(request.radius)
        low, high = -half, half  # About the area's middle, in its own turn.
        rotation = math.radians(request.yaw)
    extent = high - low
    if np.min(extent) <= 0:
        return []
    # The disk sampler spaces points in a unit square: sample a square as wide as the area's
    # long side and keep the points inside the area.
    side = float(np.max(extent))
    engine = qmc.PoissonDisk(d=2, radius=min(spacing / side, 0.9), seed=int(rng.integers(1 << 31)))
    points = low + engine.fill_space() * side
    keep = np.all(points <= high + 1e-9, axis=1)
    if circle is not None:
        keep &= np.hypot(*points.T) <= circle
    points = points[keep]
    if rotation is not None:
        c, s = math.cos(rotation), math.sin(rotation)
        points = points @ np.array([[c, s], [-s, c]]) + middle
    if request.density is not None:
        area = math.pi * circle**2 if circle is not None else float(np.prod(extent))
        wanted = int(round(request.density * area))
    else:
        wanted = request.count or len(points)
    rng.shuffle(points)
    return [(*p, turn(request, rng, 0.0, middle, p)) for p in points[:wanted]]


def edges(request, path, spacing, rng):
    """Rows along a long object's two sides, `offset` out from them."""
    low, high = footprint(path, frame=True)
    rotation = yaw_of(path)
    c, s = math.cos(rotation), math.sin(rotation)
    axis, across = np.array([c, s]), np.array([-s, c])
    centre = (low + high) / 2
    middle = np.asarray(path.position[:2], float) + centre[0] * axis + centre[1] * across
    length, width = high - low
    if width > length:  # Run along its long side.
        axis, across = across, -axis
        length, width = width, length
    count = max(1, int(length / spacing))
    steps = (np.arange(count) + 0.5) / count - 0.5
    heading = math.degrees(math.atan2(axis[1], axis[0]))
    found = []
    for sign in {"both": (-1, 1), "left": (1,), "right": (-1,)}[request.side]:
        for t in steps:
            nearest = middle + axis * t * length
            point = nearest + across * sign * (width / 2 + request.offset)
            found.append((*point, turn(request, rng, heading, nearest, point)))
    return found


def yaw_of(entity):
    w, x, y, z = entity.quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def footprint(entity, frame=False):
    """An object's collision shapes' extent in x and y: in the world, or (`frame`) in its
    own frame about its position."""
    from .compose import quaternion_matrix

    meshes = (entity.mesh.colliders or (entity.mesh.visual,)) if entity.mesh else ()
    if not meshes:
        half = np.asarray(entity.size[:2], float) / 2
        if frame:
            return -half, half
        middle = np.asarray(entity.position[:2], float)
        return middle - half, middle + half
    points = np.vstack([np.asarray(m.vertices, float) for m in meshes])
    if not frame:
        points = points @ quaternion_matrix(entity.quaternion).T + entity.position
        return points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    return points[:, :2].min(axis=0), points[:, :2].max(axis=0)


def outlines(objects, targets, clearance):
    """What blocks copies: each collision shape of each static object reaching below
    BLOCKING_HEIGHT above its base, as an x-y box grown by `clearance`. Plants' shapes are
    their trunks; ground (hills) and the objects copies go on, around or along block
    nothing."""
    from .compose import quaternion_matrix

    boxes = []
    for entity in objects:
        if entity.shape in ("plane", "robot") or entity.id in targets:
            continue
        if entity.mesh is None:  # A primitive box or ball (add_object).
            rotation = quaternion_matrix(entity.quaternion)
            half = np.asarray(entity.size, float) / 2
            if entity.shape == "sphere":
                half = np.full(3, float(entity.size[0]))
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            points = (corners * half) @ rotation.T + entity.position
            boxes.append(
                (
                    points[:, :2].min(axis=0) - clearance,
                    points[:, :2].max(axis=0) + clearance,
                    entity.id,
                )
            )
            continue
        if entity.mesh.heightfield is not None:
            continue
        rotation = quaternion_matrix(entity.quaternion)
        base = None
        for mesh in entity.mesh.colliders:
            points = np.asarray(mesh.vertices, float) @ rotation.T + entity.position
            base = points[:, 2].min() if base is None else min(base, points[:, 2].min())
        for mesh in entity.mesh.colliders:
            points = np.asarray(mesh.vertices, float) @ rotation.T + entity.position
            if points[:, 2].min() > base + BLOCKING_HEIGHT:
                continue
            boxes.append(
                (
                    points[:, :2].min(axis=0) - clearance,
                    points[:, :2].max(axis=0) + clearance,
                    entity.id,
                )
            )
    return boxes


def blocked(x, y, body, boxes, robots):
    """Why a copy with shapes `body` meters across its middle cannot stand at (x, y), or None."""
    point = np.array([x, y])
    for low, high, owner in boxes:
        nearest = np.clip(point, low, high)
        if np.linalg.norm(point - nearest) < body:
            return f"blocked by {owner}"
    for robot in robots:
        start = np.asarray(robot.position[:2], float)
        heading = yaw_of(robot)
        ahead = np.array([math.cos(heading), math.sin(heading)])
        reach = float(np.clip((point - start) @ ahead, 0, ROBOT_AHEAD))
        if np.linalg.norm(point - start - reach * ahead) < ROBOT_CLEAR + body:
            return f"in {robot.id}'s way"
    return None


def lowest_top(target):
    """The level copies placed within `target` stand on: its lowest top (a bed's soil
    rather than its edging, a plaza's paving rather than its curb, a table's top)."""
    from .compose import support_height

    low, high = footprint(target)
    heights = [
        support_height([target], x, y)
        for x in np.linspace(low[0], high[0], 11)
        for y in np.linspace(low[1], high[1], 11)
    ]
    found = [h for h in heights if h > 0]
    return min(found) if found else 0.0


def on_top(target, x, y, body, level):
    """Whether a copy stands wholly on `target`'s top at `level` at (x, y)."""
    from .compose import support_height

    edge = max(body, 0.05)
    return all(
        abs(support_height([target], x + dx, y + dy) - level) < 2e-3
        for dx, dy in ((0, 0), (edge, 0), (-edge, 0), (0, edge), (0, -edge))
    )
