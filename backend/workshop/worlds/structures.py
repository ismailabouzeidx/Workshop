"""Architecture and set pieces from a few numbers: floors, walls, rooms, platforms, stairs,
ramps, spiral ramps and stairs, columns, paved plazas and planting beds.

A structure is one static entity. Its collision shapes are its convex solids (axis-aligned
boxes become MuJoCo's exact box contacts), and its render surfaces are the same solids as
UV-mapped meshes whose texture repeats every `tile` meters and stands upright on walls:
MuJoCo's own box mapping smears a texture down vertical faces. A structure stands on z = 0
of its own frame, and stairs and ramps climb along +x.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import ConvexHull

# A floor's top stands this high, so it never shares a plane with the ground under it.
FLOOR_LIFT = 0.01
# A plaza's paving stands this high, and plazas and beds reach this deep: a foot that sinks
# into a top a centimeter up also touches the ground plane under it (training.floors.SLAB).
PAVING = 0.04
DEPTH = 0.1
# The ring a plaza's curb or a bed's edging is built of, and their width.
EDGE_SEGMENTS = 24
EDGE = 0.12
# Convex solids one structure may have (scene.MeshGeometry.colliders).
MAX_SOLIDS = 128
Wall = Literal["+x", "-x", "+y", "-y"]


class Opening(BaseModel):
    """A doorway or window in a wall: `offset` meters along the wall from its middle (or its
    start, for a lone wall), `width` and `height`, from `sill` meters above the floor."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    wall: Wall | None = Field(default=None, description="A room's wall: +x, -x, +y or -y.")
    offset: float = 0.0
    width: float = Field(default=1.0, gt=0.1, le=20)
    height: float = Field(default=2.1, gt=0.1, le=20)
    sill: float = Field(default=0.0, ge=0, le=20)


class StructureSpec(BaseModel):
    """The numbers one structure kind reads; the others are ignored.

    floor: size (x, y), thickness. wall: length, height, thickness, openings. room: size
    (inner x, y), height, thickness, openings (each naming its wall), ceiling. platform:
    size (x, y), height. stairs: steps, rise, run (tread depth), width, landing. ramp:
    length, width, rise, landing. spiral_ramp: radius (outer), width, turns, rise (total),
    segments (per turn), thickness, rail, column. spiral_stairs: radius, width, turns, rise,
    steps (per turn), rail, column. column: radius, height. plaza: shape (round: radius;
    rect: size), curb (its height above the paving, 0 for none). bed: shape (round: radius;
    rect: size), rise (the soil's height), curb (the edging's height above the soil).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    size: tuple[float, float] = Field(default=(4.0, 4.0), description="Floor or room x and y.")
    length: float = Field(default=4.0, gt=0.05, le=60)
    width: float = Field(default=1.2, gt=0.05, le=60)
    height: float = Field(default=2.6, gt=0.01, le=30)
    thickness: float = Field(default=0.15, ge=0.02, le=2)
    openings: tuple[Opening, ...] = Field(default=(), max_length=16)
    ceiling: bool = False
    steps: int = Field(default=8, ge=1, le=64)
    rise: float = Field(default=0.12, gt=0, le=30, description="Step height, or total rise.")
    run: float = Field(default=0.3, gt=0.05, le=5)
    landing: float = Field(default=1.0, ge=0, le=20)
    radius: float = Field(default=2.5, gt=0.1, le=30)
    turns: float = Field(default=1.0, gt=0.05, le=5)
    segments: int = Field(default=24, ge=6, le=64)
    rail: float = Field(default=0.3, ge=0, le=2, description="Outer rail height; 0 for none.")
    column: bool = True
    shape: Literal["round", "rect"] = Field(
        default="round", description="A plaza's or bed's outline: round (radius) or rect (size)."
    )
    curb: float = Field(
        default=0.0, ge=0, le=1, description="A plaza's curb or a bed's edging height; 0 none."
    )


@dataclass(frozen=True)
class Solid:
    points: np.ndarray
    # Which of the structure's surfaces covers it.
    part: str


def turned(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rotation.T


def box(low, high, part, yaw=0.0, about=(0.0, 0.0)):
    """The box between corners `low` and `high`, turned `yaw` about the vertical line
    through `about`."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    corners = np.array(
        [[(low, high)[(i >> axis) & 1][axis] for axis in range(3)] for i in range(8)], float
    )
    if yaw:
        pivot = np.array([*about, 0.0])
        corners = turned(corners - pivot, yaw) + pivot
    return Solid(corners, part)


def wall_pieces(length, height, thickness, openings, part):
    """A wall along +x from 0 to `length`, centered on y = 0, cut around its openings."""
    spans = sorted((max(0.0, o.offset), min(length, o.offset + o.width), o) for o in openings)
    pieces, x = [], 0.0
    for start, end, opening in spans:
        if end <= start:
            continue
        if start > x:
            pieces.append(box((x, -thickness / 2, 0), (start, thickness / 2, height), part))
        if opening.sill > 0:
            pieces.append(box((start, -thickness / 2, 0), (end, thickness / 2, opening.sill), part))
        top = opening.sill + opening.height
        if top < height:
            pieces.append(box((start, -thickness / 2, top), (end, thickness / 2, height), part))
        x = max(x, end)
    if x < length:
        pieces.append(box((x, -thickness / 2, 0), (length, thickness / 2, height), part))
    return pieces


def placed(pieces, yaw, offset):
    return [Solid(turned(p.points, yaw) + np.asarray(offset, float), p.part) for p in pieces]


def floor(spec):
    sx, sy = spec.size
    return [
        box((-sx / 2, -sy / 2, FLOOR_LIFT - spec.thickness), (sx / 2, sy / 2, FLOOR_LIFT), "floor")
    ]


def wall(spec):
    pieces = wall_pieces(spec.length, spec.height, spec.thickness, spec.openings, "walls")
    return placed(pieces, 0.0, (-spec.length / 2, 0, 0))


def room(spec):
    sx, sy = spec.size
    t, h = spec.thickness, spec.height
    # Under a ceiling the walls rise through it: a seam where they only met let the sun's
    # shadow map leak a bright band along the top of the walls.
    wall = h + t if spec.ceiling else h
    solids = [
        box(
            (-sx / 2 - t, -sy / 2 - t, FLOOR_LIFT - 0.1),
            (sx / 2 + t, sy / 2 + t, FLOOR_LIFT),
            "floor",
        )
    ]
    # Walls along x (+y and -y) span the inside; walls along y span the corners too.
    sides = {
        "+y": (sx, 0.0, (-sx / 2, sy / 2 + t / 2, 0)),
        "-y": (sx, math.pi, (sx / 2, -sy / 2 - t / 2, 0)),
        "+x": (sy + 2 * t, math.pi / 2, (sx / 2 + t / 2, -sy / 2 - t, 0)),
        "-x": (sy + 2 * t, -math.pi / 2, (-sx / 2 - t / 2, sy / 2 + t, 0)),
    }
    for name, (length, yaw, start) in sides.items():
        cuts = []
        for o in spec.openings:
            if o.wall == name:
                # Offsets run from the wall's middle; the wall's own start is its corner.
                cuts.append(o.model_copy(update={"offset": length / 2 + o.offset - o.width / 2}))
        solids += placed(wall_pieces(length, wall, t, cuts, "walls"), yaw, start)
    if spec.ceiling:
        solids.append(
            box((-sx / 2 - t, -sy / 2 - t, h), (sx / 2 + t, sy / 2 + t, h + t), "ceiling")
        )
    return solids


def platform(spec):
    sx, sy = spec.size
    return [box((-sx / 2, -sy / 2, 0), (sx / 2, sy / 2, spec.height), "floor")]


def stairs(spec):
    w, n, r, d = spec.width, spec.steps, spec.rise, spec.run
    solids = [box((i * d, -w / 2, 0), ((i + 1) * d, w / 2, (i + 1) * r), "steps") for i in range(n)]
    if spec.landing:
        solids.append(box((n * d, -w / 2, 0), (n * d + spec.landing, w / 2, n * r), "steps"))
    return solids


def ramp(spec):
    w, length, rise = spec.width, spec.length, spec.rise
    points = np.array(
        [
            [0, -w / 2, 0],
            [0, w / 2, 0],
            [length, -w / 2, 0],
            [length, w / 2, 0],
            [length, -w / 2, rise],
            [length, w / 2, rise],
        ],
        float,
    )
    solids = [Solid(points, "ramp")]
    if spec.landing:
        solids.append(box((length, -w / 2, 0), (length + spec.landing, w / 2, rise), "ramp"))
    return solids


def sector(inner, outer, a0, a1, bottom0, top0, bottom1, top1, part):
    """The slab over an annulus between angles a0 and a1, its top and bottom rising from
    (bottom0, top0) at a0 to (bottom1, top1) at a1."""
    points = []
    for angle, bottom, top in ((a0, bottom0, top0), (a1, bottom1, top1)):
        for radius in (inner, outer):
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            points += [(x, y, bottom), (x, y, top)]
    return Solid(np.array(points, float), part)


def spiral(spec, stepped):
    """A ramp or stairs winding counterclockwise around the z axis from angle 0 (+x), rising
    `rise` in `turns` turns; an outer rail and a central column keep a robot on it."""
    outer, inner = spec.radius, max(spec.radius - spec.width, 0.05)
    per_turn = spec.steps if stepped else spec.segments
    count = max(1, round(per_turn * spec.turns))
    sweep = 2 * math.pi * spec.turns / count
    climb = spec.rise / count
    slab = spec.thickness
    solids = []
    for k in range(count):
        a0, a1 = k * sweep, (k + 1) * sweep
        if stepped:
            top = (k + 1) * climb
            solids.append(sector(inner, outer, a0, a1, 0.0, top, 0.0, top, "steps"))
        else:
            h0, h1 = k * climb, (k + 1) * climb
            solids.append(sector(inner, outer, a0, a1, h0 - slab, h0, h1 - slab, h1, "ramp"))
        if spec.rail:
            h0 = (k + 1) * climb if stepped else k * climb
            h1 = (k + 1) * climb
            solids.append(
                sector(
                    outer,
                    outer + 0.06,
                    a0,
                    a1,
                    h0 - slab,
                    h0 + spec.rail,
                    h1 - slab,
                    h1 + spec.rail,
                    "rail",
                )
            )
    if spec.column and inner > 0.1:
        sides = 24
        ring = [
            (inner * math.cos(2 * math.pi * i / sides), inner * math.sin(2 * math.pi * i / sides))
            for i in range(sides)
        ]
        top = spec.rise + spec.rail + 0.3
        points = [(x, y, z) for x, y in ring for z in (0.0, top)]
        solids.append(Solid(np.array(points, float), "column"))
    if len(solids) > MAX_SOLIDS:
        raise ValueError(
            f"This spiral needs {len(solids)} solids; a structure may have {MAX_SOLIDS}. Use "
            "fewer turns or segments, or no rail."
        )
    return solids


def column(spec):
    sides = 24
    ring = [
        (
            spec.radius * math.cos(2 * math.pi * i / sides),
            spec.radius * math.sin(2 * math.pi * i / sides),
        )
        for i in range(sides)
    ]
    return [
        Solid(np.array([(x, y, z) for x, y in ring for z in (0.0, spec.height)], float), "column")
    ]


def prism(spec, bottom, top, part):
    """A plaza's or bed's body from `bottom` to `top`: a 24-gon within the radius, or a box
    of the size."""
    if spec.shape == "rect":
        sx, sy = spec.size
        return box((-sx / 2, -sy / 2, bottom), (sx / 2, sy / 2, top), part)
    ring = [
        (spec.radius * math.cos(a), spec.radius * math.sin(a))
        for a in np.linspace(0, 2 * math.pi, EDGE_SEGMENTS, endpoint=False)
    ]
    return Solid(np.array([(x, y, z) for x, y in ring for z in (bottom, top)], float), part)


def edging(spec, top, part):
    """A ring of curb or edging just inside the outline, from below ground to `top`."""
    if spec.shape == "rect":
        sx, sy = spec.size
        x, y, e = sx / 2, sy / 2, EDGE
        return [
            box((-x, -y, -DEPTH), (x, -y + e, top), part),
            box((-x, y - e, -DEPTH), (x, y, top), part),
            box((-x, -y + e, -DEPTH), (-x + e, y - e, top), part),
            box((x - e, -y + e, -DEPTH), (x, y - e, top), part),
        ]
    sweep = 2 * math.pi / EDGE_SEGMENTS
    inner = max(spec.radius - EDGE, 0.05)
    return [
        sector(inner, spec.radius, k * sweep, (k + 1) * sweep, -DEPTH, top, -DEPTH, top, part)
        for k in range(EDGE_SEGMENTS)
    ]


def plaza(spec):
    """Paving a few centimeters up and solid into the ground, with an optional curb."""
    solids = [prism(spec, -DEPTH, PAVING, "paving")]
    if spec.curb:
        solids += edging(spec, PAVING + spec.curb, "curb")
    return solids


def bed(spec):
    """A planting bed: soil raised `rise` meters inside an edging `curb` higher (at least
    5 cm), solid into the ground; plants placed within it stand on the soil."""
    soil = max(spec.rise, PAVING)
    return [prism(spec, -DEPTH, soil, "soil"), *edging(spec, soil + max(spec.curb, 0.05), "edging")]


KINDS = {
    "floor": (floor, ("floor",)),
    "wall": (wall, ("walls",)),
    "room": (room, ("floor", "walls", "ceiling")),
    "platform": (platform, ("floor",)),
    "stairs": (stairs, ("steps",)),
    "ramp": (ramp, ("ramp",)),
    "spiral_ramp": (lambda spec: spiral(spec, False), ("ramp", "rail", "column")),
    "spiral_stairs": (lambda spec: spiral(spec, True), ("steps", "rail", "column")),
    "column": (column, ("column",)),
    "plaza": (plaza, ("paving", "curb")),
    "bed": (bed, ("soil", "edging")),
}
Kind = Literal[
    "floor",
    "wall",
    "room",
    "platform",
    "stairs",
    "ramp",
    "spiral_ramp",
    "spiral_stairs",
    "column",
    "plaza",
    "bed",
]


def solids(kind: str, spec: StructureSpec) -> list[Solid]:
    if kind not in KINDS:
        raise ValueError(f"Unknown structure {kind!r}; choose one of {', '.join(KINDS)}.")
    built = KINDS[kind][0](spec)
    if len(built) > MAX_SOLIDS:
        raise ValueError(f"A structure may have {MAX_SOLIDS} solids; this one needs {len(built)}.")
    return built


def parts(kind: str) -> tuple[str, ...]:
    """The surfaces a structure kind has, the first covering most of it."""
    return KINDS[kind][1]


def faces(points):
    """A convex solid's outer triangles, wound outward, with their outward normals."""
    hull = ConvexHull(points)
    triangles, normals = [], []
    center = points.mean(axis=0)
    for simplex, equation in zip(hull.simplices, hull.equations, strict=True):
        normal = equation[:3]
        corners = points[simplex]
        if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) < 0:
            corners = corners[[0, 2, 1]]
        if np.dot(corners.mean(axis=0) - center, normal) < 0:
            normal = -normal
        triangles.append(corners)
        normals.append(normal)
    return np.array(triangles), np.array(normals)


def texture_coordinates(triangles, normals, tile):
    """Planar coordinates, in tiles, on each triangle's own plane: upright on walls (u along
    the wall, v up), x and y on floors and ceilings, so the texture lines up across pieces."""
    uvs = np.zeros((len(triangles), 3, 2))
    up = np.array([0.0, 0.0, 1.0])
    for index, (corners, normal) in enumerate(zip(triangles, normals, strict=True)):
        if abs(normal[2]) > 0.7:
            u_axis, v_axis = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
            if normal[2] < 0:
                v_axis = -v_axis
        else:
            u_axis = np.cross(up, normal)
            u_axis /= max(np.linalg.norm(u_axis), 1e-9)
            v_axis = np.cross(normal, u_axis)
            v_axis /= max(np.linalg.norm(v_axis), 1e-9)
        uvs[index, :, 0] = corners @ u_axis / tile
        uvs[index, :, 1] = corners @ v_axis / tile
    return uvs


def surface_triangles(solid_list, tile):
    """Positions (n, 3, 3), normals (n, 3, 3) and texture coordinates (n, 3, 2) of the
    outsides of `solid_list`, flat shaded."""
    all_triangles, all_normals = [], []
    for solid in solid_list:
        triangles, normals = faces(solid.points)
        all_triangles.append(triangles)
        all_normals.append(normals)
    triangles = np.concatenate(all_triangles)
    normals = np.concatenate(all_normals)
    corners = np.repeat(normals[:, None, :], 3, axis=1)
    return triangles, corners, texture_coordinates(triangles, normals, tile)


def extent(solid_list):
    points = np.concatenate([s.points for s in solid_list])
    return points.min(axis=0), points.max(axis=0)
