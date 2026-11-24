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
from typing import Annotated, Literal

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
    panes: int = Field(
        default=0,
        ge=0,
        le=8,
        description="Window lights across the opening. "
        "Zero leaves a bare opening. With a sill, add frame, mullions and transom.",
    )
    wall: Wall | None = Field(default=None, description="A room's wall: +x, -x, +y or -y.")
    offset: float = 0.0
    width: float = Field(default=1.0, gt=0.1, le=20)
    height: float = Field(default=2.1, gt=0.1, le=20)
    sill: float = Field(default=0.0, ge=0, le=20)


class SignText(BaseModel):
    """Lettering on a wayfinding plaque or freestanding menu, facing local -y."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    title: str = Field(min_length=1, max_length=64)
    lines: tuple[Annotated[str, Field(min_length=1, max_length=80)], ...] = Field(
        default=(), max_length=6
    )
    standing: bool = False
    paper: str = Field(default="#243c34", pattern=r"^#[0-9a-fA-F]{6}$")
    ink: str = Field(default="#f5ecd6", pattern=r"^#[0-9a-fA-F]{6}$")


class FixturePiece(BaseModel):
    """One solid in a fixture's local drawing. A cylinder's axis starts along z."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    shape: Literal["box", "cylinder", "ellipsoid", "tube"] = "box"
    center: tuple[float, float, float]
    size: tuple[
        Annotated[float, Field(ge=0.002, le=30)],
        Annotated[float, Field(ge=0.002, le=30)],
        Annotated[float, Field(ge=0.002, le=30)],
    ] = Field(description="Full local x, y, z dimensions in meters before rotation.")
    surface: str = Field(default="body", pattern=r"^[a-z][a-z0-9_]{0,29}$")
    rotation: tuple[float, float, float] = Field(
        default=(0, 0, 0), description="Degrees about fixed x, then y, then z."
    )
    bevel: float = Field(default=0, ge=0, description="Width in meters of a box edge chamfer.")
    wall: float | None = Field(
        default=None, gt=0, description="Radial wall thickness of an open-ended tube in meters."
    )
    copies: tuple[tuple[float, float, float], ...] = Field(
        default=(), max_length=31, description="Offsets of additional identical pieces."
    )


class PrintedMark(SignText):
    """Lettering printed on the top or front face of a rigid item, in its base frame."""

    center: tuple[float, float, float]
    width: float = Field(gt=0, le=10)
    height: float = Field(gt=0, le=10)
    face: Literal["top", "front"] = "top"


class Fixture(BaseModel):
    """One rigid, selectable item. Keep independently usable things in separate entities."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=60)
    mass: float = Field(default=0, ge=0, le=1000, description="Kilograms. Zero fixes the fixture.")
    pieces: tuple[FixturePiece, ...] = Field(min_length=1, max_length=48)
    marks: tuple[PrintedMark, ...] = Field(default=(), max_length=8)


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
    sign: SignText | None = None
    fixture: Fixture | None = None
    ceiling: bool = False
    panel_height: float = Field(
        default=0,
        ge=0,
        le=2,
        description="Room wainscot height in meters. Stops at doors and under window sills.",
    )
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
    spans = sorted(
        ((max(0.0, o.offset), min(length, o.offset + o.width), o) for o in openings),
        key=lambda span: span[:2],
    )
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
        if opening.panes and opening.sill > 0:
            sill, head = opening.sill, min(top, height)
            rail = min(0.055, (end - start) / (3 * opening.panes), (head - sill) / 5)
            if rail <= 0:
                raise ValueError("A framed window needs its sill below the wall height.")
            for z0, z1 in ((sill, sill + rail), (head - rail, head)):
                pieces.append(
                    box(
                        (start, -thickness / 2 - 0.035, z0),
                        (end, thickness / 2 + 0.035, z1),
                        "trim",
                    )
                )
            for mid in np.linspace(start + rail / 2, end - rail / 2, opening.panes + 1):
                pieces.append(
                    box(
                        (mid - rail / 2, -0.035, sill + rail),
                        (mid + rail / 2, 0.035, head - rail),
                        "trim",
                    )
                )
            z = sill + 0.72 * (head - sill)
            pieces.append(box((start + rail, -0.024, z), (end - rail, 0.024, z + rail), "trim"))
        x = max(x, end)
    if x < length:
        pieces.append(box((x, -thickness / 2, 0), (length, thickness / 2, height), part))
    return pieces


def paneling(length, wall_height, thickness, cuts, height, inside):
    """Panel each solid stretch separately so a rail never crosses a door or a window."""
    boundaries = sorted(
        {
            0.0,
            length,
            *(
                max(0.0, min(length, x))
                for cut in cuts
                for x in (cut.offset, cut.offset + cut.width)
            ),
        }
    )
    edge = inside * thickness / 2
    pieces = []
    for start, end in zip(boundaries, boundaries[1:]):
        mid = (start + end) / 2
        top = min(
            height, wall_height, *(c.sill for c in cuts if c.offset <= mid < c.offset + c.width)
        )
        if top <= 0.04:
            continue
        for z0, z1, depth in (
            (0.01, top, 0.022),
            (0.01, min(0.12, top), 0.043),
            (top - 0.032, top + 0.005, 0.051),
        ):
            near, far = sorted((edge, edge + inside * depth))
            pieces.append(box((start, near, z0), (end, far, z1), "trim"))
        count = max(1, round((end - start) / 0.63))
        near, far = sorted((edge + inside * 0.022, edge + inside * 0.032))
        for center in np.linspace(start, end, count, endpoint=False) + (end - start) / (2 * count):
            half = min(0.021, (end - start) / 2)
            pieces.append(
                box((center - half, near, 0.02), (center + half, far, top - 0.015), "trim")
            )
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
        pieces = wall_pieces(length, wall, t, cuts, "walls")
        if spec.panel_height:
            pieces += paneling(
                length, wall, t, cuts, spec.panel_height, 1 if name.endswith("x") else -1
            )
        solids += placed(pieces, yaw, start)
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


def sign(spec):
    if spec.sign is None:
        raise ValueError("A sign needs a title and optionally lines of text in sign.")
    width, height = spec.width, spec.height
    thickness = spec.thickness
    bottom = 0.18 * height if spec.sign.standing else 0
    solids = [
        box((-width / 2, -thickness / 2, bottom), (width / 2, thickness / 2, height), "frame")
    ]
    if spec.sign.standing:
        foot = min(0.12, width / 8)
        for x in (-0.37 * width, 0.37 * width):
            solids.append(
                box(
                    (x - foot / 2, -thickness / 2, 0),
                    (x + foot / 2, thickness / 2, bottom),
                    "frame",
                )
            )
            solids.append(
                box(
                    (x - foot / 2, -0.20 * height, 0),
                    (x + foot / 2, 0.20 * height, min(0.04, bottom)),
                    "frame",
                )
            )
    return solids


def fixture_hulls(piece):
    import trimesh

    size = np.array(piece.size)
    if piece.bevel and (piece.shape != "box" or piece.bevel >= size.min() / 2):
        raise ValueError("A bevel must be on a box and less than half its smallest dimension.")
    if piece.shape == "tube":
        if not piece.wall or piece.wall >= min(size[:2]) / 2:
            raise ValueError("A tube needs a wall thinner than its smallest radius.")
        angles = np.linspace(0, 2 * math.pi, 17)
        outer = size[:2] / 2
        for start, end in zip(angles[:-1], angles[1:], strict=True):
            yield np.array(
                [
                    [rx * math.cos(angle), ry * math.sin(angle), z]
                    for angle in (start, end)
                    for rx, ry in (outer - piece.wall, outer)
                    for z in (-size[2] / 2, size[2] / 2)
                ]
            )
        return
    if piece.wall is not None:
        raise ValueError("Use wall on a tube.")
    if piece.shape == "box":
        points = trimesh.creation.box(extents=size).vertices
        if piece.bevel:
            # Three inset vertices replace each sharp corner, one on each face.
            inset = piece.bevel * (1 - np.eye(3))
            points = (points[:, None] - np.sign(points[:, None]) * inset).reshape(-1, 3)
    elif piece.shape == "cylinder":
        points = trimesh.creation.cylinder(radius=0.5, height=1, sections=24).vertices * size
    else:
        points = trimesh.creation.icosphere(subdivisions=1, radius=0.5).vertices * size
    yield points


def fixture(spec):
    from scipy.spatial.transform import Rotation

    drawing = spec.fixture
    if drawing is None:
        raise ValueError(
            "Use build_fixture with label and pieces, "
            "for example pieces=[{center:[0,0,0.01],size:[0.12,0.09,0.02]}]."
        )
    solids = []
    for piece in drawing.pieces:
        rotation = Rotation.from_euler("xyz", piece.rotation, degrees=True)
        for points in fixture_hulls(piece):
            if len(solids) + 1 + len(piece.copies) > MAX_SOLIDS:
                raise ValueError(
                    f"A fixture may have at most {MAX_SOLIDS} solids including copies."
                )
            vertices = rotation.apply(points) + piece.center
            for offset in ((0, 0, 0), *piece.copies):
                solids.append(Solid(vertices + offset, piece.surface))
    # The placed position always means the base's center, as for catalog models.
    low, high = extent(solids)
    origin = np.array([*(0.5 * (low + high))[:2], low[2]])
    return [Solid(s.points - origin, s.part) for s in solids]


KINDS = {
    "fixture": (fixture, ()),
    "sign": (sign, ("frame",)),
    "floor": (floor, ("floor",)),
    "wall": (wall, ("walls", "trim")),
    "room": (room, ("floor", "walls", "ceiling", "trim")),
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
    "fixture",
    "sign",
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
