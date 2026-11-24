"""The world tools' builders: catalog models, structures and surfaces as scene entities.

Each builder returns ordinary EntityDefinitions whose render files are already in the
project's asset store, for one scene edit (contracts.ComposeWorld) to install. Physics needs
none of those files: an entity's convex colliders are inline, as every mesh entity's are.
"""

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..external.colliders import hull_mesh
from ..external.importer import MAX_SURFACE_TRIANGLES, surface_obj
from ..meshes import validate_geometry
from ..scene import EntityDefinition, MeshAppearance, MeshGeometry, TriangleMesh
from . import structures
from .convert import MODEL_TRIANGLES, convert, publish
from .surfaces import BY_NAME, DEFAULT, Surface, matter_of, surface


@dataclass(frozen=True)
class Paint:
    """A plain finish: an sRGB color, how rough and how metallic."""

    color: str
    roughness: float = 0.6
    metallic: float = 0.0
    matter: str | None = None


def finish(value, tile=None, matter=None):
    """A surface the tools name: '#rrggbb' paints it, anything else is a fetched texture."""
    if isinstance(value, str) and value.startswith("#"):
        if len(value) != 7:
            raise ValueError("Paint colors are '#rrggbb'.")
        return Paint(value.lower(), matter=matter)
    return surface(value, tile=tile, matter=matter)


def matter_for(look):
    if isinstance(look, Paint):
        return BY_NAME.get(look.matter, DEFAULT) if look.matter else DEFAULT
    return look.matter


def rgb(hex_color):
    return tuple(int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))


def yaw_quaternion(degrees):
    half = math.radians(degrees) / 2
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def appearances(store, look, triangles, normals, uvs, overhead=False):
    """Render surfaces for flat-shaded triangles in `look`, at most 65,536 triangles each;
    `overhead` ones (ceilings) are left out of views from above."""
    found = []
    texture = orm = None
    if isinstance(look, Surface):
        texture = store.add(
            look.color,
            "image/jpeg",
            width=look.size[0],
            height=look.size[1],
            source=look.source[:200],
            license=look.license[:64],
        )
        if look.orm is not None:
            orm = store.add(
                look.orm,
                "image/jpeg",
                width=look.size[0],
                height=look.size[1],
                source=look.source[:200],
                license=look.license[:64],
            )
    for start in range(0, len(triangles), MAX_SURFACE_TRIANGLES):
        rows = slice(start, start + MAX_SURFACE_TRIANGLES)
        mesh = store.add(
            surface_obj(triangles[rows], normals[rows], uvs[rows] if texture else None),
            "model/obj",
        )
        count = len(triangles[rows])
        if isinstance(look, Surface):
            found.append(
                MeshAppearance(
                    mesh=mesh,
                    triangles=count,
                    texture=texture,
                    orm=orm,
                    metallic=0.0,
                    roughness=1.0 if orm is not None else 0.8,
                    color_space="srgb",
                    overhead=overhead,
                )
            )
        else:
            found.append(
                MeshAppearance(
                    mesh=mesh,
                    triangles=count,
                    tint=(*rgb(look.color), 1.0),
                    metallic=look.metallic,
                    roughness=look.roughness,
                    color_space="srgb",
                    overhead=overhead,
                )
            )
    return found


def collider(points):
    mesh = hull_mesh(np.asarray(points, float))
    return TriangleMesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist())


def credits(looks):
    named = sorted({look.credit for look in looks if isinstance(look, Surface)})
    return "; ".join(named)[:300] or None


def mean_color(look):
    if isinstance(look, Paint):
        return look.color
    import io

    from PIL import Image

    with Image.open(io.BytesIO(look.color)) as image:
        mean = np.asarray(image.convert("RGB").resize((8, 8))).reshape(-1, 3).mean(axis=0)
    return "#" + "".join(f"{int(v):02x}" for v in mean)


def structure_entity(
    store,
    entity_id: str,
    kind: str,
    spec: structures.StructureSpec,
    position,
    yaw: float,
    surfaces: dict,
) -> EntityDefinition:
    """One structure as a static mesh entity; `surfaces` maps each of its parts (or "all")
    to a texture id or '#rrggbb', with optional (tile, matter) as {"look", "tile", "matter"}."""
    solids = structures.solids(kind, spec)
    parts = (
        tuple(dict.fromkeys(s.part for s in solids))
        if kind == "fixture"
        else structures.parts(kind)
    )
    unknown = set(surfaces) - {*parts, "all"}
    if unknown:
        raise ValueError(
            f"A {kind} has the surfaces {', '.join(parts)}; not {', '.join(sorted(unknown))}."
        )
    looks = {}
    for part in parts:
        given = surfaces.get(part, surfaces.get("all", "#b9b6ae"))
        if isinstance(given, dict):
            looks[part] = finish(given.get("look"), given.get("tile"), given.get("matter"))
        else:
            looks[part] = finish(given)
    rendered = []
    for part in parts:
        mine = [s for s in solids if s.part == part]
        if not mine:
            continue
        look = looks[part]
        tile = look.tile if isinstance(look, Surface) else 1.0
        rendered += appearances(
            store,
            look,
            *structures.surface_triangles(mine, tile),
            overhead=kind == "room" and part == "ceiling",
        )
    if kind == "sign":
        from .signs import lettering

        rendered.append(lettering(store, spec))
    if kind == "fixture" and spec.fixture.marks:
        from .signs import fixture_mark

        rendered.extend(fixture_mark(store, mark) for mark in spec.fixture.marks)
    colliders = tuple(collider(s.points) for s in solids)
    low, high = structures.extent(solids)
    largest = max(colliders, key=lambda c: np.ptp(np.asarray(c.vertices), axis=0).prod())
    geometry = validate_geometry(
        MeshGeometry(visual=largest, colliders=colliders, surfaces=tuple(rendered))
    )
    main = looks[parts[0]]
    fixture = spec.fixture if kind == "fixture" else None
    return EntityDefinition(
        id=entity_id,
        name=fixture.label if fixture else f"{kind.replace('_', ' ').capitalize()} {entity_id}",
        label=fixture.label if fixture else kind.replace("_", " "),
        shape="mesh",
        size=tuple(float(max(v, 0.01)) for v in high - low),
        position=tuple(float(v) for v in position),
        quaternion=yaw_quaternion(yaw),
        color=mean_color(main),
        mass=fixture.mass if fixture else 0,
        mesh=geometry,
        friction=matter_for(main).friction,
        source=f"structure:{kind}",
        credit=credits(looks.values()),
        recipe=json.dumps(
            {
                "structure": kind,
                "spec": spec.model_dump(mode="json", exclude_defaults=True),
                "surfaces": surfaces,
                "yaw": yaw,
            },
            separators=(",", ":"),
        ),
    )


def bounded_colliders(geometry, size):
    """Keep convex decomposition inside the visible model. Thin pieces can acquire
    centimeters of padding from CoACD. Fit each offending axis without flattening faces."""
    half = np.asarray(size) / 2
    center = np.array((0, 0, half[2]))
    low, high = center - half, center + half
    shapes = []
    for mesh in geometry.colliders:
        points = np.asarray(mesh.vertices)
        a, b = points.min(axis=0), points.max(axis=0)
        if np.any((a < low - 0.001) | (b > high + 0.001)):
            # A nearly planar visible surface still needs a positive collision volume.
            minimum = np.minimum(0.001, b - a)
            lo = np.clip(a, low, np.maximum(low, high - minimum))
            hi = np.maximum(lo + minimum, np.minimum(b, high))
            points = lo + (points - a) * (hi - lo) / np.maximum(b - a, 1e-12)
            mesh = mesh.model_copy(update={"vertices": tuple(map(tuple, points.tolist()))})
        shapes.append(mesh)
    return geometry.model_copy(update={"colliders": tuple(shapes)})


def model_entity(
    store,
    entity_id: str,
    asset_id: str,
    position,
    yaw: float,
    *,
    scale: float = 1.0,
    triangles: int = MODEL_TRIANGLES,
    member: str | None = None,
    movable: bool = False,
    mass: float | None = None,
    matter: str | None = None,
    label: str | None = None,
):
    """A catalog model as a mesh entity standing at `position`, with at most about
    `triangles` triangles; movable models get a mass from their volume and matter unless
    `mass` (kilograms) is given, and a label from the catalog unless `label` names it.
    Returns the entity and notes on the conversion."""
    from ..external.catalogs import label as catalog_label

    converted = convert(asset_id, scale, triangles=triangles, member=member)
    publish(converted.geometry, asset_id, store)
    # Read from the name each time: conversions keep older guesses.
    kind = matter_of(name=matter) if matter else matter_of(converted.name)
    weight = 0.0
    if movable:
        weight = float(mass) if mass else max(0.05, kind.density * converted.volume)
        if not 0.01 <= weight <= 1000:
            raise ValueError(f"A movable model weighs 0.01 to 1000 kg, not {weight:.3g}.")
    entity = EntityDefinition(
        id=entity_id,
        name=converted.name[:80],
        label=label or catalog_label(asset_id, converted.name),
        shape="mesh",
        size=tuple(max(v, 0.01) for v in converted.size),
        position=tuple(float(v) for v in position),
        quaternion=yaw_quaternion(yaw),
        color="#8c8c8c",
        mass=weight,
        mesh=bounded_colliders(converted.geometry, converted.size),
        friction=kind.friction,
        source=asset_id,
        credit=converted.credit,
        recipe=json.dumps(
            {
                "model": asset_id,
                **({"member": member} if member else {}),
                "scale": scale,
                "matter": kind.name,
                "yaw": yaw,
            }
        ),
    )
    return entity, converted


GROUND_SPAN = 120.0


def ground_entity(store, ground: EntityDefinition, look_value, tile=None, matter=None):
    """The ground plane drawn with a texture (or paint) out to the horizon; it still collides
    as MuJoCo's endless plane."""
    look = finish(look_value, tile, matter)
    half = GROUND_SPAN / 2
    corners = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]])
    triangles = np.array([corners[[0, 1, 2]], corners[[0, 2, 3]]], float)
    normals = np.tile([0.0, 0.0, 1.0], (2, 3, 1))
    tile_size = look.tile if isinstance(look, Surface) else 1.0
    uvs = triangles[..., :2] / tile_size
    rendered = appearances(store, look, triangles, normals, uvs)
    proxy = collider([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-0.05, 0.0)])
    return ground.model_copy(
        update={
            "mesh": MeshGeometry(visual=proxy, colliders=(), surfaces=tuple(rendered)),
            "friction": matter_for(look).friction,
            "color": mean_color(look),
            "credit": credits([look]),
            "recipe": json.dumps({"surfaces": {"ground": look_value}, "tile": tile}),
        }
    )


def box_entity(store, box: EntityDefinition, look_value, tile=None, matter=None):
    """A box primitive wearing a texture or paint on every face; it collides as before."""
    look = finish(look_value, tile, matter)
    half = np.asarray(box.size, float) / 2
    solid = structures.box(-half, half, "main")
    tile_size = look.tile if isinstance(look, Surface) else 1.0
    rendered = appearances(store, look, *structures.surface_triangles([solid], tile_size))
    return box.model_copy(
        update={
            "mesh": MeshGeometry(
                visual=collider(solid.points), colliders=(), surfaces=tuple(rendered)
            ),
            "friction": matter_for(look).friction,
            "color": mean_color(look),
            "credit": credits([look]),
            "recipe": json.dumps({"surfaces": {"main": look_value}, "tile": tile}),
        }
    )


@lru_cache(maxsize=256)
def overhead(recipe: str | None) -> frozenset[int]:
    """Which of a structure's convex solids are its ceiling: nothing stands on a roof when
    it is placed inside the room."""
    if not recipe:
        return frozenset()
    built = json.loads(recipe)
    if built.get("structure") != "room":
        return frozenset()
    spec = structures.StructureSpec.model_validate(built.get("spec") or {})
    solids = structures.solids(built["structure"], spec)
    return frozenset(i for i, solid in enumerate(solids) if solid.part == "ceiling")


@lru_cache(maxsize=4096)
def recipe_matter(recipe):
    """The matter a placed model's recipe names, or None."""
    try:
        found = json.loads(recipe) if recipe else None
    except ValueError:
        return None
    return found.get("matter") if isinstance(found, dict) else None


def objects_near(entities, x, y):
    """The objects (scene.expanded) whose shapes may reach over (x, y): every single
    entity, and those copies of a group whose footprint circle covers the point, found at
    once among hundreds."""
    from ..scene import copies_of

    for entity in entities:
        if not entity.copies:
            yield entity
            continue
        copies = copies_of(entity)
        # Models are centred over their origin, so their footprint lies within this circle.
        reach = 0.5 * math.hypot(entity.size[0], entity.size[1]) + 0.05
        points = np.array([copy.position[:2] for copy in copies])
        for index in np.flatnonzero(np.hypot(points[:, 0] - x, points[:, 1] - y) <= reach):
            yield copies[int(index)]


@lru_cache(maxsize=8192)
def hull_planes(mesh):
    """A collision shape's convex hull planes, kept: a group's copies share their shapes,
    and supports test them over and over."""
    from scipy.spatial import ConvexHull

    return ConvexHull(np.asarray(mesh.vertices, float)).equations


def support_height(entities, x, y, below=math.inf, ignore=(), movable=False, crossing=None):
    """The highest upward-facing surface of the static entities (and movable ones with
    `movable`) under (x, y) that lies below `below`, or the ground's 0. Ceilings do not
    count, nor do plants: under a tree a thing stands on the ground, not on its canopy.
    A group counts as its copies; `ignore` takes object and group ids."""
    from ..scene import group_of

    best = 0.0
    for entity in objects_near(entities, x, y):
        if (entity.mass and not movable) or {entity.id, group_of(entity.id)} & set(ignore):
            continue
        if recipe_matter(entity.recipe) == "plant":
            continue
        if entity.mesh is None or not (entity.mesh.colliders or entity.mesh.heightfield):
            continue
        rotation = quaternion_matrix(entity.quaternion)
        origin = np.asarray(entity.position, float)
        local = (np.array([x, y, 0.0]) - origin) @ rotation
        axis = np.array([0.0, 0.0, 1.0]) @ rotation
        field = entity.mesh.heightfield
        if field is not None:
            height = field_top(field, local[0], local[1])
            if height is not None:
                height += origin[2] + field.center[2]
                if best < height <= below + 1e-6:
                    best = height
        skipped = overhead(entity.recipe)
        for index, mesh in enumerate(entity.mesh.colliders):
            if index in skipped:
                continue
            span = planes_span(hull_planes(mesh), local, axis)
            if span is None or (crossing is not None and span[0] >= crossing):
                continue
            # The line starts at the world's z = 0, so the distance along it is the height.
            height = span[1]
            if best < height <= below + 1e-6:
                best = height
    return best


def field_top(field, x, y):
    """A heightfield's height above its center at (x, y) in its entity's frame, as MuJoCo's
    triangles interpolate it, or None outside it."""
    from ..meshes import field_heights, grid_heights

    u = (x - field.center[0] + field.half_size[0]) / (2 * field.half_size[0])
    v = (y - field.center[1] + field.half_size[1]) / (2 * field.half_size[1])
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    heights = field_heights(field)
    return float(grid_heights(heights, u * (field.columns - 1), v * (field.rows - 1)))


def planes_span(equations, point, axis):
    """Where the line through `point` along `axis` enters and leaves a convex hull given by
    its planes (scipy's ConvexHull.equations), as distances along the axis, or None if it
    misses."""
    rates = equations[:, :3] @ axis
    values = equations[:, :3] @ point + equations[:, 3]
    level = np.abs(rates) < 1e-12
    if np.any(values[level] > 1e-9):
        return None
    t = -values[~level] / rates[~level]
    rising = rates[~level] > 0
    high = float(t[rising].min()) if rising.any() else math.inf
    low = float(t[~rising].max()) if (~rising).any() else -math.inf
    if low > high:
        return None
    return low, high


def resting_height(entity, x, y, clearance, level=None):
    """The lowest top of `entity` under (x, y) with `clearance` meters free above it in the
    entity itself: a counter's worktop rather than the cabinets over it, a shelf's lowest
    level a thing fits on. 0 if no top is there."""
    rotation = quaternion_matrix(entity.quaternion)
    origin = np.asarray(entity.position, float)
    local = (np.array([x, y, 0.0]) - origin) @ rotation
    axis = np.array([0.0, 0.0, 1.0]) @ rotation
    spans = [
        span
        for mesh in entity.mesh.colliders
        if (span := planes_span(hull_planes(mesh), local, axis)) is not None
    ]
    # Several convex hulls can describe the same board. Merge touching spans before
    # numbering shelves so a seam in a tabletop never creates an extra level.
    boards = []
    for low, high in sorted(spans):
        if boards and low <= boards[-1][1] + 1e-3:
            boards[-1] = (boards[-1][0], max(boards[-1][1], high))
        else:
            boards.append((low, high))
    boards = [(low, high) for low, high in boards if high > 0]
    for index, (_, top) in enumerate(boards):
        if level is not None and index != (len(boards) - 1 if level == "top" else level - 1):
            continue
        if index == len(boards) - 1 or top + clearance <= boards[index + 1][0] + 1e-5:
            return top
    return 0.0


def contact_base(prop, support):
    """Vertical translation to first contact with a named support. For each pair of
    convex pieces, SciPy maximizes support_z - prop_z at a shared x,y in both hulls.
    A vise handle beyond a worktop edge therefore does not hold its mounting plate up."""
    from scipy.optimize import linprog

    def hulls(entity):
        if entity.shape == "box":
            half = np.asarray(entity.size) / 2
            meshes = [collider(structures.box(-half, half, "solid").points)]
        else:
            meshes = entity.mesh.colliders if entity.mesh else ()
        rotation = quaternion_matrix(entity.quaternion)
        for mesh in meshes:
            vertices = np.asarray(mesh.vertices) @ rotation.T + entity.position
            planes = hull_planes(mesh)
            normals = planes[:, :3] @ rotation.T
            yield (
                vertices.min(axis=0),
                vertices.max(axis=0),
                normals,
                normals @ entity.position - planes[:, 3],
            )

    tops = list(hulls(support))
    best = -math.inf
    for lo, hi, normals, bounds in hulls(prop):
        for a, b, n, limits in tops:
            if np.any(lo[:2] > b[:2]) or np.any(hi[:2] < a[:2]) or b[2] - lo[2] <= best:
                continue
            # Variables are x, y, z on the prop, z on the support.
            rows = np.vstack(
                (
                    np.column_stack((normals, np.zeros(len(normals)))),
                    np.column_stack((n[:, :2], np.zeros(len(n)), n[:, 2])),
                )
            )
            solution = linprog(
                (0, 0, 1, -1),
                A_ub=rows,
                b_ub=np.r_[bounds, limits],
                bounds=(None, None),
                method="highs",
            )
            if solution.success:
                best = max(best, -solution.fun)
    if not math.isfinite(best):
        raise ValueError(f"{prop.id} has no supporting footprint over {support.id}.")
    return float(best)


def box_top(entity, x, y):
    """The top of a level box primitive over (x, y), or 0 off it."""
    from ..training.floors import covers, rows

    matrix = rows(entity.quaternion)
    if abs(matrix[2][2]) < 0.99 or not covers(entity, matrix, x, y):
        return 0.0
    return entity.position[2] + sum(
        abs(a) * s / 2 for a, s in zip(matrix[2], entity.size, strict=True)
    )


def quaternion_matrix(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
