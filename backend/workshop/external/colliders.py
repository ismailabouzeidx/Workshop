"""Convex collision shapes for imported scenes, and where a robot can stand.

MuJoCo collides convex shapes. Each part of an imported object becomes its convex
hull when it is a closed, nearly convex solid, a CoACD decomposition when it is a
clearly concave solid, and thin slabs behind its faces when it is an open shell
(single-sided walls and floors, or rooms modelled from the inside). Then adjacent
shapes merge while their combined hull adds less than a liter, so tiled floors
become a few slabs while doorways, gaps under tables and chair legs stay open.
CoACD only decomposes one closed mesh; merging separate objects is done here.
"""

import heapq
import itertools
import time

# Before coacd, always: coacd's wheel links its own C++ standard library and exports it, so
# torch's C++ code, loaded after it, binds to that copy and crashes the process (a
# segmentation fault on the first torch operation, even `torch.ones(2)`). The split keeps
# import sorting from moving coacd above it.
import torch  # noqa: F401

# isort: split
import coacd
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

# Parts whose bounding box diagonal is shorter than this never collide.
TINY = 0.04
# Open shells get this much thickness behind their visible side.
SHELL_THICKNESS = 0.05
# Space (m³) a merge may fill that neither shape covered: tile gaps, not doorways.
MERGE_VOLUME = 1e-3
MAX_HULL_VERTICES = 256
# Stored hulls keep their most spread-out vertices; bevelled cylinders have hundreds.
STORED_HULL_VERTICES = 64
MAX_SHELL_FACES = 512
MAX_SLABS = 48
MIN_HULL_VOLUME = 1e-6
# Larger parts (sky domes, backdrops) are scenery, never collision.
MAX_PART_SIZE = 200.0
# Parts smaller than this across keep their hull: a can's concavity is nothing to a robot.
MIN_DECOMPOSE = 0.4
# An object in more small pieces than this (a plant's leaves, pebbles, beads) collides as
# clumps, one hull per cell of CLUSTER meters, not as thousands of shapes to merge.
MANY_PIECES = 32
CLUSTER = 1.0
# Thin, wide shapes (floor tiles, wall pieces) may merge across objects; solids merge only
# within their own object, so clutter is never tried against neighbouring clutter.
SLAB_THICKNESS = 0.08
SLAB_WIDTH = 0.15


def hull_of(points):
    """Vertices of the convex hull of points, or None when they span no volume."""
    try:
        hull = ConvexHull(np.asarray(points, dtype=np.float64))
    except (QhullError, ValueError):
        return None
    if hull.volume < 1e-9:
        return None
    return hull.points[hull.vertices], float(hull.volume)


def shell_slabs(piece):
    """Thin convex slabs behind an open surface's faces (along -normal)."""
    if len(piece.faces) > MAX_SHELL_FACES:
        # Too detailed to slab face by face (terrain, sculpts): treat the whole part as
        # one slab when it is flat, otherwise leave it visual only.
        extent = np.sort(piece.extents)
        if extent[0] > max(0.02, 0.02 * extent[2]):
            return []
        groups = [np.arange(len(piece.faces))]
    else:
        grouped = set()
        groups = []
        for facet in piece.facets:
            groups.append(facet)
            grouped.update(facet.tolist())
        groups += [np.array([i]) for i in range(len(piece.faces)) if i not in grouped]
    slabs = []
    normals, areas = piece.face_normals, piece.area_faces
    for group in groups:
        normal = (normals[group] * areas[group, None]).sum(axis=0)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        points = piece.vertices[np.unique(piece.faces[group])]
        if len(group) > 1 and not planar_convex(points, normal, areas[group].sum()):
            # A non-convex outline (a wall with a doorway): one slab per triangle;
            # merging rebuilds the convex pieces.
            for face in group:
                corners = piece.vertices[piece.faces[face]]
                slab = hull_of(np.vstack([corners, corners - normals[face] * SHELL_THICKNESS]))
                if slab:
                    slabs.append(slab)
            continue
        slab = hull_of(np.vstack([points, points - normal * SHELL_THICKNESS]))
        if slab:
            slabs.append(slab)
    return slabs


def planar_convex(points, normal, area):
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    try:
        outline = ConvexHull(np.column_stack([points @ u, points @ v])).volume
    except (QhullError, ValueError):
        return True
    return area >= 0.98 * outline


def decompose(piece, threshold, seed, preprocess):
    parts = coacd.run_coacd(
        coacd.Mesh(piece.vertices, piece.faces),
        threshold=threshold,
        real_metric=True,
        max_convex_hull=16,
        seed=seed,
        resolution=2000,
        mcts_iterations=60,
        mcts_nodes=15,
        preprocess_mode=preprocess,
    )
    return [h for h in (hull_of(points) for points, _ in parts) if h]


def outward(piece, center):
    """Whether faces point away from the part's middle, as a solid's do."""
    facing = ((piece.triangles_center - center) * piece.face_normals).sum(axis=1)
    return float(facing @ piece.area_faces) > 0


def on_hull(piece, points):
    """Share of the surface lying on the convex hull: near 1 for convex objects."""
    hull = ConvexHull(points)
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    centers = piece.triangles_center
    distance = np.empty(len(centers))
    # Blocks of at most 32M products: a dense object against a hull of thousands of
    # facets would otherwise want gigabytes at once.
    step = max(1, (1 << 25) // max(len(offsets), 1))
    for start in range(0, len(centers), step):
        block = centers[start : start + step]
        distance[start : start + step] = (block @ normals.T + offsets).max(axis=1)
    tolerance = max(0.005, 0.02 * float(np.linalg.norm(piece.extents)))
    return float(piece.area_faces[np.abs(distance) <= tolerance].sum() / max(piece.area, 1e-12))


def clump_hulls(pieces):
    """One hull per meter-sized cell of small pieces: a plant's leaves or a bowl's fruit
    collide as a clump, not as thousands of shapes."""
    groups = {}
    for piece in pieces:
        cell = tuple(np.floor(piece.bounds.mean(axis=0) / CLUSTER).astype(int))
        groups.setdefault(cell, []).append(piece.vertices)
    return [h for h in (hull_of(np.vstack(group)) for group in groups.values()) if h]


def part_hulls(vertices, faces, *, threshold=0.03, seed=0, deadline=None, smallest=MIN_DECOMPOSE):
    """Convex point sets (with volumes) for one object's triangles. Pieces smaller than
    `smallest` meters across collide as their hull: a scene's ornaments need no more, but a
    bowl placed on its own must keep its hollow."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    hulls = []
    pieces = [
        (float(np.linalg.norm(piece.extents)), piece) for piece in mesh.split(only_watertight=False)
    ]
    pieces = [(size, piece) for size, piece in pieces if TINY <= size <= MAX_PART_SIZE]
    small = [piece for size, piece in pieces if size < smallest]
    if len(small) > MANY_PIECES:
        hulls.extend(clump_hulls(small))
        pieces = [(size, piece) for size, piece in pieces if size >= smallest]
    for size, piece in pieces:
        hull = hull_of(piece.vertices)
        if hull is None:
            hulls.extend(shell_slabs(piece))  # Flat: a floor, a wall or a pane.
            continue
        late = deadline is not None and time.monotonic() > deadline
        small = size < smallest
        if piece.is_watertight and piece.is_winding_consistent and piece.volume > 1e-9:
            # A closed solid facing outward. Closed meshes facing inward (rooms
            # modelled from inside) have negative volume and become shells below.
            if hull[1] <= 1.03 * piece.volume or late or small or len(piece.faces) > 50_000:
                hulls.append(hull)
            else:
                hulls.extend(decompose(piece, threshold, seed, "auto") or [hull])
        elif outward(piece, hull[0].mean(axis=0)):
            # Bevels and booleans often leave solids slightly open; treat them as
            # solids. Convex ones are their hull, others are repaired by CoACD.
            if small or len(piece.faces) > 50_000 or on_hull(piece, hull[0]) >= 0.9:
                hulls.append(hull)
            elif late:
                # Out of decomposition time: slabs keep doorways open where a
                # hull would fill them, unless the part is faceted into hundreds.
                hulls.extend(shell_slabs(piece) if slabbable(piece) else [hull])
            else:
                hulls.extend(decompose(piece, threshold, seed, "on") or [hull])
        else:
            hulls.extend(shell_slabs(piece) if slabbable(piece) else [hull])
    return hulls


def slabbable(piece):
    """Whether a shell is coarse enough to become one slab per facet: rooms and
    panels are; a finely modelled prop would become hundreds of slivers."""
    return len(piece.faces) <= MAX_SHELL_FACES and len(piece.facets) <= MAX_SLABS


def is_slab(points):
    """Thin and wide: a floor tile, a wall piece, a pane; never a prop."""
    extent = np.sort(points.max(axis=0) - points.min(axis=0))
    return extent[0] <= SLAB_THICKNESS and extent[1] >= SLAB_WIDTH


def merge_hulls(hulls, tolerance=MERGE_VOLUME, owners=None, deadline=None):
    """Greedily merge touching hulls whose union adds at most `tolerance` m³.

    With `owners` (one per hull), solids merge only within their own object and
    only slabs merge across objects, so a cluttered scene does not try every prop
    against its neighbours. Past `deadline`, what is merged so far is returned.
    """
    import rtree

    items = {i: hull for i, hull in enumerate(hulls)}
    owner = dict(enumerate(owners if owners is not None else [0] * len(hulls)))
    slab = {i: is_slab(points) for i, (points, _) in items.items()}
    index = rtree.index.Index(properties=rtree.index.Property(dimension=3))
    margin = 0.01

    def box(points):
        return (*(points.min(axis=0) - margin), *(points.max(axis=0) + margin))

    for i, (points, _) in items.items():
        index.insert(i, box(points))
    heap, order = [], itertools.count()

    def consider(i, after=-1):
        points, volume = items[i]
        for j in index.intersection(box(points)):
            if j == i or j <= after or j not in items:
                continue
            if owner[i] != owner[j] and not (slab[i] and slab[j]):
                continue
            other, other_volume = items[j]
            union = hull_of(np.vstack([points, other]))
            if union is None or len(union[0]) > MAX_HULL_VERTICES:
                continue
            added = union[1] - volume - other_volume
            if added <= tolerance:
                heapq.heappush(heap, (added, next(order), i, j, union))

    for i in list(items):
        if deadline is not None and time.monotonic() > deadline:
            break  # Time is up before merging starts: what we have is what we keep.
        consider(i, after=i)  # Each pair once.
    following = len(hulls)
    while heap:
        if deadline is not None and time.monotonic() > deadline:
            break
        _, _, i, j, union = heapq.heappop(heap)
        if i not in items or j not in items:
            continue
        owner[following] = owner[i] if owner[i] == owner[j] else -1
        slab[following] = slab[i] and slab[j]
        for k in (i, j):
            index.delete(k, box(items.pop(k)[0]))
        items[following] = union
        index.insert(following, box(union[0]))
        consider(following)
        following += 1
    # Slivers (a hull thinner than a millimeter, or smaller than a cubic centimeter) cannot
    # become closed collision solids; before, they vanished into their neighbours.
    return [
        (*thin(points, volume), owner[i])
        for i, (points, volume) in items.items()
        if volume >= MIN_HULL_VOLUME and (points.max(axis=0) - points.min(axis=0)).min() >= 1e-3
    ]


def fit_budget(hulls, extents, budget):
    """Keep at most `budget` hulls of (points, volume, owner): the smallest objects by
    `extents[owner]` fall back to one hull each, smallest first, so a cluttered scene
    loses collision detail on its ornaments rather than failing. Shapes merged across
    objects (owner -1) stay. Returns the hulls and the owners that were simplified."""
    by_owner = {}
    for index, (_, _, owner) in enumerate(hulls):
        if owner >= 0:
            by_owner.setdefault(owner, []).append(index)
    dropped, replacements = set(), {}
    for owner in sorted(by_owner, key=lambda o: extents[o]):
        if len(hulls) - len(dropped) + len(replacements) <= budget:
            break
        rows = by_owner[owner]
        if len(rows) < 2:
            continue
        union = hull_of(np.vstack([hulls[i][0] for i in rows]))
        if union is None:
            continue
        dropped.update(rows)
        replacements[owner] = (*thin(*union), owner)
    kept = [hull for index, hull in enumerate(hulls) if index not in dropped]
    return kept + list(replacements.values()), tuple(replacements)


def thin(points, volume, limit=STORED_HULL_VERTICES):
    """Keep `limit` farthest-apart hull vertices; the hull shrinks by millimeters."""
    if len(points) <= limit:
        return points, volume
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(limit - 1):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return hull_of(points[chosen]) or (points, volume)


# Thickness given to a hull whose points lie nearly in a plane (a rug, a thin board), so it
# encloses a volume MuJoCo can collide with.
FLAT_HULL = 0.004


def hull_mesh(points):
    """A closed, outward-wound triangle mesh of a convex point set. A set flat in one
    direction or two is first given FLAT_HULL of thickness along them."""
    points = np.asarray(points, dtype=float)
    try:
        mesh = trimesh.Trimesh(vertices=points, process=True).convex_hull
        if mesh.is_volume:
            return mesh
    except QhullError:  # Too few points off a line or a plane to start a hull.
        pass
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=True)
    for count in (1, 2):
        offsets = [np.zeros(3)]
        for axis in axes[3 - count :]:
            offsets = [o + sign * axis * FLAT_HULL / 2 for o in offsets for sign in (-1, 1)]
        try:
            mesh = trimesh.Trimesh(
                vertices=np.vstack([points + o for o in offsets]), process=True
            ).convex_hull
        except QhullError:
            continue
        if mesh.is_volume:
            return mesh
    # A point, or points that coincide: a small cube where they are.
    return trimesh.creation.box(extents=(FLAT_HULL,) * 3).apply_translation(points.mean(axis=0))


def column_floors(hulls, xs, ys, clearance, grounds=(), obstacles=()):
    """Lowest walkable top with `clearance` free space above it, per grid column.

    Each convex hull meets a vertical line in one height interval, found exactly
    from its half-spaces, so floors under walls or furniture are never mistaken
    for open space; sculpted ground (ground.Ground) is solid up to its height there.
    Tops must face up (normal z > 0.9). `obstacles` are hulls that block like the
    others but are never floor: things that move. NaN where there is none.
    """
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    spans = {}
    if grounds:
        from .ground import column_heights

        heights, level = column_heights(grounds, xs, ys)
        for cell in np.flatnonzero(np.isfinite(heights)):
            spans[int(cell)] = [(-np.inf, float(heights.flat[cell]), float(level.flat[cell]))]
    for (points, _), floor in [(h, True) for h in hulls] + [(h, False) for h in obstacles]:
        hull = ConvexHull(points)
        low, high = points.min(axis=0), points.max(axis=0)
        i0, i1 = np.searchsorted(xs, low[0]), np.searchsorted(xs, high[0], side="right")
        j0, j1 = np.searchsorted(ys, low[1]), np.searchsorted(ys, high[1], side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        a, b, c, d = hull.equations.T  # Unit outward normals: a·x + b·y + c·z + d <= 0.
        rest = np.outer(grid_x[i0:i1, j0:j1].ravel(), a)
        rest += np.outer(grid_y[i0:i1, j0:j1].ravel(), b) + d
        up, down, side = c > 1e-9, c < -1e-9, np.abs(c) <= 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = -rest / c
        tops = np.where(up, bound, np.inf)
        upper = tops.min(axis=1)
        lower = np.where(down, bound, -np.inf).max(axis=1)
        steep = c[tops.argmin(axis=1)] if floor else np.zeros(len(tops))
        inside = (upper > lower + 1e-6) & ~(rest[:, side] > 1e-9).any(axis=1)
        cells = (np.arange(i0, i1)[:, None] * len(ys) + np.arange(j0, j1)[None, :]).ravel()
        for cell, bottom, top, facing in zip(
            cells[inside], lower[inside], upper[inside], steep[inside], strict=True
        ):
            spans.setdefault(int(cell), []).append((bottom, top, facing))
    floors = np.full(len(xs) * len(ys), np.nan)
    for cell, column in spans.items():
        for _, top, facing in sorted(column, key=lambda span: span[1]):
            blocked = any(
                bottom < top + clearance and other > top + 1e-4 for bottom, other, _ in column
            )
            if facing > 0.9 and not blocked:
                floors[cell] = top
                break
    return floors.reshape(len(xs), len(ys))


# Spawns may lie on ground this steep (about 7°): the floor 0.4 m away may differ by
# 3 cm plus this much per meter.
SPAWN_SLOPE = 0.12


def spawn_candidates(
    hulls, focus, bounds, grounds=(), clearance=0.9, standing=0.55, limit=256, obstacles=()
):
    """Robot root positions on open floor, best first.

    A spot needs floor within 0.4 m around it at its height, or rising as gently as
    SPAWN_SLOPE, and none of `obstacles` (column_floors) there. Spawned robots face +X,
    so spots with room around them and two meters of floor ahead come first; within
    each group the ones closest to `focus` win.
    """
    from scipy.ndimage import distance_transform_edt

    (x0, y0, _), (x1, y1, _) = bounds
    step = max(0.1, max(x1 - x0, y1 - y0) / 200)
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    floor = column_floors(hulls, xs, ys, clearance, grounds, obstacles)
    reach = int(np.ceil(0.4 / step))
    good = np.isfinite(floor)
    padded = np.pad(floor, reach, constant_values=np.nan)
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            shifted = padded[reach + dx : reach + dx + len(xs), reach + dy : reach + dy + len(ys)]
            good &= np.abs(shifted - floor) < 0.03 + SPAWN_SLOPE * step * np.hypot(dx, dy)
    if not good.any():
        return np.empty((0, 3))
    room = distance_transform_edt(np.pad(good, 1))[1:-1, 1:-1] * step
    ahead = np.zeros(good.shape)
    for i in range(len(xs) - 2, -1, -1):
        ahead[i] = np.where(good[i] & good[i + 1], ahead[i + 1] + step, 0)
    spots = np.argwhere(good)
    rank = np.where(
        (room[good] >= 0.6) & (ahead[good] >= 2.0), 0, np.where(room[good] >= 0.6, 1, 2)
    )
    points = np.column_stack([xs[spots[:, 0]], ys[spots[:, 1]], floor[good] + standing])
    distance = np.linalg.norm(points[:, :2] - np.asarray(focus)[:2], axis=1)
    return points[np.lexsort((distance, rank))][:limit]


def pick_spawns(candidates, clear, count=1):
    """The first candidates `clear` accepts, at least 1 m apart."""
    chosen = []
    for point in candidates:
        if all(np.linalg.norm(point - other) >= 1.0 for other in chosen) and clear(point):
            chosen.append(point)
            if len(chosen) == count:
                break
    return tuple(tuple(round(float(v), 4) for v in point) for point in chosen)
