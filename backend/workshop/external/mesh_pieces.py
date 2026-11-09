"""Connected pieces of a mesh, so a dense model can be lightened without turning its
foliage into confetti: leaf sprigs, twigs and pebbles are thinned as whole pieces (the
survivors enlarged to keep their cover) while solid surfaces are left to an edge
collapse. Pure NumPy, shared by the Blender sandbox and the tests."""

import numpy as np

SCATTER_TRIANGLES = 32  # A piece this small, among at least SCATTER_PIECES, is scatter.
SCATTER_PIECES = 64
MERGE = 1e-4  # Vertices this close (meters) are one: glTF splits them at every seam.


def pieces(positions, loop_vertices, loop_starts, loop_totals, rounds=64):
    """The connected piece of every polygon: labels 0..n-1, or -1 for the polygons of a
    piece too wide to settle in `rounds` rounds of label propagation (a trunk, a floor),
    which callers treat as solid."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    loop_vertices = np.asarray(loop_vertices, dtype=np.int64)
    loop_starts = np.asarray(loop_starts, dtype=np.int64)
    loop_totals = np.asarray(loop_totals, dtype=np.int64)
    if not len(loop_starts):
        return np.zeros(0, dtype=np.int64)
    _, merged = np.unique(np.round(positions / MERGE).astype(np.int64), axis=0, return_inverse=True)
    merged = merged.reshape(-1)
    following = np.arange(len(loop_vertices)) + 1
    following[loop_starts + loop_totals - 1] = loop_starts
    edges = np.stack([merged[loop_vertices], merged[loop_vertices[following]]], axis=1)
    labels = np.arange(int(merged.max()) + 1)
    for _ in range(rounds):
        step = labels.copy()
        np.minimum.at(step, edges[:, 0], labels[edges[:, 1]])
        np.minimum.at(step, edges[:, 1], labels[edges[:, 0]])
        step = step[step]
        if np.array_equal(step, labels):
            break
        labels = step
    unsettled = labels[edges[:, 0]] != labels[edges[:, 1]]
    open_labels = np.unique(labels[edges[unsettled].reshape(-1)])
    per_polygon = labels[merged[loop_vertices[loop_starts]]]
    settled = ~np.isin(per_polygon, open_labels)
    compact = np.full(len(per_polygon), -1, dtype=np.int64)
    if settled.any():
        compact[settled] = np.unique(per_polygon[settled], return_inverse=True)[1].reshape(-1)
    return compact


def thin(labels, triangles, ratio, seed, small=SCATTER_TRIANGLES, many=SCATTER_PIECES):
    """Which polygons to keep so the scattered pieces fall to about `ratio` of their
    triangles: (keep per polygon, scatter per piece). Pieces of at most `small` triangles
    are scatter when there are at least `many` of them; each is kept or dropped whole,
    chosen with `seed` so every seed and copy of a model agrees."""
    labels = np.asarray(labels, dtype=np.int64)
    triangles = np.asarray(triangles, dtype=np.float64)
    count = int(labels.max()) + 1 if len(labels) else 0
    settled = labels >= 0
    size = np.bincount(labels[settled], weights=triangles[settled], minlength=count)
    scatter = (size > 0) & (size <= small)
    keep = np.ones(len(labels), dtype=bool)
    if scatter.sum() < many or ratio >= 1:
        return keep, np.zeros(count, dtype=bool)
    ids = np.flatnonzero(scatter)
    order = np.random.default_rng(seed).permutation(ids)
    dropped = np.zeros(count, dtype=bool)
    dropped[order[max(1, int(round(len(ids) * ratio))) :]] = True
    keep[settled] = ~dropped[labels[settled]]
    return keep, scatter


def enlarge(positions, loop_vertices, loop_starts, loop_totals, labels, keep, scatter, factor):
    """Positions with every kept scattered piece scaled by `factor` about its centre, so
    thinned foliage keeps its cover."""
    positions = np.array(positions, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(labels, dtype=np.int64)
    if factor == 1 or not len(labels) or not np.any(scatter):
        return positions
    kept = np.zeros(len(scatter), dtype=bool)
    kept[labels[keep & (labels >= 0)]] = True
    piece = np.full(len(positions), -1, dtype=np.int64)
    polygon_of_loop = np.repeat(np.arange(len(loop_starts)), np.asarray(loop_totals))
    piece[np.asarray(loop_vertices)] = labels[polygon_of_loop]
    chosen = np.flatnonzero((piece >= 0) & (scatter & kept)[np.maximum(piece, 0)])
    if not len(chosen):
        return positions
    centre = np.zeros((len(scatter), 3))
    np.add.at(centre, piece[chosen], positions[chosen])
    members = np.bincount(piece[chosen], minlength=len(scatter))[:, None]
    centre /= np.maximum(members, 1)
    positions[chosen] = centre[piece[chosen]] + factor * (positions[chosen] - centre[piece[chosen]])
    return positions


def shares(weights, floors, budget):
    """Triangles each group keeps so that together they fit `budget`: every group keeps
    at most one common level, so light groups stay whole and the heaviest give way
    first, none below its floor. None when even the floors exceed the budget."""
    weights = np.asarray(weights, dtype=np.float64)
    floors = np.minimum(np.asarray(floors, dtype=np.float64), weights)
    if weights.sum() <= budget:
        return weights
    if floors.sum() > budget:
        return None
    low, high = 0.0, float(weights.max())
    for _ in range(64):
        level = (low + high) / 2
        if np.clip(np.full_like(weights, level), floors, weights).sum() > budget:
            high = level
        else:
            low = level
    return np.clip(np.full_like(weights, low), floors, weights)
