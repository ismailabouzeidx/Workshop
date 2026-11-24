"""A model's own UV layout, judged and prepared for reuse as lightmap islands.

Scanned models carry one non-overlapping UV layout per material, so each enters the
lightmap as its own few islands where Blender's angle-based unwrap would make one per
triangle. Blender's packer connects islands through mesh edges whose UVs agree exactly,
so coincident vertices are welded first (glTF splits them at every seam) and UVs that an
edge collapse pulled slightly apart are snapped together. Pure NumPy, shared by the
Blender sandbox and the tests."""

import math
from collections import Counter

import numpy as np

MERGE = 1e-4  # Vertices this close (meters) are one.
SNAP = 1e-4  # UVs this close around one vertex are one.
REACH = 1 / 64  # How far past the unit square a layout may reach.
STARVED = 1 / 16  # A face with this share of the layout's mean texel density, or less.
# Starved faces stay in a layout and read their neighbours' texels, so they may cover no
# more than this share of its surface; faces that leave it (outside the square, or
# overlapping others) are unwrapped afresh, and only when they are most of the layout is
# the whole layout set aside for Blender's unwrap.
STARVED_SHARE = 0.02
LOST_SHARE = 0.5


def weld_corners(positions, corners, merge=MERGE):
    """Face corners pointing at the first vertex within `merge` of theirs, except where
    that would give a face two equal corners."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    corners = np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    _, first, inverse = np.unique(
        np.round(positions / merge).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    welded = first[inverse.reshape(-1)][corners]
    distinct = (
        (welded[:, 0] != welded[:, 1])
        & (welded[:, 1] != welded[:, 2])
        & (welded[:, 0] != welded[:, 2])
    )
    return np.where(distinct[:, None], welded, corners)


def components(count, a, b):
    """The smallest member of each connected group among `count` nodes joined by the
    pairs (a, b)."""
    parent = np.arange(count)
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    while True:
        low, high = np.minimum(parent[a], parent[b]), np.maximum(parent[a], parent[b])
        hook = low < high
        if not hook.any():
            return parent
        np.minimum.at(parent, high[hook], low[hook])
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped


def snap_uvs(corners, uv, tolerance=SNAP):
    """The (n, 3, 2) corner UVs with those around one vertex pulled to their mean where
    they differ by at most `tolerance`, so an edge-collapsed model's islands connect."""
    corners = np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    flat = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    vertex = corners.reshape(-1)
    order = np.lexsort((flat[:, 0], vertex))
    v, u = vertex[order], flat[order]
    pairs = []
    for step in range(1, 64):
        if step >= len(v):
            break
        close = (v[step:] == v[:-step]) & (np.abs(u[step:] - u[:-step]).max(axis=1) <= tolerance)
        hits = np.flatnonzero(close)
        if not len(hits):
            break
        pairs.append((order[hits], order[hits + step]))
    if not pairs:
        return flat.reshape(-1, 3, 2)
    labels = components(
        len(flat), np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
    )
    sums, counts = np.zeros((len(flat), 2)), np.zeros(len(flat))
    np.add.at(sums, labels, flat)
    np.add.at(counts, labels, 1)
    return (sums[labels] / counts[labels, None]).reshape(-1, 3, 2)


def _shared_edges(corners, uv):
    """Pairs of faces that share a mesh edge, with how far their UVs disagree along it."""
    corners = np.asarray(corners, dtype=np.int64).reshape(-1, 3)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    va, vb = corners, np.roll(corners, -1, axis=1)
    ua, ub = uv, np.roll(uv, -1, axis=1)
    swap = va > vb
    low, high = np.where(swap, vb, va), np.where(swap, va, vb)
    ends = np.where(swap[..., None], np.concatenate([ub, ua], -1), np.concatenate([ua, ub], -1))
    key = (low * (int(corners.max(initial=0)) + 1) + high).reshape(-1)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    ends = ends.reshape(-1, 4)[order]
    gap = np.abs(ends[1:] - ends[:-1]).max(axis=1)
    faces = order // 3
    return faces[:-1][same], faces[1:][same], gap[same]


def islands(corners, uv):
    """Each face's island label, connecting faces across edges whose UVs agree exactly,
    as Blender's packer does."""
    corners = np.asarray(corners).reshape(-1, 3)
    a, b, gap = _shared_edges(corners, uv)
    joined = gap == 0
    return components(len(corners), a[joined], b[joined])


def own_layout(uv, corners, areas, density, min_texels):
    """A material's own UV layout as lightmap islands: the (n, 3, 2) corner UVs with NaN
    on the faces that reach outside the unit square, or None when the layout is unusable.

    Unusable means no texels at all, more than STARVED_SHARE of the surface starved of
    texels (degenerate or badly squeezed UVs), more than LOST_SHARE of it outside the
    square, or islands finer than `min_texels` each at `density` texels per meter, whose
    packing margins would crowd out the lightmap. Overlaps need Blender's exact test and
    are judged after, against the same LOST_SHARE together with the faces outside.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    areas = np.asarray(areas, dtype=np.float64).reshape(-1)
    total = float(areas.sum())
    if not len(uv) or total <= 0:
        return None
    inside = np.isfinite(uv).all(axis=(1, 2)) & (uv >= -REACH).all(axis=(1, 2))
    inside &= (uv <= 1 + REACH).all(axis=(1, 2))
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    uv_areas = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    mean = float(uv_areas[inside].sum()) / max(float(areas[inside].sum()), 1e-12)
    starved = inside & (uv_areas < STARVED * mean * areas)
    if (
        mean <= 0
        or float(areas[starved].sum()) > STARVED_SHARE * total
        or float(areas[~inside].sum()) > LOST_SHARE * total
    ):
        return None
    kept = np.flatnonzero(inside)
    count = len(np.unique(islands(np.asarray(corners).reshape(-1, 3)[kept], uv[kept])))
    if float(areas[inside].sum()) * density**2 < min_texels * count:
        return None
    return np.where(inside[:, None, None], uv, np.nan)


# Islands keep at least this share of the texels their surface asks for; below it the
# atlas grows, since Blender's packer shrinks a layout to fit rather than overflow.
KEEP_DENSITY = 0.8


def grown_size(filled, wanted, size, largest, keep=KEEP_DENSITY):
    """The atlas side that gives islands covering `filled` texels of a `size`² atlas the
    `wanted` texels their surface asks for, or `size` when they already have `keep` of it
    or the `largest` side is reached. The packed layout fills the same share of any
    side, so texels grow with the side squared."""
    if filled <= 0 or wanted <= 0 or filled >= keep * wanted or size >= largest:
        return size
    side = size * math.sqrt(wanted / filled)
    return int(min(largest, 2 ** math.ceil(math.log2(side))))


def black_triangles(lit, uv, size):
    """Mask of triangles whose texel at their UV centroid holds no light in a baked
    `size`² image, read as `lit[row, column]` with rows from the bottom as Blender
    stores pixels. An island thinner than a texel covers no texel centre, so Cycles
    leaves it black; such triangles keep live lighting instead."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    centre = uv.mean(axis=1)
    column = np.clip((centre[:, 0] * size).astype(int), 0, size - 1)
    row = np.clip((centre[:, 1] * size).astype(int), 0, size - 1)
    return ~np.asarray(lit, dtype=bool)[row, column]


# Texels around each island in a packed layout (pack_islands' margin), and the share of
# an atlas's texel density below which its largest surfaces keep live lighting instead.
MARGIN = 2.0
LEAST_DENSITY = 0.5


def packed_density(items, texels):
    """The texel density (per meter) at which `items`, (area m², islands) pairs, fill
    `texels` with every island padded by MARGIN; 0 when the margins alone overflow.

    n islands sharing A m² at d texels per meter each take (√(A·d²/n) + MARGIN)², so
    together A·d² + 2·MARGIN·d·√(A·n) + MARGIN²·n."""
    a = sum(area for area, _ in items)
    b = 2 * MARGIN * sum(math.sqrt(area * count) for area, count in items)
    c = MARGIN**2 * sum(count for _, count in items) - texels
    if a <= 0:
        return math.inf
    if c >= 0:
        return 0.0
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def fit_lightmap(items, density, texels, min_texels, least=LEAST_DENSITY):
    """What one atlas of `texels` can bake, from `items`: (part, area m², islands).

    When the surfaces' area does not fit at `least` of `density`, the largest parts keep
    live lighting first, one at a time (a sculpted ground or a hall floor would starve
    everything else). Then the finest items keep live lighting too, finest first, until
    every island left gets `min_texels` at the density left: a forest's sprigs would
    otherwise take the atlas in margins. Returns that density, the parts left out whole
    and the indices of the items left out."""
    kept, parts = list(range(len(items))), []
    while True:
        areas = Counter()
        for index in kept:
            areas[items[index][0]] += items[index][1]
        if len(areas) < 2 or sum(areas.values()) * (least * density) ** 2 <= texels:
            break
        part = max(areas, key=areas.get)
        parts.append(part)
        kept = [index for index in kept if items[index][0] != part]
    # Leaving out the finest items raises the density for the coarser rest, so whether
    # the finest one kept resolves only improves along this order: bisect for the most kept.
    order = sorted(kept, key=lambda index: items[index][1] / items[index][2])

    def reach(start):
        return min(density, packed_density([items[i][1:] for i in order[start:]], texels))

    low, high = 0, len(order)
    while low < high:
        middle = (low + high) // 2
        finest = items[order[middle]]
        if finest[1] * reach(middle) ** 2 >= min_texels * finest[2]:
            high = middle
        else:
            low = middle + 1
    return reach(low), parts, order[:low]


def tile_offset(index):
    """Where layout `index` sits before packing: its own cell of a grid two units apart,
    clear of the unit square where Blender's unwrap puts the other islands."""
    return np.array([2.0 + 2.0 * (index % 32), 2.0 * (index // 32)])
