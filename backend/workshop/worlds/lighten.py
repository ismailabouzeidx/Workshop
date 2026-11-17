"""Lighter versions of catalog models that hold more triangles than a placed model keeps.

A model is split as the Blender importer splits one it lightens (mesh_pieces): scattered
pieces (many small loose pieces: leaves, twigs, needles) and solid surfaces. Solid surfaces
are simplified by quadric edge collapse (fast-simplification), each vertex kept taking the UV
and normal of the vertex it started as. Edge collapse turns scattered pieces into confetti:
tree_small_02's leaves shrank to a third of their area before reaching the triangles asked
for, and with their open edges kept they gave up only a fifth of their triangles. So each
leaf (a scattered piece of a see-through material, as Poly Haven's leaves are) becomes two
triangles between four of its own vertices, its tip, base and widest points, grown back to
the leaf's area: a tree keeps every leaf at its size and texture, and every renderer draws
it alike (an alpha-cut card would be a rectangle to MuJoCo Warp's cameras). Other scattered
pieces, and leaves past their share, are thinned whole, the survivors enlarged to keep their
cover. Scattered pieces draw but do not collide, so the trunk collides and a robot passes
under the branches, as in Blender scenes.
"""

import threading
from dataclasses import replace

import numpy as np

from ..external import mesh_pieces

# fast-simplification works on one mesh held module-wide: one simplification at a time.
SIMPLIFYING = threading.Lock()
# Scattered pieces of a see-through material with at most this many triangles are leaves,
# and those of at most QUAD_TRIANGLES become quads: bigger ones are sprigs of several leaves,
# whose quad (tree_small_02's) showed the atlas's black between the leaves over half its area.
LEAF_TRIANGLES = 400
QUAD_TRIANGLES = 64
# Leaves' quads keep at most this share of a lightened model's triangles, past it thinned;
# solid surfaces keep at least SOLID_SHARE (or all they have); the rest is for the scatter.
LEAF_SHARE = 0.6
SOLID_SHARE = 0.3
# A solid surface of many small pieces (island_tree_02's 5,541 branches) keeps at least this
# share of its triangles, and leaves at least LEAF_FLOOR of theirs, though the model then
# holds more than asked: collapsed further, its branches flattened into dark blades.
SOLID_FLOOR = 0.3
LEAF_FLOOR = 0.25
# How much a leaf's quad may grow to keep the leaf's area.
MAX_GROWTH = 2.0


def lightened(parts, triangles, seed=0):
    """`parts` (convert.Part) with about `triangles` triangles in all, each split into its
    solid surfaces and, marked "foliage" in its material, its scattered pieces. Leaves'
    quads come first, up to their share; then solid surfaces, collapsed only past theirs;
    then the other scattered pieces, thinned to what is left. A model can stay heavier than
    asked: edge collapse may stop short, and SOLID_FLOOR and LEAF_FLOOR hold."""
    if sum(len(part.faces) for part in parts) <= triangles:
        return parts
    split = [divided(part) for part in parts]
    leaves = sum(len(leaf.faces) for _, leaf, _ in split)
    solids = sum(len(solid.faces) for solid, _, _ in split)
    loose = sum(len(scatter.faces) for _, _, scatter in split)
    floor = sum(solid.floor for solid, _, _ in split)
    if leaves + solids + loose > triangles:
        share = max(
            triangles - solids - loose,
            LEAF_SHARE * max(triangles - floor, 0),
            LEAF_FLOOR * leaves,
        )
        if leaves > share:
            split = [
                (solid, thinned(leaf, share / leaves, seed), scatter)
                for solid, leaf, scatter in split
            ]
            leaves = sum(len(leaf.faces) for _, leaf, _ in split)
        kept = min(solids, max(triangles - leaves - loose, floor, SOLID_SHARE * triangles))
        ratio = kept / max(solids, 1)
        split = [
            (collapsed(solid, max(4, int(len(solid.faces) * ratio), solid.floor)), leaf, scatter)
            for solid, leaf, scatter in split
        ]
        ratio = max(triangles - leaves - kept, 0) / max(loose, 1)
        split = [(solid, leaf, thinned(scatter, ratio, seed)) for solid, leaf, scatter in split]
    out = []
    for solid, leaf, loose in split:
        foliage = joined(leaf, loose)
        if len(solid.faces):
            out.append(solid)
        if len(foliage.faces):
            out.append(replace(foliage, material={**foliage.material, "foliage": True}))
    return out


def divided(part):
    """(solid surfaces, leaves as quads, other scattered pieces), the last two with a piece
    label for each face ("pieces")."""
    count = len(part.faces)
    labels = mesh_pieces.pieces(
        part.vertices, part.faces.ravel(), np.arange(0, 3 * count, 3), np.full(count, 3)
    )
    leafy = bool(part.material.get("blend") or part.material.get("cutout"))
    loose = single = np.zeros(count, bool)
    if (labels >= 0).any():
        sizes = np.bincount(labels[labels >= 0])
        small = (
            (sizes >= 3) & (sizes <= LEAF_TRIANGLES)
            if leafy
            else ((sizes > 0) & (sizes <= mesh_pieces.SCATTER_TRIANGLES))
        )
        if small.sum() >= mesh_pieces.SCATTER_PIECES:
            size = sizes[np.maximum(labels, 0)]
            loose = (labels >= 0) & small[np.maximum(labels, 0)]
            single = loose & (size <= QUAD_TRIANGLES) if leafy else single
    leaves, folded = quads(part, labels, single)
    solid = subset(part, ~loose)
    # Many small pieces left solid (branches) keep SOLID_FLOOR of their triangles.
    pieces = np.unique(labels[~loose & (labels >= 0)])
    small = len(pieces) and np.median(np.bincount(labels[~loose & (labels >= 0)])[pieces])
    many = len(pieces) >= mesh_pieces.SCATTER_PIECES and small <= LEAF_TRIANGLES
    solid.floor = int(SOLID_FLOOR * len(solid.faces)) if many else 0
    return solid, leaves, subset(part, folded | (loose & ~single), labels)


def quads(part, labels, loose):
    """Each leaf (the pieces `loose` marks) as two triangles: its tip and base (its ends
    along its longest axis) joined to its two widest points, grown about its middle to the
    leaf's area and facing as the leaf does. Returns the quads and the faces of leaves that
    make no quad (folded or too thin), which stay as they are."""
    if not loose.any():
        return subset(part, loose, np.zeros(len(part.faces), np.int64)), loose
    faces = part.faces[loose]
    ids, leaf_of_face = np.unique(labels[loose], return_inverse=True)
    leaf_of_face = leaf_of_face.reshape(-1)
    k = len(ids)
    vertex_leaf = np.full(len(part.vertices), -1)
    vertex_leaf[faces.ravel()] = np.repeat(leaf_of_face, 3)
    members = np.flatnonzero(vertex_leaf >= 0)
    leaf = vertex_leaf[members]
    points = part.vertices[members]
    count = np.bincount(leaf, minlength=k).astype(float)
    middle = np.stack([np.bincount(leaf, points[:, i], k) for i in range(3)], 1) / count[:, None]
    offset = points - middle[leaf]
    spread = np.empty((k, 3, 3))
    for i in range(3):
        for j in range(3):
            spread[:, i, j] = np.bincount(leaf, offset[:, i] * offset[:, j], k)
    axes = np.linalg.eigh(spread)[1]  # Columns by ascending spread.
    along = (offset * axes[leaf, :, 2]).sum(axis=1)
    across = (offset * axes[leaf, :, 1]).sum(axis=1)

    def extreme(values, highest):
        order = np.lexsort((values, leaf))
        ends = np.flatnonzero(np.diff(leaf[order])) + 1
        chosen = np.r_[ends - 1, len(order) - 1] if highest else np.r_[0, ends]
        return members[order[chosen]]

    corners = np.stack(
        [
            extreme(along, True),
            extreme(across, False),
            extreme(along, False),
            extreme(across, True),
        ],
        axis=1,
    )  # Tip, one side, base, the other side.
    tip, side, base, other = (part.vertices[corners[:, i]] for i in range(4))
    first = np.cross(side - tip, base - tip)
    second = np.cross(base - tip, other - tip)
    area = 0.5 * (np.linalg.norm(first, axis=1) + np.linalg.norm(second, axis=1))
    # The two sides lie either side of the tip-base line: the quad is not folded over.
    good = ((first * second).sum(axis=1) > 0) & (area > 1e-12)
    good &= (np.diff(np.sort(corners, axis=1), axis=1) > 0).all(axis=1)
    corner = part.vertices[faces]
    leaf_area = np.bincount(
        leaf_of_face,
        0.5
        * np.linalg.norm(
            np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
        ),
        k,
    )
    growth = np.clip(np.sqrt(leaf_area / np.maximum(area, 1e-12)), 1.0, MAX_GROWTH)
    facing = np.stack([np.bincount(leaf, part.normals[members][:, i], k) for i in range(3)], 1)
    flip = (first * facing).sum(axis=1) < 0
    corners, middle, growth, flip = corners[good], middle[good], growth[good], flip[good]
    vertices = middle[:, None] + growth[:, None, None] * (part.vertices[corners] - middle[:, None])
    order = np.where(flip[:, None], [0, 2, 1, 0, 3, 2], [0, 1, 2, 0, 2, 3])
    quad_faces = (4 * np.arange(len(corners))[:, None] + order).reshape(-1, 3)
    made = replace(
        part,
        vertices=vertices.reshape(-1, 3),
        normals=part.normals[corners].reshape(-1, 3),
        faces=quad_faces,
        uv=None if part.uv is None else part.uv[corners].reshape(-1, 2),
    )
    made.pieces = np.repeat(np.arange(len(corners)), 2)
    folded = loose.copy()
    folded[np.flatnonzero(loose)[good[leaf_of_face]]] = False
    return made, folded


def thinned(part, ratio, seed):
    """`part`'s pieces (its "pieces" labels) thinned whole to about `ratio` of them, the
    survivors enlarged about their middles to keep their cover, as the Blender importer
    thins them."""
    if ratio >= 1 or not len(part.faces):
        return part
    labels = part.pieces
    keep, scatter = mesh_pieces.thin(
        labels, np.ones(len(labels)), ratio, seed, small=np.inf, many=1
    )
    count = len(labels)
    vertices = mesh_pieces.enlarge(
        part.vertices,
        part.faces.ravel(),
        np.arange(0, 3 * count, 3),
        np.full(count, 3),
        labels,
        keep,
        scatter,
        min(3.0, max(ratio, 1e-6) ** -0.5),
    )
    return subset(replace(part, vertices=vertices), keep, labels)


def joined(first, second):
    """Two parts of one material as one, keeping their piece labels."""
    if not len(second.faces):
        return first
    if not len(first.faces):
        return second
    uv = None if first.uv is None or second.uv is None else np.vstack([first.uv, second.uv])
    made = replace(
        first,
        vertices=np.vstack([first.vertices, second.vertices]),
        normals=np.vstack([first.normals, second.normals]),
        faces=np.vstack([first.faces, second.faces + len(first.vertices)]),
        uv=uv,
    )
    made.pieces = np.r_[first.pieces, second.pieces + first.pieces.max() + 1]
    return made


def subset(part, mask, labels=None):
    """`part` with only the faces `mask` marks and the vertices they use; with `labels`, the
    faces' piece labels go along as "pieces"."""
    used, local = np.unique(part.faces[mask], return_inverse=True)
    made = replace(
        part,
        vertices=part.vertices[used],
        normals=part.normals[used],
        faces=local.reshape(-1, 3),
        uv=None if part.uv is None else part.uv[used],
    )
    made.pieces = np.zeros(0, np.int64) if labels is None else np.asarray(labels)[mask]
    return made


def collapsed(part, target):
    """`part` simplified toward `target` triangles by quadric edge collapse."""
    import fast_simplification

    if len(part.faces) <= target:
        return part
    with SIMPLIFYING:
        points, faces, collapses = fast_simplification.simplify(
            part.vertices, part.faces, target_count=target, return_collapses=True
        )
    # Each vertex kept is the first of those collapsed into it, in their original order (as
    # the library compacts its result): follow the collapses to their survivors.
    survivor = np.arange(len(part.vertices))
    if len(collapses):
        survivor[collapses[:, 1]] = collapses[:, 0]
    while True:
        jumped = survivor[survivor]
        if np.array_equal(jumped, survivor):
            break
        survivor = jumped
    mapped = survivor[part.faces]
    live = (
        (mapped[:, 0] != mapped[:, 1])
        & (mapped[:, 1] != mapped[:, 2])
        & (mapped[:, 0] != mapped[:, 2])
    )
    origin = np.unique(mapped[live])
    if len(origin) != len(points):
        raise RuntimeError("fast-simplification's result does not follow its collapses.")
    normals = part.normals[origin]
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return replace(
        part,
        vertices=np.asarray(points, float),
        normals=normals / np.where(lengths > 0, lengths, 1.0),
        faces=np.asarray(faces, np.int64),
        uv=None if part.uv is None else part.uv[origin],
    )
