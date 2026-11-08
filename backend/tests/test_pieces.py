"""Lightening a dense model keeps its foliage as whole pieces instead of confetti."""

import numpy as np
from workshop.external import mesh_pieces


def quads(count, size, spacing, offset=0.0):
    """`count` separate square cards (two triangles each) along x."""
    positions, loops, starts, totals = [], [], [], []
    for index in range(count):
        base = len(positions)
        x = offset + index * spacing
        positions += [(x, 0, 0), (x + size, 0, 0), (x + size, 0, size), (x, 0, size)]
        loops += [base, base + 1, base + 2, base, base + 2, base + 3]
        starts += [len(loops) - 6, len(loops) - 3]
        totals += [3, 3]
    return np.array(positions, float), np.array(loops), np.array(starts), np.array(totals)


def grid(side, offset):
    """One connected sheet of side×side quads, with the seam vertices duplicated as a
    glTF export does, so only merging coincident positions connects it."""
    positions, loops, starts, totals = [], [], [], []
    for i in range(side):
        for j in range(side):
            base = len(positions)
            positions += [
                (offset + i, j, 1),
                (offset + i + 1, j, 1),
                (offset + i + 1, j + 1, 1),
                (offset + i, j + 1, 1),
            ]
            loops += [base, base + 1, base + 2, base + 3]
            starts.append(len(loops) - 4)
            totals.append(4)
    return np.array(positions, float), np.array(loops), np.array(starts), np.array(totals)


def joined(*meshes):
    positions, loops, starts, totals = [], [], [], []
    for p, loop, s, t in meshes:
        starts += (np.asarray(s) + len(loops)).tolist()
        loops += (np.asarray(loop) + len(positions)).tolist()
        positions += np.asarray(p).tolist()
        totals += np.asarray(t).tolist()
    return np.array(positions), np.array(loops), np.array(starts), np.array(totals)


def test_pieces_tell_scattered_cards_from_a_seamed_sheet():
    cards = quads(100, 0.1, 0.5)
    sheet = grid(6, 100.0)
    mesh = joined(cards, sheet)
    labels = mesh_pieces.pieces(*mesh)
    assert labels.min() >= 0 and len(np.unique(labels)) == 101
    assert len(np.unique(labels[:200])) == 100 and len(np.unique(labels[200:])) == 1
    wide = mesh_pieces.pieces(*mesh, rounds=1)
    assert (wide[:200] >= 0).all() and (wide[200:] == -1).all()  # Unsettled: solid.


def test_thinning_drops_whole_pieces_and_enlarges_the_survivors():
    cards = quads(100, 0.1, 0.5)
    sheet = grid(6, 100.0)
    positions, loops, starts, totals = joined(cards, sheet)
    labels = mesh_pieces.pieces(positions, loops, starts, totals)
    keep, scatter = mesh_pieces.thin(labels, totals - 2, 0.25, seed=7)
    assert scatter.sum() == 100 and keep[200:].all()
    kept = np.unique(labels[:200][keep[:200]])
    assert len(kept) == 25 and keep[:200].sum() == 50  # Both triangles of a card go together.
    again, _ = mesh_pieces.thin(labels, totals - 2, 0.25, seed=7)
    assert np.array_equal(keep, again)
    moved = mesh_pieces.enlarge(positions, loops, starts, totals, labels, keep, scatter, 2.0)
    first = np.flatnonzero(keep[:200])[0] // 2 * 4
    assert np.allclose(np.ptp(moved[first : first + 4], axis=0), (0.2, 0, 0.2))
    assert np.allclose(
        moved[first : first + 4].mean(axis=0), positions[first : first + 4].mean(axis=0)
    )
    assert np.array_equal(moved[400:], positions[400:])  # The sheet is untouched.
    # Given the pieces' centres, the outermost cards of a cloud stay: a canopy's surface.
    ring = quads(100, 0.1, 0.5)
    rlabels = mesh_pieces.pieces(*ring)
    at = mesh_pieces.centres(ring[0], ring[1], ring[2], ring[3], rlabels)
    assert np.allclose(at[:, 0], 0.05 + 0.5 * np.arange(100))  # Each card's centre.
    keep, _ = mesh_pieces.thin(rlabels, ring[3] - 2, 0.2, seed=3, at=at)
    kept_cards = np.unique(rlabels[keep])
    assert len(kept_cards) == 20 and (kept_cards < 15).sum() + (kept_cards >= 85).sum() >= 16
    few = quads(10, 0.1, 0.5)
    keep, scatter = mesh_pieces.thin(mesh_pieces.pieces(*few), few[3] - 2, 0.25, seed=1)
    assert keep.all() and not scatter.any()  # Ten cards are an object, not scatter.
