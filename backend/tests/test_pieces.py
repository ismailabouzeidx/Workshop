"""Lightening a dense model keeps its foliage as whole pieces instead of confetti."""

import numpy as np
import pytest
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
    few = quads(10, 0.1, 0.5)
    keep, scatter = mesh_pieces.thin(mesh_pieces.pieces(*few), few[3] - 2, 0.25, seed=1)
    assert keep.all() and not scatter.any()  # Ten cards are an object, not scatter.


def test_shares_cut_the_heaviest_first_and_keep_light_objects_whole():
    # Two dense trees, a bush and pebbles: only the trees give way, to one level.
    weights = [12_000_000, 11_000_000, 400_000, 5_000]
    floors = [w * 0.02 for w in weights]
    kept = mesh_pieces.shares(weights, floors, 3_000_000)
    assert kept.sum() == pytest.approx(3_000_000, rel=1e-6)
    assert kept[2:] == pytest.approx(weights[2:])
    assert kept[0] == pytest.approx(kept[1]) and kept[0] < 1_500_000
    # A scene already within budget keeps everything.
    assert mesh_pieces.shares(weights, floors, 30_000_000) == pytest.approx(weights)
    # Floors hold: an object that cannot be lightened keeps all of its triangles.
    kept = mesh_pieces.shares([2_000_000, 2_000_000], [2_000_000, 40_000], 3_000_000)
    assert kept == pytest.approx([2_000_000, 1_000_000])
    # And when even the floors overflow, there is no fit.
    assert mesh_pieces.shares([4_000_000, 10], [4_000_000, 1], 3_000_000) is None
