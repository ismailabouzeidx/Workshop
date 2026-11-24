"""A model's own UV layout judged for the lightmap, without Blender."""

import numpy as np
from workshop.external import uv_layouts


def grid(n, scale=1.0):
    """An n×n planar grid of quads split into triangles, with UVs filling the unit square
    (or `scale` of it); positions, corners, corner UVs and triangle areas."""
    xs, ys = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    positions = np.stack([xs.ravel(), ys.ravel(), np.zeros((n + 1) ** 2)], axis=1).astype(float)
    corners = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = (
                i * (n + 1) + j,
                (i + 1) * (n + 1) + j,
                (i + 1) * (n + 1) + j + 1,
                i * (n + 1) + j + 1,
            )
            corners += [[a, b, c], [a, c, d]]
    corners = np.array(corners)
    uv = positions[corners][:, :, :2] / n * scale
    return positions, corners, uv, np.full(len(corners), 0.5)


def test_welding_joins_split_vertices_but_never_collapses_a_face():
    positions, corners, _, _ = grid(2)
    # glTF-style: the second triangle of each quad gets its own copies of the vertices.
    split = np.concatenate([positions, positions])
    doubled = corners.copy()
    doubled[1::2] += len(positions)
    welded = uv_layouts.weld_corners(split, doubled)
    assert np.array_equal(welded, corners)
    # A sliver thinner than the merge distance keeps its own corners.
    sliver = np.array([[0, 0, 0], [1e-6, 0, 0], [0, 1, 0]])
    assert np.array_equal(uv_layouts.weld_corners(sliver, [[0, 1, 2]]), [[0, 1, 2]])


def test_components_join_chains_and_keep_groups_apart():
    labels = uv_layouts.components(6, [0, 1, 4], [1, 2, 5])
    assert labels.tolist() == [0, 0, 0, 3, 4, 4]
    assert uv_layouts.components(3, [], []).tolist() == [0, 1, 2]


def test_islands_follow_exact_uv_agreement_across_edges():
    positions, corners, uv, _ = grid(2)
    assert len(np.unique(uv_layouts.islands(corners, uv))) == 1
    # A seam down the middle of the UV layout splits it in two.
    torn = uv.copy()
    torn[positions[corners][:, :, 0].min(axis=1) >= 1] += [0.1, 0.0]
    assert len(np.unique(uv_layouts.islands(corners, torn))) == 2
    # Edge collapse leaves corners around a vertex slightly apart; snapping rejoins them.
    jittered = uv + np.arange(len(corners))[:, None, None] * 1e-5
    assert len(np.unique(uv_layouts.islands(corners, jittered))) == len(corners)
    snapped = uv_layouts.snap_uvs(corners, jittered)
    assert len(np.unique(uv_layouts.islands(corners, snapped))) == 1
    assert np.abs(snapped - uv).max() < 1e-4
    # Genuinely different UVs at one vertex (a seam) stay apart.
    assert np.array_equal(uv_layouts.snap_uvs(corners, torn), torn)


def test_own_layout_keeps_clean_layouts_and_marks_faces_outside_the_square():
    positions, corners, uv, areas = grid(8)
    own = uv_layouts.own_layout(uv, corners, areas, density=50, min_texels=4)
    assert own is not None and np.array_equal(own, uv)
    # Faces pushed outside the square (a tiled texture region) are unwrapped afresh
    # while the rest keep the layout, until they are most of it.
    pushed = uv.copy()
    pushed[5:45] += 1.5
    own = uv_layouts.own_layout(pushed, corners, areas, density=50, min_texels=4)
    assert np.isnan(own[5:45]).all() and np.isfinite(np.delete(own, range(5, 45), 0)).all()
    pushed[45:80] += 1.5
    assert uv_layouts.own_layout(pushed, corners, areas, density=50, min_texels=4) is None


def test_own_layout_rejects_tiled_degenerate_and_too_fine_layouts():
    positions, corners, uv, areas = grid(4)
    assert uv_layouts.own_layout(uv * 3, corners, areas, 50, 4) is None  # Tiled texture.
    assert uv_layouts.own_layout(np.zeros_like(uv), corners, areas, 50, 4) is None
    squeezed = uv.copy()
    squeezed[:2, :, 0] = 0.3  # Two faces of 32 collapse to a line: 6% starved.
    assert uv_layouts.own_layout(squeezed, corners, areas, 50, 4) is None
    # Every face its own island: 32 islands over 16 m² at 50 texels/m is fine...
    apart = uv + np.arange(len(corners))[:, None, None] * 1e-4
    assert uv_layouts.own_layout(apart, corners, areas, 50, 4) is not None
    # ...but over 16 cm² it is too fine for four texels per island.
    assert uv_layouts.own_layout(apart, corners, areas / 10000, 50, 4) is None
    assert uv_layouts.own_layout(uv[:0], corners[:0], areas[:0], 50, 4) is None


def test_atlas_grows_until_islands_keep_their_texel_density():
    # Half the asked texels at 1024²: the side doubles, which quadruples the texels.
    assert uv_layouts.grown_size(filled=500_000, wanted=1_000_000, size=1024, largest=2048) == 2048
    # Already most of them, or at the largest side, or nothing measured: unchanged.
    assert uv_layouts.grown_size(850_000, 1_000_000, 1024, 2048) == 1024
    assert uv_layouts.grown_size(100_000, 1_000_000, 2048, 2048) == 2048
    assert uv_layouts.grown_size(0, 1_000_000, 512, 2048) == 512
    # A fifth of the texels wants a side 2.24 times longer: the next power of two.
    assert uv_layouts.grown_size(200_000, 1_000_000, 256, 2048) == 1024


def test_triangles_whose_texel_baked_black_are_found():
    lit = np.zeros((8, 8), bool)
    lit[4:, :] = True  # Only the top half of the image (rows from the bottom) holds light.
    uv = np.array(
        [
            [[0.1, 0.8], [0.3, 0.8], [0.2, 0.9]],  # Centroid in the lit half.
            [[0.1, 0.1], [0.3, 0.1], [0.2, 0.2]],  # Centroid in the black half.
            [[0.9, 0.45], [1.0, 0.45], [0.95, 0.55]],  # Straddles the boundary: lit row 3.
        ]
    )
    assert uv_layouts.black_triangles(lit, uv, 8).tolist() == [False, True, True]


def test_tile_offsets_are_distinct_cells_clear_of_the_unit_square():
    offsets = np.array([uv_layouts.tile_offset(i) for i in range(200)])
    assert len(np.unique(offsets, axis=0)) == 200
    assert (offsets[:, 0] >= 2).all() and (offsets % 2 == 0).all()


def test_packed_density_fills_the_atlas_with_every_islands_margin():
    texels = 0.5 * 2048**2
    # One island: the density at which it and its margin fill the texels exactly.
    density = uv_layouts.packed_density([(100.0, 1)], texels)
    assert np.isclose((np.sqrt(100 * density**2) + uv_layouts.MARGIN) ** 2, texels)
    # The same area cut into many islands gets less, as their margins take the rest.
    assert uv_layouts.packed_density([(100.0, 100_000)], texels) < 0.6 * density
    # Margins alone overflowing leave no density; nothing to pack leaves no limit.
    assert uv_layouts.packed_density([(1.0, 600_000)], texels) == 0
    assert uv_layouts.packed_density([], texels) == np.inf


def test_a_big_ground_keeps_live_lighting_so_the_forest_on_it_gets_texels():
    texels = 0.5 * 2048**2
    # The hilly forest: an 80 m ground beside 50 trees and their 200,000 scattered sprigs.
    items = [(0, 6400.0, 2000)]
    items += [(1 + tree, 10.0, 40) for tree in range(50)]
    items += [(51, 150.0, 200_000)]
    density, parts, fine = uv_layouts.fit_lightmap(items, 50, texels, 4)
    assert parts == [0]  # Even half the density would not fit the ground's area.
    assert fine == [51]  # The sprigs would get under 4 texels each.
    assert density > 40  # The trees keep most of the 50 texels per meter they ask for.
    # With the ground and sprigs baked, everything got about 16 texels per meter.
    assert uv_layouts.packed_density([item[1:] for item in items[1:-1]], texels) > 40
    assert uv_layouts.packed_density([item[1:] for item in items], texels) < 20


def test_a_scene_that_fits_bakes_whole_at_its_full_density():
    texels = 0.5 * 2048**2
    room = [(0, 40.0, 4), (1, 60.0, 6), (2, 5.0, 120)]
    assert uv_layouts.fit_lightmap(room, 50, texels, 4) == (50, [], [])
    # A lone ground is never left out: it bakes at what the atlas can give it.
    density, parts, fine = uv_layouts.fit_lightmap([(0, 6400.0, 2000)], 50, texels, 4)
    assert parts == [] and fine == [] and 15 < density < 20


def test_the_finest_items_go_first_when_their_margins_alone_would_fill_the_atlas():
    texels = 0.5 * 2048**2
    # 600,000 sprigs' margins outgrow the atlas on their own; rocks and trunks stay.
    sprigs = [(index, 2.0, 10_000) for index in range(60)]
    solids = [(60 + index, 20.0, 30) for index in range(40)]
    assert uv_layouts.packed_density([item[1:] for item in sprigs + solids], texels) == 0
    density, parts, fine = uv_layouts.fit_lightmap(sprigs + solids, 50, texels, 4)
    assert parts == [] and sorted(fine) == list(range(60)) and 45 < density <= 50
