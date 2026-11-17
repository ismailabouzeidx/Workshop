"""Heavy catalog models lightened to the triangles a placement keeps: leaves as quads that keep
their size and texture, the rest by edge collapse, and the converter's limits."""

import json

import numpy as np
import pytest
import trimesh
from PIL import Image
from workshop.worlds import convert, lighten
from workshop.worlds.convert import Part


def area(vertices, faces):
    edges = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
    )
    return 0.5 * np.linalg.norm(edges, axis=1).sum()


def leaf_part(count=300, seed=1):
    """`count` curled, pointed leaves of 16 triangles each, every one's UVs in its own cell of
    a 20 × 20 atlas, scattered through a canopy."""
    rng = np.random.default_rng(seed)
    along, across = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 3), indexing="ij")
    half = 0.5 * np.sqrt(1 - 0.8 * along**2)
    flat = np.stack([0.06 * along, 0.06 * across * half, 0.01 * along**2], -1).reshape(-1, 3)
    cell = np.stack([(along + 1) / 2, (across * half + 1) / 2], -1).reshape(-1, 2)
    grid = np.arange(15).reshape(5, 3)
    quads = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], -1).reshape(
        -1, 4
    )
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    vertices, uvs, all_faces = [], [], []
    for i in range(count):
        turn = trimesh.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
        vertices.append(
            flat @ turn.T + [rng.uniform(-1, 1), rng.uniform(-1, 1), 2 + rng.uniform(0, 1)]
        )
        uvs.append((cell + [i % 20, i // 20]) / 20)
        all_faces.append(faces + 15 * i)
    vertices = np.vstack(vertices)
    mesh = trimesh.Trimesh(vertices, np.vstack(all_faces), process=False)
    return Part(
        vertices,
        np.asarray(mesh.vertex_normals),
        np.vstack(all_faces),
        np.vstack(uvs),
        {"name": "leaves", "cutout": True},
    )


def trunk_part():
    """A 2 m trunk of 5,120 well-shaped triangles."""
    trunk = trimesh.creation.icosphere(subdivisions=4)
    vertices = np.asarray(trunk.vertices) * [0.15, 0.15, 1.0] + [0, 0, 1.0]
    uv = np.stack(
        [np.arctan2(vertices[:, 1], vertices[:, 0]) / (2 * np.pi) + 0.5, vertices[:, 2] / 2], 1
    )
    return Part(
        vertices,
        np.asarray(trimesh.Trimesh(vertices, trunk.faces).vertex_normals),
        np.asarray(trunk.faces, np.int64),
        uv,
        {"name": "bark", "cutout": False},
    )


def test_each_leaf_becomes_two_triangles_with_its_area_and_its_own_texture():
    leaves, trunk = leaf_part(), trunk_part()
    out = {p.material["name"]: p for p in lighten.lightened([leaves, trunk], 4000)}
    assert len(out["leaves"].faces) == 2 * 300
    # Leaves draw without colliding; the trunk collides.
    assert out["leaves"].material["foliage"] and "foliage" not in out["bark"].material
    assert area(out["leaves"].vertices, out["leaves"].faces) == pytest.approx(
        area(leaves.vertices, leaves.faces), rel=0.1
    )
    # Every quad keeps its own leaf's part of the atlas: four UVs from that leaf's cell.
    uv = out["leaves"].uv.reshape(-1, 4, 2) * 20
    cell = np.floor(uv.mean(axis=1))
    assert ((uv >= cell[:, None] - 1e-9) & (uv <= cell[:, None] + 1 + 1e-9)).all()
    assert {tuple(c) for c in cell.astype(int)} == {(i % 20, i // 20) for i in range(300)}
    # The trunk takes what is left, simplified without losing its girth.
    assert len(out["leaves"].faces) + len(out["bark"].faces) <= 4000
    assert len(out["bark"].faces) < len(trunk.faces)
    assert area(out["bark"].vertices, out["bark"].faces) > 0.9 * area(trunk.vertices, trunk.faces)


def test_quads_face_the_way_their_leaves_do():
    leaves = leaf_part(50)
    out = lighten.lightened([leaves, trunk_part()], 3000)[0]
    corners = out.vertices[out.faces]
    facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = out.normals[out.faces].mean(axis=1)
    assert ((facing * normals).sum(axis=1) > 0).all()


def test_too_many_leaves_are_thinned_and_the_rest_grown_to_keep_the_canopy():
    leaves, trunk = leaf_part(), trunk_part()
    out = {p.material["name"]: p for p in lighten.lightened([leaves, trunk], 800)}
    kept = len(out["leaves"].faces) // 2
    assert 180 <= kept <= 300 * lighten.LEAF_SHARE * 800 / 600 + 30
    assert area(out["leaves"].vertices, out["leaves"].faces) == pytest.approx(
        area(leaves.vertices, leaves.faces), rel=0.2
    )
    assert len(out["leaves"].faces) + len(out["bark"].faces) <= 800 * 1.05


def test_sprigs_of_several_leaves_are_thinned_whole_not_made_quads():
    # 100 sprigs of 72 triangles: a quad over one would show the texture between its leaves.
    across, along = np.meshgrid(np.linspace(0, 0.3, 10), np.linspace(0, 0.1, 5), indexing="ij")
    grid = np.arange(50).reshape(10, 5)
    corners = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], -1).reshape(
        -1, 4
    )
    faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
    flat = np.stack([across.ravel(), along.ravel(), np.zeros(50)], 1)
    vertices = np.vstack([flat + [i % 10, i // 10, 3.0] for i in range(100)])
    sprigs = Part(
        vertices,
        np.tile([0.0, 0.0, 1.0], (len(vertices), 1)),
        np.vstack([faces + 50 * i for i in range(100)]),
        vertices[:, :2].copy(),
        {"name": "sprigs", "blend": True},
    )
    out = {p.material["name"]: p for p in lighten.lightened([sprigs, trunk_part()], 3000)}
    kept = out["sprigs"]
    assert kept.material["foliage"] and len(kept.faces) % 72 == 0
    assert 20 <= len(kept.faces) // 72 <= 35
    assert len(kept.faces) + len(out["bark"].faces) <= 3000
    # The trunk keeps its share however much scatter there is.
    assert len(out["bark"].faces) >= lighten.SOLID_SHARE * 3000 - 10


def test_branches_of_many_pieces_keep_a_floor_rather_than_flatten():
    # 200 twigs of 48 triangles (more than scatter's 32), asked down to 1,000 triangles.
    twig = trimesh.creation.cylinder(radius=0.01, height=0.3, sections=12)
    rng = np.random.default_rng(2)
    vertices = np.vstack([twig.vertices + rng.uniform(-1, 1, 3) for _ in range(200)])
    faces = np.vstack([twig.faces + i * len(twig.vertices) for i in range(200)])
    twigs = Part(
        vertices,
        np.asarray(trimesh.Trimesh(vertices, faces).vertex_normals),
        faces,
        None,
        {"name": "branches"},
    )
    (out,) = lighten.lightened([twigs], 1000)
    assert len(out.faces) >= lighten.SOLID_FLOOR * 200 * 48 - 10
    assert "foliage" not in out.material
    # A whole surface has no floor: the trunk alone goes as low as asked.
    (trunk,) = lighten.lightened([trunk_part()], 1000)
    assert len(trunk.faces) <= 1000


def test_edge_collapse_keeps_each_vertex_attributes_from_where_it_started():
    sphere = trimesh.creation.icosphere(subdivisions=4)
    vertices = np.asarray(sphere.vertices)
    ids = np.stack([np.arange(len(vertices)) / len(vertices), np.zeros(len(vertices))], 1)
    part = Part(
        vertices, vertices.copy(), np.asarray(sphere.faces, np.int64), ids, {"name": "ball"}
    )
    out = lighten.collapsed(part, 500)
    assert len(out.faces) <= 500
    origin = np.rint(out.uv[:, 0] * len(vertices)).astype(int)
    # Each kept vertex wears the UV and normal of an original vertex it moved only a little from.
    assert np.linalg.norm(out.vertices - vertices[origin], axis=1).max() < 0.4
    assert np.allclose(
        out.normals, vertices[origin] / np.linalg.norm(vertices[origin], axis=1)[:, None]
    )


def test_models_within_the_triangles_asked_are_left_whole():
    parts = [leaf_part(20), trunk_part()]
    assert lighten.lightened(parts, 100_000) is parts


@pytest.fixture
def ball_cache(tmp_path, monkeypatch):
    """A textured ball of 20,480 triangles as a glTF download."""
    ball = trimesh.creation.icosphere(subdivisions=5, radius=0.2)
    uv = np.stack([np.arctan2(ball.vertices[:, 1], ball.vertices[:, 0]), ball.vertices[:, 2]], 1)
    ball.visual = trimesh.visual.TextureVisuals(
        uv=(uv - uv.min(0)) / np.ptp(uv, 0), image=Image.new("RGB", (64, 64), (90, 160, 60))
    )
    folder = tmp_path / "models" / "test_ball"
    folder.mkdir(parents=True)
    for name, data in trimesh.Scene(ball).export(file_type="gltf").items():
        (folder / ("test_ball_1k.gltf" if name == "model.gltf" else name)).write_bytes(data)
    (folder / "manifest.json").write_text(
        '{"id": "test_ball", "kind": "models", "name": "Test Ball", "license": "CC0-1.0", '
        '"source": "https://polyhaven.com/a/test_ball", "files": {}}'
    )
    # Through the environment, so converters in child processes find it too.
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path))
    return folder


def test_a_heavy_model_is_simplified_to_the_triangles_asked_and_says_so(ball_cache):
    light = convert.convert("test_ball", triangles=5000)
    kept = sum(s.triangles for s in light.geometry.surfaces)
    assert 4900 <= kept <= 5000
    assert light.notes == (f"simplified from 20,480 to {kept:,} triangles",)
    assert light.size == pytest.approx((0.4, 0.4, 0.4), abs=0.01)
    assert (ball_cache / "workshop-world" / f"v{convert.VERSION}-1.0000-5000.json").is_file()
    whole = convert.convert("test_ball", triangles=50_000)
    assert sum(s.triangles for s in whole.geometry.surfaces) == 20_480 and not whole.notes
    # The whole conversion serves every request it fits, without converting again.
    assert convert.convert("test_ball", triangles=30_000).geometry == whole.geometry
    assert not (ball_cache / "workshop-world" / f"v{convert.VERSION}-1.0000-30000.json").exists()


def test_a_model_kept_at_one_scale_is_scaled_rather_than_converted_again(
    ball_cache, monkeypatch
):
    first = convert.convert("test_ball", triangles=5000)
    whole = convert.convert("test_ball", triangles=50_000)

    def cut(*args, **kwargs):
        raise AssertionError("converted again")

    monkeypatch.setattr(convert, "collision_hulls", cut)
    double = convert.convert("test_ball", 2.0, triangles=5000)
    assert double.size == pytest.approx([2 * v for v in first.size])
    assert double.volume == pytest.approx(8 * first.volume)
    assert double.notes == first.notes
    textures = [s.texture for s in double.geometry.surfaces]
    assert textures == [s.texture for s in first.geometry.surfaces]
    blobs = ball_cache / "workshop-world" / "blobs"
    obj = (blobs / f"{double.geometry.surfaces[0].mesh.sha256}.obj").read_text()
    top = max(float(line.split()[3]) for line in obj.splitlines() if line.startswith("v "))
    assert top == pytest.approx(0.8, abs=0.01)  # A 0.4 m ball standing on its base, doubled.
    assert np.max(np.asarray(double.geometry.colliders[0].vertices)[:, 2]) == pytest.approx(
        2 * np.max(np.asarray(first.geometry.colliders[0].vertices)[:, 2])
    )
    # Kept at this scale too, and as its source was: lightened, or whole for any request.
    kept = ball_cache / "workshop-world"
    assert (kept / f"v{convert.VERSION}-2.0000-5000.json").is_file()
    half = convert.convert("test_ball", 0.5, triangles=30_000)
    assert sum(s.triangles for s in half.geometry.surfaces) == sum(
        s.triangles for s in whole.geometry.surfaces
    )
    assert (kept / f"v{convert.VERSION}-0.5000.json").is_file()
    # Triangles kept at no scale still need a conversion.
    assert convert.cached("test_ball", 2.0, triangles=8000) is None


def test_other_triangles_keep_the_collision_shapes_already_cut(ball_cache, monkeypatch):
    first = convert.convert("test_ball", triangles=5000)

    def cut(*args, **kwargs):
        raise AssertionError("cut again")

    monkeypatch.setattr(convert, "collision_hulls", cut)
    finer = convert.convert("test_ball", 2.0, triangles=8000)
    assert 7900 <= sum(s.triangles for s in finer.geometry.surfaces) <= 8000
    for kept, scaled in zip(first.geometry.colliders, finer.geometry.colliders, strict=True):
        assert np.asarray(scaled.vertices) == pytest.approx(2 * np.asarray(kept.vertices))
    assert finer.volume == pytest.approx(8 * first.volume)


def test_a_model_the_cutter_crashes_on_gets_one_hull_per_piece(ball_cache):
    found = convert.convert("test_ball", triangles=5000, cut=False)
    assert len(found.geometry.colliders) == 1
    assert found.notes[-1] == "collision shapes are one hull per piece: cutting them crashed"


def test_a_broken_batch_is_converted_one_model_at_a_time():
    from workshop.worlds import tools

    calls = []
    codes = {("cone", True): -6, ("tree", True): -9}

    def run(key, cut):
        calls.append((key[0], cut))
        return codes.get((key[0], cut), 0)

    tools.settle([("chair", 1.0, 250_000, ""), ("cone", 1.0, 250_000, "")], run=run)
    assert calls == [("chair", True), ("cone", True), ("cone", False)]
    with pytest.raises(RuntimeError, match=r"tree killed, likely out of memory.*fewer triangles="):
        tools.settle([("tree", 1.0, 250_000, "")], run=run)
    codes[("cone", False)] = -11
    with pytest.raises(RuntimeError, match=r"Converting cone \(b\) crashed: choose another"):
        tools.settle([("cone", 1.0, 250_000, "b")], run=run)


def test_a_batch_converts_in_child_processes_ahead_of_placing(ball_cache, monkeypatch):
    from workshop.worlds import tools

    def inline(*args, **kwargs):
        raise AssertionError("prepare converted in the server's own process")

    monkeypatch.setattr(convert, "convert", inline)
    batch = [
        tools.ModelPlacement(asset_id="test_ball", position=(0, 0), triangles=count)
        for count in (5000, 8000, 5000)
    ]
    tools.prepare(batch)
    assert convert.cached("test_ball", triangles=5000) is not None
    assert convert.cached("test_ball", triangles=8000) is not None
    tools.prepare(batch)  # All kept: nothing to convert, no process started.


def test_files_too_heavy_to_load_are_refused(ball_cache, monkeypatch):
    monkeypatch.setattr(convert, "MAX_SOURCE_TRIANGLES", 10_000)
    with pytest.raises(ValueError, match="too heavy to lighten"):
        convert.convert("test_ball")
    with pytest.raises(ValueError, match="1,000 to 1,500,000"):
        convert.convert("test_ball", triangles=10)


@pytest.fixture
def set_cache(tmp_path, monkeypatch):
    """A model set as Poly Haven ships one: two boxes side by side, each a root node, the
    second tilted; its catalog size three times the file's, as Objaverse-style files are."""
    a = trimesh.creation.box(extents=(0.2, 0.1, 0.3))
    b = trimesh.creation.box(extents=(0.4, 0.2, 0.2))
    scene = trimesh.Scene()
    scene.add_geometry(
        a,
        node_name="test_set_a_LOD0",
        transform=trimesh.transformations.translation_matrix((-1, 0, 0)),
    )
    tilt = trimesh.transformations.rotation_matrix(0.5, (0, 0, 1))
    tilt[:3, 3] = (1, 0, 0)
    scene.add_geometry(b, node_name="test_set_b_LOD0", transform=tilt)
    folder = tmp_path / "models" / "test_set"
    folder.mkdir(parents=True)
    for name, data in scene.export(file_type="gltf").items():
        (folder / ("test_set_1k.gltf" if name == "model.gltf" else name)).write_bytes(data)
    # Each member a root of its own, as in Poly Haven's files (trimesh nests them).
    gltf = json.loads((folder / "test_set_1k.gltf").read_text())
    (root,) = gltf["scenes"][0]["nodes"]
    gltf["scenes"][0]["nodes"] = gltf["nodes"][root].get("children", [])
    (folder / "test_set_1k.gltf").write_text(json.dumps(gltf))
    extent = scene.extents  # glTF is Y up: x, z, y in Workshop's frame.
    dims = [3 * float(extent[0]), 3 * float(extent[2]), 3 * float(extent[1])]
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "id": "test_set",
                "kind": "models",
                "name": "Test Set",
                "license": "CC0-1.0",
                "source": "https://polyhaven.com/a/test_set",
                "files": {},
                "dimensions_m": dims,
            }
        )
    )
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path))
    return folder


def test_a_set_lists_its_members_and_converts_one_at_the_set_s_scale(set_cache):
    listed = {m["member"]: m["size_m"] for m in convert.members("test_set")}
    assert set(listed) == {"a", "b"}
    turned = trimesh.creation.box(extents=(0.4, 0.2, 0.2))
    turned.apply_transform(trimesh.transformations.rotation_matrix(0.5, (0, 0, 1)))
    width, height, depth = turned.extents  # glTF is Y up.
    assert listed["b"] == pytest.approx([width, depth, height], abs=1e-3)
    member = convert.convert("test_set", member="b")
    # The set is a third of its catalog size, so every member grows three times.
    assert member.size == pytest.approx([3 * width, 3 * depth, 3 * height], abs=2e-3)
    assert member.name == "Test Set (b)"
    whole = convert.convert("test_set")
    assert whole.size[0] > 2 * member.size[0]
    kept = sorted(p.name for p in (set_cache / "workshop-world").glob("*.json"))
    assert kept == [f"v{convert.VERSION}-1.0000-b.json", f"v{convert.VERSION}-1.0000.json"]
    with pytest.raises(ValueError, match="members: a, b"):
        convert.convert("test_set", member="c")


def test_a_single_model_has_no_members(ball_cache):
    assert convert.members("test_ball") == []


def test_converted_models_are_ready_to_place(ball_cache):
    assert "test_ball" not in convert.ready_models()
    convert.convert("test_ball", triangles=5000)
    assert "test_ball" in convert.ready_models()

