"""Poly Haven assets an agent searches for and downloads, then places in Blender."""

import hashlib
import io
import json
import os
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image
from workshop.agents import asset_tools
from workshop.external import polyhaven

DOWNLOADS = "https://dl.polyhaven.org/file/ph-assets"


def jpeg(color, size=64):
    image = Image.new("RGB", (size, size), color)
    image.putpixel((0, 0), (255, 255, 255))
    stream = io.BytesIO()
    image.save(stream, "JPEG", quality=95)
    return stream.getvalue()


def hdr(width=8, height=4):
    """A flat Radiance sky; rows narrower than 8 pixels are stored uncompressed."""
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode()
    return header + bytes([128, 160, 200, 129]) * (width * height)


def crate(name, offset=(0.0, 0.0, 0.0)):
    """A textured 0.5 m box standing on z=0, as a Poly Haven glTF with its files."""
    positions, normals, uvs, indices = [], [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[axis] = sign
            u, v = (a for a in range(3) if a != axis)
            start = len(positions)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                point = np.zeros(3)
                point[axis], point[u], point[v] = sign, du, dv
                positions.append(point * 0.25 + (0, 0, 0.25) + offset)
                normals.append(normal)
                uvs.append(((du + 1) / 2, (dv + 1) / 2))
            a, b, c = positions[start : start + 3]
            outward = np.cross(b - a, c - a) @ normal > 0
            indices += [start + i for i in ((0, 1, 2, 0, 2, 3) if outward else (0, 2, 1, 0, 3, 2))]
    to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # Blender Z-up → glTF Y-up.
    arrays = (
        (np.array(positions) @ to_gltf.T).astype(np.float32),
        (np.array(normals) @ to_gltf.T).astype(np.float32),
        np.array(uvs, np.float32),
        np.array(indices, np.uint16),
    )
    views, offset = [], 0
    for array in arrays:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": array.nbytes})
        offset += array.nbytes
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": f"{name}_paint",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"uri": f"textures/{name}_diff_1k.jpg"}],
        "buffers": [{"uri": f"{name}.bin", "byteLength": offset}],
        "bufferViews": views,
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 24,
                "type": "VEC3",
                "min": arrays[0].min(axis=0).tolist(),
                "max": arrays[0].max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 24, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
    }
    return {
        f"{name}_1k.gltf": json.dumps(gltf).encode(),
        f"{name}.bin": b"".join(array.tobytes() for array in arrays),
        f"textures/{name}_diff_1k.jpg": jpeg((150, 90, 40)),
    }


def entry(url, data):
    return {"url": url, "md5": hashlib.md5(data).hexdigest(), "size": len(data)}


class FakeHaven:
    """Poly Haven's API and download host, served from memory."""

    def __init__(self):
        self.catalogs = {kind: {} for kind in polyhaven.KINDS}
        self.listings, self.downloads, self.requests = {}, {}, []

    def add(self, kind, asset_id, info, files):
        self.catalogs[kind][asset_id] = info
        urls = {relative: f"{DOWNLOADS}/{kind}/{asset_id}/{relative}" for relative in files}
        self.downloads.update({urls[relative]: data for relative, data in files.items()})
        if kind == "models":
            # Each resolution's glTF shares the geometry file and has its own textures.
            listing = {"gltf": {}}
            for size in ("1k", "2k"):
                main = f"{asset_id}_{size}.gltf"
                if main not in files:
                    continue
                included = {
                    r: entry(urls[r], files[r])
                    for r in files
                    if not r.endswith(".gltf")
                    and (f"_{size}." in r or ("_1k." not in r and "_2k." not in r))
                }
                listing["gltf"][size] = {
                    "gltf": {**entry(urls[main], files[main]), "include": included}
                }
        elif kind == "textures":
            listing = {}
            for key, short in (("Diffuse", "diff"), ("Rough", "rough"), ("Displacement", "disp")):
                for size in ("1k", "2k"):
                    name = f"{asset_id}_{short}_{size}.jpg"
                    if name in files:
                        listing.setdefault(key, {})[size] = {"jpg": entry(urls[name], files[name])}
        else:
            listing = {
                "hdri": {
                    size: {
                        "hdr": entry(
                            urls[f"{asset_id}_{size}.hdr"], files[f"{asset_id}_{size}.hdr"]
                        )
                    }
                    for size in ("1k", "4k")
                    if f"{asset_id}_{size}.hdr" in files
                }
            }
        self.listings[asset_id] = listing
        return listing

    def __call__(self, request):
        self.requests.append(str(request.url))
        assert request.headers["user-agent"] == polyhaven.USER_AGENT
        if request.url.host == "api.polyhaven.com":
            if request.url.path == "/assets":
                return httpx.Response(200, json=self.catalogs[request.url.params["t"]])
            listing = self.listings.get(request.url.path.removeprefix("/files/"))
            return httpx.Response(200, json=listing) if listing else httpx.Response(404)
        data = self.downloads.get(str(request.url))
        return httpx.Response(200, content=data) if data is not None else httpx.Response(404)


@pytest.fixture
def haven(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path / "cache"))
    fake = FakeHaven()
    fake.add(
        "models",
        "fake_crate",
        {
            "name": "Wooden Crate",
            "tags": ["crate", "box", "storage"],
            "categories": ["props"],
            "dimensions": [500, 500, 500],
            "polycount": 12,
        },
        crate("fake_crate"),
    )
    fake.add(
        "models",
        "fake_cart",
        {
            "name": "Tool Cart",
            "tags": ["workshop"],
            "categories": ["props"],
            "category": "Furniture/Storage Furniture/Carts & Trolleys",
            "polycount": 900,
        },
        crate("fake_cart"),
    )
    # A file ten times smaller than the size the catalog lists, as a real shelf is.
    fake.add(
        "models",
        "fake_giant",
        {"name": "Giant Bin", "category": "Containers", "dimensions": [5000, 5000, 5000]},
        crate("fake_giant"),
    )
    # Hangs below its origin, as a pendant lamp's file does.
    fake.add(
        "models",
        "fake_pendant",
        {"name": "Pendant", "category": "Lighting", "dimensions": [500, 500, 500]},
        crate("fake_pendant", offset=(0.0, 0.0, -1.0)),
    )
    # Listed 5 m long: a tree's catalog box spans the LOD copies laid out in its .blend.
    fake.add(
        "models",
        "fake_lods",
        {"name": "Tree With LODs", "category": "Nature", "dimensions": [5000, 500, 500]},
        crate("fake_lods"),
    )
    fake.add(
        "models",
        "fake_sofa",
        {"name": "Sofa", "category": "Furniture/Seating/Sofas & Couches", "polycount": 2000},
        crate("fake_sofa"),
    )
    # Published only as a .blend file: Poly Haven lists no glTF for it.
    fake.listings["fake_sofa"] = {"blend": {"1k": {"blend": {"url": "x", "md5": "0", "size": 1}}}}
    fake.add(
        "textures",
        "fake_concrete",
        {"name": "Worn Concrete", "tags": ["floor"], "dimensions": [3000, 3000]},
        {
            "fake_concrete_diff_1k.jpg": jpeg((120, 120, 110)),
            "fake_concrete_rough_1k.jpg": jpeg((200, 200, 200)),
        },
    )
    # Poly Haven's "1K" files are not always 1024 pixels on a side.
    fake.add(
        "textures",
        "fake_carpet",
        {"name": "Dirty Carpet", "tags": ["rug"], "dimensions": [2000, 2000]},
        {
            "fake_carpet_diff_1k.jpg": jpeg((90, 70, 60), size=1026),
            "fake_carpet_rough_1k.jpg": jpeg((128, 128, 128), size=1026),
            "fake_carpet_disp_1k.jpg": jpeg((100, 100, 100), size=1026),
        },
    )
    fake.add(
        "hdris", "fake_sky", {"name": "Clear Sky", "tags": ["sunny"]}, {"fake_sky_1k.hdr": hdr()}
    )
    fake.catalogs["models"]["../escape"] = {"name": "Escape crate"}
    original = polyhaven.client

    def mocked():
        real = original()
        real.close()
        assert not real.follow_redirects
        return httpx.Client(transport=httpx.MockTransport(fake), headers=real.headers)

    monkeypatch.setattr(polyhaven, "client", mocked)
    return fake


def test_search_ranks_name_matches_and_reports_real_sizes(haven):
    (crate_, *_) = found = polyhaven.search("wooden crate")
    assert crate_["id"] == "fake_crate" and crate_["kind"] == "models"
    assert crate_["dimensions_m"] == [0.5, 0.5, 0.5] and crate_["polycount"] == 12
    assert all(item["id"] != "../escape" for item in found)  # Unsafe ids are dropped.
    assert [a["id"] for a in polyhaven.search("concrete floor", "textures")] == ["fake_concrete"]
    assert polyhaven.search("sky", "hdris")[0]["id"] == "fake_sky"
    requests = len(haven.requests)
    polyhaven.search("crate", "models")
    assert len(haven.requests) == requests  # The catalog is cached for a week.
    with pytest.raises(ValueError, match="Describe what to look for"):
        polyhaven.search("  ?! ")


def test_fetch_verifies_each_file_and_keeps_one_copy(haven):
    result = polyhaven.fetch("fake_crate")
    assert result["use"].endswith('use_model("fake_crate", location=(x, y, 0), rotation=0.0)')
    assert result["license"] == "CC0-1.0" and result["dimensions_m"] == [0.5, 0.5, 0.5]
    folder = polyhaven.cache_root() / "models" / "fake_crate"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert set(manifest["files"]) == {
        "fake_crate_1k.gltf",
        "fake_crate.bin",
        "textures/fake_crate_diff_1k.jpg",
    }
    assert manifest["source"] == "https://polyhaven.com/a/fake_crate"
    requests = len(haven.requests)
    assert polyhaven.fetch("fake_crate") == result
    assert len(haven.requests) == requests  # Cached downloads are verified, not refetched.
    assert polyhaven.fetch("fake_sky")["use"].endswith('use_sky("fake_sky")')
    # A file changed after download is refused until fetched again.
    (folder / "fake_crate.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed on disk"):
        polyhaven.fetch("fake_crate")
    with pytest.raises(ValueError, match="call search_assets first"):
        polyhaven.fetch("no_such_asset")
    with pytest.raises(ValueError, match="asset id returned by search_assets"):
        polyhaven.fetch("../escape")


@pytest.mark.parametrize(
    "tamper, message",
    [
        (lambda listing: listing.update(md5="0" * 32), "checksum"),
        (lambda listing: listing.update(url="https://example.com/fake.gltf"), "download host"),
        (
            lambda listing: listing["include"].update({"../x.bin": entry(DOWNLOADS, b"x")}),
            "file path",
        ),
    ],
)
def test_fetch_refuses_unexpected_files_and_leaves_nothing(haven, tamper, message):
    tamper(haven.listings["fake_crate"]["gltf"]["1k"]["gltf"])
    with pytest.raises(ValueError, match=message):
        polyhaven.fetch("fake_crate")
    models = polyhaven.cache_root() / "models"
    assert not models.exists() or not any(models.iterdir())


def test_an_oddly_sized_downloaded_texture_is_still_a_material(haven):
    polyhaven.fetch("fake_carpet")
    material, data = polyhaven.texture_material("fake_carpet")
    assert (material.width, material.height) == (1026, 1026) and len(data) > 0


def test_a_downloaded_texture_is_a_library_material(haven):
    with pytest.raises(ValueError, match="search_assets and fetch_asset"):
        polyhaven.texture_material("fake_concrete")
    polyhaven.fetch("fake_concrete")
    material, data = polyhaven.texture_material("fake_concrete")
    assert material.tile_m == 3.0 and (material.width, material.height) == (64, 64)
    assert material.sha256 == hashlib.sha256(data).hexdigest()
    red, green, blue = (int(material.color[i : i + 2], 16) for i in (1, 3, 5))
    assert abs(red - 120) <= 3 and abs(blue - 110) <= 3


def test_agent_tools_search_fetch_cap_downloads_and_explain_outages(haven):
    runtime = SimpleNamespace(
        _lock=threading.Lock(), environments=object(), _fetches=0, waiting=nullcontext
    )
    found = asset_tools.invoke_assets(
        runtime, "search_assets", {"query": "crate", "kind": "models"}
    )
    assert found["assets"][0]["id"] == "fake_crate"
    # A query may list alternatives: any matching word finds an asset.
    found = asset_tools.invoke_assets(runtime, "search_assets", {"query": "crates or concretes"})
    assert {a["id"] for a in found["assets"]} == {"fake_crate", "fake_concrete"}
    # A whole shopping list searches in one call, each query with its own results.
    found = asset_tools.invoke_assets(
        runtime, "search_assets", {"queries": ["sofa", "cart", "nothing_here"], "kind": "models"}
    )
    assert [(r["query"], [a["id"] for a in r["assets"]]) for r in found["results"]] == [
        ("sofa", ["fake_sofa"]),
        ("cart", ["fake_cart"]),
        ("nothing_here", []),
    ]
    assert found["results"][1]["assets"][0]["category"].startswith("Furniture/")
    with pytest.raises(ValueError, match="not both and not neither"):
        asset_tools.invoke_assets(runtime, "search_assets", {"query": "sofa", "queries": ["x"]})
    tour = asset_tools.invoke_assets(runtime, "search_assets", {"kind": "models", "limit": 6})
    assert tour["kind"] == "models" and tour["sections"] and "no query" in tour["note"]
    # One call fetches everything a scene needs; one bad id does not stop the rest, and
    # neither does a model Poly Haven publishes without a glTF file.
    fetched = asset_tools.invoke_assets(
        runtime,
        "fetch_asset",
        {"asset_ids": ["fake_crate", "fake_sky", "missing", "fake_crate", "fake_sofa"]},
    )
    assert [a["id"] for a in fetched["assets"]] == ["fake_crate", "fake_sky"]
    assert fetched["failed"] == [
        {"id": "missing", "error": "Poly Haven has no asset 'missing'; call search_assets first."},
        {
            "id": "fake_sofa",
            "error": "This model has no glTF file at 1K on Poly Haven; choose another.",
        },
    ]
    assert runtime._fetches == 4
    runtime._fetches = asset_tools.MAX_FETCHES - 1
    with pytest.raises(ValueError, match="1 remain"):
        asset_tools.invoke_assets(runtime, "fetch_asset", {"asset_ids": ["fake_crate", "fake_sky"]})
    with pytest.raises(ValueError):
        asset_tools.invoke_assets(runtime, "fetch_asset", {"asset_ids": ["x"] * 25})
    with pytest.raises(ValueError):
        asset_tools.invoke_assets(runtime, "search_assets", {"query": "x", "kind": "meshes"})
    haven.listings.clear()
    runtime._fetches = 0
    with pytest.raises(ValueError, match="fake_cart: Poly Haven unreachable"):
        asset_tools.invoke_assets(runtime, "fetch_asset", {"asset_ids": ["fake_cart"]})


BLENDER = os.getenv("WORKSHOP_TEST_BLENDER") == "1"
SCENE = """import bpy
from workshop_blender import use_material, use_model, use_sky
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.1))
floor = bpy.context.object
floor.scale = (8, 8, 0.2)
use_material(floor, "fake_concrete")
use_model("fake_crate", location=(2.0, 1.0, 0.0), rotation=0.5)
use_model("fake_crate", location=(2.0, -1.5, 0.0), collision=False)
use_sky("fake_sky", strength=0.8)
"""


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_generated_scenes_place_fetched_models_textures_and_skies(haven, tmp_path):
    from test_external import wait_job
    from test_imports import inside
    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    service = EnvironmentService(tmp_path / "external")
    try:
        request = GenerateEnvironment(
            description="Crates on concrete", authoring_code=SCENE, look="materials"
        )
        job = wait_job(service, service.start(request))
        assert job.status == "failed" and "fetch_asset" in job.message
        for asset_id in ("fake_concrete", "fake_crate", "fake_sky"):
            polyhaven.fetch(asset_id)
        job = wait_job(service, service.start(request))
        assert job.status == "ready", job.message
        (variant,) = job.variants
        assert "Assets by Poly Haven (polyhaven.com), CC0: fake_crate, fake_sky." in variant.notes
        assert variant.triangles == 12 * 3
        asset = service.asset(job.id, variant.seed, require_validated=False)
        surfaces = [s for e in asset.entities for s in e.mesh.surfaces]
        assert variant.textures == ("fake_concrete",)
        assert any(
            s.texture and s.texture.source.startswith("polyhaven/fake_concrete@") for s in surfaces
        )
        # Both crates share one imported material and texture.
        crates = {s.texture.source for s in surfaces if s.texture and "crate" in s.texture.source}
        assert crates == {"generated#fake_crate_paint"}
        hulls = [
            (np.asarray(c.vertices) + e.position, 0)
            for e in asset.entities
            for c in e.mesh.colliders
        ]
        assert inside(hulls, (2.0, 1.0, 0.25))  # The crate stands where it was placed.
        assert not inside(hulls, (2.0, -1.5, 0.25))  # The decoration does not collide.
        assert service.validate(job.id, variant.seed).passed
    finally:
        service.close()


def test_browse_lists_catalog_sections_and_pages_through_one(haven):
    runtime = SimpleNamespace(
        _lock=threading.Lock(), environments=object(), _fetches=0, waiting=nullcontext
    )
    sections = asset_tools.invoke_assets(runtime, "browse_assets", {})
    assert sections["kind"] == "models"
    assert {"category": "Furniture", "assets": 2} in sections["sections"]
    assert {"category": "Furniture/Seating", "assets": 1} in sections["sections"]
    assert {"category": "Other", "assets": 1} in sections["sections"]  # No section path.
    page = asset_tools.invoke_assets(runtime, "browse_assets", {"category": "furniture"})
    assert page["total"] == 2 and [a["id"] for a in page["assets"]] == ["fake_sofa", "fake_cart"]
    assert page["assets"][0] == {
        "id": "fake_sofa",
        "kind": "models",
        "name": "Sofa",
        "polycount": 2000,
        "section": "Furniture/Seating/Sofas & Couches",
        "source": "Poly Haven",
        "license": "CC0",
    }
    page = asset_tools.invoke_assets(
        runtime, "browse_assets", {"category": "Furniture", "offset": 1, "limit": 1}
    )
    assert page["offset"] == 1 and [a["id"] for a in page["assets"]] == ["fake_cart"]
    assert asset_tools.invoke_assets(runtime, "browse_assets", {"category": "Beds"})["assets"] == []
    with pytest.raises(ValueError):
        asset_tools.invoke_assets(runtime, "browse_assets", {"category": "x", "kind": "meshes"})


ROOM = """import bpy
from workshop_blender import bounds_of, room, use_model, use_sky
made = room((6, 5), height=2.6, openings=[("+x", 0, 2.0, 2.2), ("-y", 1.0, 1.2, 2.0, 0.9)],
            floor_material="fake_concrete", wall_material=("fake_concrete", 1.5))
assert len(made["walls"]) == 3 + 4 + 1 + 1, [w.name for w in made["walls"]]  # Door, window, plain.
low, high = bounds_of(made["floor"])
assert abs(high[2]) < 1e-6 and abs(high[0] - 3.2) < 1e-6, (low, high)
base = use_model("fake_crate", location=(1.0, 1.0, 0.0))
top = use_model("fake_crate", location=(1.0, 1.0, 0.0), on=base)
assert abs(top.location.z - 0.5) < 1e-6, top.location
dense = use_model("fake_cart", location=(-2.0, -1.0, 0.0), triangles=6)  # 12 in the file.
assert len(dense.children[0].data.polygons) < 12 and not dense.children[0].modifiers
use_sky("fake_sky")
print("measured crate", [round(v, 2) for v in bounds_of(base)[1]])
giant = use_model("fake_giant", location=(2.0, -1.5, 0.0))
assert abs(bounds_of(giant)[1][2] - 5.0) < 0.05, bounds_of(giant)  # Scaled to the catalog.
lods = use_model("fake_lods", location=(-2.0, 1.5, 0.0))
assert abs(bounds_of(lods)[1][2] - 0.5) < 0.05, bounds_of(lods)  # One long axis: left alone.
pendant = use_model("fake_pendant", location=(0.0, 2.0, 0.0))
assert abs(bounds_of(pendant)[0][2]) < 1e-3, bounds_of(pendant)  # Its base lands at z=0.
"""


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_room_stacking_and_decimation_helpers_build_a_judged_draft(haven, tmp_path):
    from test_external import wait_job
    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    for asset_id in (
        "fake_concrete",
        "fake_crate",
        "fake_cart",
        "fake_giant",
        "fake_lods",
        "fake_pendant",
        "fake_sky",
    ):
        polyhaven.fetch(asset_id)
    service = EnvironmentService(tmp_path / "external")
    try:
        request = GenerateEnvironment(description="Room draft", authoring_code=ROOM, draft=True)
        job = wait_job(service, service.start(request))
        assert job.status == "ready", job.message
        (variant,) = job.variants
        assert variant.notes[0].startswith("Draft:")
        layout = variant.layout
        assert layout.models == 5 and layout.placements == 6 and layout.primitives == 10
        assert layout.floating == () and layout.sunk == () and layout.outside == ()
        assert variant.triangles < 6 * 12 + 10 * 12  # The lightened cart lost triangles.
        assert "fake_pendant: the file's origin is 1.00 m above its base" in variant.output
        assert "fake_cart: lightened from 12 to about 6 triangles." in variant.output
        assert [p.view for p in variant.photos] == ["robot", "corner", "wide"], variant.photo_note
        assert "measured crate [1.25, 1.25, 0.5]" in variant.output
        assert (
            "fake_giant: the file is 0.50 m across but the catalog lists 5.00 m" in variant.output
        )
        with pytest.raises(ValueError, match="draft"):
            service.validate(job.id, 42)
    finally:
        service.close()


def glb_triangles(path):
    """Triangles a GLB draws: each node's mesh counted once per node that uses it."""
    import json
    import struct

    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + size])
    accessors = document["accessors"]
    per_mesh = [
        sum(accessors[p["indices"]]["count"] // 3 for p in mesh["primitives"])
        for mesh in document["meshes"]
    ]
    return sum(per_mesh[node["mesh"]] for node in document["nodes"] if "mesh" in node), document


@pytest.mark.skipif(not BLENDER, reason="Requires installed Blender and Bubblewrap")
def test_the_display_scene_draws_lightened_models_whole(haven, tmp_path):
    from test_external import wait_job
    from workshop.external.models import GenerateEnvironment
    from workshop.external.service import EnvironmentService

    for asset_id in (
        "fake_concrete",
        "fake_crate",
        "fake_cart",
        "fake_giant",
        "fake_lods",
        "fake_pendant",
        "fake_sky",
    ):
        polyhaven.fetch(asset_id)
    service = EnvironmentService(tmp_path / "external")
    try:
        request = GenerateEnvironment(description="Room", authoring_code=ROOM, look="materials")
        job = wait_job(service, service.start(request))
        assert job.status == "ready", job.message
        (variant,) = job.variants
        export = service.root / str(job.id) / "variants" / str(variant.seed) / "import"
        drawn, document = glb_triangles(export / "display.glb")
        # Physics keeps the cart lightened to 6 triangles; the display draws all 12.
        assert drawn >= variant.triangles + 6, (drawn, variant.triangles)
        # The box-projected concrete floor reached glTF with texture coordinates of its own.
        floor = next(m for m in document["materials"] if m["name"].startswith("fake_concrete"))
        assert "baseColorTexture" in floor["pbrMetallicRoughness"]
        assert "metallicRoughnessTexture" in floor["pbrMetallicRoughness"]  # Its roughness map.
    finally:
        service.close()


def test_sharper_textures_and_skies_come_down_where_poly_haven_has_them(haven):
    import json

    haven.add(
        "textures",
        "fake_tiles",
        {"name": "Tiles", "tags": ["floor"], "dimensions": [2000, 2000]},
        {
            "fake_tiles_diff_1k.jpg": jpeg((150, 120, 100)),
            "fake_tiles_diff_2k.jpg": jpeg((150, 120, 100), size=2048),
            "fake_tiles_rough_1k.jpg": jpeg((180, 180, 180)),
        },
    )
    haven.add(
        "hdris",
        "fake_dusk",
        {"name": "Dusk", "tags": ["sunset"]},
        {"fake_dusk_1k.hdr": hdr(), "fake_dusk_4k.hdr": hdr()},
    )
    polyhaven.fetch("fake_tiles")
    polyhaven.fetch("fake_dusk")
    tiles = polyhaven.cache_root() / "textures" / "fake_tiles"
    dusk = polyhaven.cache_root() / "hdris" / "fake_dusk"
    assert (tiles / "fake_tiles_diff_2k.jpg").is_file() and (
        tiles / "fake_tiles_diff_1k.jpg"
    ).is_file()
    assert not (tiles / "fake_tiles_rough_2k.jpg").exists()  # Not published at 2K: kept at 1K.
    assert (dusk / "fake_dusk_4k.hdr").is_file()
    # Fetched again, nothing changes; a cache from before sharp copies is topped up once.
    downloads = len(haven.requests)
    polyhaven.fetch("fake_tiles")
    assert len(haven.requests) == downloads
    manifest = json.loads((dusk / "manifest.json").read_text())
    del manifest["sharp"]
    (dusk / "manifest.json").write_text(json.dumps(manifest))
    polyhaven.fetch("fake_dusk")
    assert (
        len(haven.requests) > downloads
        and json.loads((dusk / "manifest.json").read_text())["sharp"] == "4k"
    )


def test_a_texture_cached_before_height_maps_is_topped_up_once(haven):
    import json

    polyhaven.fetch("fake_carpet")
    folder = polyhaven.cache_root() / "textures" / "fake_carpet"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (
        manifest["maps"] == ["diff", "disp", "rough"]
        and (folder / "fake_carpet_disp_1k.jpg").is_file()
    )
    # As a cache written before Workshop kept height maps: no height, no list of maps.
    (folder / "fake_carpet_disp_1k.jpg").unlink()
    del manifest["files"]["fake_carpet_disp_1k.jpg"], manifest["maps"]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    downloads = len(haven.requests)
    polyhaven.fetch("fake_carpet")
    assert len(haven.requests) > downloads and (folder / "fake_carpet_disp_1k.jpg").is_file()
    assert not any(p.name.startswith(".old-") for p in folder.parent.iterdir())
    downloads = len(haven.requests)
    polyhaven.fetch("fake_carpet")
    assert len(haven.requests) == downloads  # Topped up once; now it is current.


def sharp_crate(name):
    """A crate published at 1K and 2K, as Poly Haven publishes most models."""
    files = crate(name)
    gltf = json.loads(files[f"{name}_1k.gltf"])
    gltf["images"] = [{"uri": f"textures/{name}_diff_2k.jpg"}]
    files[f"{name}_2k.gltf"] = json.dumps(gltf).encode()
    files[f"textures/{name}_diff_2k.jpg"] = jpeg((150, 90, 40), size=2048)
    return files


def test_models_come_down_at_2k_too_where_poly_haven_has_them(haven):
    info = {"name": "Sharp crate", "tags": ["crate"], "dimensions": [500, 500, 500]}
    haven.add("models", "sharp_crate", info, sharp_crate("sharp_crate"))
    haven.add("models", "odd_crate", info, sharp_crate("odd_crate"))
    polyhaven.fetch("sharp_crate")
    folder = polyhaven.cache_root() / "models" / "sharp_crate"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert set(manifest["files"]) == {
        "sharp_crate_1k.gltf",
        "sharp_crate_2k.gltf",
        "sharp_crate.bin",
        "textures/sharp_crate_diff_1k.jpg",
        "textures/sharp_crate_diff_2k.jpg",
    }
    assert manifest["sharp"] == "2k"
    # A 2K glTF whose shared geometry differs from the 1K one's is left behind: the
    # model stays at 1K rather than mixing the two.
    sharp = haven.listings["odd_crate"]["gltf"]["2k"]["gltf"]
    sharp["include"]["odd_crate.bin"] = {**sharp["include"]["odd_crate.bin"], "md5": "0" * 32}
    polyhaven.fetch("odd_crate")
    odd = polyhaven.cache_root() / "models" / "odd_crate"
    assert not (odd / "odd_crate_2k.gltf").exists() and (odd / "odd_crate_1k.gltf").is_file()
