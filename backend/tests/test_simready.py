"""A composed centimeter-scale USD prop through catalog, placement, and training."""

import hashlib
import json
from pathlib import Path

import pytest
from workshop.assets import AssetStore
from workshop.external import catalogs, simready
from workshop.external.providers import BlenderProvider
from workshop.training import objects
from workshop.worlds.compose import model_entity


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSHOP_SIMREADY_ROOT", str(tmp_path / "usd"))
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path / "cache"))
    folder = simready.root() / "fixture_woodBlock_a01"
    (folder / ".metadata").mkdir(parents=True)
    (folder / "payload").mkdir()
    (folder / "model.usda").write_text(
        '#usda 1.0\n(\n defaultPrim = "Prop"\n metersPerUnit = 0.01\n upAxis = "Y"\n)\n'
        'def Xform "Prop" (prepend references = @payload/shape.usda@</Prop>) {}\n'
    )
    (folder / "payload/shape.usda").write_text(
        '#usda 1.0\ndef Xform "Prop" {\n def Mesh "Block" {\n'
        "point3f[] points = [(0,0,0),(30,0,0),(30,20,0),(0,20,0),"
        "(0,0,10),(30,0,10),(30,20,10),(0,20,10)]\n"
        "int[] faceVertexCounts = [4,4,4,4,4,4]\n"
        "int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,2,3,7,6,0,4,7,3,1,2,6,5]\n"
        'uniform token subdivisionScheme = "none"\n}\n}\n'
    )
    (folder / simready.ROOTS).write_text(json.dumps({"entries": ["model.usda"]}))
    items = [
        {
            "relative_path": str(p),
            "hash": {"sha256": hashlib.sha256((folder / p).read_bytes()).hexdigest()},
        }
        for p in (Path("model.usda"), Path("payload/shape.usda"))
    ]
    bill = folder / simready.BOM
    bill.write_text(json.dumps({"items": items}))
    digest = hashlib.sha256(bill.read_bytes()).hexdigest()
    (folder / simready.METADATA).write_text(
        json.dumps(
            {
                "package_id": "fixture.v1",
                "license": "CC-BY-4.0",
                "content_hash": {"sha256": digest},
                "metadata": [{"name": bill.name, "hash": {"sha256": digest}}],
            }
        )
    )
    return folder


def test_filtered_search_browse_and_checksums_stay_local(package, monkeypatch):
    (result,) = catalogs.search("wood block", source="simready")
    assert result["id"] == f"simready_{package.name}"
    assert result["license"] == "CC-BY-4.0"
    assert catalogs.categories(source="simready")
    assert catalogs.browse(result["section"], source="simready")["total"] == 1
    assert not catalogs.search("block", licenses=("CC0",), source="simready")
    monkeypatch.setattr(BlenderProvider, "availability", lambda self: (True, ""))
    (package / "payload/shape.usda").write_text("incomplete")
    with pytest.raises(ValueError, match="checksum mismatch"):
        catalogs.fetch(result["id"])
    assert not (catalogs.polyhaven.cache_root() / "models" / result["id"]).exists()


def test_composed_usd_has_the_same_physical_size_in_scene_and_training(package, tmp_path):
    available, reason = BlenderProvider.from_environment().availability()
    if not available:
        pytest.skip(reason)
    asset_id = f"simready_{package.name}"
    fetched = catalogs.fetch(asset_id)
    assert fetched["dimensions_m"] == pytest.approx((0.3, 0.1, 0.2))
    assert fetched["polycount"] == 12
    store = AssetStore(tmp_path / "project" / "assets")
    entity, _ = model_entity(store, "block", asset_id, (0, 0, 0), 0)
    assert entity.size == pytest.approx((0.3, 0.1, 0.2))
    assert entity.source == asset_id and "NVIDIA" in entity.credit
    geometry = objects.geometry(asset_id, scale=0.5, colliding=True)
    assert objects.extent(asset_id) == pytest.approx(entity.size)
    assert geometry.colliders[0].vertices
    objects.publish(asset_id, geometry, store)
    assert all(store.read(s.mesh) for s in geometry.surfaces)


def test_hub_fetch_reads_only_the_selected_package_and_revision(package, tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    requested = []

    def fetch(repo_id, filename, *, repo_type, revision, local_dir, token):
        assert (repo_id, repo_type, revision, token) == (
            simready.DATASET,
            "dataset",
            simready.REVISION,
            False,
        )
        assert filename.startswith(package.name + "/")
        requested.append(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package.parent / filename, target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    received = simready.download(package.name, tmp_path / "fetched")
    assert (received / "payload/shape.usda").read_bytes() == (
        package / "payload/shape.usda"
    ).read_bytes()
    assert set(requested) == {
        f"{package.name}/{p}"
        for p in (
            simready.METADATA,
            simready.ROOTS,
            simready.BOM,
            "model.usda",
            "payload/shape.usda",
        )
    }
    with pytest.raises(ValueError, match="Invalid SimReady package path"):
        simready.relative("../other/model.usda")
