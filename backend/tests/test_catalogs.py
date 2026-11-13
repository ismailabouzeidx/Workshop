"""Asset sources beside Poly Haven, searched, fetched and credited as one catalog."""

import hashlib
import json

import pytest
from workshop.external import catalogs, polyhaven


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An offline cache: Poly Haven's catalogs and an ABO index, written as files."""
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path))
    for kind in polyhaven.KINDS:
        (tmp_path / f"catalog-{kind}.json").write_text("{}")
    (tmp_path / "catalog-models.json").write_text(
        json.dumps(
            {"wooden_bookshelf": {"name": "Wooden Bookshelf", "dimensions": [1374, 581, 2063]}}
        )
    )
    source = catalogs.SOURCES["abo"]
    source.write_index(
        {
            f"abo_{product}": {
                "kind": "models",
                "name": name,
                "category": "Furniture/Office Chairs",
                "tags": ["chair", colour],
                "description": "",
                "dimensions_m": [0.556, 0.53, 0.78],
                "polycount": 9000,
                "file": f"{product[-1]}/{product}.glb",
            }
            for product, name, colour in (
                ("B07MNYTYQL", "AmazonBasics Low-Back Office Chair, Black", "black"),
                ("B07MNYG18D", "AmazonBasics Low-Back Office Chair, Grey", "grey"),
                ("B07HSG7KWF", "Rivet Leather Office Bookshelf Chair", "brown"),
            )
        }
    )
    return tmp_path


@pytest.mark.parametrize(
    "written, family",
    [
        ("CC0-1.0", "CC0"),
        ("by", "CC-BY"),
        ("CC BY 4.0", "CC-BY"),
        ("by-nc-sa", "CC-BY-NC-SA"),
        ("CC-BY-NC-4.0", "CC-BY-NC"),
    ],
)
def test_licenses_are_named_by_their_family(written, family):
    assert catalogs.license_family(written) == family


def test_one_search_ranks_every_source_and_collapses_colour_variants(cache):
    found = catalogs.search("office chair", "models")
    assert [e["id"] for e in found] == ["abo_B07MNYTYQL", "abo_B07HSG7KWF"]
    assert found[0]["variants"] == ["abo_B07MNYG18D"]  # The grey one of the same chair.
    assert found[0]["source"] == "Amazon Berkeley Objects" and found[0]["license"] == "CC-BY-4.0"
    shelves = catalogs.search("bookshelf", "models")
    assert [e["source"] for e in shelves] == ["Poly Haven", "Amazon Berkeley Objects"]
    # When a person asks for no conditions, only CC0 assets are offered.
    assert [e["id"] for e in catalogs.search("bookshelf", "models", licenses=("CC0",))] == [
        "wooden_bookshelf"
    ]


class FakeResponse:
    def __init__(self, content, etag):
        self.content, self.headers = content, {"etag": f'"{etag}"'}

    def raise_for_status(self):
        pass


class FakeHost:
    def __init__(self, content, etag=None):
        self.content = content
        self.etag = etag or hashlib.md5(content).hexdigest()
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        return FakeResponse(self.content, self.etag)


def test_a_fetch_goes_to_the_source_checks_it_and_records_its_credit(cache):
    host = FakeHost(b"glTF-binary")
    used = catalogs.fetch("abo_B07HSG7KWF", http=host)
    assert host.urls == [
        "https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/F/B07HSG7KWF.glb"
    ]
    assert used["use"].endswith('use_model("abo_B07HSG7KWF", location=(x, y, 0), rotation=0.0)')
    assert used["license"] == "CC-BY-4.0" and used["source"] == "Amazon Berkeley Objects"
    folder = cache / "models" / "abo_B07HSG7KWF"
    assert (folder / "model.glb").read_bytes() == b"glTF-binary"
    assert catalogs.fetch("abo_B07HSG7KWF", http=host) == used and len(host.urls) == 1
    # A download that does not match the source's checksum is not kept.
    with pytest.raises(ValueError, match="checksum"):
        catalogs.fetch("abo_B07MNYTYQL", http=FakeHost(b"cut short", etag="0" * 32))
    assert not (cache / "models" / "abo_B07MNYTYQL").exists()
    with pytest.raises(ValueError, match="no asset"):
        catalogs.fetch("abo_NOTAPRODUCT", http=host)
    (cache / "models" / "chair_01").mkdir(parents=True)
    (cache / "models" / "chair_01" / "manifest.json").write_text("{}")
    notes = catalogs.credits(["abo_B07HSG7KWF", "chair_01"])
    assert notes[0].startswith("Assets from Amazon.com (Amazon Berkeley Objects), CC-BY-4.0:")
    assert "(abo_B07HSG7KWF)" in notes[0]
    assert notes[1] == "Assets by Poly Haven (polyhaven.com), CC0: chair_01."
