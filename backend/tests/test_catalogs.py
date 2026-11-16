"""Asset sources beside Poly Haven, searched, fetched and credited as one catalog."""

import hashlib
import json
import shutil

import pytest
from workshop.external import catalogs, polyhaven, sections


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An offline cache: Poly Haven's catalogs and an ABO index, written as files."""
    monkeypatch.setenv("WORKSHOP_ASSET_CACHE", str(tmp_path))
    for kind in polyhaven.KINDS:
        (tmp_path / f"catalog-{kind}.json").write_text("{}")
    (tmp_path / "catalog-models.json").write_text(
        json.dumps(
            {
                "wooden_bookshelf": {
                    "name": "Wooden Bookshelf",
                    "category": "Furniture/Storage Furniture/Shelving",
                    "dimensions": [1374, 581, 2063],
                }
            }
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
    # Its own store's category, and the section it is browsed under with every source's.
    assert found[0]["category"] == "Furniture/Office Chairs"
    assert found[0]["section"] == "Furniture/Seating"
    shelves = catalogs.search("bookshelf", "models")
    assert [e["source"] for e in shelves] == ["Poly Haven", "Amazon Berkeley Objects"]
    # When a person asks for no conditions, only CC0 assets are offered.
    assert [e["id"] for e in catalogs.search("bookshelf", "models", licenses=("CC0",))] == [
        "wooden_bookshelf"
    ]


@pytest.mark.parametrize(
    "kind, fields, section",
    [
        # The longest term found, then the last: a name ends in what the thing is.
        ("models", ("table_lamp",), "Lighting/Floor & Desk"),
        ("models", ("Lamp Table",), "Furniture/Tables"),
        ("models", ("Coffee Table, Walnut",), "Furniture/Tables"),
        ("models", ("Threshold Porcelain Coffee Mug",), "Food & Kitchen/Tableware"),
        ("models", ("Storage Ottoman with Integrated Tray",), "Furniture/Seating"),
        ("models", ("Bottles and Cans and Cups",), "Containers & Storage/Cans, Tins & Bottles"),
        # THOR's CamelCase types, plurals, and a field that says nothing passing to the next.
        ("models", ("TeddyBear",), "Leisure/Games & Toys"),
        ("models", ("shelves",), "Furniture/Storage Furniture"),
        ("models", ("home_furniture_and_decor", "Rivet Modern Armchair"), "Furniture/Seating"),
        # An accented word is one word, and a brand or colour is not a thing.
        ("models", ("/Catégories/Meubles/Salon",), sections.OTHER),
        ("models", ("Stone & Beam Industrial Console",), "Furniture/Tables"),
        (
            "models",
            ("HyperX Cloud II Headset Gun Metal",),
            "Electronics & Appliances/Audio & Video",
        ),
        ("textures", ("Paving Stones",), "Stone/Cobblestone & Paving"),
        ("textures", ("Scattered Leaves",), "Ground & Terrain/Forest Floor"),
        ("hdris", ("Sunset",), sections.OTHER),
    ],
)
def test_every_source_files_its_assets_under_poly_havens_sections(kind, fields, section):
    assert sections.section(kind, *fields) == section


def test_a_section_is_browsed_across_every_source_in_turns(cache):
    catalogs.SOURCES["obj"].write_index(
        {
            "obj_armchair": {
                "kind": "models",
                "name": "Velvet Armchair",
                "category": "ArmChair/armchair",
                "tags": ["armchair"],
                "description": "",
                "license": "CC-BY-NC",
                "file": "glbs/000-000/armchair.glb",
            }
        }
    )
    counts = {s["category"]: s["assets"] for s in catalogs.categories("models")}
    assert counts["Furniture"] == 5 and counts["Furniture/Seating"] == 4
    assert counts["Furniture/Storage Furniture"] == 1
    page = catalogs.browse("seating", "models")
    # Amazon's chairs and Objaverse's take turns; the grey chair is the black one's variant.
    assert page["total"] == 3
    assert [a["id"] for a in page["assets"]] == [
        "abo_B07MNYTYQL",
        "obj_armchair",
        "abo_B07HSG7KWF",
    ]
    assert page["assets"][0] == {
        "id": "abo_B07MNYTYQL",
        "kind": "models",
        "name": "AmazonBasics Low-Back Office Chair, Black",
        "section": "Furniture/Seating",
        "dimensions_m": [0.556, 0.53, 0.78],
        "polycount": 9000,
        "source": "Amazon Berkeley Objects",
        "license": "CC-BY-4.0",
        "variants": ["abo_B07MNYG18D"],
    }
    furniture = catalogs.browse("Furniture", "models", offset=1, limit=2)
    assert furniture["total"] == 4 and furniture["offset"] == 1
    assert [a["source"] for a in furniture["assets"]] == ["Amazon Berkeley Objects", "Objaverse"]
    # Only some licenses, when a person asks.
    assert catalogs.browse("Furniture", "models", licenses=("CC0",))["total"] == 1
    assert [a["id"] for a in catalogs.browse("seating", licenses=("CC-BY-NC",))["assets"]] == [
        "obj_armchair"
    ]
    assert "Furniture/Seating" not in {
        s["category"] for s in catalogs.categories("models", ("CC0",))
    }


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
    assert used["blender"].endswith('use_model("abo_B07HSG7KWF", location=(x, y, 0), rotation=0.0)')
    assert used["license"] == "CC-BY-4.0" and used["source"] == "Amazon Berkeley Objects"
    folder = cache / "models" / "abo_B07HSG7KWF"
    assert (folder / "model.glb").read_bytes() == b"glTF-binary"
    assert catalogs.fetch("abo_B07HSG7KWF", http=host) == used and len(host.urls) == 1
    # A folder an interrupted fetch left without its manifest is fetched again.
    (folder / "manifest.json").unlink()
    assert catalogs.fetch("abo_B07HSG7KWF", http=host) == used and len(host.urls) == 2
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


class Redirecting:
    """Hugging Face: the resolve URL answers with a checksum and a CDN location."""

    def __init__(self, content, location="https://us.aws.cdn.hf.co/xet/abc", digest=None):
        self.content, self.location = content, location
        self.digest = digest or hashlib.sha256(content).hexdigest()
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        if url.startswith(catalogs.OBJAVERSE):
            response = FakeResponse(b"", "")
            response.status_code = 302
            response.headers = {"x-linked-etag": f'"{self.digest}"', "location": self.location}
            return response
        response = FakeResponse(self.content, "")
        response.status_code = 200
        return response


def test_an_objaverse_model_comes_from_hugging_faces_cdn_with_its_turn_and_credit(cache):
    uid = "0" * 32
    catalogs.SOURCES["obj"].write_index(
        {
            f"obj_{uid}": {
                "kind": "models",
                "name": "Antique Gramophone",
                "category": "TableTopDecor/gramophone",
                "tags": ["gramophone"],
                "description": "A brass gramophone with a wooden base.",
                "dimensions_m": [0.4, 0.5, 0.6],
                "polycount": 30000,
                "license": "CC-BY-NC",
                "author": "Jane Modeler",
                "page": f"https://sketchfab.com/3d-models/{uid}",
                "file": f"glbs/000-001/{uid}.glb",
                "front": 1.57,
                "place": ["object"],
            }
        }
    )
    assert catalogs.search("gramophone", licenses=("CC-BY",)) == []  # It is NC.
    host = Redirecting(b"glTF")
    used = catalogs.fetch(f"obj_{uid}", http=host)
    assert host.urls[1] == "https://us.aws.cdn.hf.co/xet/abc"
    assert used["license"] == "CC-BY-NC"
    assert used["credit"] == '"Antique Gramophone" by Jane Modeler (Sketchfab, via Objaverse)'
    manifest = json.loads((cache / "models" / f"obj_{uid}" / "manifest.json").read_text())
    # ObjaTHOR's turn is about Unity's left-handed up axis: Blender's is the opposite.
    assert manifest["front_rotation"] == -1.57 and manifest["exact_size"] is True
    # Each Objaverse model is credited to its own author.
    assert catalogs.credits([f"obj_{uid}"]) == [
        f'Asset "Antique Gramophone" by Jane Modeler (Sketchfab, via Objaverse), CC-BY-NC: '
        f"obj_{uid}."
    ]
    # Only Hugging Face's CDN, and only what matches its checksum.
    for host, reason in (
        (Redirecting(b"glTF", location="https://evil.example/x"), "CDN"),
        (Redirecting(b"glTF", digest="f" * 64), "checksum"),
    ):
        shutil.rmtree(cache / "models" / f"obj_{uid}", ignore_errors=True)
        with pytest.raises(ValueError, match=reason):
            catalogs.fetch(f"obj_{uid}", http=host)
        assert not (cache / "models" / f"obj_{uid}").exists()


def test_a_scanned_object_is_unpacked_side_by_side_and_measured(cache):
    import io
    import zipfile

    catalogs.SOURCES["gso"].write_index(
        {
            "gso_Chef_Pot": {
                "kind": "models",
                "name": "Chef Pot",
                "category": "Household",
                "tags": ["scanned", "household"],
                "description": "Chef Pot",
                "file": "Chef_Pot",
            }
        }
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("meshes/model.obj", "v -0.1 -0.2 0\nv 0.1 0.2 0.15\nf 1 2 1\n")
        bundle.writestr("meshes/model.mtl", "map_Kd texture.png\n")
        bundle.writestr("materials/textures/texture.png", b"PNG")
    host = FakeHost(archive.getvalue())
    used = catalogs.fetch("gso_Chef_Pot", http=host)
    assert host.urls == ["https://fuel.gazebosim.org/1.0/GoogleResearch/models/Chef_Pot.zip"]
    assert used["dimensions_m"] == [0.2, 0.4, 0.15] and used["license"] == "CC-BY-4.0"
    folder = cache / "models" / "gso_Chef_Pot"
    assert sorted(p.name for p in folder.iterdir()) == [
        "manifest.json",
        "model.mtl",
        "model.obj",
        "texture.png",
    ]


class AmbientHost:
    """ambientCG: its link redirects to its file host, which serves the zip."""

    def __init__(self, archives, location_host="acg-download.struffelproductions.com"):
        self.archives, self.host, self.urls = archives, location_host, []

    def get(self, url):
        self.urls.append(url)
        if url.startswith("https://ambientcg.com/get"):
            response = FakeResponse(b"", "")
            response.status_code = 302
            name = url.rsplit("=", 1)[1]
            response.headers = {"location": f"https://{self.host}/file/{name}"}
            return response
        response = FakeResponse(self.archives[url.rsplit("/", 1)[1]], "")
        response.status_code = 200
        return response


def test_an_ambientcg_material_is_kept_as_workshops_textures_are(cache):
    import io
    import zipfile

    archives = {}
    for resolution in ("1K", "2K"):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as bundle:
            for map_name in ("Color", "Roughness", "NormalGL", "AmbientOcclusion"):
                bundle.writestr(f"Tiles063_{resolution}-JPG_{map_name}.jpg", b"JPEG")
            bundle.writestr(f"Tiles063_{resolution}-JPG.blend", b"BLEND")
        archives[f"Tiles063_{resolution}-JPG.zip"] = archive.getvalue()
    link = "https://ambientcg.com/get?file=Tiles063_{}-JPG.zip"
    catalogs.SOURCES["acg"].write_index(
        {
            "acg_tiles063": {
                "kind": "textures",
                "name": "Tiles 063",
                "category": "Tiles",
                "tags": ["tiles", "hexagon"],
                "description": "",
                "dimensions_m": [0.45, 0.45],
                "files": {
                    "1k": [link.format("1K"), len(archives["Tiles063_1K-JPG.zip"])],
                    "2k": [link.format("2K"), len(archives["Tiles063_2K-JPG.zip"])],
                },
                "file": "Tiles063",
            }
        }
    )
    used = catalogs.fetch("acg_tiles063", http=AmbientHost(archives))
    assert (
        used["blender"].endswith('use_material(obj, "acg_tiles063")')
        and used["license"] == "CC0-1.0"
    )
    folder = cache / "textures" / "acg_tiles063"
    assert sorted(p.name for p in folder.glob("*.jpg")) == [
        "acg_tiles063_diff_1k.jpg",
        "acg_tiles063_diff_2k.jpg",
        "acg_tiles063_rough_1k.jpg",
        "acg_tiles063_rough_2k.jpg",
    ]
    assert json.loads((folder / "manifest.json").read_text())["maps"] == ["diff", "rough"]
    # Only from ambientCG's own hosts.
    shutil.rmtree(folder)
    with pytest.raises(ValueError, match="own host"):
        catalogs.fetch("acg_tiles063", http=AmbientHost(archives, "evil.example"))


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        (("Wooden Bowl 01",), "bowl"),
        (("Dresser/cabinet", "Kitchen Counter Top"), "cabinet"),
        (("", "Modern Faux Leather Counter-Height Stool", "STOOL_SEATING"), "stool"),
        (("Food Lime 01",), "lime"),
        (("Small coffee table with a vase",), "coffee table"),
        (("Untitled scan 7",), None),
    ],
)
def test_a_model_is_named_by_its_most_telling_catalog_term(fields, said):
    assert sections.thing("models", *fields) == said
