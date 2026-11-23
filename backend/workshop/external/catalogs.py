"""Models and materials from more sources than Poly Haven, searched as one catalog.

Poly Haven (polyhaven.py) has about 520 CC0 models: real, but thin beyond workshops,
living rooms and parks. These sources add what it lacks, each under its own license,
which every search result, fetch and scene's notes name:

- NVIDIA SimReady (simready_): OpenUSD props and furniture, CC BY 4.0, credited to NVIDIA.
- Amazon Berkeley Objects (abo_): 7,953 artist-made furniture and home products with
  PBR materials and real dimensions, CC BY 4.0, credited to Amazon.com.
- Objaverse (obj_): the 50,092 objects AI2's ObjaTHOR curated for Holodeck, of every
  kind, with a description, a real size and the turn that faces each forward; each under
  its Sketchfab author's Creative Commons license, credited by name.
- Google Scanned Objects (gso_): 1,033 scanned household items (kitchenware, toys,
  shoes, boxes) to fill shelves and tables, CC BY 4.0, credited to Google.
- ambientCG (acg_): 2,041 PBR materials (wood, tiles, plaster, fabric, metal, ground),
  CC0, kept as Poly Haven's textures are so use_material takes them the same way.

Each source keeps a compact local index that `scripts/fetch_catalogs.py` builds once
from the source's own published metadata, so a search is instant and offline. A fetch
downloads one asset from the source's own host into the same cache Poly Haven's go to
(the sandbox mounts it read-only at /assets), checked against the checksum the source
publishes, with a manifest Workshop's Blender helpers read: real size, license, credit.
Ids carry the source as a prefix; Poly Haven's stay bare. Licenses are named as their
families (CC0, CC-BY, CC-BY-NC, ...) so a person can ask for only some. Every source's
assets are filed under Poly Haven's sections (sections.py), so browsing one shows them all.
"""

import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from . import polyhaven, sections, simready

LICENSES = ("CC0", "CC-BY", "CC-BY-SA", "CC-BY-ND", "CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND")
ASSET_ID = re.compile(r"[A-Za-z0-9_]{1,80}")

_lock = threading.Lock()
_indexes: dict[str, tuple[float, dict, dict, dict]] = {}


def license_family(text) -> str:
    """CC0-1.0, "by", "CC BY 4.0", "by-nc-sa" ... as one of LICENSES."""
    words = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()
    if "cc0" in words or "zero" in words or "publicdomain" in words:
        return "CC0"
    parts = ["BY"] + [p.upper() for p in ("sa", "nd", "nc") if p in words]
    order = {"BY": 0, "NC": 1, "SA": 2, "ND": 2}
    return "CC-" + "-".join(sorted(parts, key=order.__getitem__))


class Source:
    """One catalog beside Poly Haven: its id prefix, license and index."""

    prefix = ""
    name = ""
    url = ""
    # Whether each asset has its own author to credit, rather than the collection's.
    authored = False

    def index_path(self) -> Path:
        return polyhaven.cache_root() / "catalogs" / f"{self.prefix}.json.gz"

    def index(self) -> dict:
        """{asset id: entry}, or {} until fetch_catalogs.py has built it."""
        path = self.index_path()
        try:
            stamp = path.stat().st_mtime
        except OSError:
            return {}
        cached = _indexes.get(self.prefix)
        if cached is None or cached[0] != stamp:
            with gzip.open(path, "rt") as source:
                entries = json.load(source)
            # Each entry's words, split once: a search then only compares sets.
            prepared = {
                asset_id: polyhaven.features(
                    info.get("name", ""),
                    " ".join((*info.get("tags", ()), *info.get("category", "").split("/"))),
                    info.get("description", ""),
                )
                for asset_id, info in entries.items()
            }
            filed = {
                asset_id: sections.section(info["kind"], *self.section_fields(info))
                for asset_id, info in entries.items()
            }
            cached = (stamp, entries, prepared, filed)
            _indexes[self.prefix] = cached
        return cached[1]

    def prepared(self, asset_id):
        return _indexes[self.prefix][2][asset_id]

    def section(self, asset_id):
        """Where the asset is filed among Poly Haven's sections (sections.py)."""
        return _indexes[self.prefix][3][asset_id]

    def section_fields(self, info):
        """What an entry says it is, for sections.section: its most telling field first."""
        return info.get("category", ""), info.get("name", ""), " ".join(info.get("tags", ()))

    def write_index(self, entries: dict) -> int:
        path = self.index_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with gzip.open(temporary, "wt") as target:
            json.dump(entries, target, separators=(",", ":"))
        temporary.replace(path)
        return len(entries)

    def build(self, http) -> int:
        raise NotImplementedError

    def download(self, entry, http) -> dict[str, bytes]:
        """The asset's files by their names in its cache folder, checked."""
        raise NotImplementedError

    def measure(self, files) -> dict:
        """What the manifest learns from the files themselves, such as a real size."""
        return {}


ABO = "https://amazon-berkeley-objects.s3.amazonaws.com"


def _english(values):
    """The en_US value of an ABO field, else the first."""
    values = values or []
    for value in values:
        if value.get("language_tag", "").startswith("en"):
            return value.get("value", "")
    return values[0].get("value", "") if values else ""


class AmazonBerkeleyObjects(Source):
    prefix = "abo"
    name = "Amazon Berkeley Objects"
    url = "https://amazon-berkeley-objects.s3.amazonaws.com/index.html"
    credit = "Amazon.com (Amazon Berkeley Objects)"
    # Product types too broad to file a product by: its name says more.
    BROAD = {
        "home_furniture_and_decor",
        "home",
        "furniture",
        "home_bed_and_bath",
        "outdoor_living",
        "office_products",
        "kitchen",
        "consumer_electronics",
        "accessory_or_part_or_supply",
        "biss",
        "tools",
        "auto_accessory",
        "professional_healthcare",
        "instrument_parts_and_accessories",
        "ce_accessory",
        "building_material",
    }

    def section_fields(self, info):
        kind = (info.get("tags") or [""])[0]
        first = "" if kind in self.BROAD else kind
        return first, info.get("name", ""), info.get("category", ""), kind

    def build(self, http):
        response = http.get(f"{ABO}/3dmodels/metadata/3dmodels.csv.gz")
        response.raise_for_status()
        models = {
            row["3dmodel_id"]: row
            for row in csv.DictReader(io.StringIO(gzip.decompress(response.content).decode()))
        }
        entries = {}
        for shard in "0123456789abcdef":
            response = http.get(f"{ABO}/listings/metadata/listings_{shard}.json.gz")
            response.raise_for_status()
            for line in gzip.decompress(response.content).decode().splitlines():
                listing = json.loads(line)
                row = models.get(listing.get("3dmodel_id"))
                if row is None or not ASSET_ID.fullmatch(row["3dmodel_id"]):
                    continue
                asset_id = f"abo_{row['3dmodel_id']}"
                if asset_id in entries:
                    continue
                node = (listing.get("node") or [{}])[0].get("node_name", "")
                # glTF is Y-up: extents (x, y, z) are width, height and depth.
                x, y, z = (float(row[f"extent_{axis}"]) for axis in "xyz")
                entries[asset_id] = {
                    "kind": "models",
                    "name": _english(listing.get("item_name"))[:120],
                    "category": node.removeprefix("/Categories/")[:120],
                    "tags": [
                        tag
                        for tag in (
                            (listing.get("product_type") or [{}])[0].get("value", "").lower(),
                            _english(listing.get("color")).lower(),
                            _english(listing.get("material")).lower(),
                            _english(listing.get("style")).lower(),
                        )
                        if tag
                    ],
                    "description": " ".join(
                        b.get("value", "")
                        for b in listing.get("bullet_point") or []
                        if b.get("language_tag", "").startswith("en")
                    )[:200],
                    "dimensions_m": [round(x, 3), round(z, 3), round(y, 3)],
                    "polycount": int(row["faces"] or 0),
                    "file": row["path"],
                }
        return self.write_index(entries)

    def download(self, entry, http):
        url = f"{ABO}/3dmodels/original/{entry['file']}"
        response = http.get(url)
        response.raise_for_status()
        data = response.content
        # S3 publishes a single-part upload's MD5 as its ETag.
        tag = response.headers.get("etag", "").strip('"')
        if "-" not in tag and tag and hashlib.md5(data).hexdigest() != tag:
            raise ValueError("The ABO model does not match its published checksum.")
        return {"model.glb": data}

    def manifest(self, asset_id, entry):
        return {
            "license": "CC-BY-4.0",
            "credit": self.credit,
            "source": f"{self.url}#{asset_id.removeprefix('abo_')}",
        }


OBJATHOR = "https://pub-daedd7738a984186a00f2ab264d06a07.r2.dev/2023_09_23/annotations.json.gz"
OBJAVERSE = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
REDIRECTS = (301, 302, 303, 307, 308)


class Objaverse(Source):
    prefix = "obj"
    name = "Objaverse"
    url = "https://objaverse.allenai.org"
    authored = True

    def section_fields(self, info):
        # ObjaTHOR's own word for the object, then the AI2-THOR type it stands in for.
        thor, _, category = info.get("category", "").partition("/")
        return category, thor, info.get("name", "")

    def build(self, http):
        from concurrent.futures import ThreadPoolExecutor

        def get_json(url):
            response = http.get(url)
            response.raise_for_status()
            return json.loads(gzip.decompress(response.content))

        notes = get_json(OBJATHOR)
        paths = get_json(f"{OBJAVERSE}/object-paths.json.gz")
        groups = sorted({paths[uid].split("/")[1] for uid in notes if uid in paths})
        metadata = {}
        # Licenses, authors and names live in Objaverse's own metadata, 3.5 MB a group.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for found in pool.map(lambda g: get_json(f"{OBJAVERSE}/metadata/{g}.json.gz"), groups):
                metadata.update({uid: found[uid] for uid in found if uid in notes})
        entries = {}
        for uid, note in notes.items():
            meta = metadata.get(uid)
            if not meta or meta.get("isAgeRestricted") or uid not in paths:
                continue
            box = note["thor_metadata"]["assetMetadata"]["boundingBox"]
            # THOR's box is Y-up after ObjaTHOR's scaling: width, height and depth.
            x, y, z = (box["max"][axis] - box["min"][axis] for axis in "xyz")
            user = meta.get("user") or {}
            category = str(note.get("category") or "object")
            entries[f"obj_{uid}"] = {
                "kind": "models",
                "name": str(meta.get("name") or category)[:120],
                "category": f"{note.get('ref_category') or 'Object'}/{category}"[:120],
                "tags": [category, *(str(t.get("name")) for t in (meta.get("tags") or [])[:5])],
                "description": str(note.get("description") or note.get("description_auto") or "")[
                    :200
                ],
                "dimensions_m": [round(x, 3), round(z, 3), round(y, 3)],
                "polycount": int(meta.get("faceCount") or 0),
                "license": license_family(meta.get("license", "")),
                "author": str(user.get("displayName") or user.get("username") or "")[:60],
                "page": meta.get("viewerUrl", ""),
                "file": paths[uid],
                "front": float(note.get("pose_z_rot_angle") or 0.0),
                "place": [
                    k[2:].lower()
                    for k in ("onFloor", "onObject", "onWall", "onCeiling")
                    if note.get(k)
                ],
            }
        return self.write_index(entries)

    def download(self, entry, http):
        # Hugging Face answers with the file's SHA-256 and size, then its CDN serves it.
        first = http.get(f"{OBJAVERSE}/{entry['file']}")
        if first.status_code not in REDIRECTS:
            first.raise_for_status()
            raise ValueError("Objaverse did not publish this model's checksum.")
        digest = first.headers.get("x-linked-etag", "").strip('"')
        location = first.headers.get("location", "")
        host = re.match(r"https://([^/]+)/", location)
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not host
            or not (host.group(1).endswith(".hf.co") or host.group(1).endswith(".huggingface.co"))
        ):
            raise ValueError("Objaverse's download did not come from Hugging Face's CDN.")
        response = http.get(location)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError("The Objaverse model does not match its published checksum.")
        return {"model.glb": response.content}

    def manifest(self, asset_id, entry):
        author = entry.get("author") or "an unnamed author"
        return {
            "license": entry["license"],
            "credit": f'"{entry["name"][:60]}" by {author} (Sketchfab, via Objaverse)',
            "source": entry.get("page") or self.url,
            # Turn about Z that faces it forward, and its real size (ObjaTHOR's): Objaverse
            # files come in any unit and facing any way. ObjaTHOR's angle turns about
            # Unity's up axis, which is left-handed: in Blender it is the opposite turn.
            "front_rotation": -float(entry.get("front", 0.0)),
            "exact_size": True,
            "placement": entry.get("place", []),
        }


FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"


class GoogleScannedObjects(Source):
    prefix = "gso"
    name = "Google Scanned Objects"
    url = "https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research"
    BROAD = {"Household", "Consumer Goods", "Bottles and Cans and Cups"}

    def section_fields(self, info):
        # Fuel's category when it names one kind of thing (Shoe, Toys), else the scan's name.
        category = info.get("category", "")
        first = "" if category in self.BROAD else category
        return first, info.get("name", ""), info.get("description", ""), category

    def build(self, http):
        entries, page = {}, 1
        while True:
            response = http.get(f"{FUEL}?per_page=100&page={page}")
            if response.status_code == 404 and entries:
                break  # Fuel answers past its last page with 404.
            response.raise_for_status()
            models = response.json()
            if not models:
                break
            for model in models:
                name = str(model.get("name", ""))
                asset_id = "gso_" + re.sub(r"[^A-Za-z0-9_]", "_", name)[:76]
                if not name or not ASSET_ID.fullmatch(asset_id):
                    continue
                entries[asset_id] = {
                    "kind": "models",
                    "name": name.replace("_", " ")[:120],
                    # Fuel's own: Shoe, Toys, Consumer Goods, Bottles and Cans and Cups...
                    "category": str((model.get("categories") or ["Household"])[0])[:120],
                    # Fuel's categories are broad: a scan's name says what it is, so its
                    # words label it, as a category labels the other sources' models.
                    "tags": [
                        "scanned",
                        *(
                            w.lower()
                            for w in re.split(r"[_\s]+", name)
                            if len(w) > 2 and w.isalpha()
                        ),
                    ],
                    "description": str(model.get("description", "")).split("\n")[0][:200],
                    "file": name,
                }
            if len(models) < 100:
                break
            page += 1
        return self.write_index(entries)

    def download(self, entry, http):
        import zipfile

        response = http.get(f"{FUEL}/{entry['file']}.zip")
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("The scanned object's archive is damaged.")
            names = set(bundle.namelist())
            needed = ("meshes/model.obj", "meshes/model.mtl", "materials/textures/texture.png")
            if not all(name in names for name in needed):
                raise ValueError("The scanned object's archive lacks its mesh or texture.")
            obj, mtl, png = (bundle.read(name) for name in needed)
        # Side by side, so the material finds its texture where it names it.
        return {"model.obj": obj, "model.mtl": mtl, "texture.png": png}

    def measure(self, files):
        """The scan's real size in meters (Z-up, resting on z=0)."""
        low, high = [math.inf] * 3, [-math.inf] * 3
        for line in files["model.obj"].decode(errors="replace").splitlines():
            if line.startswith("v "):
                for axis, value in enumerate(map(float, line.split()[1:4])):
                    low[axis], high[axis] = min(low[axis], value), max(high[axis], value)
        if not all(math.isfinite(v) for v in (*low, *high)):
            raise ValueError("The scanned object's mesh has no vertices.")
        return {"dimensions_m": [round(top - bottom, 3) for bottom, top in zip(low, high)]}

    def manifest(self, asset_id, entry):
        return {
            "license": "CC-BY-4.0",
            "credit": "Google LLC (Google Scanned Objects)",
            "source": f"https://app.gazebosim.org/GoogleResearch/fuel/models/{entry['file']}",
        }


ACG = "https://ambientcg.com/api/v2/full_json"
ACG_HOSTS = ("ambientcg.com", "acg-download.struffelproductions.com")
# ambientCG's map names as Workshop's (polyhaven.TEXTURE_MAPS): colour, roughness, height.
ACG_MAPS = {"Color": "diff", "Roughness": "rough", "Displacement": "disp"}


class AmbientCG(Source):
    prefix = "acg"
    name = "ambientCG"
    url = "https://ambientcg.com"

    def build(self, http):
        entries, offset = {}, 0
        while True:
            response = http.get(
                f"{ACG}?type=Material&limit=250&offset={offset}"
                "&include=tagData,displayData,dimensionsData,downloadData"
            )
            response.raise_for_status()
            found = response.json().get("foundAssets") or []
            for asset in found:
                # Lowercase, as Workshop's material ids are; ambientCG's own id is kept.
                asset_id = f"acg_{str(asset.get('assetId', '')).lower()}"
                if not ASSET_ID.fullmatch(asset_id):
                    continue
                folders = (asset.get("downloadFolders") or {}).get("default") or {}
                zips = ((folders.get("downloadFiletypeCategories") or {}).get("zip") or {}).get(
                    "downloads"
                ) or []
                files = {
                    z["attribute"][:2].lower(): [z["downloadLink"], int(z["size"])]
                    for z in zips
                    if z.get("attribute") in ("1K-JPG", "2K-JPG")
                }
                if "1k" not in files:
                    continue
                size = [float(asset.get("dimensionX") or 0), float(asset.get("dimensionY") or 0)]
                entries[asset_id] = {
                    "kind": "textures",
                    "name": str(asset.get("displayName") or asset_id)[:120],
                    "category": str(asset.get("displayCategory") or "")[:120],
                    "tags": [str(tag) for tag in (asset.get("tags") or [])[:8]],
                    "description": str(asset.get("description") or "")[:200],
                    # Its real size in centimeters; Workshop tiles in meters.
                    **({"dimensions_m": [v / 100 for v in size]} if all(size) else {}),
                    "files": files,
                    "file": str(asset.get("assetId", "")),
                }
            offset += len(found)
            if len(found) < 250:
                break
        return self.write_index(entries)

    def download(self, entry, http):
        import zipfile

        files = {}
        for resolution, (link, size) in sorted(entry["files"].items()):
            response = http.get(link)
            if response.status_code in REDIRECTS:
                location = response.headers.get("location", "")
                host = re.match(r"https://([^/]+)/", location)
                if not host or host.group(1) not in ACG_HOSTS:
                    raise ValueError("ambientCG's download did not come from its own host.")
                response = http.get(location)
            response.raise_for_status()
            if len(response.content) != size:
                raise ValueError("The ambientCG download does not match its listed size.")
            with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
                if bundle.testzip() is not None:
                    raise ValueError("The ambientCG archive is damaged.")
                for name in bundle.namelist():
                    stem = name.rsplit("_", 1)[-1].removesuffix(".jpg")
                    if name.endswith(".jpg") and stem in ACG_MAPS:
                        target = f"{entry['id']}_{ACG_MAPS[stem]}_{resolution}.jpg"
                        files[target] = bundle.read(name)
        if f"{entry['id']}_diff_1k.jpg" not in files:
            raise ValueError("The ambientCG material has no colour map.")
        return files

    def manifest(self, asset_id, entry):
        return {
            "license": "CC0-1.0",
            "credit": "ambientCG (ambientcg.com)",
            "source": f"https://ambientcg.com/view?id={entry['file']}",
            "sharp": "2k",
        }

    def measure(self, files):
        """The maps it has: not every material has roughness or height."""
        return {"maps": sorted({name.rsplit("_", 2)[-2] for name in files})}


class SimReady(Source):
    prefix = "simready"
    name = "NVIDIA SimReady"
    url = simready.COLLECTION

    def index(self):
        if not self.index_path().exists() and simready.root().is_dir():
            with polyhaven.asset_lock("simready_catalog"):
                if not self.index_path().exists():
                    self.write_index(dict(simready.entries(include_hub=False)))
        return super().index()

    def build(self, http, *, include_hub=True):
        entries = dict(simready.entries(include_hub))
        with polyhaven.asset_lock("simready_catalog"):
            return self.write_index(entries)

    def measure(self, files):
        return json.loads(files["simready.json"])

    def download(self, entry, http):
        return simready.prepare(entry)

    def manifest(self, asset_id, entry):
        url = f"{self.url}/tree/{simready.REVISION}/{entry['package']}"
        return {
            "credit": f"NVIDIA SimReady, {entry['name']} ({entry['license']})",
            "source": url,
            "license": entry["license"],
        }


SOURCES = {
    source.prefix: source
    # On equal matches: artist-made products, then real scans, then Sketchfab uploads.
    for source in (
        SimReady(),
        AmazonBerkeleyObjects(),
        GoogleScannedObjects(),
        Objaverse(),
        AmbientCG(),
    )
}


def source_of(asset_id):
    """The source an id belongs to, or None for Poly Haven's bare ids."""
    prefix, _, rest = str(asset_id).partition("_")
    return SOURCES.get(prefix) if rest else None


def label(asset_id, name=""):
    """What a catalog model is in a word or two ('coffee table', 'bowl'), as a camera's
    segmentation names it: the most telling term its catalog entry gives, else the last
    word of its name. Reads only what is on disk."""
    fields = ()
    try:
        source = source_of(asset_id)
        if source is not None:
            info = source.index().get(asset_id)
            fields = source.section_fields(info) if info else ()
        else:
            path = polyhaven.cache_root() / "catalog-models.json"
            info = json.loads(path.read_text()).get(asset_id) if path.is_file() else None
            if info:
                fields = (
                    info.get("name", ""),
                    " ".join(info.get("categories", ())),
                    " ".join(info.get("tags", ())),
                )
    except (OSError, ValueError):
        fields = ()
    found = sections.thing("models", *fields, name)
    if found:
        return found
    words = re.findall(r"[a-z]+", str(name).split(",")[0].lower())
    return words[-1] if words else "object"


def _license(source, asset_id, info):
    return info.get("license") or source.manifest(asset_id, info)["license"]


def _entry(source, asset_id, info, *, brief=False):
    """An asset as the agent sees it; `brief` (for browsing) leaves out its source's own
    category, tags and description."""
    return {
        "id": asset_id,
        "kind": info["kind"],
        "name": info.get("name") or asset_id,
        **({} if brief else {"category": info.get("category", "")}),
        "section": source.section(asset_id),
        **({} if brief else {"tags": list(info.get("tags", ()))[:6]}),
        **({"dimensions_m": info["dimensions_m"]} if info.get("dimensions_m") else {}),
        **({"polycount": info["polycount"]} if info.get("polycount") else {}),
        **({} if brief else {"description": info.get("description", "")[:200]}),
        # Where it belongs (ObjaTHOR's): floor, object (a table or shelf), wall or ceiling.
        **({"goes_on": info["place"]} if info.get("place") else {}),
        "source": source.name,
        "license": _license(source, asset_id, info),
    }


def _polyhaven(entry, *, brief=False):
    """A Poly Haven entry (polyhaven.entry) with its section, source and license."""
    section = entry["category"] or sections.OTHER
    if brief:  # Poly Haven's category is its section.
        entry = {key: value for key, value in entry.items() if key != "category"}
    return {**entry, "section": section, "source": "Poly Haven", "license": "CC0"}


def _collapse(found, limit=None):
    """A product sold in several colours as one entry naming the others' ids."""
    results, families = [], {}
    for entry in found:
        family = (
            entry["source"],
            tuple(round(v, 2) for v in entry.get("dimensions_m") or ()),
            re.split(r"[,(–]| - ", entry["name"].lower())[0].strip()[:48],
        )
        if family in families:
            first = families[family]
            first["variants"] = [*first.get("variants", []), entry["id"]][:6]
            continue
        if len(results) == limit:
            continue
        families[family] = entry
        results.append(entry)
    return results


def search(query, kind=None, limit=12, licenses=(), http=None, *, source=None):
    """Assets from every source matching any query word, those matching the most words
    first; `licenses` keeps only those families (CC0, CC-BY, ...) when a person asks."""
    from ..worlds.convert import ready_models

    words = polyhaven.query_words(query)
    allowed = set(licenses)
    # Among equal matches, models ready to place (downloaded and converted) come first.
    ready = ready_models()
    found = []
    if source in (None, "polyhaven") and (not allowed or "CC0" in allowed):
        for matched, score, name, _, asset_id, entry in polyhaven.scored(words, kind, http):
            key = (-matched, asset_id not in ready, -score, 0, name, asset_id)
            found.append((key, _polyhaven(entry)))
    # On equal matches Poly Haven's curated CC0 models come first, then each source.
    for rank, provider in enumerate(SOURCES.values(), 1):
        if source is not None and source != provider.prefix:
            continue
        for asset_id, info in provider.index().items():
            if kind and info["kind"] != kind:
                continue
            entry = None
            matched, score = polyhaven.match(
                words, "", "", "", prepared=provider.prepared(asset_id)
            )
            if matched:
                entry = _entry(provider, asset_id, info)
                if allowed and license_family(entry["license"]) not in allowed:
                    continue
                key = (
                    -matched,
                    asset_id not in ready and not info.get("installed"),
                    -score,
                    rank,
                    entry["name"],
                    asset_id,
                )
                found.append((key, entry))
    found.sort(key=lambda item: item[0])
    return [
        {**entry, "ready": True} if entry["id"] in ready else entry
        for entry in _collapse((entry for _, entry in found), limit)
    ]


def _filed(kind, licenses, http, source):
    """(source rank, section, asset id, index entry, source or None for Poly Haven) of
    each asset of `kind` under the licenses asked for."""
    allowed = set(licenses)
    if source in (None, "polyhaven") and (not allowed or "CC0" in allowed):
        for asset_id, info in polyhaven.catalog(kind, http).items():
            yield 0, str(info.get("category", "")) or sections.OTHER, asset_id, info, None
    for rank, provider in enumerate(SOURCES.values(), 1):
        if source is not None and source != provider.prefix:
            continue
        for asset_id, info in provider.index().items():
            if info["kind"] != kind:
                continue
            if allowed and license_family(_license(provider, asset_id, info)) not in allowed:
                continue
            yield rank, provider.section(asset_id), asset_id, info, provider


def categories(kind="models", licenses=(), http=None, *, source=None):
    """The catalog's sections for `kind`, two levels deep, with how many assets each holds
    across every source: Poly Haven's own sections, which the other sources file into."""
    counts: dict[str, int] = {}
    for _, section, *_ in _filed(kind, licenses, http, source):
        parts = section.split("/")
        for depth in (1, 2):
            if depth <= len(parts):
                key = "/".join(parts[:depth])
                counts[key] = counts.get(key, 0) + 1
    return [{"category": key, "assets": count} for key, count in sorted(counts.items())]


def browse(category, kind="models", offset=0, limit=40, licenses=(), http=None, *, source=None):
    """One page of the assets filed under a section, from every source: `category` is a
    section path or any part of one, matched without regard to case. The sources take
    turns, each in name order, so every page shows what each one holds; names that are
    only numbers or ids ("10.520", "#30daysinVR") come after the rest."""
    wanted = " ".join(str(category).lower().split())
    by_source: dict[int, list] = {}
    for rank, section, asset_id, info, provider in _filed(kind, licenses, http, source):
        if wanted in " ".join(section.lower().split()):
            name = str(info.get("name") or asset_id).lower()
            by_source.setdefault(rank, []).append(
                ((not name[:1].isalpha(), name, asset_id), asset_id, info, provider)
            )
    turns = [
        _collapse(
            _polyhaven(polyhaven.entry(kind, asset_id, info, brief=True), brief=True)
            if source is None
            else _entry(source, asset_id, info, brief=True)
            for _, asset_id, info, source in sorted(found, key=lambda item: item[0])
        )
        for _, found in sorted(by_source.items())
    ]
    found = [entry for turn in itertools.zip_longest(*turns) for entry in turn if entry]
    return {
        "category": category,
        "kind": kind,
        "total": len(found),
        "offset": offset,
        "assets": found[offset : offset + limit],
    }


def fetch(asset_id, http=None):
    """Download an asset once into the cache, from whichever source holds it; returns
    how authoring code can use it, with its source, license and credit."""
    source = source_of(asset_id)
    if source is None:
        return {**polyhaven.fetch(asset_id, http), "source": "Poly Haven"}
    if not ASSET_ID.fullmatch(asset_id or ""):
        raise ValueError("Use an asset id returned by search_assets.")
    info = source.index().get(asset_id)
    if info is None:
        raise ValueError(f"{source.name} has no asset {asset_id!r}; call search_assets first.")
    folder = polyhaven.cache_root() / info["kind"] / asset_id
    with polyhaven.asset_lock(asset_id):
        if (folder / "manifest.json").is_file():
            return polyhaven.summary(polyhaven.verified(info["kind"], asset_id))
        with polyhaven.client() if http is None else polyhaven._borrow(http) as session:
            files = source.download({**info, "id": asset_id}, session)
        folder.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".fetch-", dir=folder.parent))
        try:
            recorded = {}
            for relative, data in files.items():
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                recorded[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            manifest = {
                "id": asset_id,
                "kind": info["kind"],
                "name": info.get("name") or asset_id,
                "source_name": source.name,
                **source.manifest(asset_id, info),
                "files": recorded,
                "dimensions_m": info.get("dimensions_m"),
                "polycount": info.get("polycount"),
                **source.measure(files),
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
            if folder.exists():  # Left without a manifest by an interrupted fetch.
                shutil.rmtree(folder)
            os.replace(staging, folder)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return polyhaven.summary(manifest)


def credits(asset_ids):
    """One note per source naming the assets a scene used, their license and credit."""
    groups: dict[str, list] = {}
    for asset_id in asset_ids:
        source = source_of(asset_id)
        kind = next(
            (
                k
                for k in polyhaven.KINDS
                if (polyhaven.cache_root() / k / asset_id / "manifest.json").is_file()
            ),
            None,
        )
        manifest = {}
        if kind is not None:
            manifest = json.loads(
                (polyhaven.cache_root() / kind / asset_id / "manifest.json").read_text()
            )
        key = source.name if source else "Poly Haven"
        groups.setdefault(key, []).append((asset_id, manifest))
    notes = []
    for name, assets in groups.items():
        if name == "Poly Haven":
            notes.append(
                f"Assets by Poly Haven (polyhaven.com), CC0: {', '.join(a for a, _ in assets)}."
            )
            continue
        credits = {m.get("credit") for _, m in assets}
        source = next((s for s in SOURCES.values() if s.name == name), None)
        if not (source and source.authored) and len(credits) == 1 and None not in credits:
            # One collection, one credit (Amazon.com, Google).
            licenses = sorted({m.get("license", "") for _, m in assets} - {""})
            listed = ", ".join(f"{m.get('name', a)[:40]} ({a})" for a, m in assets)
            notes.append(f"Assets from {credits.pop()}, {' / '.join(licenses)}: {listed}.")
            continue
        # Each its own author (Objaverse's Sketchfab uploads): one note each, so none is cut.
        for asset_id, manifest in assets:
            credit = manifest.get("credit") or f"{asset_id} from {name}"
            notes.append(f"Asset {credit}, {manifest.get('license', '')}: {asset_id}.")
    return [note[:300] for note in notes]
