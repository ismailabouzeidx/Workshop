"""Models and materials from more sources than Poly Haven, searched as one catalog.

Poly Haven (polyhaven.py) has about 520 CC0 models: real, but thin beyond workshops,
living rooms and parks. These sources add what it lacks, each under its own license,
which every search result, fetch and scene's notes name:

- Amazon Berkeley Objects (abo_): 7,953 artist-made furniture and home products with
  PBR materials and real dimensions, CC BY 4.0, credited to Amazon.com.

Each source keeps a compact local index that `scripts/fetch_catalogs.py` builds once
from the source's own published metadata, so a search is instant and offline. A fetch
downloads one asset from the source's own host into the same cache Poly Haven's go to
(the sandbox mounts it read-only at /assets), checked against the checksum the source
publishes, with a manifest Workshop's Blender helpers read: real size, license, credit.
Ids carry the source as a prefix; Poly Haven's stay bare. Licenses are named as their
families (CC0, CC-BY, CC-BY-NC, ...) so a person can ask for only some.
"""

import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from . import polyhaven

LICENSES = ("CC0", "CC-BY", "CC-BY-SA", "CC-BY-ND", "CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND")
ASSET_ID = re.compile(r"[A-Za-z0-9_]{1,80}")

_lock = threading.Lock()
_indexes: dict[str, tuple[float, dict]] = {}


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
                cached = (stamp, json.load(source))
            _indexes[self.prefix] = cached
        return cached[1]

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


SOURCES = {source.prefix: source for source in (AmazonBerkeleyObjects(),)}


def source_of(asset_id):
    """The source an id belongs to, or None for Poly Haven's bare ids."""
    prefix, _, rest = str(asset_id).partition("_")
    return SOURCES.get(prefix) if rest else None


def _entry(source, asset_id, info):
    return {
        "id": asset_id,
        "kind": info["kind"],
        "name": info.get("name") or asset_id,
        "category": info.get("category", ""),
        "tags": list(info.get("tags", ()))[:6],
        **({"dimensions_m": info["dimensions_m"]} if info.get("dimensions_m") else {}),
        **({"polycount": info["polycount"]} if info.get("polycount") else {}),
        "description": info.get("description", "")[:200],
        "source": source.name,
        "license": info.get("license") or source.manifest(asset_id, info)["license"],
    }


def search(query, kind=None, limit=12, licenses=(), http=None):
    """Assets from every source matching any query word, those matching the most words
    first; `licenses` keeps only those families (CC0, CC-BY, ...) when a person asks."""
    words = polyhaven.query_words(query)
    allowed = set(licenses)
    found = []
    if not allowed or "CC0" in allowed:
        for matched, score, name, _, asset_id, entry in polyhaven.scored(words, kind, http):
            found.append(
                (
                    (-matched, -score, 0, name, asset_id),
                    {**entry, "source": "Poly Haven", "license": "CC0"},
                )
            )
    # On equal matches Poly Haven's curated CC0 models come first, then each source.
    for rank, source in enumerate(SOURCES.values(), 1):
        for asset_id, info in source.index().items():
            if kind and info["kind"] != kind:
                continue
            entry = None
            matched, score = polyhaven.match(
                words,
                info.get("name", ""),
                " ".join((*info.get("tags", ()), *info.get("category", "").split("/"))),
                info.get("description", ""),
            )
            if matched:
                entry = _entry(source, asset_id, info)
                if allowed and license_family(entry["license"]) not in allowed:
                    continue
                found.append(((-matched, -score, rank, entry["name"], asset_id), entry))
    found.sort(key=lambda item: item[0])
    # A product sold in several colours is one result naming the others' ids.
    results, families = [], {}
    for _, entry in found:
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
    with _lock:
        if (folder / "manifest.json").is_file():
            return polyhaven.summary(polyhaven.verified(info["kind"], asset_id))
        with polyhaven.client() if http is None else polyhaven._borrow(http) as session:
            files = source.download(info, session)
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
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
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
        licenses = sorted({m.get("license", "") for _, m in assets} - {""})
        credit = next((m["credit"] for _, m in assets if m.get("credit")), name)
        listed = ", ".join(f"{m.get('name', a)[:40]} ({a})" for a, m in assets)
        notes.append(f"Assets from {credit}, {' / '.join(licenses)}: {listed}.")
    return [note[:300] for note in notes]
