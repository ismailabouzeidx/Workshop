"""Poly Haven's CC0 models, textures and skies, downloaded when an agent asks for them.

Only Poly Haven's API (api.polyhaven.com) and download host (dl.polyhaven.org) are
contacted, over HTTPS, from the host process; the Blender sandbox never touches the
network. Every file is checked against the size and MD5 that Poly Haven lists before it
is kept, and the cache records each file's SHA-256 so later uses can verify it. The
sandbox mounts the cache read-only at /assets. Poly Haven asks API users for a
descriptive User-Agent and credit; Workshop credits each asset it uses.
"""

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from .materials import REPOSITORY, Material

API = "https://api.polyhaven.com"
DOWNLOAD_HOST = "dl.polyhaven.org"
USER_AGENT = "Workshop/1.0 (asset library; github.com/ismailabouzeidx/Workshop)"
LICENSE = "CC0-1.0"
KINDS = ("models", "textures", "hdris")
ASSET_ID = re.compile(r"[A-Za-z0-9_]{1,80}")
SAFE_PATH = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
CATALOG_SECONDS = 7 * 24 * 3600
# The texture maps Workshop keeps: color for every renderer, roughness and height for
# Cycles (photos, looks and baked lighting show the surface's relief as a bump).
TEXTURE_MAPS = {"Diffuse": "diff", "Rough": "rough", "Displacement": "disp"}
# Sharper copies for Cycles and the editor's display scene, where Poly Haven has them:
# floors and walls fill the view, furniture stands close to it, and a sky is seen behind
# every window. MuJoCo and the robot cameras keep the 1K texture files; a model's
# textures reach them through the scene's texture budget.
SHARP = {"textures": "2k", "hdris": "4k", "models": "2k"}

_lock = threading.Lock()
_catalogs = threading.RLock()
_verified: dict[Path, tuple[int, int, int]] = {}


def cache_root() -> Path:
    configured = os.environ.get("WORKSHOP_ASSET_CACHE", "").strip()
    return Path(configured).expanduser() if configured else REPOSITORY / "artifacts" / "polyhaven"


def client():
    import httpx

    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=False)


def _json(http, url):
    response = http.get(url)
    response.raise_for_status()
    return response.json()


def catalog(kind, http=None):
    """Poly Haven's list of `kind` assets, refreshed weekly."""
    if kind not in KINDS:
        raise ValueError("Choose models, textures or hdris.")
    path = cache_root() / f"catalog-{kind}.json"
    with _catalogs:
        # Lookups may run side by side; one of them refreshes a stale catalog.
        if path.is_file() and time.time() - path.stat().st_mtime < CATALOG_SECONDS:
            return json.loads(path.read_text())
        with client() if http is None else _borrow(http) as session:
            data = _json(session, f"{API}/assets?t={kind}")
        if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
            raise ValueError("Poly Haven returned an unexpected asset list.")
        data = {key: value for key, value in data.items() if ASSET_ID.fullmatch(key)}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(path)
        return data


class _borrow:
    """Use a caller's HTTP client without closing it."""

    def __init__(self, http):
        self.http = http

    def __enter__(self):
        return self.http

    def __exit__(self, *_):
        return False


def meters(info):
    dimensions = info.get("dimensions")
    if isinstance(dimensions, list) and len(dimensions) in (2, 3):
        return [round(float(value) / 1000, 3) for value in dimensions]
    return None


STOPWORDS = {"the", "and", "for", "with", "from", "that", "this", "some", "any", "old", "new"}


def stems(text):
    """Lowercase words without a plural ending, so "shelves" finds "shelf" in names."""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 4 and word.endswith("ves"):
            word = word[:-3] + "f"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def entry(kind, asset_id, info, *, brief=False):
    """An asset as the agent sees it: id, name, where it sits in Poly Haven's
    catalog, its real size and polycount; `brief` leaves out tags and description."""
    return {
        "id": asset_id,
        "kind": kind,
        "name": info.get("name", asset_id),
        "category": str(info.get("category", ""))[:120],
        **({} if brief else {"tags": list(info.get("tags", ()))[:6]}),
        **({"dimensions_m": meters(info)} if kind != "hdris" and meters(info) else {}),
        **({"polycount": info["polycount"]} if "polycount" in info else {}),
        **({} if brief else {"description": str(info.get("description", ""))[:200]}),
    }


def query_words(query):
    """The words a query looks for: stems without stopwords, unless that leaves none."""
    words = set(stems(query))
    words = {word for word in words if len(word) > 2 and word not in STOPWORDS} or words
    if not words:
        raise ValueError("Describe what to look for, e.g. 'wooden chair' or 'sunset sky'.")
    return words


def features(name, labels, description):
    """What `match` compares a query with, worked out once per asset."""
    name = name.lower().replace("_", " ")
    return name, set(stems(name)), set(stems(labels)), set(stems(description))


def match(words, name, labels, description, prepared=None):
    """(words matched, score) of one asset: a whole word of its name counts most,
    "shelf" inside "bookshelf" less, then its tags or categories, then its description.
    `prepared` is the asset's features(), when kept from an earlier search."""
    name, tokens, labels, description = prepared or features(name, labels, description)
    score, matched = 0, 0
    for word in words:
        points = (
            (3 if word in tokens else 2 if word in name else 0)
            + 2 * (word in labels)
            + (word in description)
        )
        score += points
        matched += points > 0
    return matched, score


def scored(words, kind=None, http=None):
    """(words matched, score, name, kind, id, entry) of each Poly Haven asset that
    matches any word, for ranking beside other sources (catalogs.search)."""
    for each in (kind,) if kind else KINDS:
        for asset_id, info in catalog(each, http).items():
            labels = " ".join(
                map(
                    str,
                    (
                        *info.get("tags", ()),
                        *info.get("categories", ()),
                        *str(info.get("category", "")).split("/"),
                    ),
                )
            )
            matched, score = match(
                words,
                f"{asset_id} {info.get('name', '')}",
                labels,
                str(info.get("description", "")),
            )
            if matched:
                yield (
                    matched,
                    score,
                    info.get("name", asset_id),
                    each,
                    asset_id,
                    entry(each, asset_id, info),
                )


def search(query, kind=None, limit=12, http=None):
    """Assets matching any query word in their name, tags, categories or description,
    those matching the most words first: a query may list alternatives."""
    found = sorted(
        ((-m, -s, name, each, asset_id), found)
        for m, s, name, each, asset_id, found in scored(query_words(query), kind, http)
    )
    return [found for _, found in found[:limit]]


def categories(kind="models", http=None):
    """Poly Haven's catalog sections for `kind`, two levels deep, with asset counts."""
    counts: dict[str, int] = {}
    for info in catalog(kind, http).values():
        parts = (str(info.get("category", "")) or "Other").split("/")
        for depth in (1, 2):
            if depth <= len(parts):
                key = "/".join(parts[:depth])
                counts[key] = counts.get(key, 0) + 1
    return [{"category": key, "assets": count} for key, count in sorted(counts.items())]


def browse(category, kind="models", offset=0, limit=40, http=None):
    """One page of the assets filed under a catalog section, by name: `category` is a
    section path or any part of one, matched without regard to case."""
    wanted = " ".join(str(category).lower().split())
    found = sorted(
        (str(info.get("name", asset_id)).lower(), asset_id, info)
        for asset_id, info in catalog(kind, http).items()
        if wanted in " ".join(str(info.get("category", "")).lower().split())
    )
    return {
        "category": category,
        "kind": kind,
        "total": len(found),
        "offset": offset,
        "assets": [
            entry(kind, asset_id, info, brief=True)
            for _, asset_id, info in found[offset : offset + limit]
        ],
    }


def _plan(kind, asset_id, files):
    """(relative path, url, md5, size) of each file Workshop keeps for an asset."""
    plan = []
    if not isinstance(files, dict):
        raise ValueError("Poly Haven listed this asset's files in an unexpected form.")
    if kind == "models":
        listed = files.get("gltf", {}).get("1k", {}).get("gltf")
        if not isinstance(listed, dict):
            # Some models are published only as .blend or FBX; Blender imports glTF.
            raise ValueError("This model has no glTF file at 1K on Poly Haven; choose another.")
        plan.append((Path(urlparse(str(listed["url"])).path).name, listed))
        plan += list(listed.get("include", {}).items())
        sharp = files.get("gltf", {}).get(SHARP["models"], {}).get("gltf")
        if isinstance(sharp, dict):
            # The sharp glTF shares files with the 1K one by name (its geometry); kept
            # only when those are the same files, so neither glTF reads the other's.
            extra = [(Path(urlparse(str(sharp["url"])).path).name, sharp)]
            extra += list(sharp.get("include", {}).items())
            kept = dict(plan)
            if all(name not in kept or kept[name].get("md5") == e.get("md5") for name, e in extra):
                plan += [(name, e) for name, e in extra if name not in kept]
    elif kind == "textures":
        for key, short in TEXTURE_MAPS.items():
            listed = files.get(key, {}).get("1k", {}).get("jpg")
            if listed:
                plan.append((f"{asset_id}_{short}_1k.jpg", listed))
        if not plan or not plan[0][0].endswith("_diff_1k.jpg"):
            raise ValueError("This texture has no color map at 1K.")
        sharp = SHARP["textures"]
        for key, short in TEXTURE_MAPS.items():
            listed = files.get(key, {}).get(sharp, {}).get("jpg")
            if listed:
                plan.append((f"{asset_id}_{short}_{sharp}.jpg", listed))
    else:
        listed = files.get("hdri", {}).get("1k", {}).get("hdr")
        if not isinstance(listed, dict):
            raise ValueError("This sky has no 1K HDR file on Poly Haven; choose another.")
        plan.append((f"{asset_id}_1k.hdr", listed))
        sharp = files.get("hdri", {}).get(SHARP["hdris"], {}).get("hdr")
        if isinstance(sharp, dict):
            plan.append((f"{asset_id}_{SHARP['hdris']}.hdr", sharp))
    checked = []
    for relative, listed in plan:
        try:
            url = urlparse(str(listed["url"]))
            md5, size = str(listed["md5"]), int(listed["size"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Poly Haven listed a file without its checksum or size.") from None
        if url.scheme != "https" or url.hostname != DOWNLOAD_HOST:
            raise ValueError("Poly Haven listed a file outside its download host.")
        if not SAFE_PATH.fullmatch(relative) or ".." in relative.split("/"):
            raise ValueError("Poly Haven listed an unexpected file path.")
        checked.append((relative, listed["url"], md5, size))
    # No size cap: the dense scanned trees are hundreds of MiB at 1K, and use_model
    # lightens any model to its triangle budget inside Blender's memory limit.
    return checked


def fetch(asset_id, http=None):
    """Download an asset once into the cache; returns how authoring code can use it."""
    if not ASSET_ID.fullmatch(asset_id or ""):
        raise ValueError("Use an asset id returned by search_assets.")
    kind = next((each for each in KINDS if asset_id in catalog(each, http)), None)
    if kind is None:
        raise ValueError(f"Poly Haven has no asset {asset_id!r}; call search_assets first.")
    folder = cache_root() / kind / asset_id
    with _lock:
        if (folder / "manifest.json").is_file() and not stale(folder, kind):
            return summary(verified(kind, asset_id))
        info = catalog(kind, http)[asset_id]
        with client() if http is None else _borrow(http) as session:
            plan = _plan(kind, asset_id, _json(session, f"{API}/files/{asset_id}"))
            folder.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".fetch-", dir=folder.parent))
            try:
                files = {}
                for relative, url, md5, size in plan:
                    response = session.get(url)
                    response.raise_for_status()
                    data = response.content
                    if len(data) != size or hashlib.md5(data).hexdigest() != md5:
                        raise ValueError(f"{relative} does not match Poly Haven's checksum.")
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    files[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "size": size}
                manifest = {
                    "id": asset_id,
                    "kind": kind,
                    "name": info.get("name", asset_id),
                    "license": LICENSE,
                    "source": f"https://polyhaven.com/a/{asset_id}",
                    "files": files,
                    "dimensions_m": meters(info),
                    "polycount": info.get("polycount"),
                }
                if kind == "textures":
                    manifest["maps"] = sorted(TEXTURE_MAPS.values())
                if kind in SHARP:
                    # Asked for, whether or not Poly Haven publishes it for this asset.
                    manifest["sharp"] = SHARP[kind]
                (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
                old = None
                if folder.exists():  # A texture cached before Workshop kept its height.
                    old = folder.with_name(f".old-{asset_id}-{os.getpid()}")
                    os.replace(folder, old)
                os.replace(staging, folder)
                if old is not None:
                    shutil.rmtree(old, ignore_errors=True)
                    _verified.pop(folder, None)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    return summary(manifest)


def stale(folder, kind):
    """Whether a cached texture or sky predates a map or resolution Workshop now keeps."""
    if kind not in SHARP:
        return False
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    if manifest.get("sharp") != SHARP[kind]:
        return True
    maps = manifest.get("maps", ["diff", "rough"]) if kind == "textures" else []
    return bool(set(TEXTURE_MAPS.values()) - set(maps)) if kind == "textures" else False


def verified(kind, asset_id):
    """The cached asset's manifest, after checking every file's SHA-256 once."""
    folder = cache_root() / kind / asset_id
    manifest = json.loads((folder / "manifest.json").read_text())
    for relative, recorded in manifest["files"].items():
        path = folder / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Downloaded asset {asset_id} is incomplete; fetch it again.")
        stat = path.stat()
        key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if _verified.get(path) != key:
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded["sha256"]:
                raise ValueError(f"Downloaded asset {asset_id} changed on disk; fetch it again.")
            _verified[path] = key
    return manifest


def tile_size(manifest):
    """Meters one texture repeat covers, from Poly Haven's real-world size."""
    size = (manifest.get("dimensions_m") or [2.0])[0]
    return float(min(20.0, max(0.2, size)))


def summary(manifest):
    asset_id, kind = manifest["id"], manifest["kind"]
    size = manifest.get("dimensions_m")
    use = {
        "models": f'use_model("{asset_id}", location=(x, y, 0), rotation=0.0)',
        "textures": f'use_material(obj, "{asset_id}")',
        "hdris": f'use_sky("{asset_id}")',
    }[kind]
    return {
        "id": asset_id,
        "kind": kind,
        "name": manifest["name"],
        "use": f"from workshop_blender import use_model, use_material, use_sky; {use}",
        **({"dimensions_m": size} if size and kind != "hdris" else {}),
        **({"polycount": manifest["polycount"]} if manifest.get("polycount") else {}),
        "source": manifest.get("source_name", "Poly Haven"),
        "license": manifest.get("license", LICENSE),
        **({"credit": manifest["credit"]} if manifest.get("credit") else {}),
    }


def texture_material(asset_id):
    """A downloaded texture as a library Material, with its verified color map bytes."""
    from PIL import Image

    if (
        not ASSET_ID.fullmatch(asset_id)
        or not (cache_root() / "textures" / asset_id / "manifest.json").is_file()
    ):
        raise ValueError(
            f"Unknown library material {asset_id!r}; call list_materials, or search_assets "
            "and fetch_asset for a Poly Haven texture."
        )
    manifest = verified("textures", asset_id)
    name = f"{asset_id}_diff_1k.jpg"
    data = (cache_root() / "textures" / asset_id / name).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        mean = image.convert("RGB").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    material = Material(
        id=asset_id,
        name=manifest["name"],
        tile_m=tile_size(manifest),
        color="#" + "".join(f"{channel:02x}" for channel in mean),
        tags=(),
        url=f"https://{DOWNLOAD_HOST}/{asset_id}",
        sha256=manifest["files"][name]["sha256"],
        bytes=len(data),
        width=width,
        height=height,
    )
    return material, data
