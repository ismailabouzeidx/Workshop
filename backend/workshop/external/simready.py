"""Prepare one NVIDIA SimReady package for Workshop's model and baking tools."""

import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .materials import REPOSITORY
from .providers import BlenderProvider

DATASET = "nvidia/simready-assets"
REVISION = "21b045a878e13d4ca922f0f8ebc2ff1e84bb06d4"
COLLECTION = f"https://huggingface.co/datasets/{DATASET}"
METADATA = "com.nvidia.simready.packaging.json"
ROOTS = ".metadata/com.nvidia.simready.root_usds.json"
BOM = ".metadata/com.nvidia.simready.packaging.bom.json"
PACKAGE = re.compile(r"[A-Za-z0-9_]{1,71}")


def root():
    return Path(os.environ.get("WORKSHOP_SIMREADY_ROOT") or REPOSITORY / "artifacts/simready")


def entries(include_hub):
    packages = {}
    if include_hub:
        from huggingface_hub import HfApi
        from huggingface_hub.hf_api import RepoFolder

        tree = HfApi().list_repo_tree(DATASET, repo_type="dataset", revision=REVISION, token=False)
        packages.update((entry.path, None) for entry in tree if isinstance(entry, RepoFolder))
    packages.update((path.parent.name, path) for path in root().glob(f"*/{METADATA}"))
    for package, metadata in sorted(packages.items()):
        if not PACKAGE.fullmatch(package):
            continue
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", package).replace("_", " ").lower()
        name = re.sub(r" [a-z]\d+$", "", words)
        yield (
            f"simready_{package}",
            {
                "kind": "models",
                "name": name,
                "tags": ["NVIDIA", "SimReady", "OpenUSD"],
                "license": json.loads(metadata.read_bytes())["license"]
                if metadata
                else "CC-BY-4.0",
                "package": package,
                "installed": metadata is not None,
            },
        )


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid SimReady package path {name!r}.")
    return path


def package_file(package, name):
    path = (package / relative(name)).resolve()
    if not path.is_relative_to(package.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid SimReady package file {name!r}.")
    return path


def download(package_name, directory):
    """Download just the selected package at the indexed revision, with its relative paths."""
    from huggingface_hub import hf_hub_download

    def fetch(name):
        hf_hub_download(
            DATASET,
            f"{package_name}/{relative(name)}",
            repo_type="dataset",
            revision=REVISION,
            local_dir=directory,
            token=False,
        )

    package = directory / package_name
    for name in (METADATA, ROOTS, BOM):
        fetch(name)
    items = json.loads(package_file(package, BOM).read_bytes())["items"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, (item["relative_path"] for item in items)))
    return package


def prepare(entry):
    """Compose the root layer inside Blender's existing sandbox and export its visible meshes."""
    from .worker import run_blender, safe_file

    name = entry["package"]
    if not PACKAGE.fullmatch(name):
        raise ValueError("Invalid SimReady package name.")
    provider = BlenderProvider.from_environment()
    available, reason = provider.availability()
    if not available:
        raise ValueError(reason)
    with tempfile.TemporaryDirectory(prefix="workshop-simready-") as tmp:
        package = root() / name
        if not (package / METADATA).is_file():
            try:
                package = download(name, Path(tmp) / "download")
            except OSError as error:
                raise ValueError(
                    f"Could not fetch NVIDIA SimReady package {name}: {error}"
                ) from error

        info = json.loads(package_file(package, METADATA).read_bytes())
        bill = package_file(package, BOM)
        hashes = {m["name"]: m["hash"]["sha256"] for m in info["metadata"]}
        if hashlib.sha256(bill.read_bytes()).hexdigest() != hashes.get(bill.name):
            raise ValueError("The SimReady bill of materials does not match its package manifest.")
        for item in json.loads(bill.read_bytes())["items"]:
            path = package_file(package, item["relative_path"])
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["hash"]["sha256"]:
                    raise ValueError(f"SimReady checksum mismatch for {item['relative_path']}.")
        layers = json.loads(package_file(package, ROOTS).read_bytes())["entries"]
        if len(layers) != 1:
            raise ValueError("Choose a SimReady prop with one root USD layer.")
        layer = package_file(package, layers[0]).relative_to(package.resolve())
        job = Path(tmp) / "convert"
        job.mkdir()
        (job / "request.json").write_text(json.dumps({"layer": layer.as_posix()}))
        command = provider.command(job, "simready", source_package=package.resolve())
        try:
            run_blender(job, command, seconds=300, files=16, size=512 << 20, activity="USD import")
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        measured = json.loads(safe_file(job, "dimensions.json", 2048).read_bytes())
        metadata = {
            "package_id": info["package_id"],
            "root_layer": layer.as_posix(),
            "license": info["license"],
            "content_sha256": info["content_hash"]["sha256"],
            "dimensions_m": measured["dimensions_m"],
            "polycount": measured["polycount"],
        }
        return {
            "model.glb": safe_file(job, "model.glb", 512 << 20).read_bytes(),
            "simready.json": json.dumps(metadata).encode(),
        }
