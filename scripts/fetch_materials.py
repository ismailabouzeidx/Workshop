#!/usr/bin/env python3
"""Download Workshop's pinned CC0 texture library and verify every file.

Textures come from Poly Haven (polyhaven.com) under CC0. Files are pinned by
sha256 in resources/materials/manifest.json; anything that does not match is
rejected. Set WORKSHOP_MATERIALS to choose the folder (default artifacts/materials).
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from workshop.external.materials import (  # noqa: E402
    MANIFEST,
    file_digest,
    library_root,
    load_manifest,
)

USER_AGENT = "Workshop/1.0 (texture library; github.com/ismailabouzeidx/Workshop)"


def fetch(manifest_path: Path, root: Path) -> list[str]:
    manifest = load_manifest(manifest_path)
    root.mkdir(parents=True, exist_ok=True)
    fetched = []
    for material in manifest.materials:
        target = root / f"{material.id}.jpg"
        if (
            target.is_file()
            and not target.is_symlink()
            and target.stat().st_size == material.bytes
            and file_digest(target) == material.sha256
        ):
            continue
        request = urllib.request.Request(material.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(material.bytes + 1)
        if len(data) != material.bytes or hashlib.sha256(data).hexdigest() != material.sha256:
            raise SystemExit(f"{material.id}: download does not match its pinned sha256.")
        temporary = root / f".{material.id}.part"
        temporary.write_bytes(data)
        os.replace(temporary, target)
        fetched.append(material.id)
    expected = {f"{m.id}.jpg" for m in manifest.materials}
    extra = sorted(entry.name for entry in root.iterdir() if entry.name not in expected)
    if extra:
        raise SystemExit(
            f"Remove unexpected files from {root} so the sandbox can mount it: {', '.join(extra)}"
        )
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or library_root()
    fetched = fetch(args.manifest, root)
    manifest = load_manifest(args.manifest)
    print(
        f"{len(manifest.materials)} textures verified in {root} "
        f"({len(fetched)} downloaded). {manifest.attribution}."
    )


if __name__ == "__main__":
    main()
