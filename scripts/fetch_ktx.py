#!/usr/bin/env python3
"""Download Workshop's pinned KTX-Software (4.4.2) and verify it.

The editor's display textures are encoded as KTX2 with its `ktx` tool, which the GPU
holds in about a quarter of the memory of JPEG and PNG textures. The archive comes from
Khronos's GitHub releases and must match its published SHA-1 and Workshop's pinned
SHA-256; the installed files must match theirs. Set WORKSHOP_KTX to choose the folder
(default artifacts/tools).
"""

import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from workshop.external import ktx  # noqa: E402


def main() -> int:
    executable, reason = ktx.status()
    if executable is not None:
        print(f"{reason} is installed in {ktx.tool_root()}.")
        return 0
    root = ktx.tool_root().parent
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        archive = Path(folder) / ktx.ARCHIVE
        print(f"Downloading {ktx.URL}")
        with urllib.request.urlopen(ktx.URL, timeout=120) as response:
            archive.write_bytes(response.read())
        data = archive.read_bytes()
        if (
            hashlib.sha1(data).hexdigest() != ktx.ARCHIVE_SHA1
            or hashlib.sha256(data).hexdigest() != ktx.ARCHIVE_SHA256
        ):
            print("The download does not match KTX-Software's pinned checksums.", file=sys.stderr)
            return 1
        with tarfile.open(archive) as bundle:
            # Only the tool's own folder, without links that leave it.
            bundle.extractall(root, members=_inside(bundle), filter="data")
    executable, reason = ktx.status()
    print(reason if executable is not None else f"Installed files do not verify: {reason}")
    return 0 if executable is not None else 1


def _inside(bundle):
    for member in bundle.getmembers():
        if member.name == ktx.FOLDER or member.name.startswith(f"{ktx.FOLDER}/"):
            yield member


if __name__ == "__main__":
    sys.exit(main())
