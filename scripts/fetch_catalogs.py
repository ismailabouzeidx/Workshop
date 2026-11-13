#!/usr/bin/env python3
"""Build Workshop's local catalog indexes for the asset sources beside Poly Haven.

Each source's own published metadata is downloaded once and kept as a compact index in
the asset cache (artifacts/polyhaven/catalogs, or WORKSHOP_ASSET_CACHE), so searching is
instant and offline; models and materials themselves download when an agent uses them.
Run again to refresh. Name sources to build only those, e.g. `fetch_catalogs.py abo`.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import httpx  # noqa: E402
from workshop.external import catalogs, polyhaven  # noqa: E402


def main(names) -> int:
    chosen = names or list(catalogs.SOURCES)
    unknown = [name for name in chosen if name not in catalogs.SOURCES]
    if unknown:
        print(f"Unknown sources {unknown}; choose from {list(catalogs.SOURCES)}.", file=sys.stderr)
        return 1
    headers = {"User-Agent": polyhaven.USER_AGENT}
    with httpx.Client(headers=headers, timeout=300, follow_redirects=True) as http:
        for name in chosen:
            source = catalogs.SOURCES[name]
            started = time.time()
            count = source.build(http)
            print(f"{source.name}: {count} assets indexed in {time.time() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
