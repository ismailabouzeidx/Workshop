#!/usr/bin/env python3
"""Build Workshop's local catalog indexes for the asset sources beside Poly Haven.

Each source's own published metadata is downloaded once and kept as a compact index in
the asset cache (artifacts/polyhaven/catalogs, or WORKSHOP_ASSET_CACHE), so searching is
instant and offline; models and materials themselves download when an agent uses them.
Run again to refresh. Name sources to build only those, e.g. `fetch_catalogs.py abo`.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import httpx  # noqa: E402
from workshop.external import catalogs, polyhaven  # noqa: E402


def main(names) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*")
    parser.add_argument(
        "--local-only", action="store_true", help="Index installed SimReady packages offline."
    )
    args = parser.parse_args(names)
    chosen = args.sources or (["simready"] if args.local_only else list(catalogs.SOURCES))
    if args.local_only and chosen != ["simready"]:
        parser.error("--local-only applies to the simready source.")
    unknown = [name for name in chosen if name not in catalogs.SOURCES]
    if unknown:
        print(f"Unknown sources {unknown}; choose from {list(catalogs.SOURCES)}.", file=sys.stderr)
        return 1
    headers = {"User-Agent": polyhaven.USER_AGENT}
    with httpx.Client(headers=headers, timeout=300, follow_redirects=True) as http:
        for name in chosen:
            source = catalogs.SOURCES[name]
            started = time.time()
            count = source.build(http, include_hub=False) if args.local_only else source.build(http)
            print(f"{source.name}: {count} assets indexed in {time.time() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
