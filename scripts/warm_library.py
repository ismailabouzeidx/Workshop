"""warm_library.py [WORKERS]: convert every downloaded catalog model once, then each member of
a model set, so that placing it in a world takes seconds at any scale (search_assets marks
it ready). Last night's living room spent 21 minutes downloading and 8 converting its 36
models. Each conversion runs in a process of its own (a tree's takes gigabytes), WORKERS
(default 1) at a time; failures are logged and skipped; whole models come first, so a run
stopped early has warmed what most placements use. Run with the Workshop venv and
PYTHONPATH=backend under a memory cap; artifacts/density/when_free.sh starts it once the
machine is free.
"""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "artifacts" / "density" / "warm.jsonl"
MOST_MEMBERS = 24


def one(asset_id, member, cut):
    from workshop.worlds.convert import cached, convert

    if cached(asset_id, member=member) is None:
        convert(asset_id, member=member, cut=cut)


def warm(asset_id, member):
    """Convert one model (or member) in a process of its own and log how it went."""
    started = time.time()
    try:
        for cut in ("cut", "nocut"):
            done = subprocess.run(
                [sys.executable, __file__, asset_id, member or "", cut],
                capture_output=True,
                text=True,
                timeout=900,
            )
            # Killed by a signal other than memory's: CoACD crashed; hull pieces instead.
            if not done.returncode < 0 or done.returncode == -9:
                break
        errors = [line for line in done.stderr.splitlines() if "Error" in line]
        failed = errors[-1][:200] if errors and done.returncode else None
        ok = done.returncode == 0
    except subprocess.TimeoutExpired:
        ok, failed = False, "took over 15 minutes"
    with open(LOG, "a") as log:
        log.write(
            json.dumps(
                {
                    "asset": asset_id,
                    "member": member,
                    "seconds": round(time.time() - started),
                    "ok": ok,
                    **({"error": failed} if failed else {}),
                }
            )
            + "\n"
        )


def main():
    if len(sys.argv) >= 3:  # A child: one conversion, cut unless told otherwise.
        one(sys.argv[1], sys.argv[2] or None, sys.argv[3:] != ["nocut"])
        return
    workers = int(sys.argv[1]) if len(sys.argv) == 2 else 1
    from workshop.external import polyhaven
    from workshop.worlds.convert import cached, members

    models = sorted(
        d.name
        for d in (polyhaven.cache_root() / "models").iterdir()
        if (d / "manifest.json").is_file()
    )
    LOG.parent.mkdir(parents=True, exist_ok=True)
    wanted = [(asset_id, None) for asset_id in models]
    for asset_id in models:
        try:
            listed = [m["member"] for m in members(asset_id)]
        except (OSError, ValueError, KeyError, IndexError):
            listed = []
        wanted += [(asset_id, member) for member in listed if len(listed) <= MOST_MEMBERS]
    pending = []
    for asset_id, member in wanted:
        try:
            if cached(asset_id, member=member) is not None:
                continue
        except Exception:
            pass
        pending.append((asset_id, member))
    print(f"{len(pending)} of {len(wanted)} to convert, {workers} at a time", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: warm(*job), pending))


if __name__ == "__main__":
    main()
