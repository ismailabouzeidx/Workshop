"""Side-by-side picture sheets of every Workbench case: one row per configuration (the scripted
reference and each model), one column per rendered view, each row labelled with its verdict.

A second, blind set labels the rows A, B, C … in a per-case shuffled order, for reviewing visual
fidelity without knowing the model; the key is written separately, to open after the review.

Usage: python eval/workbench/compare.py OUT_DIR eval/results/BATCH [eval/results/BATCH ...]
Needs ImageMagick's `montage`. Rows come from the batches' rows.jsonl and trials/*/views.
"""

import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from workshop.benchmark.report import load  # noqa: E402
from workshop.benchmark.tasks import load_tasks  # noqa: E402

VIEWS = ("overview", "close", "corner")
TILE = "480x270+6+6"


def configuration(batch: Path, condition: str) -> str:
    if condition in ("reference", "negative"):
        return f"scripted {condition}"
    metadata = json.loads((batch / "metadata.json").read_text(encoding="utf-8"))
    return (metadata.get("model") or "?").split("/")[-1] + f" ({condition})"


def collect(batches):
    """Each case's trials, with verdicts judged again from the saved records by the current
    checks, as the results table and the gate judge them (not the verdict stored at run time).
    A configuration's latest batch decides each case, as in the results table."""
    tasks = load_tasks(ROOT / "eval" / "workbench" / "cases.json")
    latest = {}
    for batch in batches:
        if "reliability" in batch.name:
            continue
        for row in load(batch, tasks)[1]:
            views = batch / "trials" / row.get("run_id", "-") / "views"
            pictures = [views / f"{v}.jpg" for v in VIEWS]
            if row["condition"] == "negative" or not all(p.is_file() for p in pictures):
                continue
            verdict = "PASS" if row["success"] else "FAIL"
            name = configuration(batch, row["condition"])
            latest[(row["task"], name)] = (name, verdict, pictures)
    cases = defaultdict(list)
    for (task, _), entry in latest.items():
        cases[task].append(entry)
    return cases


def sheet(rows, out: Path, title: str) -> None:
    args = ["montage"]
    for label, pictures in rows:
        for view, picture in zip(VIEWS, pictures, strict=True):
            args += ["-label", f"{label} · {view}", str(picture)]
    args += ["-tile", f"{len(VIEWS)}x", "-geometry", TILE, "-pointsize", "16", "-title", title]
    args += ["-background", "white", str(out)]
    subprocess.run(args, check=True)


def main(out: Path, batches) -> None:
    (out / "named").mkdir(parents=True, exist_ok=True)
    (out / "blind").mkdir(parents=True, exist_ok=True)
    key = {}
    index = ["# Workbench picture comparison", "", "| Case | Named | Blind |", "|---|---|---|"]
    for task, entries in sorted(collect(batches).items()):
        sheet(
            [(f"{name} — {verdict}", pictures) for name, verdict, pictures in entries],
            out / "named" / f"{task}.jpg",
            task,
        )
        shuffled = entries[:]
        random.Random(task).shuffle(shuffled)
        letters = [chr(ord("A") + i) for i in range(len(shuffled))]
        blind = zip(letters, shuffled, strict=True)
        sheet(
            [(letter, pictures) for letter, (_, _, pictures) in blind],
            out / "blind" / f"{task}.jpg",
            f"{task} (blind)",
        )
        key[task] = {
            letter: {"configuration": name, "verdict": verdict}
            for letter, (name, verdict, _) in zip(letters, shuffled, strict=True)
        }
        index.append(f"| `{task}` | [named](named/{task}.jpg) | [blind](blind/{task}.jpg) |")
    (out / "blind-key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    (out / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"Wrote {len(key)} cases to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p).resolve() for p in sys.argv[2:]])
