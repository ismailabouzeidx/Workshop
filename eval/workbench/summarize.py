"""Summarize Benchmark Workbench batches as Markdown: results by capability, the four scores, time,
retries and cost per success, then a failure log with evidence links.

Usage: python eval/workbench/summarize.py OUT.md eval/results/BATCH [eval/results/BATCH ...]
Every row is judged again from its saved record and trial evidence, as the gate does.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from workshop.agents.models import RunRecord  # noqa: E402
from workshop.benchmark.report import load, wilson  # noqa: E402
from workshop.benchmark.tasks import load_tasks  # noqa: E402

AREAS = {"s": "Scene", "m": "Motion", "d": "Data", "t": "Training", "i": "Approvals"}
SCORES = ("scene", "outcome", "evidence", "delivery", "policy")


def area(task_id: str) -> str:
    part = task_id.removeprefix("wb-").removeprefix("h-")
    return AREAS.get(part[:1], "Other")


def config(metadata: dict, condition: str) -> str:
    if condition in ("reference", "negative"):
        return f"scripted {condition}"
    model = (metadata.get("model") or "?").split("/")[-1]
    serving = metadata.get("serving_provider")
    return f"{model} ({condition}{', ' + serving if serving else ''})"


def first_failure(record: RunRecord, checks: list) -> tuple[str, str, str]:
    """The first tool step that did not succeed, what was expected, what was observed."""
    failed = [c for c in checks if c["required"] and not c["passed"]]
    expected = "; ".join(f"{c['kind']} [{c['score']}]" for c in failed) or "-"
    observed = " ".join(c["detail"] for c in failed)[:400] or "-"
    stage = next((s for s in record.run.stages if s.status not in ("succeeded", "pending")), None)
    step = f"{stage.title} ({stage.status}): {(stage.message or '')[:160]}" if stage else "none"
    return step, expected, observed


def recovered(record: RunRecord) -> str:
    """Whether a step that failed was followed by the same tool succeeding. Only called for
    runs whose task failed, so a retry that worked is at most a partial recovery."""
    stages = record.run.stages
    bad = [i for i, s in enumerate(stages) if s.status in ("rejected", "failed")]
    if not bad:
        return "no failed step"
    retried = sorted(
        {
            stages[i].title
            for i in bad
            if any(t.title == stages[i].title and t.status == "succeeded" for t in stages[i + 1 :])
        }
    )
    if retried:
        return f"partly: {', '.join(retried)} worked on retry; the task still failed"
    return "no"


def main(out: Path, batches: list[Path]) -> None:
    tasks = load_tasks(ROOT / "eval" / "workbench" / "cases.json")
    # A configuration's latest batch decides each case: a rerun after a fix replaces the earlier
    # row, which is listed as superseded rather than counted twice.
    latest = {}
    for batch in batches:
        metadata, rows = load(batch, tasks)
        for row in rows:
            if row["condition"] == "reference" and "reliability" in batch.name:
                continue  # Measures the reference's own rate; reported apart.
            key = (config(metadata, row["condition"]), row["task"], row.get("repeat", 1))
            latest[key] = (batch, metadata, row)
    superseded = []
    for batch in batches:
        for row in load(batch, tasks)[1]:
            metadata = json.loads((batch / "metadata.json").read_text(encoding="utf-8"))
            key = (config(metadata, row["condition"]), row["task"], row.get("repeat", 1))
            if key in latest and latest[key][0] != batch:
                superseded.append((key[0], row["task"], batch.name, latest[key][0].name))
    groups = defaultdict(list)
    failures = []
    for batch, metadata, row in latest.values():
        name = config(metadata, row["condition"])
        groups[name].append(row)
        if row["success"] or row["condition"] == "negative":
            continue
        if "error" in row:
            failures.append((name, row["task"], "crash", row["error"][:200], "-", "-", "-", ""))
            continue
        path = batch / "runs" / f"{row['run_id']}.json"
        record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        step, expected, observed = first_failure(record, row["checks"])
        views = batch / "trials" / row["run_id"] / "views"
        evidence = f"[record]({path.relative_to(ROOT)})" + (
            f" · [views]({views.relative_to(ROOT)})" if views.is_dir() else ""
        )
        failures.append(
            (name, row["task"], step, expected, observed, recovered(record), evidence, "")
        )

    lines = ["# Benchmark Workbench results", ""]
    lines += [f"Batches: {', '.join(f'`{b.name}`' for b in batches)}.", ""]
    lines += [
        "| Configuration | Passed (95% CI) | Scene | Motion | Data | Training | Approvals |"
        " Scene score | Outcome score | Evidence score | Delivery | Policy | Median time |"
        " Retries | Cost | Cost per success |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in groups.items():
        passed = sum(r["success"] for r in rows)
        low, high = wilson(passed, len(rows))
        by_area = defaultdict(lambda: [0, 0])
        for r in rows:
            by_area[area(r["task"])][1] += 1
            by_area[area(r["task"])][0] += bool(r["success"])
        cells = [
            f"{by_area[a][0]}/{by_area[a][1]}" if by_area[a][1] else "—" for a in AREAS.values()
        ]
        score_cells = []
        for score in SCORES:
            judged = [
                all(c["passed"] for c in r.get("checks", []) if c["score"] == score)
                for r in rows
                if any(c["score"] == score for c in r.get("checks", []))
            ]
            score_cells.append(f"{sum(judged)}/{len(judged)}" if judged else "—")
        times = sorted(r.get("wall_seconds", 0) for r in rows if "wall_seconds" in r)
        median = times[len(times) // 2] if times else 0
        retries = sum(r.get("retries", 0) for r in rows)
        cost = sum(r.get("cost_usd") or 0 for r in rows)
        per = f"${cost / passed:.4f}" if passed else "—"
        if any(r.get("condition") in ("codex", "claude-code") for r in rows):
            # A client on the user's own plan reports no dollar cost; it uses the plan's limits.
            cost_cell, per = "plan", "plan"
        else:
            cost_cell = f"${cost:.4f}"
        lines.append(
            f"| {name} | {passed}/{len(rows)} ({low:.0%}–{high:.0%}) | "
            + " | ".join(cells)
            + " | "
            + " | ".join(score_cells)
            + f" | {median:.0f} s | {retries} | {cost_cell} | {per} |"
        )
    if superseded:
        lines += ["", "Superseded by a later batch (not counted twice):", ""]
        replaced = defaultdict(list)
        for name, task, old, new in superseded:
            replaced[(name, old, new)].append(task)
        lines += [
            f"- {name}: {len(cases)} case(s) from `{old}` replaced by `{new}`"
            + (f" ({', '.join(f'`{t}`' for t in sorted(cases))})" if len(cases) <= 4 else "")
            for (name, old, new), cases in replaced.items()
        ]
    lines += ["", "## Failure log", ""]
    if not failures:
        lines.append("No failures.")
    else:
        lines += [
            "| Configuration | Case | First failing step | Expected (failed checks) | Observed |"
            " Recovered | Evidence |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, task, step, expected, observed, rec, evidence, _ in failures:
            cell = observed.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {name} | `{task}` | {step} | {expected} | {cell} | {rec} | {evidence} |"
            )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p).resolve() for p in sys.argv[2:]])
