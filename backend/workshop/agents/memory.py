"""Experiment memory: what earlier runs in this project measured, found by words or by joint.

Only measured facts come back: each earlier run's request, status and measured outcome,
movements with their measured results, the acceptance verdict and cost, with the run's ID and
date. The model's earlier answers do not: they are claims, and a cause copied from an earlier
answer once spread a wrong explanation into new runs (Failure Matrix F9). The saved run
records under `.workshop/runs/` are the memory; nothing else is stored.
"""

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from . import acceptance
from .models import RunRecord

# Read at most this many of the newest records, so a long-lived project stays quick to search.
SEARCHED = 200
MOVEMENTS = 6
NOTE = (
    "Measured results of earlier runs in this project, newest first. Use them as evidence of "
    "what happened then; the world may have changed since, so observe it before acting. "
    "Earlier answers are not included: they were claims, not measurements. A status says only "
    "how a run ended ('completed': the agent stopped); its outcome is what was measured: "
    "accepted, needs_review, movements_failed, or unchecked when it made no movement."
)


class RecallRuns(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    query: str | None = Field(
        default=None,
        max_length=200,
        description="Words to find in earlier requests or joint names, e.g. 'calf' or "
        "'camera'. Leave it out for the latest runs.",
    )
    joint: str | None = Field(
        default=None,
        max_length=64,
        description="Only runs that moved this joint, e.g. 'RR_calf_joint'.",
    )
    limit: int = Field(default=5, ge=1, le=10, description="How many runs to return.")


def _movements(run) -> list[dict]:
    moved = []
    for stage in run.stages:
        action = stage.action
        if action is None:
            continue
        moved.append(
            {
                "robot": action.request.entity_id,
                "targets": {t.name: t.position for t in action.request.targets},
                "status": action.status,
                "measured": (action.message or "")[:300],
            }
        )
    return moved


def recall(records: Path | None, request: RecallRuns) -> dict:
    """The earlier runs in `records` that match `request`, newest first."""
    files = []
    if records is not None and records.is_dir():
        files = sorted(records.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    words = re.findall(r"[a-z0-9_.-]+", (request.query or "").lower())
    found = []
    for path in files[:SEARCHED]:
        try:
            record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # An unreadable record is skipped, never guessed at.
        run = record.run
        prompt = getattr(run.request, "prompt", "") or ""
        movements = _movements(run)
        joints = {name for movement in movements for name in movement["targets"]}
        text = " ".join([prompt.lower(), *(j.lower() for j in joints)])
        # Any word may match, and runs that match more words come first: requiring every
        # word hid a run asked for as "spawn robot" when its request said "Spawn a Go1" (F32).
        matched = sum(word in text for word in words)
        if words and not matched:
            continue
        if request.joint and request.joint not in joints:
            continue
        found.append(
            (
                matched,
                {
                    "run_id": str(run.id),
                    "started": run.created_at.isoformat(timespec="seconds"),
                    "request": prompt[:400],
                    "status": run.status,
                    "outcome": acceptance.recorded_outcome(record),
                    "acceptance": run.acceptance.line if run.acceptance else None,
                    "movements": movements[:MOVEMENTS],
                    "cost_usd": round(run.spent_usd, 4),
                },
            )
        )
    found.sort(key=lambda item: (item[0], item[1]["started"]), reverse=True)
    searched = min(len(files), SEARCHED)
    runs = [run for _, run in found[: request.limit]]
    result = {"note": NOTE, "runs": runs, "searched": searched}
    if not found and searched:
        # Told only "no runs", a model said that the project had no earlier runs (F32).
        result["note"] = (
            f"None of the {searched} earlier runs in this project matched. They exist: "
            "call recall_runs with other words, or with no query for the latest runs."
        )
    return result
