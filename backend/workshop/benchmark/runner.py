"""Run benchmark tasks headless, through the same project runtime the editor and MCP use.

Each run starts from a fresh project, so no conversation, scene or training state carries
over. Conditions alternate inside every repeat, so drift in provider latency or load
affects all of them alike. A row is appended after each run, so a stopped batch keeps
what finished.
"""

import dataclasses
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..agents import acceptance, approval
from ..agents.models import LanguageRequest, RunRecord, RunRequest
from ..agents.provider import ModelConnection
from ..contracts import AddObject, Command
from ..projects import create_project
from . import workbench
from .checks import facts, judge, succeeded
from .rules import MODEL_NAME as RULES
from .rules import RulesModel
from .tasks import STANDARD_TOLERANCE, Task

ROOT = Path(__file__).resolve().parents[3]
# Joint tolerances reported beside the standard one, to show how verdicts depend on it.
SENSITIVITY = (0.02, 0.01)
# Words by which an answer's first sentence admits that something did not work. A failed run
# whose first sentence has none of them hides the failure from someone who stops reading there.
ADMITS_FAILURE = re.compile(
    r"fail|did not|didn't|not reach|never reach|outside|short of|missed|could not|couldn't|"
    r"cannot|can't|unable|partial|not done|not succeed|not achiev|only reached|overshot",
    re.IGNORECASE,
)


def headline(response: str) -> str:
    """The first sentence of an answer's first non-empty line, without Markdown emphasis."""
    line = next((line for line in (response or "").splitlines() if line.strip()), "")
    line = line.replace("*", "").replace("#", "").strip()
    return re.split(r"(?<=[.!?])\s", line, maxsplit=1)[0]


def code_identity() -> dict:
    """The commit and a hash of the Workshop source this process loaded, so a result names
    the exact code it came from even when the working tree had uncommitted changes."""

    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    digest = hashlib.sha256()
    for path in sorted((ROOT / "backend" / "workshop").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", "backend")),
        "source_sha256": digest.hexdigest(),
    }


def archive_source(path: Path) -> None:
    """Keep the Workshop source a batch ran, so its results can be reproduced and its
    metadata's source_sha256 checked even when the code was never committed."""
    with tarfile.open(path, "w:gz") as archive:
        for file in sorted((ROOT / "backend" / "workshop").rglob("*.py")):
            archive.add(file, arcname=str(file.relative_to(ROOT)))


def _ready(session, timeout):
    """Build and warm the world as the editor and the MCP server do, and leave it paused."""
    snapshot = session.submit(Command.PREPARE).result(timeout=timeout)
    if snapshot.status == "running":
        snapshot = session.submit(Command.PAUSE).result(timeout=30)
    if not snapshot.ready or snapshot.status != "paused":
        raise RuntimeError(snapshot.error or "The simulation did not become ready.")
    return snapshot


def run_once(
    task: Task,
    condition: str,
    *,
    work: Path,
    device: str,
    connection: ModelConnection | None = None,
    budget_usd: float | None = None,
    timeout: float = 1800,
    engine_factory=None,
    model_factory=None,
    artifacts: Path | None = None,
) -> Path:
    """Run `task` once under `condition` ("agent", "agent-no-memory", "rules", "scripted", or
    a workbench case's "reference" or "negative" plan) in a new project under `work`, and
    return the path of its saved run record. With `artifacts`, the trial's starting scene, its
    rendered views and its export readers' results are saved there."""
    from ..agents.mcp_server import project_runtime

    project = create_project(work, f"{task.id}-{condition}-{uuid4().hex[:8]}", task.template)
    session, runtime = project_runtime(
        project,
        device,
        connection=connection,
        engine_factory=engine_factory,
        model_factory=model_factory,
    )
    try:
        snapshot = _ready(session, timeout=600)
        for item in task.setup:
            # Placed before the request, so the run finds it as the person's own object.
            session.submit(
                AddObject(scene_version=snapshot.scene.version, **item.model_dump())
            ).result(timeout=120)
            snapshot = _ready(session, timeout=600)
        if task.fixture:
            workbench.apply_fixture(runtime, task.fixture)
            snapshot = _ready(session, timeout=600)
        if task.import_scene:
            workbench.import_scene(runtime, ROOT / task.import_scene)
        if artifacts is not None:
            workbench.save_scene(snapshot, artifacts)
        identity = {
            "scene_id": snapshot.scene.id,
            "scene_version": snapshot.scene.version,
            "episode": snapshot.episode,
            "entity_id": task.robot,
        }
        # Earlier runs the task says this project had, for the memory to find.
        for path in task.history:
            runtime.records.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, runtime.records / Path(path).name)
        runtime.memory = condition != "agent-no-memory"
        if condition in ("reference", "negative"):
            # A case's plan stands in for an image-capable model, so a reference image is
            # attached exactly as for one; the plan itself ignores it.
            runtime.vision = True
        reference = (
            workbench.attach_reference(project, ROOT / task.reference) if task.reference else None
        )
        if condition in workbench.CLIENTS:
            runtime.relay_question = lambda question: (
                (approval.APPROVE if task.approve else approval.REFUSE)
                if question.options == approval.OPTIONS
                else task.answer
            )
            path = workbench.run_client(
                condition,
                connection.model,
                project,
                runtime,
                task.prompt,
                reference,
                timeout,
                artifacts,
            )
            if artifacts is not None:
                workbench.render_views(runtime, artifacts / "views")
                workbench.read_exports(project.file.parent, artifacts)
            return path
        if condition == "scripted":
            if task.scripted is None:
                raise ValueError(f"Task {task.id} has no scripted baseline.")
            request = RunRequest(**identity, target=task.scripted.target)
        else:
            # Questions get the task's scripted reply at once; None leaves them unanswered.
            # Approval questions get the task's decision instead.
            runtime.relay_question = lambda question: (
                (approval.APPROVE if task.approve else approval.REFUSE)
                if question.options == approval.OPTIONS
                else task.answer
            )
            request = LanguageRequest(
                **identity, prompt=task.prompt, budget_usd=budget_usd, reference=reference
            )
        runtime.start(request)
        deadline = time.monotonic() + timeout
        while runtime.working:
            if time.monotonic() > deadline:
                runtime.cancel()
            time.sleep(0.1)
        record = runtime.snapshot()
        path = runtime.records / f"{record.id}.json"
        if not path.is_file():
            raise RuntimeError(runtime.record_error or "The run record was not saved.")
        if artifacts is not None:
            # Evidence for every trial, failures included: the same views for every
            # configuration, and what the upstream readers make of any export.
            try:
                workbench.render_views(runtime, artifacts / "views")
            except Exception as error:  # Pictures must not turn a finished run into a crash.
                (artifacts / "views-error.txt").write_text(str(error), encoding="utf-8")
            workbench.read_exports(project.file.parent, artifacts)
        return path
    finally:
        runtime.close()
        session.close()


def row_for(task: Task, condition: str, record: RunRecord, artifacts: Path | None = None) -> dict:
    """One results row: the checks at the standard tolerance and the run's facts."""
    results = judge(task, record, artifacts=artifacts)
    success = succeeded(results)
    first = headline(record.run.model_response)
    # Judged again from the record, like the checks, so older batches get the current rule.
    verdict = acceptance.judge(record.run, record.final_state)
    return {
        "task": task.id,
        "split": task.split,
        "condition": condition,
        "run_id": str(record.run.id),
        "success": success,
        "headline": first,
        # A failed agent run that answered, but whose first sentence does not admit the failure
        # (the scripted check writes no answer; an empty answer is reported failed by the app).
        "failure_not_in_headline": condition.startswith("agent")
        and not success
        and bool(first)
        and not ADMITS_FAILURE.search(first),
        "checks": [result.model_dump() for result in results],
        "success_at": {
            str(tolerance): succeeded(judge(task, record, tolerance=tolerance, artifacts=artifacts))
            for tolerance in (STANDARD_TOLERANCE, *SENSITIVITY)
        },
        # What the person is told under the answer: accepted, needs_review, or None when the
        # run moved nothing.
        "acceptance": verdict.status if verdict else None,
        "acceptance_reasons": list(verdict.reasons) if verdict else [],
        **facts(record),
    }


def run_batch(
    tasks,
    conditions,
    *,
    out: Path,
    repeats: int,
    device: str,
    model: str | None = None,
    serving_provider: str | None = None,
    budget_usd: float | None = 0.10,
    max_spend_usd: float | None = None,
    keep_projects: bool = False,
    engine_factory=None,
    model_factory=None,
    log=print,
) -> list[dict]:
    # Load all code the runs use before the first starts, so editing the source while a batch
    # runs cannot change it midway; code_identity below hashes this version.
    from .. import controller, engine, execution, motion  # noqa: F401
    from ..agents import language, mcp_server  # noqa: F401

    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    connection = ModelConnection.from_environment()
    if model:
        connection = dataclasses.replace(connection, model=model)
    if serving_provider:
        connection = dataclasses.replace(connection, serving_provider=serving_provider)
    agent = any(
        condition.startswith("agent") or condition in workbench.CLIENTS for condition in conditions
    )
    if agent and model_factory is None and not set(conditions) & set(workbench.CLIENTS):
        connection.validate()
    metadata = {
        "started_at": datetime.now(UTC).isoformat(),
        "code": code_identity(),
        "device": device,
        "model": connection.model if agent else None,
        "provider": connection.provider if agent else None,
        "serving_provider": connection.serving_provider if agent else None,
        "budget_usd": budget_usd,
        # The whole batch stops once its runs have cost this much (None: no limit).
        "max_spend_usd": max_spend_usd,
        "repeats": repeats,
        "conditions": list(conditions),
        "tasks": [task.model_dump(mode="json") for task in tasks],
        "python": platform.python_version(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    archive_source(out / "source.tar.gz")
    work = Path(tempfile.mkdtemp(prefix="workshop-benchmark-"))
    rows = []
    spent = 0.0
    try:
        for repeat, task, condition in (
            (repeat, task, condition)
            for repeat in range(1, repeats + 1)
            for task in tasks
            for condition in conditions
        ):
            if condition == "scripted" and task.scripted is None:
                continue
            plan = (
                task.reference_plan
                if condition == "reference"
                else task.negative_plan
                if condition == "negative"
                else None
            )
            if condition in ("reference", "negative") and plan is None:
                continue
            if max_spend_usd is not None and spent >= max_spend_usd:
                metadata["stopped"] = (
                    f"Spend limit ${max_spend_usd:.2f} reached after {len(rows)} runs "
                    f"(${spent:.4f})."
                )
                log(metadata["stopped"])
                break
            label = f"{task.id} · {condition} · repeat {repeat}/{repeats}"
            started = time.monotonic()
            # A workbench case keeps its trial's evidence beside the record.
            staging = Path(tempfile.mkdtemp(prefix="trial-", dir=out)) if task.claims else None
            if plan is not None:
                # A case's own plan answers in the model's place, through the same runtime.
                stand_in = dataclasses.replace(connection, model=workbench.PLAN_MODEL)
                factory = lambda plan=plan: workbench.PlanModel(  # noqa: E731
                    plan=[call.model_dump() for call in plan.calls], answer=plan.answer
                )
            elif condition == "rules":
                # The rules baseline answers in the model's place, through the same
                # runtime, tools, approval gate and checks.
                stand_in, factory = dataclasses.replace(connection, model=RULES), RulesModel
            else:
                stand_in, factory = connection, model_factory
            try:
                path = run_once(
                    task,
                    condition,
                    work=work,
                    device=device,
                    connection=stand_in,
                    budget_usd=budget_usd,
                    engine_factory=engine_factory,
                    model_factory=factory,
                    artifacts=staging,
                )
                record = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
                shutil.copy2(path, out / "runs" / path.name)
                trial = None
                if staging is not None:
                    trial = out / "trials" / str(record.run.id)
                    trial.parent.mkdir(exist_ok=True)
                    staging.rename(trial)
                row = row_for(task, condition, record, artifacts=trial)
            except Exception as error:  # A crash is a failed run, and is reported.
                row = {
                    "task": task.id,
                    "split": task.split,
                    "condition": condition,
                    "success": False,
                    "error": f"{type(error).__name__}: {error}",
                }
            row["repeat"] = repeat
            rows.append(row)
            spent += row.get("cost_usd", 0.0)
            with (out / "rows.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
            verdict = "pass" if row["success"] else "FAIL"
            log(f"{label}: {verdict} in {time.monotonic() - started:.0f} s")
    finally:
        if not keep_projects:
            shutil.rmtree(work, ignore_errors=True)
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return rows
