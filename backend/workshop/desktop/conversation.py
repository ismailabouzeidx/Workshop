"""Bounded project conversation, kept free of Qt so it can be tested headless.

Only prose is carried between model turns. Tool calls and scene transactions
are never restored from the transcript.
"""

import re
from pathlib import Path
from uuid import UUID

from pydantic import AliasPath, BaseModel, ConfigDict, Field, field_validator

from ..agents.acceptance import status_text
from ..agents.models import Outcome, StageStatus
from ..collection.models import DatasetName, Format
from ..scene import SceneReference

# How much of a run's reasoning its turn keeps, from the end: 40 turns stay well inside the
# conversation's 1 MiB.
THINKING_KEPT = 6000


class DatasetLink(BaseModel):
    dataset: DatasetName
    format: Format
    folder: str = Field(pattern=r"^(lerobot|coco)-[0-9a-f]{10}$")
    frames: int = Field(ge=0)
    episodes: int = Field(ge=0)

    @property
    def relative_path(self):
        return Path(self.dataset, "exports", self.folder)


def dataset_links(record):
    """Only show exports actually requested and finished in this run."""
    requested = set()
    links = {}
    for stage in getattr(record, "stages", ()):
        if stage.status != "succeeded" or not isinstance(stage.result, dict):
            continue
        job = stage.result.get("export") or {}
        if stage.title == "export_dataset":
            args = stage.arguments or {}
            requested.add((args.get("dataset"), args.get("format")))
        if stage.title not in ("export_dataset", "dataset_status") or job.get("status") != "ready":
            continue
        if (job.get("dataset"), job.get("format")) in requested and job.get("path"):
            link = DatasetLink(
                dataset=job["dataset"],
                format=job["format"],
                folder=Path(job["path"]).name,
                frames=job["frames"],
                episodes=job["episodes"],
            )
            links[link.relative_path] = link
    return tuple(links.values())


def call_trail(stages, shown=10):
    """An outside agent's calls in order, repeats in a row folded (search_assets ×2), the
    one still working marked with an ellipsis; the earliest give way to the latest."""
    folded = []
    for stage in stages:
        if folded and folded[-1][0] == stage.title:
            folded[-1][1] += 1
        else:
            folded.append([stage.title, 1])
    names = [f"{title} ×{count}" if count > 1 else title for title, count in folded]
    if stages and stages[-1].status == "running":
        names[-1] += "…"
    return " · ".join((["…"] if len(names) > shown else []) + names[-shown:])


def with_mcp_outcome(record, summary):
    """Show recent physical results and errors even when the client supplies no notes."""
    if not getattr(record, "client", None):
        return summary
    updates = []
    for stage in getattr(record, "stages", ()):
        result = stage.result if isinstance(getattr(stage, "result", None), dict) else {}
        if stage.status in ("rejected", "failed"):
            updates.append(f"{stage.title} {stage.status} · {stage.message[:240]}")
        elif stage.status == "succeeded" and stage.title == "capture_camera":
            visible = result.get("metadata", {}).get("visible", ())
            boxes = [obj for obj in visible if "bbox" in obj]
            if boxes:
                examples = ", ".join(f"{box['id']} {box['bbox']}" for box in boxes[:3])
                updates.append(f"{len(boxes)} bounding boxes · {examples}")
            elif not result.get("segmentation_path"):
                updates.append("Enable camera segmentation to get bounding boxes.")
        elif stage.status == "succeeded" and stage.title == "set_playback":
            updates.append(f"Simulation {result.get('status', 'updated')}.")
        elif stage.status == "succeeded" and stage.title in ("export_dataset", "dataset_status"):
            export = result.get("export") or {}
            if export.get("status") == "failed":
                updates.append(f"Dataset export failed · {str(export.get('error') or '')[:240]}")
        elif stage.status == "succeeded":
            changed, removed = result.get("changed"), result.get("removed")
            if isinstance(changed, list) and changed:
                ids = [
                    str(item["id"])
                    for item in changed[:5]
                    if isinstance(item, dict) and "id" in item
                ]
                if ids:
                    updates.append("Scene updated · " + ", ".join(ids))
            if isinstance(removed, list) and removed:
                updates.append("Scene removed · " + ", ".join(str(item) for item in removed[:5]))
    return " · ".join([summary, *list(dict.fromkeys(updates))[-3:]])


def activity_summary(record):
    if record.question:
        return "Waiting for your answer…"
    client = getattr(record, "client", None)
    if not record.active:
        return with_mcp_outcome(record, record.message)
    if client:
        if getattr(record, "live_reply", ""):
            return "Writing…"
        trail = call_trail(record.stages) or f"{client} is connected"
        return with_mcp_outcome(record, trail)
    active = next((s.title for s in record.stages if s.status == "running"), "")
    if active == "export_dataset":
        return "Preparing dataset export…"
    if active == "stop_recording":
        return "Finishing the episode…"
    if active == "start_recording":
        return "Starting the recorder…"
    for stage in reversed(record.stages):
        if stage.status == "succeeded" and stage.title in ("start_recording", "stop_recording"):
            if stage.title == "start_recording":
                return f"Recording · {(stage.arguments or {}).get('dataset', 'episode')}"
            break
    # Between tool calls the model is reasoning, or already writing the reply it streams.
    return active or ("Writing…" if getattr(record, "live_reply", "") else "Thinking…")


# Each new request gets this many earlier turns as context: what was asked, how the answer
# opened, and what was measured. Not the answer's full text: a claim in an earlier answer is not
# evidence, and one once spread a wrong cause into new runs (Failure Matrix F9). The agent
# reads earlier measurements in full with recall_runs.
CONTEXT_TURNS = 10
OPENING = re.compile(r"^(.+?[.!?])(\s|$)", re.S)


def opening(text: str) -> str:
    """An answer's first sentence, which states its outcome."""
    text = " ".join((text or "").split())
    match = OPENING.match(text)
    return (match.group(1) if match else text)[:300]


def measured(record) -> str:
    """What a run measured: its acceptance verdict and its movements' results."""
    parts = []
    verdict = getattr(record, "acceptance", None)
    if verdict is not None:
        parts.append(verdict.line)
    for stage in getattr(record, "stages", ()):
        action = getattr(stage, "action", None)
        if action is not None and action.message:
            parts.append(action.message[:240])
    return " ".join(parts[:7])[:2000]


class TraceStep(BaseModel):
    title: str
    status: StageStatus
    message: str = ""
    result_message: str = Field(default="", validation_alias=AliasPath("result", "message"))

    @field_validator("result_message", mode="before")
    @classmethod
    def text_result(cls, value):
        return value[:300] if isinstance(value, str) else ""


class TurnTrace(BaseModel):
    """Read just the chat fields from a run, leaving its scene and tool payloads on disk."""

    thinking: str = ""
    stages: tuple[TraceStep, ...] = ()


class _ArchivedTrace(BaseModel):
    run: TurnTrace


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID
    prompt: str = Field(max_length=4000)
    response: str = Field(max_length=8000)
    status: str = Field(max_length=32)
    summary: str = Field(max_length=2000)
    # The acceptance verdict and movement results the run measured; empty for older turns.
    outcome: str = Field(default="", max_length=2000)
    # The run's measured outcome, shown beside its status (AgentRun.outcome); None for older
    # turns.
    result: Outcome | None = None
    reference: SceneReference | None = None
    datasets: tuple[DatasetLink, ...] = ()
    # The tail of the model's reasoning during the run, shown when thinking is toggled on;
    # never sent back to the model.
    thinking: str = Field(default="", max_length=THINKING_KEPT)
    # The outside agent that worked this turn over MCP; None is Workshop's own agent. Its
    # prompt is empty when the agent never relayed the person's request.
    client: str | None = Field(default=None, max_length=120)


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(default=1, ge=1, le=1)
    turns: tuple[Turn, ...] = Field(default=(), max_length=40)
    draft: str = Field(default="", max_length=4000)
    draft_reference: SceneReference | None = None


class Conversation:
    def __init__(self, file: Path | None):
        self.file = file
        self.data = Transcript()
        self._traces: dict[UUID, TurnTrace] = {}
        self.error = ""
        if file and file.exists():
            try:
                if file.stat().st_size > 1024 * 1024:
                    raise ValueError("Conversation exceeds the 1 MiB limit.")
                self.data = Transcript.model_validate_json(file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                self.error = f"Could not read conversation: {error}"

    def has_trace(self, turn):
        trace = self._traces.get(turn.id)
        if turn.thinking or (trace and (trace.stages or trace.thinking)):
            return True
        return self.file is not None and (self.file.parent / "runs" / f"{turn.id}.json").is_file()

    def trace(self, turn):
        """Open the matching run only when the reader expands this turn."""
        if turn.id not in self._traces:
            trace = TurnTrace(thinking=turn.thinking)
            if self.file is not None:
                file = self.file.parent / "runs" / f"{turn.id}.json"
                try:
                    saved = _ArchivedTrace.model_validate_json(file.read_bytes()).run
                    trace = TurnTrace(thinking=saved.thinking or turn.thinking, stages=saved.stages)
                except (OSError, ValueError):
                    pass
            self._traces[turn.id] = trace
        return self._traces[turn.id]

    def context(self):
        return tuple(
            message
            for turn in self.data.turns[-CONTEXT_TURNS:]
            for message in (
                {
                    "role": "user",
                    "content": turn.prompt or f"({turn.client} worked in this project.)",
                },
                {
                    "role": "assistant",
                    "content": (
                        (f"{turn.client}, over MCP: " if turn.client else "")
                        + f"Answer opened: {opening(turn.response)}\n"
                        # "completed" alone says only that the run ended (F3).
                        f"Run status: {status_text(turn.status, turn.result)}. "
                        f"{turn.summary[:500]}"
                        + (f"\nMeasured: {turn.outcome}" if turn.outcome else "")
                    ),
                },
            )
        )

    def complete(self, record):
        client = getattr(record, "client", None)
        turn = Turn(
            id=record.id,
            datasets=dataset_links(record),
            prompt=record.request.prompt if getattr(record, "prompt_known", True) else "",
            response=(record.model_response or "")[:8000],
            status=record.status,
            summary=with_mcp_outcome(record, record.message)[:2000],
            outcome=measured(record),
            result=getattr(record, "outcome", None),
            reference=getattr(record.request, "reference", None),
            thinking=(getattr(record, "thinking", "") or "")[-THINKING_KEPT:],
            # As the client named itself in its handshake, which nothing bounds.
            client=client[:120] if client else None,
        )
        self.data.turns = (*tuple(t for t in self.data.turns if t.id != turn.id), turn)[-40:]
        self._traces[turn.id] = TurnTrace.model_validate(record, from_attributes=True)
        if len(self._traces) > len(self.data.turns):
            self._traces = {
                t.id: self._traces[t.id] for t in self.data.turns if t.id in self._traces
            }
        self.save()

    def save(self, draft=None):
        if draft is not None:
            self.data.draft = draft[:4000]
        if self.file is None:
            return
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.file.with_suffix(".tmp")
            payload = self.data.model_dump_json(indent=2)
            while len(payload.encode("utf-8")) > 1024 * 1024 and self.data.turns:
                self.data.turns = self.data.turns[1:]
                payload = self.data.model_dump_json(indent=2)
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(self.file)
            self.error = ""
        except OSError as error:
            self.error = f"Could not save conversation: {error}"
