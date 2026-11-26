"""Bounded project conversation and native Markdown presentation.

Only prose is carried between model turns. Tool calls and scene transactions
are never restored from the transcript.
"""

import html
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextDocument
from PySide6.QtWidgets import QFrame, QTextBrowser

from ..collection.models import DatasetName, Format
from ..scene import SceneReference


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


def activity_summary(record):
    if record.question:
        return "Waiting for your answer…"
    if not record.active:
        return record.message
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
    return active or "Thinking…"


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID
    prompt: str = Field(max_length=4000)
    response: str = Field(max_length=8000)
    status: str = Field(max_length=32)
    summary: str = Field(max_length=2000)
    reference: SceneReference | None = None
    datasets: tuple[DatasetLink, ...] = ()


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
        self.error = ""
        if file and file.exists():
            try:
                if file.stat().st_size > 1024 * 1024:
                    raise ValueError("Conversation exceeds the 1 MiB limit.")
                self.data = Transcript.model_validate_json(file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                self.error = f"Could not read conversation: {error}"

    def context(self):
        return tuple(
            message
            for turn in self.data.turns[-6:]
            for message in (
                {"role": "user", "content": turn.prompt},
                {
                    "role": "assistant",
                    "content": (
                        turn.response[:2500]
                        + f"\nRecorded outcome: {turn.status}. {turn.summary[:500]}"
                    ),
                },
            )
        )

    def complete(self, record):
        turn = Turn(
            id=record.id,
            datasets=dataset_links(record),
            prompt=record.request.prompt,
            response=(record.model_response or "")[:8000],
            status=record.status,
            summary=record.message[:2000],
            reference=getattr(record.request, "reference", None),
        )
        self.data.turns = (*tuple(t for t in self.data.turns if t.id != turn.id), turn)[-40:]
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


class ConversationView(QTextBrowser):
    activity_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("conversation")
        self.setAccessibleName("Project conversation")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dataset_root = None
        self._folders = {}
        self.anchorClicked.connect(self._follow)
        self.assumed = ()
        self._key = None

    def _follow(self, url):
        relative = self._folders.get(url.toString())
        if relative and self.dataset_root:
            root = self.dataset_root.resolve()
            folder = (root / relative).resolve()
            if folder.is_relative_to(root) and (folder / "workshop.json").is_file():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
            return
        self.activity_requested.emit()

    def _datasets(self, turn_id, links):
        rows = []
        for index, link in enumerate(links):
            key = f"dataset:{turn_id}-{index}"
            self._folders[key] = link.relative_path
            label = "LeRobot v3.0" if link.format == "lerobot" else "COCO"
            episodes = "episode" if link.episodes == 1 else "episodes"
            thumbnail = ""
            if self.dataset_root:
                preview = (self.dataset_root / link.relative_path / "preview.png").resolve()
                if preview.is_relative_to(self.dataset_root.resolve()) and preview.is_file():
                    thumbnail = (
                        f"<td><img src='{html.escape(preview.as_uri())}' "
                        "alt='First recorded frame'></td>"
                    )
            rows.append(
                "<table bgcolor='#202124' cellspacing='0' cellpadding='8'><tr>"
                f"{thumbnail}<td><b>{html.escape(link.dataset)}</b> · {label}<br>"
                f"{link.episodes} {episodes} · {link.frames:,} frames<br>"
                f"<a href='{key}'>Open dataset ↗</a></td></tr></table>"
            )
        return "".join(rows)

    def show_turns(self, turns, record, split_assumptions):
        key = (turns, record)
        if key == self._key:
            return
        self._key = key
        scrollbar = self.verticalScrollBar()
        follow = scrollbar.value() >= scrollbar.maximum() - 24
        position = scrollbar.value()
        rows = []
        self._folders.clear()
        for turn in turns:
            if record is None or turn.id != record.id:
                rows.append(
                    self._turn(
                        turn.prompt,
                        turn.response,
                        turn.status,
                        turn.summary,
                        dataset_html=self._datasets(turn.id, turn.datasets),
                        reference=turn.reference,
                    )
                )
        if record is not None and record.profile == "language":
            response, self.assumed = split_assumptions(record.model_response or "")
            rows.append(
                self._turn(
                    record.request.prompt,
                    response,
                    record.status,
                    activity_summary(record),
                    activity=True,
                    dataset_html=self._datasets(record.id, dataset_links(record)),
                    reference=record.request.reference,
                )
            )
            if self.assumed:
                rows.append(
                    "<p style='color:#c4b798'>Assumptions: "
                    + html.escape(" · ".join(self.assumed))
                    + "</p>"
                )
        self.setHtml(
            "<html><head><style>body { color:#e4e4e7; font-size:14px; }"
            "p { margin-top:8px; margin-bottom:12px; }"
            "pre { white-space:pre-wrap; } a { color:#a1a1aa; text-decoration:none; }"
            "</style></head><body>" + "".join(rows) + "</body></html>"
        )
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    @staticmethod
    def _turn(
        prompt, response, status, summary, *, activity=False, reference=None, dataset_html=""
    ):
        document = QTextDocument()
        document.setMarkdown(response)
        prose = document.toHtml().split("<body", 1)[-1].split(">", 1)[-1].rsplit("</body>", 1)[0]
        attachment = (
            "<br><small>Attached image · " + html.escape(reference.filename) + "</small>"
            if reference
            else ""
        )
        return (
            "<table width='100%' cellspacing='0' cellpadding='12'><tr>"
            "<td bgcolor='#1e1e1e'><span style='color:#a1a1aa;font-size:11px'>You</span>"
            f"<p>{html.escape(prompt).replace(chr(10), '<br>')}{attachment}</p></td></tr></table>"
            "<p style='color:#a1a1aa;font-size:11px;margin-top:26px'>Workshop</p>"
            + prose
            + dataset_html
            + f"<p style='color:#a1a1aa;font-size:12px'>{html.escape(summary)}"
            f" · {html.escape(status)}</p>"
            + ("<p><a href='activity:latest'>View activity ↗</a></p>" if activity else "")
            + "<p>&nbsp;</p>"
        )
