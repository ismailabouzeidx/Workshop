"""Bounded project conversation and native Markdown presentation.

Only prose is carried between model turns. Tool calls and scene transactions
are never restored from the transcript.
"""

import html
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QFrame, QTextBrowser

from ..scene import SceneReference


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID
    prompt: str = Field(max_length=4000)
    response: str = Field(max_length=8000)
    status: str = Field(max_length=32)
    summary: str = Field(max_length=2000)
    reference: SceneReference | None = None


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
        self.anchorClicked.connect(lambda url: self.activity_requested.emit())
        self.assumed = ()
        self._key = None

    def show_turns(self, turns, record, split_assumptions):
        key = (turns, record)
        if key == self._key:
            return
        self._key = key
        scrollbar = self.verticalScrollBar()
        follow = scrollbar.value() >= scrollbar.maximum() - 24
        position = scrollbar.value()
        rows = []
        for turn in turns:
            if record is None or turn.id != record.id:
                rows.append(
                    self._turn(
                        turn.prompt,
                        turn.response,
                        turn.status,
                        turn.summary,
                        reference=turn.reference,
                    )
                )
        if record is not None and record.profile == "language":
            response, self.assumed = split_assumptions(record.model_response or "")
            summary = (
                "Waiting for your answer…"
                if record.question
                else next((s.title for s in record.stages if s.status == "running"), "Thinking…")
                if record.active
                else record.message
            )
            rows.append(
                self._turn(
                    record.request.prompt,
                    response,
                    record.status,
                    summary,
                    activity=True,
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
    def _turn(prompt, response, status, summary, *, activity=False, reference=None):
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
            + f"<p style='color:#a1a1aa;font-size:12px'>{html.escape(summary)}"
            f" · {html.escape(status)}</p>"
            + ("<p><a href='activity:latest'>View activity ↗</a></p>" if activity else "")
            + "<p>&nbsp;</p>"
        )
