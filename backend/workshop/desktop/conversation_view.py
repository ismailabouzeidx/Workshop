"""Native Markdown presentation of the project conversation."""

import html
import re
from itertools import groupby
from pathlib import Path
from uuid import UUID

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QImage,
    QPainter,
    QPainterPath,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrameFormat,
    QTextTable,
)
from PySide6.QtWidgets import QFrame, QTextBrowser

from ..agents.acceptance import ACCEPTED, REVIEW, status_text
from .conversation import THINKING_KEPT, Conversation, TurnTrace, activity_summary, dataset_links

# Rich text draws its tables square and has no border-radius, so these backgrounds come
# off the tables after each render and are painted rounded behind the text (_round).
BUBBLE = "#18181b"  # the person's message
CARD = "#141416"  # what a run produced, such as a dataset
FAILURE = "#2a1416"  # a run that failed, with why
TABLE = "#0f0f11"  # a reply's own Markdown table, its grid replaced by row lines
RULE = "#26262b"
RADIUS = 12
# A table's panel colour, kept on its format once its own background is taken off.
PANEL = QTextFormat.Property.UserProperty.value + 1
# Set on the document, not in the page's head, so a turn inserted alone reads the same.
PAGE = (
    "p { margin-top:8px; margin-bottom:12px; } pre { white-space:pre-wrap; } "
    "a { color:#a1a1aa; text-decoration:none; }"
)


class ConversationView(QTextBrowser):
    activity_requested = Signal()

    def __init__(self, conversation=None):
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
        self.conversation = conversation if conversation is not None else Conversation(None)
        self._expanded = set()
        self._split_assumptions = None
        self.document().setDefaultStyleSheet(PAGE)
        self._key = None
        self._past_turns = self._past_current = None
        self._live_start, self._live = 0, ""
        self._panels = []

    def _follow(self, url):
        if url.scheme() == "thinking":
            if self._key is None:
                return
            try:
                turn_id = UUID(url.path())
            except ValueError:
                return
            turns, record = self._key
            if not (record and turn_id == record.id) and not any(t.id == turn_id for t in turns):
                return
            cursor = self.textCursor()
            focused = cursor.hasSelection() and cursor.charFormat().anchorHref() == url.toString()
            start, end = cursor.selectionStart(), cursor.selectionEnd()
            self._expanded.symmetric_difference_update((turn_id,))
            self.show_turns(turns, record, self._split_assumptions, toggled=turn_id)
            if focused:
                # Qt loses the focused link when its document changes. Keep Enter and Tab
                # working from the same disclosure after a keyboard activation.
                cursor = QTextCursor(self.document())
                cursor.setPosition(start)
                cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                self.setTextCursor(cursor)
            return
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
                    # Through loadResource, which rounds the picture's corners.
                    rounded = QUrl.fromLocalFile(str(preview))
                    rounded.setScheme("preview")
                    thumbnail = (
                        f"<td><img src='{html.escape(rounded.toString())}' "
                        "alt='First recorded frame'></td>"
                    )
            rows.append(
                f"<table bgcolor='{CARD}' cellspacing='0' cellpadding='10'><tr>"
                f"{thumbnail}<td><b>{html.escape(link.dataset)}</b> · {label}<br>"
                f"{link.episodes} {episodes} · {link.frames:,} frames<br>"
                f"<a href='{key}'>Open dataset ↗</a></td></tr></table>"
            )
        return "".join(rows)

    def show_turns(self, turns, record, split_assumptions, *, toggled=None):
        key = (turns, record)
        if toggled is None and key == self._key:
            return
        self._key = key
        self._split_assumptions = split_assumptions
        scrollbar = self.verticalScrollBar()
        follow = toggled is None and scrollbar.value() >= scrollbar.maximum() - 24
        position = scrollbar.value()
        current = record.id if record is not None else None
        if (
            turns != self._past_turns
            or current != self._past_current
            or (toggled is not None and toggled != current)
        ):
            # The finished turns changed: lay the whole page out again.
            self._past_turns, self._past_current = turns, current
            self._expanded.intersection_update({current, *(t.id for t in turns)})
            self._folders.clear()
            self.setHtml(
                "".join(
                    self._turn(
                        turn.prompt,
                        turn.response,
                        status_text(turn.status, turn.result),
                        turn.summary,
                        trace_html=self._saved_trace(turn),
                        dataset_html=self._datasets(turn.id, turn.datasets),
                        reference=turn.reference,
                        agent=getattr(turn, "client", None) or "Workshop",
                    )
                    for turn in turns
                    if turn.id != current
                )
            )
            cursor = QTextCursor(self.document())
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertBlock()
            self._live_start, self._live = cursor.position(), ""
        live = self._live_turn(record, split_assumptions)
        if live != self._live:
            # A streaming reply changes only the live turn at the end: replace just that,
            # so the turns above keep their layout and the page does not flicker.
            cursor = QTextCursor(self.document())
            cursor.setPosition(self._live_start)
            cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
            if live:
                cursor.insertHtml(live)
            else:
                cursor.removeSelectedText()
            self._live = live
        self._round()
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def _saved_trace(self, turn):
        expanded = turn.id in self._expanded
        if not expanded and not self.conversation.has_trace(turn):
            return ""
        trace = self.conversation.trace(turn) if expanded else None
        return _trace(turn.id, expanded, trace=trace)

    def _live_turn(self, record, split_assumptions):
        """The run in progress, or the last one, as its turn: while it works, the reply as
        the model writes it."""
        if record is None or record.profile != "language":
            self.assumed = ()
            return ""
        response, self.assumed = split_assumptions(record.model_response or "")
        if record.active and not record.model_response:
            response = record.live_reply
        expanded = record.id in self._expanded
        summary = activity_summary(record)
        if record.active and not record.question and not record.live_reply:
            if record.client or summary == "Thinking…":
                summary = None
        return self._turn(
            record.request.prompt if getattr(record, "prompt_known", True) else "",
            response,
            status_text(record.status, record.outcome),
            summary,
            activity=True,
            trace_html=(
                _trace(
                    record.id,
                    expanded,
                    trace=TurnTrace.model_validate(record, from_attributes=True)
                    if expanded
                    else None,
                    active=record.active,
                )
                if expanded or record.active or record.thinking or record.stages
                else ""
            ),
            assumptions=self.assumed,
            dataset_html=self._datasets(record.id, dataset_links(record)),
            reference=record.request.reference,
            agent=getattr(record, "client", None) or "Workshop",
        )

    def _round(self):
        """Take each new table's square background off and keep it to paint rounded; a
        reply's own Markdown table loses its grid for row lines on a rounded panel. A table
        keeps its panel colour, so one seen before is not taken for a Markdown table."""
        self._panels = []
        frames = list(self.document().rootFrame().childFrames())
        while frames:
            frame = frames.pop()
            frames.extend(frame.childFrames())
            if not isinstance(frame, QTextTable):
                continue
            form = frame.format()
            if not form.hasProperty(PANEL):
                if form.background().style() == Qt.BrushStyle.NoBrush:
                    form.setProperty(PANEL, QColor(TABLE))
                    form.setBorder(0)
                    form.setBorderCollapse(True)
                    form.setCellSpacing(0)
                    form.setCellPadding(7)
                    _rule(frame)
                else:
                    form.setProperty(PANEL, form.background().color())
                    form.clearBackground()
                frame.setFormat(form)
            self._panels.append((frame, form.colorProperty(PANEL), form.cellPadding()))

    def loadResource(self, kind, name):
        """A dataset's preview with rounded corners, to sit inside its rounded card."""
        if name.scheme() != "preview":
            return super().loadResource(kind, name)
        path = Path(name.path()).resolve()
        root = self.dataset_root.resolve() if self.dataset_root else None
        picture = QImage()
        if root and path.name == "preview.png" and path.is_relative_to(root):
            picture.load(str(path))
        if picture.isNull():
            return picture
        rounded = QImage(picture.size(), QImage.Format.Format_ARGB32_Premultiplied)
        rounded.fill(Qt.GlobalColor.transparent)
        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(picture.rect()), RADIUS - 4, RADIUS - 4)
        painter.setClipPath(outline)
        painter.drawImage(0, 0, picture)
        painter.end()
        return rounded

    def paintEvent(self, event):
        if self._panels:
            painter = QPainter(self.viewport())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.translate(
                -self.horizontalScrollBar().value(), -self.verticalScrollBar().value()
            )
            layout = self.document().documentLayout()
            for frame, color, padding in self._panels:
                # A table's bounding rect has its full size but starts at its first cell's
                # text, inside the cell padding; with no border or spacing, step back out.
                box = layout.frameBoundingRect(frame).translated(-padding, -padding)
                painter.setBrush(color)
                painter.drawRoundedRect(box, RADIUS, RADIUS)
            painter.end()
        super().paintEvent(event)

    @staticmethod
    def _turn(
        prompt,
        response,
        status,
        summary,
        *,
        activity=False,
        reference=None,
        trace_html="",
        assumptions=(),
        agent="Workshop",
        dataset_html="",
    ):
        document = QTextDocument()
        document.setMarkdown(response)
        prose = document.toHtml().split("<body", 1)[-1].split(">", 1)[-1].rsplit("</body>", 1)[0]
        attachment = (
            "<br><small>Attached image · " + html.escape(reference.filename) + "</small>"
            if reference
            else ""
        )
        bubble = (
            f"<table width='100%' bgcolor='{BUBBLE}' cellspacing='0' cellpadding='14'><tr>"
            "<td><span style='color:#a1a1aa;font-size:11px'>You</span>"
            f"<p>{html.escape(prompt).replace(chr(10), '<br>')}{attachment}</p></td></tr></table>"
            if prompt
            else ""
        )
        if summary and summary.startswith(f"{agent} "):
            # The MCP summary also lists tool names. The expandable trace owns that list.
            summary = re.sub(r"(after \d+ tool calls?): \w+(?:, \w+)*\.", r"\1.", summary, count=1)
        return (
            bubble
            + f"<p style='color:#a1a1aa;font-size:11px;margin-top:26px'>{html.escape(agent)}</p>"
            + trace_html
            + prose
            # Part of the answer, so above what the run produced and how it ended.
            + (
                "<p style='color:#c4b798'>Assumptions: "
                + html.escape(" · ".join(assumptions))
                + "</p>"
                if assumptions
                else ""
            )
            + dataset_html
            + (_summary(summary, status) if summary is not None else "")
            + ("<p><a href='activity:latest'>View activity ↗</a></p>" if activity else "")
            + "<p>&nbsp;</p>"
        )


def _rule(table):
    """A line under every row but the last, in place of a Markdown table's grid."""
    for row in range(table.rows() - 1):
        for column in range(table.columns()):
            cell = table.cellAt(row, column)
            form = cell.format().toTableCellFormat()
            form.setBottomBorder(1)
            form.setBottomBorderBrush(QColor(RULE))
            form.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            cell.setFormat(form)


def _trace(turn_id, expanded, *, trace=None, active=False):
    arrow = "▾" if expanded else "▸"
    action = "Collapse" if expanded else "Expand"
    heading = (
        f"<p><a href='thinking:{turn_id}' title='{action} this reply’s trace'>"
        f"{arrow} Thinking</a></p>"
    )
    if not expanded:
        return heading
    details = []
    if trace.thinking.strip():
        notes = trace.thinking.strip()
        if len(notes) > THINKING_KEPT:
            notes = "…" + notes[-THINKING_KEPT:]
        details.append(html.escape(notes).replace("\n", "<br>"))
    for stage, repeats in groupby(trace.stages):
        count = sum(1 for _ in repeats)
        title = html.escape(stage.title) + (f" ×{count}" if count > 1 else "")
        line = f"<b>{title}</b> · {html.escape(stage.status.capitalize())}"
        message = stage.message or stage.result_message
        if message:
            line += " — " + html.escape(message[:300])
        details.append(line)
    if not details:
        details.append("Waiting for activity…" if active else "No activity was recorded.")
    return heading + "<p style='color:#a1a1aa;margin-left:12px'>" + "<br>".join(details) + "</p>"


def _summary(summary, status):
    """The run's summary line, its status after a separator rather than after the summary's
    own full stop ("7 tool calls · completed"); a failure as a red card that says why, and an
    acceptance verdict, when the run moved a robot, on a line of its own so a result that
    needs checking is not read as done."""
    if status == "failed":
        return (
            f"<table width='100%' bgcolor='{FAILURE}' cellspacing='0' cellpadding='12'><tr><td>"
            "<span style='color:#f87171;font-weight:600'>Failed</span><br>"
            f"<span style='color:#fecaca'>{html.escape(summary.strip())}</span>"
            "</td></tr></table>"
        )
    for marker, color in ((REVIEW, "#e5b567"), (ACCEPTED, "#8fc99a")):
        head, found, verdict = summary.partition(marker)
        if found:
            return (
                "<p style='color:#a1a1aa;font-size:12px'>"
                f"{html.escape(head.strip().removesuffix('.'))} · {html.escape(status)}</p>"
                f"<p style='color:{color};font-size:13px'><b>{marker}</b>{html.escape(verdict)}</p>"
            )
    return (
        "<p style='color:#a1a1aa;font-size:12px'>"
        f"{html.escape(summary.strip().removesuffix('.'))} · {html.escape(status)}</p>"
    )
