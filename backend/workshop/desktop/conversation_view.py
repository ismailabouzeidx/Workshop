"""Native Markdown presentation of the project conversation."""

import html

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextDocument
from PySide6.QtWidgets import QFrame, QTextBrowser

from ..agents.acceptance import ACCEPTED, REVIEW, status_text
from .conversation import activity_summary, dataset_links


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
        self._past_turns = self._past_current = None
        self._past = ""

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
        current = record.id if record is not None else None
        # Finished turns stay as they are while a reply streams in, many times a second, so
        # their Markdown is rendered once per change of the conversation.
        if turns is not self._past_turns or current != self._past_current:
            self._folders.clear()
            self._past_turns, self._past_current = turns, current
            self._past = "".join(
                self._turn(
                    turn.prompt,
                    turn.response,
                    status_text(turn.status, turn.result),
                    turn.summary,
                    dataset_html=self._datasets(turn.id, turn.datasets),
                    reference=turn.reference,
                )
                for turn in turns
                if turn.id != current
            )
        rows = [self._past]
        if record is not None and record.profile == "language":
            response, self.assumed = split_assumptions(record.model_response or "")
            thinking = ""
            if record.active and not record.model_response:
                # The reply as the model writes it, after the reasoning it streams first.
                response, thinking = record.live_reply, record.live_thinking
            rows.append(
                self._turn(
                    record.request.prompt,
                    response,
                    status_text(record.status, record.outcome),
                    activity_summary(record),
                    activity=True,
                    thinking=thinking,
                    assumptions=self.assumed,
                    dataset_html=self._datasets(record.id, dataset_links(record)),
                    reference=record.request.reference,
                )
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
        prompt,
        response,
        status,
        summary,
        *,
        activity=False,
        reference=None,
        thinking="",
        assumptions=(),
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
        return (
            "<table width='100%' cellspacing='0' cellpadding='12'><tr>"
            "<td bgcolor='#1e1e1e'><span style='color:#a1a1aa;font-size:11px'>You</span>"
            f"<p>{html.escape(prompt).replace(chr(10), '<br>')}{attachment}</p></td></tr></table>"
            "<p style='color:#a1a1aa;font-size:11px;margin-top:26px'>Workshop</p>"
            + _thinking(thinking)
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
            + _summary(summary, status)
            + ("<p><a href='activity:latest'>View activity ↗</a></p>" if activity else "")
            + "<p>&nbsp;</p>"
        )


def _thinking(thinking, shown=600):
    """The reasoning a reply streams before its words, dimmed, its latest part only."""
    if not thinking.strip():
        return ""
    tail = thinking if len(thinking) <= shown else "…" + thinking[-shown:]
    return (
        "<p style='color:#71717a;font-size:12px'><i>"
        + html.escape(tail.strip()).replace(chr(10), "<br>")
        + "</i></p>"
    )


def _summary(summary, status):
    """The run's summary line, its status after a separator rather than after the summary's
    own full stop ("7 tool calls · completed"); its acceptance verdict, when it moved a robot,
    on a line of its own so a result that needs checking is not read as done."""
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
