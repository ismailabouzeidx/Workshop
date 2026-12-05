"""How a turn reads in the Agent panel: the answer, what the run made, and how it ended."""

from uuid import uuid4

import pytest

pytest.importorskip("PySide6", reason="the conversation view needs Qt")


def test_a_turns_status_follows_its_summary_without_a_stray_full_stop(qt_app):
    from workshop.desktop.conversation_view import _summary

    line = _summary("26 tool calls · 1 rejected.", "completed")
    assert "26 tool calls · 1 rejected · completed" in line


def test_the_latest_answers_assumptions_stay_above_its_dataset_and_status(qt_app):
    from workshop.desktop.conversation_view import ConversationView

    html = ConversationView._turn(
        "Record the Panda carrying the cube",
        "Recorded one episode.",
        "completed",
        "26 tool calls.",
        activity=True,
        assumptions=("15 fps", "one episode"),
        dataset_html="<table><tr><td>panda_cube_red_to_green</td></tr></table>",
    )
    parts = (
        "Recorded one episode",
        "Assumptions: 15 fps · one episode",
        "panda_cube_red_to_green",
        "26 tool calls · completed",
        "View activity",
    )
    places = [html.index(part) for part in parts]
    assert places == sorted(places)


def test_a_token_wider_than_the_panel_breaks_instead_of_widening_the_page(qt_app):
    from PySide6.QtCore import Qt
    from workshop.desktop.conversation import Turn
    from workshop.desktop.conversation_view import ConversationView

    token = "lerobot-" + "33a1cfdc6f" * 10
    turn = Turn(
        id=uuid4(),
        prompt="Export it",
        response=f"Exported to `{token}`.",
        status="completed",
        summary="3 tool calls.",
    )
    view = ConversationView()
    # Laid out at its size as a shown view is, without a window on screen.
    view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    view.resize(320, 400)
    view.show()
    view.show_turns((turn,), None, lambda text: (text, ()))
    qt_app.processEvents()
    assert view.document().idealWidth() <= view.viewport().width()


def test_a_failed_turn_says_why_in_a_red_card(qt_app):
    from workshop.desktop.conversation_view import FAILURE, _summary

    card = _summary("Stopped after 5 rejected tool calls without progress.", "failed")
    assert FAILURE in card and "color:#f87171" in card
    assert "Failed" in card and "Stopped after 5 rejected tool calls" in card


def test_bubbles_cards_and_tables_are_painted_rounded_not_square(qt_app):
    from PySide6.QtCore import Qt
    from workshop.desktop.conversation import Turn
    from workshop.desktop.conversation_view import ConversationView

    table = "| class | share |\n|---|---|\n| cube | 0.14% |\n| robot | 6.6% |"
    turn = Turn(
        id=uuid4(),
        prompt="Label the scene",
        response=f"Labels:\n\n{table}",
        status="failed",
        summary="Stopped after 5 rejected tool calls without progress.",
    )
    view = ConversationView()
    view.show_turns((turn,), None, lambda text: (text, ()))
    # The message bubble, the reply's table and the failure card; Qt draws none of them.
    assert len(view._panels) == 3
    for frame, _, _ in view._panels:
        assert frame.format().background().style() == Qt.BrushStyle.NoBrush
        assert frame.format().border() == 0


def test_clicking_thinking_reopens_a_project_tool_trace(qt_app, tmp_path):
    import json
    from pathlib import Path
    from unittest.mock import patch

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from workshop.desktop.conversation import Conversation, Turn
    from workshop.desktop.conversation_view import ConversationView

    file = tmp_path / "conversation.json"
    saved = Conversation(file)
    turn = Turn(
        id=uuid4(), prompt="Move the weight", response="Placed.", status="completed", summary=""
    )
    saved.data.turns = (turn,)
    saved.save()
    folder = tmp_path / "runs"
    folder.mkdir()
    archive = folder / f"{turn.id}.json"
    archive.write_text(
        json.dumps(
            {
                "run": {
                    "stages": [
                        {
                            "title": "plan_arm_motion",
                            "status": "succeeded",
                            "result": {"message": "Route found"},
                        },
                        {"title": "pick_place", "status": "failed", "message": "No contact <5 mm"},
                    ]
                }
            }
        )
    )
    conversation = Conversation(file)
    view = ConversationView(conversation)
    view.resize(420, 520)
    view.show()
    with patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as reads:
        view.show_turns(conversation.data.turns, None, lambda text: (text, ()))
        qt_app.processEvents()
        assert "pick_place" not in view.toPlainText()
        reads.assert_not_called()
        for expanded in (True, False, True):
            cursor = view.document().find("Thinking")
            cursor.setPosition(cursor.selectionStart() + 3)
            point = view.cursorRect(cursor).center()
            assert view.anchorAt(point) == f"thinking:{turn.id}"
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
            shown = view.toPlainText()
            assert ("plan_arm_motion · Succeeded — Route found" in shown) == expanded
            assert ("pick_place · Failed — No contact <5 mm" in shown) == expanded
            assert "Placed." in shown
        view.setTextCursor(view.document().find("▾ Thinking"))
        QTest.keyClick(view, Qt.Key.Key_Return)
        assert "pick_place" not in view.toPlainText()
        QTest.keyClick(view, Qt.Key.Key_Return)
        assert "pick_place" in view.toPlainText()
        reads.assert_called_once_with(archive)
    view.close()
