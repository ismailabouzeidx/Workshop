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
