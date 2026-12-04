"""The agent asks about missing details, waits for the answer, and states assumptions."""

import json
import os

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request, world  # noqa: F401
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import SYSTEM_PROMPT
from workshop.agents.runtime import AgentRuntime

QUESTION = {
    "question": "Where should the camera go?",
    "options": ["On the Go2's head, facing forward", "Overhead, looking down at the scene"],
}


def test_a_question_waits_for_the_answer_and_returns_it_to_the_model(world):  # noqa: F811
    model = ToolModel(
        responses=[
            call("ask_user", QUESTION),
            AIMessage(content="Done.\nAssumptions:\n60 degree field of view"),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    before = world.snapshot()
    try:
        runtime.start(language_request(world, prompt="add a camera"))
        wait_for(lambda: runtime.snapshot().question is not None)
        question = runtime.snapshot().question
        assert question.text == QUESTION["question"] and question.options == tuple(
            QUESTION["options"]
        )
        assert runtime.working  # The run waits instead of guessing.
        runtime.answer("On the Go2's head, facing forward")
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.status == "completed" and record.question is None
        (stage,) = record.stages
        assert stage.title == "ask_user" and stage.status == "succeeded"
        assert stage.message == "Answered: On the Go2's head, facing forward"
        reply = next(m for m in model.inputs[1] if isinstance(m, ToolMessage))
        assert json.loads(reply.content)["answer"] == "On the Go2's head, facing forward"
        assert "Assumptions:" in record.model_response
        assert world.snapshot() == before
        with pytest.raises(ValueError, match="not waiting"):
            runtime.answer("too late")
    finally:
        runtime.close()


def test_stop_ends_a_run_that_is_waiting_for_an_answer(world):  # noqa: F811
    model = ToolModel(responses=[call("ask_user", QUESTION)])
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world, prompt="add a camera"))
        wait_for(lambda: runtime.snapshot().question is not None)
        with pytest.raises(ValueError, match="Type an answer"):
            runtime.answer("   ")
        runtime.cancel()
        wait_for(lambda: not runtime.working)
        assert runtime.snapshot().status == "cancelled"
        assert runtime.snapshot().question is None
    finally:
        runtime.close()


def test_the_closing_assumptions_are_split_from_the_answer():
    pytest.importorskip("PySide6", reason="the agent panel is a Qt widget")
    from workshop.desktop.agent_panel import split_assumptions

    assert split_assumptions("Added.") == ("Added.", ())
    assert split_assumptions("Done.\n**Assumptions:**\n1. base mount\n2) 60 degrees\n") == (
        "Done.",
        ("base mount", "60 degrees"),
    )
    assert split_assumptions("x\n## Assumptions\n* one\n\n- two") == ("x", ("one", "two"))
    assert split_assumptions("I made no assumptions: none needed.")[1] == ()


def test_questions_are_offered_before_discovery_and_assumptions_are_required():
    assert "ask_user" in SYSTEM_PROMPT and "Assumptions:" in SYSTEM_PROMPT
    from workshop.agents.models import AskUser

    with pytest.raises(ValueError):
        AskUser(question="Which?", options=("a", "b", "c", "d", "e"))
    with pytest.raises(ValueError):
        AskUser(question="Which?", options=("",))


GL = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


@pytest.mark.skipif(not GL, reason="Requires the native Qt desktop")
def test_agent_panel_shows_the_question_and_sends_a_chosen_answer(qt_app, world):  # noqa: F811
    from PySide6.QtTest import QTest
    from workshop.desktop.agent_panel import AgentPanel

    panel = AgentPanel(world)
    model = ToolModel(
        responses=[
            call("ask_user", QUESTION),
            AIMessage(content="Added **head_cam**.\n\nAssumptions:\n- 60 degree view\n- 320x240"),
        ]
    )
    panel.runtime._model_factory = lambda: model
    panel.resize(760, 900)
    panel.show()
    try:
        panel.update_environment(world.snapshot())
        panel.prompt.setPlainText("add a camera")
        assert panel.run_button.isEnabled()
        panel.run_button.click()
        wait_for(lambda: panel.runtime.snapshot().question is not None)
        panel.refresh()
        QTest.qWait(100)
        assert (
            panel.question.isVisibleTo(panel) and panel.question_text.text() == QUESTION["question"]
        )
        buttons = [
            panel.question_options.itemAt(i).widget()
            for i in range(panel.question_options.count())
            if panel.question_options.itemAt(i).widget()
        ]
        assert [b.text() for b in buttons] == QUESTION["options"]
        # One option per row, each as wide as the question box and as tall as it needs.
        assert len({b.y() for b in buttons}) == len(buttons)
        assert all(b.width() > panel.question.width() * 0.8 for b in buttons)
        assert all(b.height() >= b.sizeHint().height() for b in buttons)
        buttons[1].click()
        wait_for(lambda: not panel.runtime.working)
        panel.refresh()
        QTest.qWait(100)
        assert not panel.question.isVisibleTo(panel)
        assert panel.runtime.snapshot().stages[0].message.endswith("looking down at the scene")
        # The answer and its assumptions show under the summary, not in a tab.
        assert panel.reply.isVisibleTo(panel) and panel.reply.assumed == (
            "60 degree view",
            "320x240",
        )
        text = panel.reply.toPlainText()
        assert "add a camera" in text and "Added head_cam." in text
        assert "Assumptions" in text and "320x240" in text
    finally:
        panel.close_runtime()
