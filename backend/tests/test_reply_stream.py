"""The agent's reply reaches its run as the model writes it, so the Agent panel shows the
model at work: the reasoning it streams first, then its words, until the answer replaces
them."""

import asyncio
import re
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from test_agent import wait_for
from test_language_agent import ToolModel, language_request
from test_session import TestEngine, control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.language import ReplyStream
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import SpawnRobot
from workshop.session import SimulationSession


@pytest.fixture
def world():
    session = SimulationSession(engine_factory=TestEngine)
    control(session, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    yield session
    session.close()


class StreamingModel(ToolModel):
    """Writes each reply a few words at a time after its reasoning, as OpenRouter streams a
    reasoning model; LangChain reports every piece to the run's callbacks."""

    streaming: bool = False
    pause: float = 0.2

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = (await self._agenerate(messages, stop, None, **kwargs)).generations[0].message
        thought = {"reasoning_content": "They said hi."}
        yield ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs=thought))
        for piece in re.findall(r"\S+\s*", reply.content):
            await asyncio.sleep(self.pause)
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


def test_the_reply_streams_onto_the_run_until_the_answer_replaces_it(world):
    answer = "Hi! The scene holds one Go2."
    model = StreamingModel(responses=[AIMessage(content=answer)], streaming=True)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    try:
        runtime.start(language_request(world, prompt="hi"))
        wait_for(lambda: runtime.snapshot().live_reply.startswith("Hi! The"))
        record = runtime.snapshot()
        assert record.live_thinking == "They said hi." and not record.model_response
        wait_for(lambda: not runtime.working)
        record = runtime.snapshot()
        assert record.model_response == answer and len(record.model_calls) == 1
        assert record.live_reply == record.live_thinking == ""
        assert record.thinking == "They said hi."  # Kept, for the turn to show later.
    finally:
        runtime.close()


def test_the_agent_panel_shows_the_reasoning_then_the_words_as_they_arrive(world, qt_app):
    from workshop.desktop.conversation_view import ConversationView

    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.host(language_request(world, prompt="Place a table"), client="Test")
    runtime.reply_streamed("Placing the table", "The table goes under the arm.")
    view = ConversationView()
    view.show_turns((), runtime.snapshot(), lambda text: (text, ()))
    from PySide6.QtCore import QUrl

    assert "▸ Thinking" in view.toPlainText()
    assert (
        "Placing the table" in view.toPlainText() and "goes under the arm" not in view.toPlainText()
    )
    view.anchorClicked.emit(QUrl(f"thinking:{runtime.snapshot().id}"))
    shown = view.toPlainText()
    assert shown.index("The table goes under the arm.") < shown.index("Placing the table")
    assert "Writing…" in shown  # Words are arriving, so the model is past its reasoning.
    runtime.release("completed", "Done.")


def test_a_model_a_tool_calls_does_not_speak_for_the_agent(world):
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.host(language_request(world, prompt="Judge the scene"), client="Test")
    stream, critic, agent = ReplyStream(runtime), uuid4(), uuid4()

    async def write(run, node, words):
        await stream.on_chat_model_start({}, [], run_id=run, metadata={"langgraph_node": node})
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=words))
        await stream.on_llm_new_token(words, chunk=chunk, run_id=run)

    asyncio.run(write(critic, "tools", "Score: 7 of 10."))
    assert runtime.snapshot().live_reply == ""
    asyncio.run(write(agent, "model", "Placing the table first."))
    assert runtime.snapshot().live_reply == "Placing the table first."
    runtime.release("completed", "Done.")
    assert runtime.snapshot().live_reply == ""


def test_saved_thinking_expands_only_for_the_clicked_reply(world, qt_app):
    from PySide6.QtCore import QUrl
    from workshop.desktop.conversation import Conversation
    from workshop.desktop.conversation_view import ConversationView

    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.host(language_request(world, prompt="Place a table"), client="Test")
    for words, thought in (
        ("Placing it.", "The table goes under the arm."),
        ("Done.", "Check the cube."),
    ):
        runtime.reply_started()
        runtime.reply_streamed(words, thought)
    runtime.release("completed", "Done.")
    record = runtime.snapshot()
    assert record.thinking == "The table goes under the arm.\n\nCheck the cube."
    conversation = Conversation(None)
    conversation.complete(record)
    (turn,) = conversation.data.turns
    assert turn.thinking == record.thinking
    view = ConversationView()
    other = turn.model_copy(update={"id": uuid4(), "thinking": "A different trace."})
    view.show_turns((turn, other), None, lambda text: (text, ()))
    assert "Check the cube." not in view.toPlainText()
    link = QUrl(f"thinking:{turn.id}")
    view.anchorClicked.emit(link)
    assert (
        "Check the cube." in view.toPlainText() and "A different trace." not in view.toPlainText()
    )
    view.anchorClicked.emit(link)
    assert "Check the cube." not in view.toPlainText()


def test_a_streaming_reply_rewrites_only_its_own_turn(world, qt_app):
    from workshop.desktop.conversation import Turn
    from workshop.desktop.conversation_view import ConversationView

    earlier = Turn(id=uuid4(), prompt="hi", response="Hello.", status="completed", summary="")
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.host(language_request(world, prompt="Place a table"), client="Test")
    view = ConversationView()
    layouts = []
    whole_page = view.setHtml
    view.setHtml = lambda page: (layouts.append(page), whole_page(page))
    for word in ("Placing ", "the ", "table ", "first."):
        runtime.reply_streamed(word, "")
        view.show_turns((earlier,), runtime.snapshot(), lambda text: (text, ()))
    shown = view.toPlainText()
    # The earlier turn was laid out once; each new word replaced only the live turn.
    assert len(layouts) == 1 and shown.count("Hello.") == 1
    assert "Placing the table first." in shown and shown.count("Place a table") == 1
    runtime.release("completed", "Done.")


def test_opening_an_earlier_trace_keeps_the_live_dataset_link(world, qt_app, tmp_path, monkeypatch):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    from workshop.agents.models import Stage
    from workshop.desktop.conversation import Turn
    from workshop.desktop.conversation_view import ConversationView

    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.host(language_request(world, prompt="Export the take"), client="Test")
    try:
        folder = tmp_path / "take" / "exports" / "lerobot-0123456789"
        folder.mkdir(parents=True)
        (folder / "workshop.json").touch()
        args = {"dataset": "take", "format": "lerobot"}
        export = {**args, "status": "ready", "path": str(folder), "frames": 12, "episodes": 1}
        stage = Stage(
            key="export",
            title="export_dataset",
            status="succeeded",
            arguments=args,
            result={"export": export},
        )
        live = runtime.snapshot().model_copy(update={"stages": (stage,)})
        earlier = Turn(
            id=uuid4(),
            prompt="Hi",
            response="Hello",
            status="completed",
            summary="",
            thinking="Checked the scene.",
        )
        view = ConversationView()
        view.dataset_root = tmp_path
        view.show_turns((earlier,), live, lambda s: (s, ()))
        view.anchorClicked.emit(QUrl(f"thinking:{earlier.id}"))
        opened = []
        monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
        view.anchorClicked.emit(QUrl(f"dataset:{live.id}-0"))
        assert opened == [QUrl.fromLocalFile(str(folder))]
    finally:
        runtime.release("completed", "Done.")
