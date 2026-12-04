"""A finished run shows what was measured beside its status (Failure Matrix F3).

"completed" says only that the agent loop ended, even when every movement failed. Wherever a
run's status reaches a person or an outside agent, its measured outcome is beside it: the Agent
panel and its conversation, the follow-up context, recall_runs over MCP, the saved record and
the trace. Saved runs come from the held-out v1 batch and the session that found F3.
"""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request, movement, reach_return_model
from test_mcp_server import drive
from test_session import TestEngine, control
from workshop.agents import acceptance
from workshop.agents.environment import SessionEnvironment
from workshop.agents.memory import RecallRuns, recall
from workshop.agents.models import RunRecord
from workshop.agents.runtime import AgentRuntime
from workshop.benchmark import trace
from workshop.contracts import SpawnRobot
from workshop.desktop.conversation import Conversation
from workshop.session import SimulationSession

ROOT = Path(__file__).resolve().parents[2]
HELD_OUT = ROOT / "eval" / "results" / "2026-12-01-heldout" / "runs"
# Both movements stopped short, and the answer opened with "Done".
FAILED = next(HELD_OUT.glob("0dce9b1e-*.json"))
ACCEPTED = next(HELD_OUT.glob("5743d2c1-*.json"))
# The agent rightly refused to move a head the robot does not have.
NOTHING = next(HELD_OUT.glob("2804bcb7-*.json"))
# Runs 9c516751 and 05e26b73, where F3 was found: one movement failed, one succeeded.
FOUND_F3 = sorted((ROOT / "eval" / "evidence" / "2026-12-01-workshop_v1" / "runs").glob("*.json"))


class StuckEngine(TestEngine):
    """Joints never move, so every movement fails."""

    def step(self):
        pass


def session(engine=TestEngine):
    world = SimulationSession(device="cpu", engine_factory=engine)
    control(world, SpawnRobot(asset_id="unitree_go2", scene_version=0))
    return world


@pytest.fixture
def world():
    world = session()
    yield world
    world.close()


def failing_model(world):
    # The answer claims success; only the measurements decide the outcome.
    return ToolModel(
        responses=[
            call("discover_tools"),
            call("move_joints", movement(world, 0.08, minimum_duration=0.1, timeout=1.5)),
            AIMessage(content="Done: the hip is at 0.08 rad."),
        ]
    )


def rejected_model(world):
    return ToolModel(
        responses=[
            call("discover_tools"),
            call("move_joints", movement(world, 0.08, entity_id="another_robot")),
            AIMessage(content="Done."),
        ]
    )


def load(path) -> RunRecord:
    return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.mark.failure("F3")
@pytest.mark.parametrize(
    ("path", "outcome", "shown"),
    [
        (FAILED, "movements_failed", "completed · movements failed"),
        *((path, "movements_failed", "completed · movements failed") for path in FOUND_F3),
        (ACCEPTED, "accepted", "completed · accepted"),
        (NOTHING, "unchecked", "completed · not checked"),
    ],
    ids=lambda value: value.name[:8] if isinstance(value, Path) else None,
)
def test_saved_runs_show_their_measured_outcome_beside_completed(path, outcome, shown, tmp_path):
    record = load(path)
    # Saved before outcomes were stored: derived from the measurements, never the answer.
    assert record.run.status == "completed" and record.run.outcome is None
    assert acceptance.recorded_outcome(record) == outcome
    assert acceptance.status_text(record.run.status, outcome) == shown
    assert f"status `completed` · outcome `{outcome}`" in trace.markdown(path)
    records = tmp_path / "runs"
    records.mkdir()
    shutil.copy(path, records / path.name)
    (found,) = recall(records, RecallRuns())["runs"]
    assert (found["status"], found["outcome"]) == ("completed", outcome)


def test_the_runs_that_found_f3_are_both_in_the_evidence():
    assert [path.name[:8] for path in FOUND_F3] == ["05e26b73", "9c516751"]


@pytest.mark.failure("F3")
def test_a_run_whose_every_movement_failed_completes_with_movements_failed(tmp_path):
    world = session(StuckEngine)
    model = failing_model(world)
    runtime = AgentRuntime(SessionEnvironment(world), model_factory=lambda: model)
    runtime.records = tmp_path / "runs"
    try:
        runtime.start(language_request(world))
        wait_for(lambda: not runtime.working)
        run = runtime.snapshot()
        assert run.status == "completed" and run.outcome == "movements_failed", run.message
        assert [s.action.status for s in run.stages if s.action] == ["failed"]
        # The saved record states it beside the status, and reads back unchanged.
        path = runtime.records / f"{run.id}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))["run"]
        assert (saved["status"], saved["outcome"]) == ("completed", "movements_failed")
        assert load(path).run == run
        # The next request's context, after the conversation is reopened.
        Conversation(tmp_path / "conversation.json").complete(run)
        conversation = Conversation(tmp_path / "conversation.json")
        assert conversation.data.turns[-1].result == "movements_failed"
        (_, answer) = conversation.context()
        assert "Run status: completed · movements failed." in answer["content"]
        assert "Recorded outcome: completed" not in answer["content"]
    finally:
        runtime.close()
        world.close()


@pytest.mark.failure("F3")
def test_outside_agents_read_the_outcome_beside_the_status_over_mcp(world, tmp_path):
    records = tmp_path / "runs"
    records.mkdir()
    for path in (FAILED, ACCEPTED, NOTHING):
        shutil.copy(path, records / path.name)
    runtime = AgentRuntime(SessionEnvironment(world))
    runtime.records = records

    async def steps(client):
        return await client.call_tool("recall_runs", {"limit": 10})

    result = drive(runtime, steps, client="test agent")
    assert not result.is_error
    runs = result.structured_content["runs"]
    found = {r["run_id"][:8]: (r["status"], r["outcome"]) for r in runs}
    assert found == {
        "0dce9b1e": ("completed", "movements_failed"),
        "5743d2c1": ("completed", "accepted"),
        "2804bcb7": ("completed", "unchecked"),
    }
    assert "outcome is what was measured" in result.structured_content["note"]
    # The outside agent's own run moved nothing, so nothing measured its result.
    own = runtime.snapshot()
    assert (own.status, own.outcome) == ("completed", "unchecked")
    assert load(records / f"{own.id}.json").run.outcome == "unchecked"


@pytest.mark.failure("F3")
@pytest.mark.parametrize(
    ("engine", "model", "outcome", "badge", "color"),
    [
        (StuckEngine, failing_model, "movements_failed", "COMPLETED · MOVEMENTS FAILED", "#edab9f"),
        (TestEngine, reach_return_model, "accepted", "COMPLETED · ACCEPTED", "#a8d5bc"),
        (TestEngine, rejected_model, "unchecked", "COMPLETED · NOT CHECKED", ""),
    ],
    ids=["movements-failed", "accepted", "nothing-moved"],
)
def test_the_agent_panel_shows_the_outcome_beside_completed(
    qt_app, tmp_path, engine, model, outcome, badge, color
):
    from workshop.desktop.agent_panel import AgentPanel, split_assumptions

    world = session(engine)
    panel = AgentPanel(world, training_root=tmp_path / "training")
    replies = model(world)
    panel.runtime._model_factory = lambda: replies
    panel.show()
    try:
        panel.update_environment(world.snapshot())
        panel.select_robot("go2_1")  # as the window does when a robot is picked
        assert panel.robot.currentData() == "go2_1"
        panel.prompt.setPlainText("Move the front-right hip to 0.08 rad then return.")
        panel.run_button.click()
        wait_for(lambda: bool(replies.inputs))
        wait_for(lambda: not panel.runtime.working, timeout=20)
        panel.refresh()
        record = panel.runtime.snapshot()
        assert (record.status, record.outcome) == ("completed", outcome), record.message
        shown = acceptance.status_text(record.status, outcome)
        # The activity badge and the summary line, colored by what was measured.
        assert panel.run_id.text() == f"RUN  {str(record.id)[:8]}  ·  {badge}"
        assert panel.summary.text().startswith(f"{shown.capitalize()} · ")
        assert panel.summary.styleSheet() == (f"color: {color}" if color else "")
        # Under the answer, for this run and again once it is an earlier turn.
        assert f" · {shown}" in panel.reply.toPlainText()
        panel.reply.show_turns(panel.conversation.data.turns, None, split_assumptions)
        assert f" · {shown}" in panel.reply.toPlainText()
        # The project's saved record and the next request's context.
        saved = load(tmp_path / "runs" / f"{record.id}.json")
        assert saved.run.outcome == outcome
        assert f"Run status: {shown}." in panel.conversation.context()[1]["content"]
    finally:
        panel.close()
        panel.runtime.close()
        world.close()


def test_records_and_transcripts_saved_before_outcomes_still_load(tmp_path):
    raw = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    assert raw["version"] == 1 and "outcome" not in raw["run"]
    record = RunRecord.model_validate(raw)
    assert record.run.outcome is None and record.run.acceptance is None
    stored = record.run.model_copy(update={"outcome": "accepted"})
    assert json.loads(stored.model_dump_json())["outcome"] == "accepted"
    # Every saved record still loads, and each gets an outcome from its measurements.
    paths = sorted((ROOT / "eval").glob("*/*/runs/*.json"))
    assert len(paths) >= 150
    for path in paths:
        assert acceptance.recorded_outcome(load(path)) in acceptance.LABELS, path.name
    # A conversation saved before turns kept the outcome.
    file = tmp_path / "conversation.json"
    turn = {"id": str(uuid4()), "prompt": "Add a camera.", "response": "Added it."}
    turn |= {"status": "completed", "summary": "2 tool calls."}
    file.write_text(json.dumps({"version": 1, "turns": [turn]}), encoding="utf-8")
    conversation = Conversation(file)
    assert not conversation.error and conversation.data.turns[0].result is None
    assert "Run status: completed. 2 tool calls." in conversation.context()[1]["content"]


def test_the_outcome_is_shown_beside_statuses_that_read_as_success_only():
    assert acceptance.status_text("succeeded", "needs_review") == "succeeded · needs review"
    assert acceptance.status_text("failed", "movements_failed") == "failed"
    assert acceptance.status_text("cancelled", "unchecked") == "cancelled"
    assert acceptance.status_text("running", None) == "running"
    assert acceptance.status_text("completed", None) == "completed"  # an older turn
