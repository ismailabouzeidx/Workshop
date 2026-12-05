"""Project transcripts are bounded prose, never resumable action logs."""

from types import SimpleNamespace
from uuid import uuid4

from workshop.desktop.conversation import Conversation, activity_summary, call_trail


def record(prompt="Make a world", response="Created the world.", status="completed", **more):
    return SimpleNamespace(
        id=uuid4(),
        request=SimpleNamespace(prompt=prompt),
        model_response=response,
        status=status,
        message="Policy ended.",
        **more,
    )


def test_an_outside_agents_turns_name_it_and_never_invent_a_request(tmp_path):
    conversation = Conversation(tmp_path / "conversation.json")
    conversation.complete(
        record(
            prompt="Claude Code connected over MCP.",
            response="",
            client="Claude Code",
            prompt_known=False,
        )
    )
    relayed = record(prompt="Add a kitchen", response="Built it.", client="Claude Code")
    conversation.complete(SimpleNamespace(**vars(relayed), prompt_known=True))
    quiet, relayed = Conversation(tmp_path / "conversation.json").data.turns
    assert (quiet.prompt, quiet.client) == ("", "Claude Code")
    assert (relayed.prompt, relayed.client) == ("Add a kitchen", "Claude Code")
    asked, answered, *rest = conversation.context()
    assert asked == {"role": "user", "content": "(Claude Code worked in this project.)"}
    assert answered["content"].startswith("Claude Code, over MCP: ")
    assert rest[0] == {"role": "user", "content": "Add a kitchen"}


def test_a_connected_agents_calls_show_as_a_trail_while_it_works():
    def stage(title, status="succeeded"):
        return SimpleNamespace(title=title, status=status)

    stages = (stage("observe"), stage("search_assets"), stage("search_assets"))
    assert call_trail(stages) == "observe · search_assets ×2"
    assert call_trail((*stages, stage("fetch_asset", "running"))).endswith("fetch_asset…")
    many = tuple(stage(f"tool_{i}") for i in range(12))
    assert call_trail(many, shown=3) == "… · tool_9 · tool_10 · tool_11"
    live = record(status="running", question=None, stages=(), client="Codex")
    live.active = True
    assert activity_summary(live) == "Codex is connected"
    live.stages = stages
    assert activity_summary(live) == "observe · search_assets ×2"


def test_project_conversation_reopens_and_updates_without_duplicate_turns(tmp_path):
    file = tmp_path / ".workshop" / "conversation.json"
    conversation = Conversation(file)
    run = record()
    conversation.complete(run)
    conversation.complete(run)
    conversation.save(draft="Add a camera next")
    restored = Conversation(file)
    assert len(restored.data.turns) == 1
    assert restored.data.draft == "Add a camera next"
    assert restored.context()[0] == {"role": "user", "content": "Make a world"}
    assert "Created the world" in restored.context()[1]["content"]
    assert not {"tool", "tool_calls", "scene_version"}.intersection(restored.context()[1])
    assert Conversation(tmp_path / "other-project.json").data.turns == ()


def test_transcript_retention_and_corrupt_input_are_bounded(tmp_path):
    file = tmp_path / "conversation.json"
    conversation = Conversation(file)
    for index in range(45):
        conversation.complete(record(prompt=str(index)))
    assert len(conversation.data.turns) == 40
    assert len(conversation.context()) == 20  # The last 10 turns, a request and an outcome each.
    file.write_text("invalid")
    restored = Conversation(file)
    assert restored.error and not restored.data.turns


def test_context_carries_measurements_and_the_opening_not_the_answers_claims():
    """A cause stated later in an answer once spread into new runs (F9). The next request
    gets how the answer opened and what was measured, not the rest of its text."""
    run = record(
        prompt="Move the front-right hip to 0.08 rad and back.",
        response="The hip stopped short at 0.0609. The home hold pulled the joint back to 0.",
    )
    move = SimpleNamespace(
        message="Settled outside 0.03 of the target: FR_hip_joint at 0.0609 (error 0.0191)."
    )
    run.stages = (
        SimpleNamespace(title="move_joints", status="succeeded", result=None, action=move),
        SimpleNamespace(title="observe", status="succeeded", result=None, action=None),
    )
    run.acceptance = SimpleNamespace(line="Needs review: FR_hip_joint ended 0.019 short.")
    conversation = Conversation(None)
    conversation.complete(run)
    (_, answer) = conversation.context()
    assert answer["content"].startswith("Answer opened: The hip stopped short at 0.0609.")
    assert "home hold" not in answer["content"]
    assert "Needs review: FR_hip_joint ended 0.019 short." in answer["content"]
    assert "FR_hip_joint at 0.0609 (error 0.0191)" in answer["content"]
