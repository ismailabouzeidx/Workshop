"""Project transcripts are bounded prose, never resumable action logs."""

from types import SimpleNamespace
from uuid import uuid4

from workshop.desktop.conversation import Conversation


def record(prompt="Make a world", response="Created the world.", status="completed"):
    return SimpleNamespace(
        id=uuid4(),
        request=SimpleNamespace(prompt=prompt),
        model_response=response,
        status=status,
        message="Policy ended.",
    )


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
