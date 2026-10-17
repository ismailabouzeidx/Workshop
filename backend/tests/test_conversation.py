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
    assert len(conversation.context()) == 12
    file.write_text("invalid")
    restored = Conversation(file)
    assert restored.error and not restored.data.turns
