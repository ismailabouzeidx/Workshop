"""Malformed model replies and stale state: the run recovers or says why it stopped, and the
world is left as it was. The model is a test double; the agent loop, the tool dispatch and the
simulation owner are real."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ConfigDict
from test_agent import wait_for
from test_language_agent import ToolModel, call, language_request, movement, world  # noqa: F401
from test_session import control
from workshop.agents.environment import SessionEnvironment
from workshop.agents.runtime import AgentRuntime
from workshop.contracts import AddObject


def run(session, model):
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(language_request(session))
        wait_for(lambda: not runtime.working, timeout=20)
        return runtime.snapshot()
    finally:
        runtime.close()


def robot(session):
    return next(entity for entity in session.snapshot().entities if entity.id == "go2_1")


def test_a_tool_call_the_provider_could_not_parse_is_asked_again(world):  # noqa: F811
    before = world.snapshot()
    broken = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "move_joints", "args": '{"targets": [', "id": "cut", "error": "bad JSON"}
        ],
    )
    model = ToolModel(responses=[broken, call("discover_tools"), AIMessage(content="Ready.")])
    record = run(world, model)
    assert record.status == "completed", record.message
    assert "so nothing ran" in model.inputs[1][-1].content
    assert [s.title for s in record.stages] == ["discover_tools"]
    assert world.snapshot() == before


def test_a_tool_that_does_not_exist_runs_nothing_and_the_run_goes_on(world):  # noqa: F811
    before = world.snapshot()
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("teleport_robot", {"x": 5}),
            AIMessage(content="There is no teleport tool, so the robot stayed where it was."),
        ]
    )
    record = run(world, model)
    assert record.status == "completed" and "1 rejected" in record.message
    stage = record.stages[-1]
    assert stage.title == "teleport_robot" and stage.status == "rejected"
    assert stage.message == "There is no tool named teleport_robot."
    assert world.snapshot() == before


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"targets": "FR_hip_joint to 0.08"}, "targets"),
        ({"targets": [{"name": "FR_hip_joint", "position": "far"}]}, "position"),
        ({"tolerance": "tight"}, "tolerance"),
        ({"targets": []}, "targets"),
        ({"timeout": float("nan")}, "timeout"),
    ],
)
def test_wrongly_typed_arguments_name_the_field_and_change_nothing(world, arguments, field):  # noqa: F811
    before = world.snapshot()
    model = ToolModel(
        responses=[
            call("discover_tools"),
            call("move_joints", movement(world, 0.08, **arguments)),
            AIMessage(content="The movement was rejected, so nothing moved."),
        ]
    )
    record = run(world, model)
    assert record.status == "completed", record.message
    rejection = model.inputs[-1][-1]
    assert isinstance(rejection, ToolMessage) and rejection.status == "error"
    assert rejection.content.startswith("Rejected:") and field in rejection.content
    assert "pydantic" not in rejection.content
    assert record.stages[-1].status == "rejected"
    assert world.snapshot() == before


class EditsMidRun(ToolModel):
    """Before its third reply, the person adds an object in the editor."""

    model_config = ConfigDict(extra="allow")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.inputs) == 2:
            version = self.session.snapshot().scene.version
            control(
                self.session,
                AddObject(
                    scene_version=version, id="crate", shape="box", size=(0.3, 0.3, 0.3),
                    position=(1.5, 0.0, 0.15),
                ),
            )  # fmt: skip
        return await super()._agenerate(messages, stop, run_manager, **kwargs)


@pytest.mark.failure("F23")
def test_a_scene_the_person_changed_mid_run_stops_the_agents_stale_movement(world):  # noqa: F811
    model = EditsMidRun(
        responses=[
            call("discover_tools"),
            call("observe"),
            call("move_joints", movement(world, 0.08)),
            AIMessage(content="Moved the hip."),
        ]
    )
    model.session = world
    held = robot(world).targets
    record = run(world, model)
    assert record.status == "failed"
    # Said once, with what to do; the stale movement never reached the robot.
    assert record.message == "Environment changed. Start a new task in the current episode."
    assert "move_joints" not in [s.title for s in record.stages]
    assert robot(world).targets == held
    assert "crate" in {entity.id for entity in world.snapshot().scene.entities}


@pytest.mark.failure("F23")
def test_the_person_sees_why_the_run_stopped_and_what_to_do(qt_app, world):  # noqa: F811
    """The same stale run in the real Agent panel: the person reads the outcome and the next
    step in the panel's summary, and the object they added is still in the scene."""
    from workshop.desktop.agent_panel import AgentPanel

    panel = AgentPanel(world)
    model = EditsMidRun(
        responses=[
            call("discover_tools"),
            call("observe"),
            call("move_joints", movement(world, 0.08)),
            AIMessage(content="Moved the hip."),
        ]
    )
    model.session = world
    panel.runtime._model_factory = lambda: model
    panel.show()
    try:
        panel.update_environment(world.snapshot())
        panel.prompt.setPlainText("Move the front-right hip to 0.08 rad.")
        panel.run_button.click()
        wait_for(lambda: bool(model.inputs))
        wait_for(lambda: not panel.runtime.working, timeout=20)
        panel.refresh()
        summary = panel.summary.text()
        assert summary.startswith("Failed · Environment changed. Start a new task in the current")
        assert "crate" in {entity.id for entity in world.snapshot().scene.entities}
    finally:
        panel.close()
        panel.runtime.close()
