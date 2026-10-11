"""Native tool discovery remains read-only and follows actual environment state."""

import json
import os
from pathlib import Path

import pytest
from test_desktop import wait_for

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1",
    reason="Enable native desktop checks",
)


def test_inspect_tools_discovery_schemas_limits_and_live_availability(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_session import TestEngine
    from workshop.actions import CancelAction, JointTarget, MoveJoints
    from workshop.agents.environment import SessionEnvironment
    from workshop.desktop.window import WorkshopWindow
    from workshop.robots import robot_definition
    from workshop.scene import drop_scene
    from workshop.session import SimulationSession

    calls = []

    def factory(scene, device, timestep):
        calls.append(scene)
        return TestEngine(scene, device, timestep)

    scene = drop_scene()
    scene = scene.model_copy(
        update={
            "entities": (
                scene.entities[0],
                robot_definition("unitree_go2", "go2_1", (0, 0, 0.55)),
            )
        }
    )
    session = SimulationSession(scene=scene, engine_factory=factory)
    editor = WorkshopWindow(session, remember_layout=False)
    try:
        editor.show()
        wait_for(lambda: editor.view.isValid() and not editor.view.loading)
        before = session.snapshot()
        QTest.mouseClick(editor.agent.inspect_tools, Qt.MouseButton.LeftButton)
        dialog = editor.agent.tool_inspector
        assert dialog.isVisible()
        capabilities = editor.agent.runtime.environment.capabilities("go2_1")
        names = tuple(
            dialog.tools.topLevelItem(i).text(0) for i in range(dialog.tools.topLevelItemCount())
        )
        assert names == (
            *capabilities.tools,
            "discover_tools",
            "simulate",
            "start_training",
            "training_status",
            "list_training_runs",
            "cancel_training",
        )
        assert capabilities.tools == ("observe", "move_joints", "cancel_action")
        assert json.loads(dialog.input.toPlainText())["properties"] == {}
        assert "ready" in json.loads(dialog.result.toPlainText())["properties"]
        assert dialog._items["move_joints"].text(1) == "Not ready"
        dialog.tools.setCurrentItem(dialog._items["move_joints"])
        schema = json.loads(dialog.input.toPlainText().split("INPUT SCHEMA\n")[1])
        assert schema["additionalProperties"] is False
        assert schema["properties"]["scene_id"]["format"] == "uuid"
        assert "targets" in schema["required"] and schema["properties"]["timeout"]["maximum"] == 30
        assert dialog.limits.topLevelItemCount() == len(capabilities.joints) == 12
        for index, joint in enumerate(capabilities.joints):
            row = dialog.limits.topLevelItem(index)
            assert row.text(0) == joint.name and float(row.text(1)) == pytest.approx(
                joint.lower, abs=0.0001
            )
        assert not calls and session.snapshot() == before

        session.submit("prepare").result(5)
        editor.bridge.refresh()
        assert dialog._items["move_joints"].text(1) == "Available"
        assert dialog._items["cancel_action"].text(1) == "No action"
        bound = session.snapshot()
        accepted = session.submit(
            MoveJoints(
                entity_id="go2_1",
                scene_id=bound.scene.id,
                scene_version=bound.scene.version,
                episode=bound.episode,
                targets=(JointTarget(name="FR_hip_joint", position=0.08),),
            )
        ).result(5)
        editor.bridge.refresh()
        assert dialog._items["move_joints"].text(1) == "Busy"
        assert dialog._items["cancel_action"].text(1) == "Available"
        dialog.tools.setCurrentItem(dialog._items["cancel_action"])
        assert str(accepted.action.id) in dialog.availability.text()
        session.submit(CancelAction(action_id=accepted.action.id)).result(5)
        editor.bridge.refresh()
        assert dialog._items["move_joints"].text(1) == "Available"
        assert dialog._items["cancel_action"].text(1) == "No action"

        dialog.tools.setCurrentItem(dialog._items["move_joints"])
        dialog.input.verticalScrollBar().setValue(70)
        scroll = dialog.input.verticalScrollBar().value()
        editor.agent._refresh_tools()
        assert dialog.input.verticalScrollBar().value() == scroll

        output = Path(os.getenv("WORKSHOP_SCREENSHOT_DIR", "artifacts"))
        output.mkdir(parents=True, exist_ok=True)
        dialog.tabs.setCurrentIndex(0)
        QTest.qWait(50)
        assert dialog.grab().save(str(output / "workshop-tools.png"))
        assert session.snapshot().steps == 0 and len(calls) == 1

        class ObserveOnly(SessionEnvironment):
            def capabilities(self, entity_id):
                return (
                    super()
                    .capabilities(entity_id)
                    .model_copy(update={"tools": ("observe",), "joints": ()})
                )

        editor.agent.runtime.environment = ObserveOnly(session)
        editor.agent._refresh_tools()
        assert "1 / 3" in dialog.context.text()
        assert dialog._items["move_joints"].text(1) == "Unsupported"
        assert dialog.limits.topLevelItemCount() == 0
        dialog.close()
        editor.agent._inspect_tools()
        assert dialog.isVisible()
    finally:
        editor.close()
        assert not editor.agent.tool_inspector.isVisible() and session.closed
