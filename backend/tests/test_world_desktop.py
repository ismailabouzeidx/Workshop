"""Real native/GPU scene building and calibrated RGB-D through language tools."""

import base64
import os
from pathlib import Path

import numpy as np
import pytest
from langchain_core.messages import AIMessage
from PIL import Image
from test_desktop import approve_in_panel, wait_for
from test_language_agent import ToolModel, call

pytestmark = pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_DESKTOP") != "1"
    or os.getenv("WORKSHOP_TEST_PHYSICS") != "1"
    or os.getenv("WORKSHOP_DEVICE") == "cpu",
    reason="Requires native Qt and CUDA sensing",
)


def test_native_world_robot_camera_and_training_configuration(qt_app, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from workshop.desktop.window import WorkshopWindow
    from workshop.projects import create_project, open_project
    from workshop.session import SimulationSession

    project = create_project(tmp_path, "World tools", "go2_check")
    session = SimulationSession(scene=project.document.scene)
    editor = WorkshopWindow(session, project=project, remember_layout=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    output = Path("artifacts/expanded-desktop")
    output.mkdir(exist_ok=True)
    try:
        editor.show()
        editor.bridge.submit("prepare")
        wait_for(
            lambda: editor.snapshot.ready and not editor.view.loading and not editor.bridge.busy,
            timeout=120,
        )
        panel = editor.agent
        model = ToolModel(
            responses=[
                call("discover_tools", {"group": "robots"}),
                call(
                    "spawn_robot",
                    {"scene_version": 0, "asset_id": "unitree_go1", "position": [-2, 0, 0.55]},
                ),
                call("discover_tools", {"group": "world"}),
                call("remove_object", {"scene_version": 1, "entity_id": "go2_1"}),
                call(
                    "create_environment",
                    {"scene_version": 2, "terrain": {"kind": "stairs", "step_height": 0.05}},
                ),
                call(
                    "add_object",
                    {
                        "scene_version": 3,
                        "id": "marker",
                        "shape": "box",
                        "position": [-3, 0, 0.35],
                        "size": [0.5, 0.5, 0.7],
                        "color": "#ea8238",
                    },
                ),
                call("discover_tools", {"group": "cameras"}),
                call(
                    "add_camera",
                    {
                        "scene_version": 4,
                        "camera": {
                            "id": "front",
                            "entity_id": "go1_2",
                            "body": "trunk",
                            "width": 160,
                            "height": 120,
                        },
                    },
                ),
                call("capture_camera", {"camera_id": "front"}),
                call("discover_tools", {"group": "training"}),
                call(
                    "validate_training",
                    {"task": "stairs", "iterations": 10, "num_envs": 32, "minibatch_size": 192},
                ),
                AIMessage(
                    content="Scene, RGB-D and stair configuration ready. Policy not trained yet."
                ),
            ]
        )
        panel.runtime._model_factory = lambda: model
        panel.runtime.vision = True  # An image-capable model sees what the camera captured.
        panel.prompt.setPlainText(
            "Build Go1 stairs, add a camera, capture RGB-D and validate mini-batches of 192."
        )
        QTest.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        approve_in_panel(panel)  # go2_1 was in the scene before the request.
        wait_for(
            lambda: not panel.runtime.working and panel.runtime.snapshot() is not None, timeout=240
        )
        record = panel.runtime.snapshot()
        assert record.status == "completed", record.message
        assert (
            record.current_identity.scene_version == 5
            and record.current_identity.entity_id == "go1_2"
        )
        wait_for(lambda: editor.snapshot.scene.version == 5 and not editor.view.loading)
        camera = next(s.result for s in record.stages if s.title == "capture_camera")
        rgb = np.array(Image.open(camera["rgb_path"]))
        depth = np.load(camera["depth_path"], allow_pickle=False)
        assert rgb.shape == (120, 160, 3) and rgb.std() > 10
        assert depth.shape == (120, 160) and depth.dtype == np.float32
        assert 1 < depth[60, 80] < 2
        assert camera["metadata"]["scene_version"] == 5 and camera["metadata"]["step"] == 0
        assert camera["image"].startswith("The RGB image follows")
        shown = [
            block["image_url"]["url"]
            for inputs in model.inputs
            for message in inputs
            if isinstance(message.content, list)
            for block in message.content
            if isinstance(block, dict) and block.get("type") == "image_url"
        ]
        assert shown == [
            "data:image/png;base64,"
            + base64.b64encode(Path(camera["rgb_path"]).read_bytes()).decode()
        ]
        assert session.snapshot().steps == 0
        assert not panel.runtime.training.jobs()
        panel.tabs.setCurrentWidget(panel.camera_panel)
        QTest.qWait(100)
        assert editor.grab().save(str(output / "world-camera.png"))
        panel._inspect_tools()
        inspector = panel.tool_inspector
        from workshop.agents.tools import ALL_TOOL_CONTRACTS

        assert inspector.tools.topLevelItemCount() == len(ALL_TOOL_CONTRACTS)
        inspector.tools.setCurrentItem(inspector._items["create_environment"])
        QTest.qWait(100)
        assert inspector.grab().save(str(output / "expanded-tools.png"))
        inspector.close()
        assert editor.save_project() and not editor.project_dirty
        restored = open_project(editor.project.file)
        assert restored.document.scene == session.snapshot().scene
        (output / "run.json").write_text(record.model_dump_json(indent=2))
    finally:
        editor.close()
        qt_app.processEvents()
        session.close()
