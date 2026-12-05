"""Record real owner steps and read both published formats using the upstream readers."""

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from test_actions import request
from test_mcp_server import drive
from workshop.agents.environment import SessionEnvironment
from workshop.agents.runtime import AgentRuntime
from workshop.collection.models import (
    CollectionStatus,
    ExportDataset,
    StartRecording,
    StopRecording,
)
from workshop.collection.setup import tools_python
from workshop.robots import robot_definition
from workshop.scene import CameraDefinition, drop_scene
from workshop.session import SimulationSession


def scene(robot=False):
    base = drop_scene()
    top = CameraDefinition(
        id="top", position=(0, 0, 3), quaternion=(1, 0, 0, 0), width=96, height=64
    )
    entities = base.entities + (
        (robot_definition("unitree_go2", "go2_1", (0, 0.8, 0.55)),) if robot else ()
    )
    return base.model_copy(update={"entities": entities, "cameras": (top,)})


def send(session, operation):
    return session.submit(operation).result(180)


def export(session, fmt):
    result = send(session, ExportDataset(dataset="reach", format=fmt))
    deadline = time.monotonic() + 120
    while result.export.status == "exporting":
        assert time.monotonic() < deadline
        time.sleep(0.1)
        result = send(session, CollectionStatus())
    assert result.export.status == "ready", result.export.error
    return Path(result.export.path)


def test_control_clock_and_reader_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    session = SimulationSession(device="cpu", scene=scene(True), dataset_root=tmp_path)
    try:
        first_rows = None
        recorded_move = None
        for take in range(2):
            start = send(session, "prepare" if not take else "reset")
            active = send(
                session,
                StartRecording(
                    dataset="reach",
                    camera_id="top",
                    robot_id="go2_1",
                    task="Move the front hip",
                    fps=30,
                    episode=start.episode,
                    scene_version=0,
                ),
            ).recording
            assert active.frames == 0
            with pytest.raises(ValueError, match="Finish recording"):
                send(session, "reset")
            with pytest.raises(ValueError, match="no longer active"):
                send(session, StopRecording(recording_id="00000000-0000-0000-0000-000000000000"))
            move = (
                request(start)
                if recorded_move is None
                else recorded_move.model_copy(update={"episode": start.episode})
            )
            send(session, move)
            for _ in range(25):
                end = send(session, "step")
            result = send(session, StopRecording(recording_id=active.id))
            assert (result.datasets[0].frames, result.datasets[0].episodes) == (
                4 * (take + 1),
                take + 1,
            )
            folder = tmp_path / "reach" / "episodes" / str(active.id)
            rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
            np.testing.assert_allclose(
                rows[-1]["next_position"], [j.position for j in end.entities[-1].joints]
            )
            np.testing.assert_allclose(rows[3]["next_position"], rows[4]["position"])
            assert len(rows) == 25 and len(rows[0]["controls"][0]) == 12
            assert not np.allclose(rows[0]["action"], rows[-1]["action"])
            assert [r["step"] for r in rows if "image" in r] == [0, 8, 16, 24]
            if first_rows is not None:
                # Replay the same request through the executor from reset.
                np.testing.assert_allclose(
                    rows[-1]["next_position"], first_rows[-1]["next_position"]
                )
                np.testing.assert_allclose(rows[-1]["controls"], first_rows[-1]["controls"])
            else:
                from workshop.actions import MoveJoints

                first_rows = rows
                header = json.loads((folder / "episode.json").read_text())
                execution = header["executions"][rows[0]["execution_id"]]
                recorded_move = MoveJoints.model_validate(execution["request"])
        if not tools_python().is_file():
            pytest.skip("Install the optional dataset runtime to check the upstream readers.")
        vla = export(session, "lerobot")
        detection = export(session, "coco")
        subprocess.run(
            [
                str(tools_python()),
                "-I",
                "-c",
                """
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from pycocotools.coco import COCO
vla, vision, folder = map(Path, sys.argv[1:])
ds = LeRobotDataset('workshop/reach', root=vla)
assert len(ds) == 8 and ds.meta.total_episodes == 2
assert ds.meta.info['codebase_version'] == 'v3.0' and ds.fps == 30
assert ds[7]['observation.images.top'].shape == (3, 64, 96)
# The camera is an MP4, as in LeRobot's own datasets, and no emptied staging folder stays.
assert ds.meta.features['observation.images.top']['dtype'] == 'video'
assert any((vla/'videos').rglob('*.mp4')) and not (vla/'images').exists()
assert ds[7]['task'] == 'Move the front hip'
rows = [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
np.testing.assert_allclose(ds[7]['action'], rows[24]['action'], rtol=1e-6)
np.testing.assert_allclose(ds[7]['observation.state'], rows[24]['position'], rtol=1e-6)
api = COCO(str(vision/'annotations.json'))
assert len(api.imgs) == 8 and api.anns
img = api.imgs[8]
assert img['simulation_step'] == 24 and img['episode_id'] == folder.name
original = np.asarray(Image.open(folder/'000000024.mask.png'))
legend = {i['id']: i['value'] for i in json.loads((folder/'episode.json').read_text())['objects']}
semantic = np.asarray(Image.open(vision/img["semantic_file_name"]))
for ann in api.loadAnns(api.getAnnIds(imgIds=8)):
    decoded = api.annToMask(ann)
    np.testing.assert_array_equal(decoded, original == legend[ann['object_id']])
    assert np.all(semantic[decoded.astype(bool)] == ann["category_id"])
    ys, xs = np.where(decoded)
    assert ann['area'] == len(xs)
    assert ann['bbox'] == [xs.min(), ys.min(), np.ptp(xs)+1, np.ptp(ys)+1]
""",
                str(vla),
                str(detection),
                str(folder),
            ],
            check=True,
            timeout=120,
        )
    finally:
        session.close()


def test_mcp_can_save_a_static_vision_episode_and_reopen_it(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSHOP_DATA", str(tmp_path))
    session = SimulationSession(device="cpu", scene=drop_scene(), dataset_root=tmp_path)
    runtime = AgentRuntime(SessionEnvironment(session))

    async def steps(client):
        camera = await client.call_tool(
            "add_camera",
            {
                "scene_version": 0,
                "camera": scene().cameras[0].model_dump(mode="json"),
            },
        )
        assert not camera.is_error, camera.content
        capture = await client.call_tool("capture_camera", {"camera_id": "top"})
        assert not capture.is_error, capture.content
        from PIL import Image

        evidence = capture.structured_content
        metadata = evidence["metadata"]
        assert Path(metadata["bbox_preview_path"]).is_file()
        assert metadata["visible"]
        with Image.open(evidence["segmentation_path"]) as image:
            segmentation = np.asarray(image)
        ids = {obj["id"]: obj["value"] for obj in metadata["objects"]}
        for obj in metadata["visible"]:
            ys, xs = np.where(segmentation == ids[obj["id"]])
            assert obj["bbox"] == [
                xs.min(),
                ys.min(),
                xs.max() - xs.min() + 1,
                ys.max() - ys.min() + 1,
            ]
        started = await client.call_tool(
            "start_recording",
            {
                "dataset": "objects",
                "camera_id": "top",
                "task": "Identify the drop objects",
                "scene_version": camera.structured_content["scene_version"],
                "episode": camera.structured_content["episode"],
            },
        )
        assert not started.is_error, started.content
        active = started.structured_content["recording"]
        assert active["frames"] == 1
        stopped = await client.call_tool("stop_recording", {"recording_id": active["id"]})
        assert not stopped.is_error, stopped.content
        state = await client.call_tool("dataset_status", {})
        assert state.structured_content["datasets"][0]["formats"] == ["coco"]
        if tools_python().is_file():
            receipt = await client.call_tool(
                "export_dataset", {"dataset": "objects", "format": "coco"}
            )
            assert not receipt.is_error
            deadline = time.monotonic() + 30
            while receipt.structured_content["export"]["status"] == "exporting":
                assert time.monotonic() < deadline
                await asyncio.sleep(0.1)
                receipt = await client.call_tool("dataset_status", {})
            assert Path(receipt.structured_content["export"]["path"]).is_dir()

    try:
        send(session, "prepare")
        drive(runtime, steps)
        status = send(session, CollectionStatus())
        assert status.datasets[0].frames == 1 and status.recording is None
    finally:
        session.close()
    reopened = SimulationSession(device="cpu", dataset_root=tmp_path)
    try:
        assert send(reopened, CollectionStatus()).datasets == status.datasets
    finally:
        reopened.close()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Opt-in native editor test")
def test_native_record_save_and_export(qt_app, tmp_path):
    from test_desktop import wait_for
    from workshop.desktop.window import WorkshopWindow

    session = SimulationSession(device="cpu", scene=scene(), dataset_root=tmp_path)
    window = WorkshopWindow(session, remember_layout=False)
    try:
        send(session, "prepare")
        window.actions["datasets"].trigger()
        panel = window._collection_dialog
        wait_for(lambda: panel.report is not None)
        panel.name.setText("visible-objects")
        panel.task.setText("Segment objects on the workshop floor")
        panel.record.click()
        wait_for(lambda: panel.report.recording and panel.report.recording.preview_path)
        assert session.snapshot().recording_dataset == "visible-objects"
        assert window.actions["datasets"].text().endswith("Recording")
        assert not window.close()
        panel.layer.setCurrentIndex(1)
        wait_for(lambda: panel.thumbnail and panel.thumbnail[1])
        assert not panel.preview.pixmap().isNull()
        panel.record.click()
        wait_for(lambda: panel.report.recording is None)
        panel.tabs.setCurrentIndex(1)
        assert panel.library.currentItem().text(0) == "visible-objects"
        assert panel.export_button.isEnabled() and panel.format.currentData() == "coco"
        if tools_python().is_file():
            panel.export_button.click()
            wait_for(lambda: panel.report.export and panel.report.export.status != "exporting")
            assert panel.report.export.status == "ready", panel.report.export.error
            assert panel.open_button.isVisible()
    finally:
        window.close()


def test_writer_failure_keeps_partial_take_out_of_exports(tmp_path, monkeypatch):
    from test_session import TestEngine
    from workshop.collection import recorder

    class CameraEngine(TestEngine):
        def read_camera(self, camera_id):
            return {
                "segmentation": np.ones((64, 96), np.uint16),
                "appearance_complete": True,
                "objects": [],
            }

    def fail(_):
        raise OSError("Disk full")

    monkeypatch.setattr(recorder, "encode_camera", fail)
    session = SimulationSession(
        "cpu", engine_factory=CameraEngine, scene=scene(), dataset_root=tmp_path
    )
    try:
        send(session, "prepare")
        send(
            session, StartRecording(dataset="failure", camera_id="top", scene_version=0, episode=0)
        )
        deadline = time.monotonic() + 5
        while (status := send(session, CollectionStatus())).recording:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert "Disk full" in status.message and status.datasets[0].episodes == 0
        assert send(session, "step").ready and not session.snapshot().error
        assert list((tmp_path / "failure" / "episodes").glob(".*/interrupted.json"))
        with pytest.raises(ValueError, match="Save an episode"):
            send(session, ExportDataset(dataset="failure", format="coco"))
    finally:
        session.close()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Opt-in native editor test")
def test_record_request_from_the_main_composer(qt_app, tmp_path, monkeypatch):
    """Send free text from an empty project; only the language provider is a fixture."""
    from langchain_core.messages import AIMessage, ToolMessage
    from PySide6.QtCore import QSettings, QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QMessageBox
    from test_desktop import wait_for
    from test_language_agent import ToolModel, call
    from workshop.agents.provider import ModelConnection
    from workshop.desktop.conversation import Conversation
    from workshop.desktop.recent import RecentProjects
    from workshop.desktop.workspace import DesktopWorkspace

    if not tools_python().is_file():
        pytest.skip("Requires the export runtime.")
    prompt = "Please record a Go2 moving its front right hip on a blue mat for VLA training."
    kwargs = {
        "dataset": "mat-reach",
        "task": "Move the front right hip",
        "camera_id": "top",
        "robot_id": "go2_1",
        "scene_version": 3,
        "episode": 3,
        "fps": 10,
    }

    class RecordingModel(ToolModel):
        async def _agenerate(self, messages, **options):
            result = await super()._agenerate(messages, **options)
            reply = result.generations[0].message
            lookup = {m.name: m for m in messages if isinstance(m, ToolMessage)}
            for tool in reply.tool_calls:
                if tool["name"] == "move_joints":
                    tool["args"]["scene_id"] = json.loads(lookup["observe"].content)["scene"]["id"]
                if tool["name"] == "stop_recording":
                    receipt = json.loads(lookup["start_recording"].content)
                    tool["args"]["recording_id"] = receipt["recording"]["id"]
            return result

    model = RecordingModel(
        responses=[
            call("observe"),
            call(
                "add_object",
                {
                    "id": "mat",
                    "label": "mat",
                    "shape": "box",
                    "position": (0, 0, 0.005),
                    "size": (3, 3, 0.01),
                    "color": "#3366aa",
                    "scene_version": 0,
                },
            ),
            call(
                "spawn_robot",
                {"asset_id": "unitree_go2", "position": (0, 0, 0.55), "scene_version": 1},
            ),
            call(
                "add_camera",
                {"camera": scene().cameras[0].model_dump(mode="json"), "scene_version": 2},
            ),
            call("simulate", {"seconds": 2}),
            call("start_recording", kwargs),
            call(
                "move_joints",
                {
                    "entity_id": "go2_1",
                    "scene_version": 3,
                    "episode": 3,
                    "targets": [{"name": "FR_hip_joint", "position": 0.08}],
                },
            ),
            call("stop_recording", {"outcome": "success"}),
            call("export_dataset", {"dataset": "mat-reach", "format": "lerobot"}),
            AIMessage(content="The recording is ready."),
        ]
    )
    real_init = AgentRuntime.__init__

    def configured(self, *args, **options):
        real_init(self, *args, **options, model_factory=lambda: model)

    monkeypatch.setattr(AgentRuntime, "__init__", configured)
    from workshop.desktop.model_preferences import ModelPreferences

    monkeypatch.setattr(
        ModelPreferences, "load", lambda _: ModelConnection(provider="ollama", model="fixture")
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    settings.setValue("project_location", str(tmp_path / "projects"))

    def owner(**options):
        return SimulationSession(**{**options, "device": "cpu"})

    app = DesktopWorkspace(
        qt_app, recent=RecentProjects(settings), remember_layout=False, session_factory=owner
    )
    try:
        app.show()
        app.welcome.prompt.setPlainText(prompt)
        app.welcome.send.click()
        wait_for(lambda: app.editor is not None and app.editor.agent.runtime.snapshot(), timeout=90)
        panel = app.editor.agent
        wait_for(lambda: not panel.runtime.working, timeout=180)
        record = panel.runtime.snapshot()
        assert record.status == "completed", (
            record.message,
            [(s.title, s.message) for s in record.stages],
        )
        assert "start_recording" in model.bindings[0]
        assert app.editor._collection_dialog is None
        move = next(s for s in record.stages if s.title == "move_joints")
        assert move.action.status == "succeeded"
        wait_for(lambda: "Open dataset" in panel.reply.toPlainText())
        turn = Conversation(panel.conversation.file).data.turns[-1]
        (link,) = turn.datasets
        assert turn.prompt == prompt and link.frames > 1 and link.episodes == 1
        folder = app.editor.project.file.parent / ".workshop/datasets" / link.relative_path
        assert (folder / "meta/info.json").is_file()
        assert (folder / "preview.png").as_uri() in panel.reply.toHtml()
        opened = []
        monkeypatch.setattr(
            QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
        )
        panel.reply.anchorClicked.emit(QUrl(f"dataset:{turn.id}-0"))
        assert opened == [str(folder)]
    finally:
        app.close()
