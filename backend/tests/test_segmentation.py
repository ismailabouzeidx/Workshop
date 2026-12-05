"""Camera captures say which scene object each pixel shows, with every object's label."""

import io

import numpy as np
from PIL import Image


def test_a_capture_segments_each_object_with_its_label():
    from workshop.contracts import CaptureCamera
    from workshop.scene import CameraDefinition, EntityDefinition, drop_scene
    from workshop.session import SimulationSession

    ground = drop_scene().entities[0]
    crate = EntityDefinition(
        id="crate",
        name="Crate",
        label="crate",
        shape="box",
        size=(0.6, 0.6, 0.4),
        position=(-0.5, 0, 0.2),
        color="#a0703c",
    )
    ball = EntityDefinition(
        id="ball",
        name="Ball",
        shape="sphere",
        size=(0.2, 0.2, 0.2),
        position=(0.5, 0, 0.2),
        color="#3c70a0",
        mass=0.5,
    )
    # Looking straight down from 3 m: image right is world +x.
    top = CameraDefinition(
        id="top", position=(0, 0, 3), quaternion=(1, 0, 0, 0), fovy=60, width=128, height=96
    )
    scene = drop_scene().model_copy(update={"entities": (ground, crate, ball), "cameras": (top,)})
    session = SimulationSession("cpu", scene=scene)
    try:
        session.submit("prepare").result(300)
        frame = session.submit(CaptureCamera(scene_version=0, camera_id="top")).result(120)
    finally:
        session.close()
    legend = {item["id"]: item for item in frame.objects}
    assert legend["crate"]["label"] == "crate" and legend["ground"]["label"] == "ground"
    # A primitive without a label is named by its shape.
    assert legend["ball"]["label"] == "sphere"
    values = np.asarray(Image.open(io.BytesIO(frame.segmentation_png)))
    assert values.shape == (96, 128) and values.dtype == np.uint16
    middle = values[48]
    # Left of center the crate, right of it the ball, the ground between and around.
    left, right = middle[: 64 - 8], middle[64 + 8 :]
    assert legend["crate"]["value"] in set(left.tolist())
    assert legend["ball"]["value"] in set(right.tolist())
    assert legend["ground"]["value"] in set(middle.tolist())
    assert set(np.unique(values).tolist()) <= {0, *(item["value"] for item in frame.objects)}


def test_a_capture_says_what_is_visible_and_saves_a_colored_preview(tmp_path):
    from workshop.agents.world_tools import seen
    from workshop.cameras import CameraArtifact

    values = np.zeros((40, 60), np.uint16)
    values[:, :30] = 1  # The ground fills the left half,
    values[10:20, 40:50] = 3  # and a ball a small square.
    Image.fromarray(values).save(tmp_path / "segmentation.png")
    objects = [
        {"value": 1, "id": "ground", "label": "ground", "name": "Ground"},
        {"value": 2, "id": "crate", "label": "crate", "name": "Crate"},
        {"value": 3, "id": "ball", "label": "ball", "name": "Ball"},
    ]
    artifact = CameraArtifact(
        id="c",
        metadata={"objects": objects},
        rgb_path=str(tmp_path / "rgb.png"),
        depth_path=None,
        metadata_path=str(tmp_path / "capture.json"),
        segmentation_path=str(tmp_path / "segmentation.png"),
    )
    seen(artifact)
    assert [(v["id"], v["share"]) for v in artifact.metadata["visible"]] == [
        ("ground", 0.5),
        ("ball", round(100 / 2400, 4)),
    ]
    assert [v["bbox"] for v in artifact.metadata["visible"]] == [[0, 0, 30, 40], [40, 10, 10, 10]]
    assert "bbox_preview_path" not in artifact.metadata
    preview = np.asarray(Image.open(artifact.metadata["segmentation_preview_path"]))
    assert preview.shape == (40, 60, 3) and preview[0, 59].tolist() == [0, 0, 0]
    assert preview[0, 0].tolist() != preview[15, 45].tolist()
