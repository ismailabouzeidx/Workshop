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
