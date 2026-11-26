"""mjlab RGB-D sensor adapters and durable, bounded camera capture artifacts."""

from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from .contracts import CameraFrame
from .training.files import write_json


def camera_sensor_cfg(camera):
    from mjlab.sensor import CameraSensorCfg

    return CameraSensorCfg(
        name=camera.id,
        parent_body=f"{camera.entity_id}/{camera.body}" if camera.entity_id else None,
        pos=camera.position,
        quat=camera.quaternion,
        fovy=camera.fovy,
        width=camera.width,
        height=camera.height,
        data_types=(
            "rgb",
            *(("depth",) if camera.depth else ()),
            *(("segmentation",) if camera.segmentation else ()),
        ),
        use_textures=True,
        use_shadows=True,
    )


def instance_colors(values):
    """A stable display palette for the sensor's integer instance IDs."""
    import numpy as np
    from PIL import Image

    hues = (np.arange(int(values.max()) + 1) * 0.618034) % 1.0
    palette = np.stack([hues, np.full_like(hues, 0.65), np.full_like(hues, 0.95)], axis=1)
    rgb = np.array(Image.fromarray((palette[None] * 255).astype(np.uint8), "HSV").convert("RGB"))[0]
    rgb[0] = 0
    return Image.fromarray(rgb[values])


def encode_camera(sample):
    """Encode a copied sensor sample for the single-capture command or dataset writer."""
    import io

    import numpy as np
    from PIL import Image

    metadata = sample.copy()
    for key, destination in (
        ("rgb", "rgb_png"),
        ("depth", "depth_npy"),
        ("segmentation", "segmentation_png"),
    ):
        array = metadata.pop(key)
        buffer = io.BytesIO()
        if array is not None:
            if key == "depth":
                np.save(buffer, array, allow_pickle=False)
            else:
                Image.fromarray(array).save(buffer, format="PNG")
        metadata[destination] = buffer.getvalue() if array is not None else None
    return metadata


class CameraArtifact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    metadata: dict
    rgb_path: str
    depth_path: str | None
    metadata_path: str
    segmentation_path: str | None = None


def save_capture(root: Path, frame: CameraFrame) -> CameraArtifact:
    root.mkdir(parents=True, exist_ok=True)
    if sum(1 for _ in root.glob("*/capture.json")) >= 128:
        raise ValueError("This project has reached its 128 camera-capture limit.")
    capture_id = str(uuid4())
    folder = root / capture_id
    folder.mkdir()
    try:
        (folder / "rgb.png").write_bytes(frame.rgb_png)
        depth = folder / "depth.npy" if frame.depth_npy else None
        if depth:
            depth.write_bytes(frame.depth_npy)
        segmentation = folder / "segmentation.png" if frame.segmentation_png else None
        if segmentation:
            segmentation.write_bytes(frame.segmentation_png)
        artifact = CameraArtifact(
            id=capture_id,
            metadata=frame.model_dump(mode="json"),
            rgb_path=str(folder / "rgb.png"),
            depth_path=str(depth) if depth else None,
            metadata_path=str(folder / "capture.json"),
            segmentation_path=str(segmentation) if segmentation else None,
        )
        write_json(folder / "capture.json", artifact.model_dump(mode="json"))
        return artifact
    except Exception:
        import shutil

        shutil.rmtree(folder)
        raise
