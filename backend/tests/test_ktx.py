"""Display textures stored as KTX2 by the pinned encoder, or kept as they are without it."""

import io
import json
import struct

import numpy as np
import pytest
from PIL import Image
from test_display import glb, write_display
from workshop.external import ktx
from workshop.external.display import check_glb, store_display

INSTALLED = ktx.status()[0] is not None


def image(size):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def textured(slot):
    """A display GLB whose one 30 x 20 image a material uses in `slot`."""
    texture = {"index": 0}
    material = (
        {"pbrMetallicRoughness": {"baseColorTexture": texture}}
        if slot == "baseColorTexture"
        else {slot: texture}
    )
    return glb(
        document_extra={"textures": [{"source": 0}], "materials": [material]},
        image=image((30, 20)),
    )


def stored(tmp_path, data, notes):
    exported, blobs = tmp_path / "import", tmp_path / "blobs"
    blobs.mkdir(parents=True)
    write_display(exported, data=data)
    display = store_display(exported, blobs, notes)
    return (blobs / f"{display.glb.sha256}.glb").read_bytes()


def ktx2_images(data):
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    binary = data[28 + length :]
    for picture in document["images"]:
        view = document["bufferViews"][picture["bufferView"]]
        yield document, binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]


@pytest.mark.skipif(not INSTALLED, reason="Run scripts/fetch_ktx.py for KTX-Software 4.4.2")
@pytest.mark.parametrize(
    "slot, transfer", [("baseColorTexture", 2), ("normalTexture", 1)], ids=["srgb", "linear"]
)
def test_display_textures_are_stored_as_ktx2_in_powers_of_two(tmp_path, slot, transfer):
    notes = []
    data = stored(tmp_path, textured(slot), notes)
    assert notes == [] and check_glb(data)
    ((document, picture),) = ktx2_images(data)
    assert document["images"][0]["mimeType"] == "image/ktx2"
    assert document["textures"][0] == {"extensions": {"KHR_texture_basisu": {"source": 0}}}
    assert "KHR_texture_basisu" in document["extensionsRequired"]
    assert picture.startswith(ktx.KTX2) and ktx.whole_ktx2(picture)
    # 30 x 20 becomes 32 x 16, so every mip level splits into whole 4 x 4 blocks.
    assert struct.unpack_from("<II", picture, 20) == (32, 16)
    assert struct.unpack_from("<I", picture, 40)[0] == 6  # Mip levels down to 1 x 1.
    # Colour is sRGB (KHR_DF_TRANSFER_SRGB, 2); a normal map is linear (1).
    descriptor = struct.unpack_from("<I", picture, 48)[0]
    assert picture[descriptor + 14] == transfer
    # Cut short, it is refused like a truncated PNG.
    half = picture[: len(picture) // 2]
    assert not ktx.whole_ktx2(half)
    with pytest.raises(ValueError, match="cut short"):
        check_glb(glb(image=half))


def test_without_the_encoder_display_textures_stay_as_they_are(tmp_path, monkeypatch):
    original = textured("baseColorTexture")
    monkeypatch.setattr(ktx, "status", lambda: (None, "KTX-Software 4.4.2 is not installed"))
    notes = []
    assert stored(tmp_path / "missing", original, notes) == original
    assert notes == ["Display textures stay JPEG and PNG: KTX-Software 4.4.2 is not installed"]

    def broken(data, executable, workers=None):
        raise ValueError("ktx could not encode an image")

    monkeypatch.setattr(ktx, "status", lambda: ("ktx", "KTX-Software 4.4.2"))
    monkeypatch.setattr(ktx, "encode_glb", broken)
    notes = []
    assert stored(tmp_path / "broken", original, notes) == original
    assert notes == ["Display textures stay JPEG and PNG: ktx could not encode an image"]


def test_a_changed_encoder_file_is_refused(tmp_path, monkeypatch):
    root = tmp_path / ktx.FOLDER
    for relative in ktx.FILES:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b"not the pinned file")
    monkeypatch.setenv("WORKSHOP_KTX", str(tmp_path))
    executable, reason = ktx.status()
    assert executable is None and "does not match KTX-Software 4.4.2" in reason
    monkeypatch.setenv("WORKSHOP_KTX", str(tmp_path / "empty"))
    assert "run scripts/fetch_ktx.py" in ktx.status()[1]
