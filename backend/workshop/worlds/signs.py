"""Readable lettering on a physical sign. The bitmap and face travel with the project."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..external.importer import surface_obj
from ..scene import MeshAppearance
from .surfaces import png

FONT = Path(__file__).resolve().parents[3] / "resources/fonts/InterVariable.ttf"


def lettering(store, spec):
    sign = spec.sign
    bottom = 0.18 * spec.height if sign.standing else 0
    # Inset from the board's edges to leave its physical frame visible.
    inset = 0.035 * min(spec.width, spec.height - bottom)
    width = spec.width - 2 * inset
    height = spec.height - bottom - 2 * inset
    y = -spec.thickness / 2 - 0.001
    z = bottom + inset
    corners = np.array(
        [
            [-width / 2, y, z],
            [width / 2, y, z],
            [width / 2, y, z + height],
            [-width / 2, y, z + height],
        ]
    )
    return printed_face(store, sign, corners, [0, -1, 0], width, height)


def fixture_mark(store, mark):
    w, h = mark.width, mark.height
    if mark.face == "top":
        corners = [[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]]
        normal = [0, 0, 1]
    else:
        corners = [[-w / 2, 0, -h / 2], [w / 2, 0, -h / 2], [w / 2, 0, h / 2], [-w / 2, 0, h / 2]]
        normal = [0, -1, 0]
    return printed_face(store, mark, np.array(corners) + mark.center, normal, w, h)


def printed_face(store, sign, corners, normal, width, height):
    scale = 1024 / max(width, height)
    w, h = max(16, round(width * scale)), max(16, round(height * scale))
    image = Image.new("RGB", (w, h), sign.paper)
    draw = ImageDraw.Draw(image)
    margin = max(2, round(0.085 * min(w, h)))

    def line(text, y, size):
        font = ImageFont.truetype(str(FONT), max(1, round(size)))
        fitted = min(1.0, (w - 2 * margin) / max(1.0, draw.textlength(text, font=font)))
        font = font.font_variant(size=max(1, int(font.size * fitted)))
        draw.text((w / 2, y), text, anchor="mm", fill=sign.ink, font=font)

    if sign.lines:
        line(sign.title, 0.26 * h, 0.36 * h)
        draw.line(
            (margin, 0.51 * h, w - margin, 0.51 * h), fill=sign.ink, width=max(1, round(h * 0.003))
        )
        step = 0.41 * h / len(sign.lines)
        for n, text in enumerate(sign.lines):
            line(text, 0.54 * h + (n + 0.5) * step, min(0.18 * h, 0.70 * step))
    else:
        line(sign.title, h / 2, 0.42 * h)

    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    data = surface_obj(corners[faces], np.tile(normal, (2, 3, 1)), uv[faces])
    return MeshAppearance(
        mesh=store.add(data, "model/obj"),
        triangles=2,
        texture=store.add(
            png(image),
            "image/png",
            width=w,
            height=h,
            source="Workshop sign text",
            license="Project-authored",
        ),
        color_space="srgb",
        roughness=0.9,
    )
