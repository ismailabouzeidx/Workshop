"""Small monochrome editor icons rendered by Qt, without a font or web runtime."""

from functools import lru_cache

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

PATHS = {
    "send": '<path d="M8 13V3m-4 4 4-4 4 4" stroke-width="1.8"/>',
    "stop": '<rect x="4" y="4" width="8" height="8" rx="1" fill="currentColor"/>',
    "chat": '<path d="M2 2h12v9H7l-4 3v-3H2Z"/>',
    "folder": '<path d="M2 4h5l2 2h5v8H2ZM2 4V2h5l2 2"/>',
    "search": '<circle cx="6.5" cy="6.5" r="4.5"/><path d="m10 10 4 4"/>',
    "save": '<path d="M2 2h10l2 2v10H2ZM5 2v4h6V2M5 14V9h6v5"/>',
    "robot": '<path d="M3 5h10v8H3ZM8 2v3M1 7v4m14-4v4M5 13v2m6-2v2"/>'
    '<circle cx="5.5" cy="8" r=".5"/><circle cx="10.5" cy="8" r=".5"/><path d="M6 11h4"/>',
    "add": '<path d="M8 2v12M2 8h12"/>',
    "remove": '<path d="M4 4h8v10H4ZM2 4h12M6 2h4m-4 5v4m4-4v4"/>',
    "viewport": '<path d="m8 1 6 3.5v7L8 15l-6-3.5v-7Zm0 0v7m6-3.5L8 8 2 4.5M8 8v7"/>',
    "cube": '<path d="m8 1 6 3.5v7L8 15l-6-3.5v-7Zm0 7 6-3.5M8 8 2 4.5M8 8v7"/>',
    "sphere": '<circle cx="8" cy="8" r="6"/><ellipse cx="8" cy="8" rx="3" ry="6"/>',
    "plane": '<path d="m1 8 7-4 7 4-7 4Z"/>',
    "scene": '<path d="M2 2h4v4H2Zm8 8h4v4h-4ZM4 6v6h6"/>',
    "play": '<path d="m5 3 7 5-7 5Z" fill="currentColor" stroke="none"/>',
    "pause": '<path d="M5 3v10m6-10v10" stroke-width="3"/>',
    "step": '<path d="m3 3 7 5-7 5Z" fill="currentColor" stroke="none"/><path d="M13 3v10"/>',
    "reset": '<path d="M3 6a5.5 5.5 0 1 1 0 5M3 2v4h4"/>',
    "focus": '<path d="M2 6V2h4m4 0h4v4m0 4v4h-4m-4 0H2v-4"/><circle cx="8" cy="8" r="2"/>',
    "grid": '<path d="M2 2h12v12H2ZM6 2v12m4-12v12M2 6h12M2 10h12"/>',
    "sun": '<circle cx="8" cy="8" r="3"/><path d="M8 1v2m0 10v2M1 8h2m10 0h2'
    'M3 3l1.4 1.4m7.2 7.2L13 13M3 13l1.4-1.4m7.2-7.2L13 3"/>',
    "photo": '<path d="M2 5h3l1.5-2h3L11 5h3v8H2Z"/><circle cx="8" cy="9" r="2.5"/>',
    "properties": '<path d="M3 1v14M8 1v14m5-14v14M1 5h4m1 5h4m1-5h4"/>',
    "dataset": '<ellipse cx="8" cy="3.5" rx="5.5" ry="2"/>'
    '<path d="M2.5 3.5v9c0 2.7 11 2.7 11 0v-9M2.5 8c0 2.7 11 2.7 11 0"/>',
    "console": '<path d="m2 4 4 4-4 4m6 0h6"/>',
}


@lru_cache(maxsize=32)
def icon(name: str, color: str = "#b8c2cf") -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" '
        f'viewBox="0 0 16 16" fill="none" stroke="{color}" color="{color}" '
        f'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">'
        f"{PATHS[name]}</svg>"
    )
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)
