"""Outliner, read-only properties, and simulation time display."""

import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..scene import Entity
from .icons import icon


class Outliner(QTreeWidget):
    selected = Signal(str)

    def __init__(self, entities: tuple[Entity, ...]):
        super().__init__()
        self.setHeaderHidden(True)
        self.setIndentation(16)
        self.setUniformRowHeights(True)
        self.setAccessibleName("Scene outliner")
        self._items: dict[str, QTreeWidgetItem] = {}
        collection = QTreeWidgetItem(self, ["Scene Collection"])
        collection.setIcon(0, icon("scene"))
        scene = QTreeWidgetItem(collection, ["Drop Test"])
        scene.setIcon(0, icon("scene"))
        for entity in entities:
            item = QTreeWidgetItem(scene, [entity.name])
            item.setData(0, Qt.ItemDataRole.UserRole, entity.id)
            item.setIcon(0, icon("cube" if entity.shape == "box" else entity.shape, "#c8a36e"))
            self._items[entity.id] = item
        self.expandAll()
        self.currentItemChanged.connect(self._selected)

    def _selected(self, item: QTreeWidgetItem | None, previous) -> None:
        if item is not None:
            entity_id = item.data(0, Qt.ItemDataRole.UserRole)
            if entity_id:
                self.selected.emit(entity_id)

    def select_entity(self, entity_id: str) -> None:
        if entity_id in self._items:
            self.setCurrentItem(self._items[entity_id])


class Properties(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setAccessibleName("Object properties")
        content = QWidget()
        self.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        self.name = QLabel()
        layout.addWidget(self.name)
        self.kind = QLabel()
        self.kind.setObjectName("muted")
        layout.addWidget(self.kind)
        self.fields: dict[str, QLabel] = {}

        def group(title, rows):
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setContentsMargins(8, 10, 8, 8)
            form.setSpacing(6)
            for label, keys in rows:
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(3)
                for key in keys:
                    field = QLabel("0.000")
                    field.setObjectName("field")
                    field.setAlignment(Qt.AlignmentFlag.AlignRight)
                    field.setMinimumWidth(40)
                    self.fields[key] = field
                    row_layout.addWidget(field)
                form.addRow(label, row)
            layout.addWidget(box)

        group(
            "Transform",
            [
                ("Location X", ["x"]),
                ("Y", ["y"]),
                ("Z", ["z"]),
                ("Rotation W", ["qw"]),
                ("X", ["qx"]),
                ("Y", ["qy"]),
                ("Z", ["qz"]),
            ],
        )
        group("Geometry", [("Size X / Y / Z", ["sx", "sy", "sz"])])
        group(
            "Rigid Body",
            [
                ("Mass (kg)", ["mass"]),
                ("Velocity X", ["vx"]),
                ("Y", ["vy"]),
                ("Z", ["vz"]),
            ],
        )
        units = QLabel(
            "Location: m   ·   Velocity: m/s\nRotation: quaternion (WXYZ)\nSphere size: radius"
        )
        units.setObjectName("muted")
        units.setWordWrap(True)
        layout.addWidget(units)
        layout.addStretch()

    def update_entity(self, entity: Entity) -> None:
        self.name.setText(entity.name)
        self.kind.setText(
            f"{entity.shape.capitalize()}  ·  {'Dynamic' if entity.mass else 'Static'}"
        )
        values = {
            **dict(zip(("x", "y", "z"), entity.position, strict=True)),
            **dict(zip(("qw", "qx", "qy", "qz"), entity.quaternion, strict=True)),
            **dict(zip(("sx", "sy", "sz"), entity.size, strict=True)),
            **dict(zip(("vx", "vy", "vz"), entity.velocity, strict=True)),
            "mass": entity.mass,
        }
        for key, value in values.items():
            self.fields[key].setText(f"{value:.3f}")


class TimeRuler(QWidget):
    """Read-only simulation clock. No scrubbing until state replay exists."""

    def __init__(self):
        super().__init__()
        self.time = 0.0
        self.setMinimumHeight(54)
        self.setToolTip("Simulation time in seconds. Playback history is not recorded yet.")

    def set_time(self, seconds: float) -> None:
        self.time = seconds
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#252525"))
        painter.setPen(QPen(QColor("#393939"), 1))
        start = math.floor(self.time / 10) * 10
        width = max(self.width() - 32, 1)
        for index in range(21):
            x = 16 + index / 20 * width
            painter.drawLine(int(x), 23, int(x), self.height())
            if index % 2 == 0:
                painter.setPen(QColor("#a3a3a3"))
                painter.drawText(
                    QRectF(x - 20, 1, 40, 20),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{start + index / 2:g}",
                )
                painter.setPen(QColor("#393939"))
        x = 16 + (self.time - start) / 10 * width
        painter.setPen(QPen(QColor("#6e9bd7"), 2))
        painter.drawLine(int(x), 21, int(x), self.height())
        painter.end()
