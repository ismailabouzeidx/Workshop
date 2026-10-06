"""Outliner, read-only properties, and simulation time display."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..scene import EntityDefinition, EntityState
from .icons import icon
from .robot_controls import RobotControls


class Outliner(QTreeWidget):
    selected = Signal(str)

    def __init__(self, entities: tuple[EntityDefinition, ...]):
        super().__init__()
        self.setHeaderHidden(True)
        self.setIndentation(16)
        self.setUniformRowHeights(True)
        self.setAccessibleName("Scene outliner")
        self._items: dict[str, QTreeWidgetItem] = {}
        self.set_entities(entities)
        self.currentItemChanged.connect(self._selected)

    def set_entities(self, entities: tuple[EntityDefinition, ...]) -> None:
        self.blockSignals(True)
        self.clear()
        self._items.clear()
        collection = QTreeWidgetItem(self, ["Scene"])
        collection.setIcon(0, icon("scene"))
        for entity in entities:
            item = QTreeWidgetItem(collection, [entity.name])
            item.setData(0, Qt.ItemDataRole.UserRole, entity.id)
            item.setIcon(0, icon("cube" if entity.shape == "box" else entity.shape))
            self._items[entity.id] = item
        self.expandAll()
        self.blockSignals(False)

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
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(5)
        self.name = QLabel()
        self.name.setObjectName("objectName")
        layout.addWidget(self.name)
        self.kind = QLabel()
        self.kind.setObjectName("muted")
        layout.addWidget(self.kind)
        self.robot_info = QLabel()
        self.robot_info.setObjectName("muted")
        self.robot_info.setWordWrap(True)
        layout.addWidget(self.robot_info)
        self.control = RobotControls()
        layout.addWidget(self.control)
        self.fields: dict[str, QLabel] = {}

        def group(title, rows):
            box = QGroupBox(title)
            form = QVBoxLayout(box)
            form.setContentsMargins(0, 8, 0, 8)
            form.setSpacing(6)
            for label, keys, axes in rows:
                caption = QLabel(label)
                caption.setObjectName("muted")
                form.addWidget(caption)
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(5)
                for key, axis in zip(keys, axes, strict=True):
                    cell = QWidget()
                    cell.setObjectName("valueCell")
                    cell_layout = QHBoxLayout(cell)
                    cell_layout.setContentsMargins(0, 0, 0, 0)
                    cell_layout.setSpacing(3)
                    axis_label = QLabel(axis)
                    axis_label.setObjectName("axis")
                    cell_layout.addWidget(axis_label)
                    field = QLabel("0.000")
                    field.setObjectName("value")
                    field.setAlignment(Qt.AlignmentFlag.AlignRight)
                    field.setMinimumWidth(35)
                    self.fields[key] = field
                    cell_layout.addWidget(field, 1)
                    row_layout.addWidget(cell, 1)
                form.addWidget(row)
            layout.addWidget(box)
            return box

        group(
            "Transform",
            [
                ("Position · m", ["x", "y", "z"], ["X", "Y", "Z"]),
                ("Rotation · quaternion", ["qw", "qx", "qy", "qz"], ["W", "X", "Y", "Z"]),
            ],
        )
        self.geometry_group = group(
            "Geometry", [("Dimensions · m", ["sx", "sy", "sz"], ["X", "Y", "Z"])]
        )
        group(
            "Rigid Body",
            [
                ("Mass", ["mass"], ["kg"]),
                ("Velocity · m/s", ["vx", "vy", "vz"], ["X", "Y", "Z"]),
            ],
        )
        self.joints = QTreeWidget()
        self.joints.setHeaderLabels(["Joint · rad", "Actual", "Target", "rad/s"])
        self.joints.setRootIsDecorated(False)
        self.joints.setMinimumHeight(260)
        self.joints.setColumnWidth(0, 128)
        self.joints.setColumnWidth(1, 64)
        self.joints.setColumnWidth(2, 64)
        layout.addWidget(self.joints)
        units = QLabel("Live values · read only")
        units.setObjectName("muted")
        units.setWordWrap(True)
        layout.addWidget(units)
        layout.addStretch()

    def update_entity(self, entity: EntityDefinition, state: EntityState) -> None:
        self.name.setText(entity.name)
        self.kind.setText(
            f"{entity.shape.capitalize()}  ·  {'Dynamic' if entity.mass else 'Static'}"
        )
        robot = entity.shape == "robot"
        self.geometry_group.setVisible(not robot)
        self.robot_info.setVisible(robot)
        self.joints.setVisible(robot)
        if robot:
            self.robot_info.setText(
                f"Menagerie · {len(state.joints)} joints · {len(state.bodies)} links\n"
                f"{entity.asset_id} · mjlab position PD"
            )
            if self.joints.topLevelItemCount() != len(state.joints):
                self.joints.clear()
                for joint in state.joints:
                    QTreeWidgetItem(self.joints, [joint.name, "", "", ""])
            targets = {joint.name: joint.position for joint in state.targets}
            for index, joint in enumerate(state.joints):
                item = self.joints.topLevelItem(index)
                item.setText(1, f"{joint.position:.3f}")
                item.setText(2, f"{targets[joint.name]:.3f}" if joint.name in targets else "—")
                item.setText(3, f"{joint.velocity:.3f}")
        dimensions = (entity.size[0] * 2,) * 3 if entity.shape == "sphere" else entity.size
        values = {
            **dict(zip(("x", "y", "z"), state.position, strict=True)),
            **dict(zip(("qw", "qx", "qy", "qz"), state.quaternion, strict=True)),
            **dict(zip(("sx", "sy", "sz"), dimensions, strict=True)),
            **dict(zip(("vx", "vy", "vz"), state.velocity, strict=True)),
            "mass": entity.mass,
        }
        for key, value in values.items():
            self.fields[key].setText(f"{value:.3f}")


class TimeRuler(QWidget):
    """Read-only simulation clock. No scrubbing until state replay exists."""

    def __init__(self):
        super().__init__()
        self.time = 0.0
        self.setMinimumHeight(58)
        self.setToolTip("Simulation time in seconds. Playback history is not recorded yet.")

    def set_time(self, seconds: float) -> None:
        self.time = seconds
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#171c23"))
        painter.setPen(QPen(QColor("#29313b"), 1))
        start = math.floor(self.time / 10) * 10
        width = max(self.width() - 32, 1)
        for index in range(21):
            x = 16 + index / 20 * width
            painter.drawLine(int(x), 28, int(x), 34 if index % 2 else self.height())
            if index % 2 == 0:
                painter.setPen(QColor("#8594a7"))
                painter.drawText(
                    QRectF(x - 20, 1, 40, 20),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{start + index / 2:g}",
                )
                painter.setPen(QColor("#29313b"))
        x = 16 + (self.time - start) / 10 * width
        painter.setPen(QPen(QColor("#6aa7ee"), 1))
        painter.drawLine(int(x), 28, int(x), self.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#6aa7ee"))
        painter.drawPolygon(QPolygonF([QPointF(x - 4, 24), QPointF(x + 4, 24), QPointF(x, 30)]))
        painter.end()
