"""Native joint-control client of the same action boundary used by scripts."""

from pydantic import ValidationError
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..actions import CancelAction, JointTarget, MoveJoints
from ..robots import robot_asset


class RobotControls(QGroupBox):
    requested = Signal(object)

    def __init__(self):
        super().__init__("Joint Control")
        self._key = None
        self._state = None
        self._snapshot = None
        self._definition = None
        self._error = None
        self._action_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        form = QFormLayout()
        self.joint = QComboBox()
        self.joint.setAccessibleName("Control joint")
        self.target = self._spin("Joint target", -4, 4, 0, " rad")
        self.duration = self._spin("Minimum movement duration", 0.1, 10, 1, " s")
        self.timeout = self._spin("Movement timeout", 0.5, 30, 5, " s")
        form.addRow("Joint", self.joint)
        form.addRow("Target", self.target)
        form.addRow("Minimum time", self.duration)
        form.addRow("Timeout", self.timeout)
        layout.addLayout(form)
        self.actual = QLabel()
        self.actual.setObjectName("muted")
        self.actual.setWordWrap(True)
        layout.addWidget(self.actual)
        row = QHBoxLayout()
        self.apply = QPushButton("Apply")
        self.apply.setAccessibleName("Apply joint movement")
        self.cancel = QPushButton("Cancel")
        self.cancel.setAccessibleName("Cancel joint movement")
        row.addWidget(self.apply)
        row.addWidget(self.cancel)
        layout.addLayout(row)
        self.status = QLabel("Play or Step advances movement.")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.joint.currentIndexChanged.connect(self._joint_changed)
        self.apply.clicked.connect(self._apply)
        self.cancel.clicked.connect(self._cancel)
        self.hide()

    def _spin(self, name, lower, upper, value, suffix):
        spin = QDoubleSpinBox()
        spin.setAccessibleName(name)
        spin.setRange(lower, upper)
        spin.setDecimals(3)
        spin.setSingleStep(0.02 if suffix == " rad" else 0.1)
        spin.setSuffix(suffix)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        return spin

    def update_state(self, definition, state, snapshot):
        self._definition, self._state, self._snapshot = definition, state, snapshot
        supported = definition.shape == "robot" and definition.controller in (
            "home_hold",
            "source_position",
        )
        self.setVisible(supported)
        if not supported:
            return
        self._update_measurement()
        key = (definition.id, snapshot.episode)
        if key != self._key:
            self._key, self._error = key, None
            with QSignalBlocker(self.joint):
                self.joint.clear()
                for joint in robot_asset(definition.asset_id).joint_limits:
                    self.joint.addItem(joint.name, joint)
            self._joint_changed()
        action = snapshot.action
        action_id = action.id if action else None
        if action_id != self._action_id:
            self._action_id, self._error = action_id, None
        if self._error:
            self.status.setText(self._error)
            self.status.setStyleSheet("color: #e49a8a")
        elif (
            action
            and action.request.entity_id == definition.id
            and action.request.episode == snapshot.episode
        ):
            self.status.setText(
                action.status.capitalize() + (f" · {action.message}" if action.message else "")
            )
            self.status.setStyleSheet("color: #e49a8a" if action.status == "failed" else "")
        else:
            self.status.setText(
                "Apply a target, then use Play or Step. Times follow simulation time."
            )
            self.status.setStyleSheet("")

    def set_available(self, available, active):
        for widget in (self.joint, self.target, self.duration, self.timeout, self.apply):
            widget.setEnabled(available and not active)
        action = self._snapshot.action if self._snapshot else None
        self.cancel.setEnabled(
            available and active and action.request.entity_id == self._definition.id
        )

    def _joint_changed(self):
        joint = self.joint.currentData()
        if joint is None or self._state is None:
            return
        self.target.setRange(joint.lower, joint.upper)
        reference = next(
            (target.position for target in self._state.targets if target.name == joint.name),
            next(
                target.position
                for target in self._definition.initial_joints
                if target.name == joint.name
            ),
        )
        self.target.setValue(reference)
        self._update_measurement()

    def _update_measurement(self):
        if self._state is None:
            return
        joint = next(
            (joint for joint in self._state.joints if joint.name == self.joint.currentText()), None
        )
        if joint:
            self.actual.setText(f"Actual {joint.position:.3f} rad · {joint.velocity:.3f} rad/s")

    def _apply(self):
        self._error = None
        try:
            request = MoveJoints(
                entity_id=self._definition.id,
                scene_id=self._snapshot.scene.id,
                scene_version=self._snapshot.scene.version,
                episode=self._snapshot.episode,
                targets=(JointTarget(name=self.joint.currentText(), position=self.target.value()),),
                minimum_duration=self.duration.value(),
                timeout=self.timeout.value(),
            )
        except ValueError as error:
            message = error.errors()[0]["msg"] if isinstance(error, ValidationError) else str(error)
            self.activity(message, True)
            return
        self.requested.emit(request)

    def _cancel(self):
        if self._snapshot.action and self._snapshot.action.active:
            self.requested.emit(CancelAction(action_id=self._snapshot.action.id))

    def activity(self, message, error):
        if error and self.isVisible():
            self._error = message
            self.status.setText(message)
            self.status.setStyleSheet("color: #e49a8a")
