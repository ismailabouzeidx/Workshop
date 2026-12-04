"""Read-only native inspection of the harness's current tool contracts."""

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..actions import JointTarget, MoveJoints
from ..agents.tools import (
    ALL_TOOL_CONTRACTS,
    ASSET_CONTRACTS,
    DATASET_CONTRACTS,
    EXTENSION_CONTRACTS,
    TOOL_CONTRACTS,
    TRAINING_CONTRACTS,
)
from ..contracts import Command
from ..training.service import policy_device_for


class ToolInspector(QDialog):
    def __init__(self, parent=None, *, training=None, environments=None):
        super().__init__(parent)
        self.training = training
        self.environments = environments
        self.contracts = tuple(
            t
            for t in ALL_TOOL_CONTRACTS
            if (training is not None or t not in TRAINING_CONTRACTS)
            and (environments is not None or t not in ASSET_CONTRACTS)
        )
        self.setWindowTitle("Inspect tools — Workshop")
        self.resize(1000, 700)
        self.setMinimumSize(780, 540)
        self.setAccessibleName("Harness tool inspector")
        self._snapshot = None
        self._capabilities = None
        self._entity_id = None
        self._schema_key = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        title = QLabel("Harness tools")
        title.setObjectName("dialogHeading")
        layout.addWidget(title)
        subtitle = QLabel(
            "Robot tools and discovery utilities available to Workshop's agent clients."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.context = QLabel()
        self.context.setObjectName("muted")
        self.context.setWordWrap(True)
        layout.addWidget(self.context)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.tools = QTreeWidget()
        self.tools.setAccessibleName("Environment tool catalog")
        self.tools.setHeaderLabels(["Tool", "Availability"])
        self.tools.setRootIsDecorated(False)
        self.tools.setColumnWidth(0, 160)
        self._items = {}
        for tool in self.contracts:
            item = QTreeWidgetItem(self.tools, [tool.name, ""])
            item.setData(0, Qt.ItemDataRole.UserRole, tool.name)
            self._items[tool.name] = item
        self.tools.currentItemChanged.connect(self._select)
        split.addWidget(self.tools)
        detail = QWidget()
        body = QVBoxLayout(detail)
        body.setContentsMargins(12, 0, 0, 0)
        self.name = QLabel()
        self.name.setObjectName("objectName")
        body.addWidget(self.name)
        self.availability = QLabel()
        self.availability.setObjectName("muted")
        self.availability.setWordWrap(True)
        body.addWidget(self.availability)
        self.tabs = QTabWidget()
        self.overview = self._text("Tool overview")
        self.input = self._text("Tool input schema")
        self.result = self._text("Tool result schema")
        self.limits = QTreeWidget()
        self.limits.setAccessibleName("Source joint limits in radians")
        self.limits.setHeaderLabels(["Joint", "Lower (rad)", "Upper (rad)"])
        self.limits.setRootIsDecorated(False)
        self.limits.setColumnWidth(0, 180)
        self.tabs.addTab(self.overview, "Overview")
        self.tabs.addTab(self.input, "Input")
        self.tabs.addTab(self.result, "Result")
        self.tabs.addTab(self.limits, "Joint limits")
        body.addWidget(self.tabs, 1)
        split.addWidget(detail)
        split.setSizes([310, 640])
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        controls = QLabel(
            "Harness lifecycle: "
            + " / ".join(command.value for command in Command)
            + ". The runner uses play and pause to coordinate execution."
        )
        controls.setObjectName("muted")
        controls.setWordWrap(True)
        layout.addWidget(controls)
        discovery = QLabel(
            "Language tasks begin with discover_tools. The model then receives supported "
            "robot tools and simulate. Discover objects, world, robots, cameras, datasets, "
            "training or assets groups."
        )
        discovery.setObjectName("muted")
        discovery.setWordWrap(True)
        layout.addWidget(discovery)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        self.tools.setCurrentItem(self._items["observe"])

    @staticmethod
    def _text(name):
        widget = QTextEdit()
        widget.setReadOnly(True)
        widget.setAccessibleName(name)
        return widget

    def update_environment(self, snapshot, entity_id, capabilities):
        self._snapshot, self._entity_id, self._capabilities = snapshot, entity_id, capabilities
        supported = capabilities.tools if capabilities else ("observe",)
        entity = next(
            (e.name for e in snapshot.scene.entities if e.id == entity_id), "No robot selected"
        )
        self.context.setText(
            f"{entity} · {snapshot.backend} · "
            f"{len(supported)} / {len(TOOL_CONTRACTS)} robot tools · 2 harness utilities"
            f" · {len(EXTENSION_CONTRACTS)} world/sensor/setup tools"
            + (" · 4 training tools" if self.training is not None else "")
            + (" · 7 external asset tools" if self.environments is not None else "")
            + "\n"
            "Live availability follows the current environment. Inspection submits no commands."
        )
        for name, item in self._items.items():
            status, reason = self._availability(name)
            item.setText(1, status)
            item.setToolTip(1, reason)
        self._show_tool()

    def _availability(self, name):
        if name in {t.name for t in ASSET_CONTRACTS}:
            if name == "generate_environment":
                available, reason = self.environments.available()
                return ("Available" if available else "Setup required"), reason
            if name == "load_environment" and self._snapshot and self._snapshot.status != "paused":
                return "Pause scene", "Pause before loading a physically validated variant."
            return (
                "Available",
                "Managed external job; inspect actual variant validation before loading.",
            )

        if name in {t.name for t in TRAINING_CONTRACTS}:
            entity = next(
                (e for e in self._snapshot.scene.entities if e.id == self._entity_id), None
            )
            if (
                not entity
                or entity.asset_id not in ("unitree_go2", "unitree_go1")
                or self._snapshot.backend != "mjlab"
            ):
                return "Unsupported", "Go2/Go1 learning requires mjlab and a selected robot."
            if name == "start_training" and (
                not self._snapshot.ready
                or self._snapshot.status != "paused"
                or (self._snapshot.action and self._snapshot.action.active)
            ):
                return "Pause scene", "Prepare and pause the scene before starting a learning job."
            if name == "start_training" and any(j.active for j in self.training.jobs()):
                return "Busy", "A learning job already owns this project's training slot."
            if name == "start_training":
                device = policy_device_for(self._snapshot.device)
                if device == "mps":
                    return "Available", "PPO on the Apple GPU with CPU physics."
                if device == "cpu":
                    return "Available", "Short CPU training checks."
            return (
                "Available",
                "Headless training job action; independent of the viewport's physics clock.",
            )
        if name in {t.name for t in DATASET_CONTRACTS}:
            if name == "start_recording" and not (
                self._snapshot and self._snapshot.ready and self._snapshot.scene.cameras
            ):
                return "Needs camera", "Prepare a scene with a camera to record an episode."
            return "Available", "Project datasets share the editor's simulation clock."
        if name in {t.name for t in EXTENSION_CONTRACTS}:
            if name == "download_robot":
                return (
                    "Choose robot",
                    "Waits for a human selection before downloading; does not edit physics.",
                )
            if name in ("list_robots", "search_robots", "list_cameras", "list_training_tasks"):
                return "Available", "Read-only installed capability catalog."
            snapshot = self._snapshot
            if snapshot is None or not snapshot.ready:
                return "Not ready", "Prepare the world before using this tool."
            if name == "capture_camera" and not snapshot.device.startswith("cuda:"):
                return "Unsupported", "mjlab RGB-D sensors require the CUDA sensing pipeline."
            if snapshot.status != "paused" or (snapshot.action and snapshot.action.active):
                return "Pause scene", "Pause and finish the active movement before editing/capture."
            if name == "validate_training" and not any(
                e.id == self._entity_id and e.asset_id in ("unitree_go1", "unitree_go2")
                for e in snapshot.scene.entities
            ):
                return "Select robot", "Select an installed training robot."
            return "Available", "Validated tool through the existing world owner."
        if name == "discover_tools" and self._capabilities is None:
            return "Select robot", "Select a robot to discover its implemented capabilities."
        if name in ("observe", "discover_tools"):
            return "Available", "Read the latest published state, including readiness and errors."
        if self._capabilities is None or (
            name != "simulate" and name not in self._capabilities.tools
        ):
            return "Unsupported", "Select a robot whose backend advertises this tool."
        snapshot = self._snapshot
        if not snapshot.ready or snapshot.error:
            return (
                "Not ready",
                snapshot.error or "Prepare the environment before movement or cancellation.",
            )
        action = snapshot.action
        active = action is not None and action.active
        if name == "cancel_action":
            if active and action.request.entity_id == self._entity_id:
                return (
                    "Available",
                    f"Active action: {action.id}. The run must own the ID it cancels.",
                )
            return (
                "No action",
                "No active movement for this robot. An exact active action ID is required.",
            )
        if active:
            return "Busy", "Another movement occupies the environment's action channel."
        return (
            "Available",
            "Targets queue while paused; Play or Step advances their physical execution.",
        )

    def _select(self, item, previous):
        self._schema_key = None
        self._show_tool()

    def _show_tool(self):
        item = self.tools.currentItem()
        if item is None:
            return
        name = item.data(0, Qt.ItemDataRole.UserRole)
        tool = next(t for t in self.contracts if t.name == name)
        self.name.setText(f"{tool.name}  ·  {tool.title}")
        status, reason = self._availability(name)
        self.availability.setText(f"{status} · {reason}")
        # Preserve schema scroll/selection across physical state publications.
        key = (
            (
                name,
                self._entity_id,
                self._snapshot.scene.id,
                self._snapshot.scene.version,
                self._snapshot.episode,
                self._capabilities,
            )
            if self._snapshot
            else (name,)
        )
        if key == self._schema_key:
            return
        self._schema_key = key
        self.overview.setPlainText(tool.description + "\n\n" + "\n\n".join(tool.rules))
        self.input.setPlainText(json.dumps(tool.input_schema(), indent=2))
        self.result.setPlainText(json.dumps(tool.result_schema(), indent=2))
        self.limits.clear()
        if self._capabilities:
            for joint in self._capabilities.joints:
                QTreeWidgetItem(
                    self.limits, [joint.name, f"{joint.lower:.4f}", f"{joint.upper:.4f}"]
                )
        self.tabs.setTabEnabled(3, self._capabilities is not None)
        if name == "move_joints" and self._capabilities and self._capabilities.joints:
            state = next(e for e in self._snapshot.entities if e.id == self._entity_id)
            joint = self._capabilities.joints[0]
            target = next((j.position for j in state.targets if j.name == joint.name), 0)
            example = MoveJoints(
                entity_id=self._entity_id,
                scene_id=self._snapshot.scene.id,
                scene_version=self._snapshot.scene.version,
                episode=self._snapshot.episode,
                targets=(JointTarget(name=joint.name, position=target),),
            )
            self.input.setPlainText(
                "EXAMPLE · target captured on inspection, bound to this episode\n"
                + example.model_dump_json(indent=2)
                + "\n\nINPUT SCHEMA\n"
                + json.dumps(tool.input_schema(), indent=2)
            )
