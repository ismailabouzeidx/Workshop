"""Native browser for the pinned Menagerie and the user's installed robot library."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from .. import robot_library
from .icons import icon

SUPPORT = {
    "training": "Spawn and train",
    "spawn": "Spawn only",
    "unsupported": "Unsupported",
    "untested": "Untested",
}


class MenagerieDialog(QDialog):
    def __init__(self, parent=None, *, spawn_action=None):
        super().__init__(parent)
        self.setWindowTitle("Menagerie robots")
        self.resize(790, 520)
        self.spawn_action = spawn_action
        self.selected_asset = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-install")
        self.cancel_install = Event()
        self.install = None
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._check_install)
        self.finished.connect(self._shutdown)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        tools = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by robot, maker, or type…")
        self.search.setAccessibleName("Search Menagerie")
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        tools.addWidget(self.search, 1)
        self.scope = QComboBox()
        self.scope.setAccessibleName("Filter robots")
        for label, key in (
            ("Available", "available"),
            ("Training supported", "training"),
            ("Installed", "installed"),
            ("All robots", "all"),
        ):
            self.scope.addItem(label, key)
        tools.addWidget(self.scope)
        layout.addLayout(tools)

        self.robots = QTreeWidget()
        self.robots.setObjectName("menagerieList")
        self.robots.setAccessibleName("Menagerie robots")
        self.robots.setRootIsDecorated(False)
        self.robots.setUniformRowHeights(True)
        self.robots.setHeaderLabels(["Robot", "Maker", "Workshop support", "Installation"])
        header = self.robots.header()
        header.setStretchLastSection(False)
        for column in (0, 1):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for column in (2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.robots, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(self.fontMetrics().height() * 2)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.detail)
        footer = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("muted")
        footer.addWidget(self.count)
        footer.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        self.action = QPushButton()
        self.action.setObjectName("primaryButton")
        self.action.clicked.connect(self._act)
        footer.addWidget(self.action)
        layout.addLayout(footer)
        for button in (self.action, close):
            button.setAutoDefault(False)
        self.robots.currentItemChanged.connect(self._selection_changed)
        self.search.textChanged.connect(self._filter)
        self.scope.currentIndexChanged.connect(self._filter)
        if spawn_action is not None:
            spawn_action.changed.connect(self._selection_changed)
        self._load()
        self.search.setFocus()

    def _load(self, selected=None):
        with QSignalBlocker(self.robots):
            self.robots.clear()
            try:
                rows = robot_library.catalog_robots()
            except (ValueError, OSError) as error:
                self._filter()
                self.detail.setText(f"Could not read the robot library. {error}")
                return
            for row in sorted(rows, key=lambda r: r["name"].casefold()):
                installed = "Installed" if row["asset_id"] else "Not installed"
                item = QTreeWidgetItem(
                    [row["name"], row["maker"] or "", SUPPORT[row["support"]], installed]
                )
                item.setData(0, Qt.ItemDataRole.UserRole, row)
                item.setSizeHint(0, QSize(0, max(32, self.fontMetrics().height() + 14)))
                item.setForeground(1, QColor("#a1a1aa"))
                if not row["asset_id"]:
                    item.setForeground(3, QColor("#a1a1aa"))
                item.setToolTip(0, row["description_id"])
                self.robots.addTopLevelItem(item)
                if row["description_id"] == selected:
                    self.robots.setCurrentItem(item)
        self._filter()

    def _filter(self):
        words = self.search.text().casefold().split()
        scope = self.scope.currentData()
        first, shown = None, 0
        for i in range(self.robots.topLevelItemCount()):
            item = self.robots.topLevelItem(i)
            row = item.data(0, Qt.ItemDataRole.UserRole)
            includes = {
                "all": True,
                "installed": bool(row["asset_id"]),
                "training": row["support"] == "training",
                "available": bool(row["asset_id"]) or row["support"] in ("training", "spawn"),
            }
            terms = " ".join(
                (row["description_id"], row["name"], row["maker"] or "", *row["tags"])
            ).casefold()
            visible = includes[scope] and all(word in terms for word in words)
            item.setHidden(not visible)
            if visible:
                first = first or item
                shown += 1
        current = self.robots.currentItem()
        if current is None or current.isHidden():
            self.robots.setCurrentItem(first)
        self.count.setText(f"{shown} of {self.robots.topLevelItemCount()} robots")
        self._selection_changed()

    def _selection_changed(self):
        if self.install is not None:
            return
        item = self.robots.currentItem()
        if item is None or item.isHidden():
            self.action.hide()
            self.detail.setText("No matching robots.")
            return
        row = item.data(0, Qt.ItemDataRole.UserRole)
        self.action.show()
        if row["asset_id"]:
            can_spawn = self.spawn_action is not None and self.spawn_action.isEnabled()
            self.action.setVisible(self.spawn_action is not None)
            self.action.setText("Spawn robot")
            self.action.setEnabled(can_spawn)
            detail = "Open a project to spawn this robot." if self.spawn_action is None else ""
            if self.spawn_action is not None and not can_spawn:
                detail = "Spawning is available when the scene is paused and editable."
        elif row["support"] == "unsupported":
            self.action.hide()
            detail = row["support_reason"]
        else:
            self.action.setText("Install robot")
            self.action.setEnabled(True)
            detail = "The first install caches the full Menagerie snapshot."
            if row["support"] == "untested":
                detail += " Workshop will check this model during installation."
        self.detail.setText(" · ".join(filter(None, (row["license"], detail))))

    def _act(self):
        if self.install is not None:
            self.cancel_install.set()
            self.action.setEnabled(False)
            self.detail.setText("Cancelling installation…")
            return
        row = self.robots.currentItem().data(0, Qt.ItemDataRole.UserRole)
        if row["asset_id"]:
            if self.spawn_action is not None and self.spawn_action.isEnabled():
                self.selected_asset = row["asset_id"]
                self.accept()
            return
        self.cancel_install.clear()
        self.install = self.worker.submit(
            robot_library.download, row["description_id"], self.cancel_install
        )
        for widget in (self.search, self.scope, self.robots):
            widget.setEnabled(False)
        self.action.setText("Cancel installation")
        self.detail.setText(f"Installing {row['name']}…")
        self.timer.start()

    def _check_install(self):
        if not self.install.done():
            return
        self.timer.stop()
        future, self.install = self.install, None
        for widget in (self.search, self.scope, self.robots):
            widget.setEnabled(True)
        try:
            record = future.result()
        except Exception as error:
            self._selection_changed()
            self.detail.setText(str(error))
        else:
            self._load(record.description_id)

    def _shutdown(self):
        self.timer.stop()
        self.cancel_install.set()
        self.worker.shutdown(wait=False, cancel_futures=True)
