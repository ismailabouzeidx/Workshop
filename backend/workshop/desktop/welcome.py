"""Native project hub and project creation dialog."""

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..projects import Project, create_project
from .icons import icon
from .recent import RecentProjects


class NewProjectDialog(QDialog):
    def __init__(self, location: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Project — Workshop")
        self.resize(550, 360)
        self.project: Project | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        title = QLabel("Create a project")
        title.setObjectName("dialogHeading")
        layout.addWidget(title)
        form = QFormLayout()
        form.setVerticalSpacing(14)
        self.name = QLineEdit("Untitled")
        self.name.setAccessibleName("Project name")
        self.name.selectAll()
        self.location = QLineEdit(str(location))
        self.location.setAccessibleName("Project location")
        location_row = QHBoxLayout()
        location_row.addWidget(self.location)
        browse = QPushButton(icon("folder"), "Browse…")
        browse.clicked.connect(self._browse)
        location_row.addWidget(browse)
        self.template = QComboBox()
        self.template.setAccessibleName("Starting scene")
        self.template.addItem("Physics playground", "playground")
        self.template.addItem("Empty scene", "empty")
        self.template.addItem("Go2 agent workflow", "go2_check")
        self.template.setCurrentIndex(2)
        form.addRow("Name", self.name)
        form.addRow("Location", location_row)
        form.addRow("Starting scene", self.template)
        layout.addLayout(form)
        self.destination = QLabel()
        self.destination.setObjectName("muted")
        self.destination.setWordWrap(True)
        self.destination.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.destination)
        self.error = QLabel()
        self.error.setObjectName("errorMessage")
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        layout.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setIcon(QIcon())
        self.create_button = buttons.addButton(
            "Create Project", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.create_button.setObjectName("primaryButton")
        self.create_button.setDefault(True)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self._create)
        layout.addWidget(buttons)
        self.name.textChanged.connect(self._destination)
        self.location.textChanged.connect(self._destination)
        self._destination()

    def _destination(self):
        self.error.hide()
        self.destination.setText(
            str(Path(self.location.text()).expanduser() / self.name.text().strip())
        )
        self.create_button.setEnabled(
            bool(self.name.text().strip() and self.location.text().strip())
        )

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Project location", self.location.text())
        if folder:
            self.location.setText(folder)

    def _create(self):
        try:
            self.project = create_project(
                Path(self.location.text()), self.name.text(), self.template.currentData()
            )
        except (OSError, ValueError) as exception:
            self.error.setText(
                "That folder already exists. Choose another name or location."
                if isinstance(exception, FileExistsError)
                else str(exception)
            )
            self.error.show()
            return
        self.accept()


class WelcomeWindow(QWidget):
    new_requested = Signal()
    open_requested = Signal()
    project_requested = Signal(str)

    def __init__(self, recent: RecentProjects):
        super().__init__()
        self.recent = recent
        self.setWindowTitle("Workshop — Projects")
        self.setWindowIcon(icon("viewport", "#b8c9df"))
        self.resize(1120, 720)
        self.setMinimumSize(840, 520)
        self.setObjectName("welcome")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("hubSidebar")
        sidebar.setFixedWidth(206)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(22, 36, 22, 24)
        side.setSpacing(32)
        brand = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(icon("viewport", "#c4d3e6").pixmap(28, 28))
        brand.addWidget(mark)
        title = QLabel("Workshop")
        title.setObjectName("hubBrand")
        brand.addWidget(title)
        brand.addStretch()
        side.addLayout(brand)
        navigation = QFrame()
        navigation.setObjectName("hubNavigation")
        nav = QHBoxLayout(navigation)
        nav.setContentsMargins(12, 12, 12, 12)
        folder = QLabel()
        folder.setPixmap(icon("folder", "#9bc1f2").pixmap(17, 17))
        nav.addWidget(folder)
        nav.addWidget(QLabel("Projects"))
        nav.addStretch()
        side.addWidget(navigation)
        side.addStretch()
        local = QLabel("Local workspace")
        local.setObjectName("muted")
        side.addWidget(local)
        layout.addWidget(sidebar)

        content = QWidget()
        main = QVBoxLayout(content)
        main.setContentsMargins(36, 36, 36, 24)
        main.setSpacing(24)
        heading = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(8)
        projects = QLabel("Projects")
        projects.setObjectName("hubHeading")
        titles.addWidget(projects)
        description = QLabel("Your simulation workspaces.")
        description.setObjectName("muted")
        titles.addWidget(description)
        heading.addLayout(titles)
        heading.addStretch()
        self.open_button = QPushButton(icon("folder"), "Open Project…")
        self.open_button.setObjectName("hubButton")
        self.open_button.clicked.connect(self.open_requested)
        self.new_button = QPushButton(icon("add", "#f7fbff"), "New Project")
        self.new_button.setObjectName("primaryButton")
        self.new_button.clicked.connect(self.new_requested)
        for button in (self.open_button, self.new_button):
            button.setIconSize(QSize(16, 16))
            heading.addWidget(button)
        self.shortcuts = []
        for shortcut, callback in (
            ("Ctrl+N", self.new_requested.emit),
            ("Ctrl+O", self.open_requested.emit),
            ("Ctrl+Q", self.close),
        ):
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(callback)
            self.addAction(action)
            self.shortcuts.append(action)
        main.addLayout(heading)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search projects")
        self.search.setAccessibleName("Search recent projects")
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self.refresh)
        main.addWidget(self.search)
        self.pages = QStackedWidget()
        self.projects = QTreeWidget()
        self.projects.setObjectName("projectList")
        self.projects.setAccessibleName("Recent projects")
        self.projects.setHeaderLabels(["Project", "Location", "Last opened"])
        self.projects.setRootIsDecorated(False)
        self.projects.setUniformRowHeights(True)
        self.projects.setColumnWidth(0, 230)
        self.projects.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.projects.header().setStretchLastSection(False)
        self.projects.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.projects.itemActivated.connect(
            lambda item, column: self.project_requested.emit(item.data(0, Qt.ItemDataRole.UserRole))
        )
        self.projects.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.projects.customContextMenuRequested.connect(self._recent_menu)
        self.pages.addWidget(self.projects)
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.addStretch()
        empty_icon = QLabel()
        empty_icon.setPixmap(icon("folder", "#63778f").pixmap(56, 56))
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(empty_icon)
        self.empty_title = QLabel()
        self.empty_title.setObjectName("emptyHeading")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_title)
        self.empty_hint = QLabel()
        self.empty_hint.setObjectName("muted")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        empty_layout.addWidget(self.empty_hint)
        empty_layout.addStretch()
        self.pages.addWidget(empty)
        main.addWidget(self.pages, 1)
        self.footer = QLabel(
            "Double-click a project to open it. Projects are stored on this computer."
        )
        self.footer.setObjectName("muted")
        self.footer.setWordWrap(True)
        main.addWidget(self.footer)
        layout.addWidget(content, 1)
        self.refresh()

    def refresh(self):
        entries = self.recent.entries()
        self.search.setVisible(bool(entries))
        query = self.search.text().casefold()
        self.projects.clear()
        today = datetime.now().astimezone().date()
        for entry in entries:
            if query not in f"{entry.name} {entry.file}".casefold():
                continue
            path = Path(entry.file)
            try:
                date = datetime.fromisoformat(entry.opened_at).astimezone().date()
                opened = "Today" if date == today else date.strftime("%d %b %Y")
            except ValueError:
                opened = "—"
            item = QTreeWidgetItem([entry.name, str(path.parent), opened])
            if path.parent.is_relative_to(Path.home()):
                item.setText(1, "~/" + str(path.parent.relative_to(Path.home())))
            item.setIcon(0, icon("folder"))
            item.setData(0, Qt.ItemDataRole.UserRole, entry.file)
            item.setToolTip(0, entry.file)
            item.setToolTip(1, str(path.parent))
            if not path.is_file():
                item.setText(2, "Missing")
                for column in range(3):
                    item.setForeground(column, QColor("#748294"))
            self.projects.addTopLevelItem(item)
        found = self.projects.topLevelItemCount() > 0
        self.pages.setCurrentIndex(0 if found else 1)
        self.empty_title.setText("No matching projects" if entries else "No recent projects")
        self.empty_hint.setText(
            "Try a different name or folder."
            if entries
            else "Create a project or open an existing .workshop file."
        )

    def default_location(self) -> Path:
        documents = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        return self.recent.location(str(Path(documents or Path.home()) / "Workshop"))

    def set_closing(self, closing: bool):
        for widget in (self.new_button, self.open_button, self.projects):
            widget.setEnabled(not closing)
        for action in self.shortcuts[:2]:
            action.setEnabled(not closing)
        self.footer.setText(
            "Closing the previous simulation…"
            if closing
            else "Double-click a project to open it. Projects are stored on this computer."
        )

    def _recent_menu(self, point):
        item = self.projects.itemAt(point)
        if item is None:
            return
        menu = QMenu(self)
        remove = menu.addAction("Remove from Recent")
        if menu.exec(self.projects.viewport().mapToGlobal(point)) is remove:
            self.recent.remove(item.data(0, Qt.ItemDataRole.UserRole))
            self.refresh()
