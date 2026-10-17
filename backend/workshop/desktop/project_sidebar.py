"""Project navigation backed by the existing local recent-project registry."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from .icons import icon


class ProjectSidebar(QFrame):
    new_requested = Signal()
    open_requested = Signal()
    project_requested = Signal(str)

    def __init__(self, recent, *, current=None, parent=None):
        super().__init__(parent)
        self.recent, self.current = recent, current
        self.setObjectName("projectSidebar")
        self.setFixedWidth(224)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 22, 16, 16)
        layout.setSpacing(10)
        brand = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(icon("viewport", "#e4e4e7").pixmap(22, 22))
        brand.addWidget(mark)
        title = QLabel("Workshop")
        title.setObjectName("sidebarBrand")
        brand.addWidget(title)
        brand.addStretch()
        layout.addLayout(brand)
        layout.addSpacing(24)
        self.new_button = QPushButton(icon("add"), "New project")
        self.new_button.setObjectName("sidebarAction")
        self.new_button.clicked.connect(self.new_requested)
        layout.addWidget(self.new_button)
        self.open_button = QPushButton(icon("folder"), "Open project")
        self.open_button.setObjectName("sidebarAction")
        self.open_button.clicked.connect(self.open_requested)
        layout.addWidget(self.open_button)
        layout.addSpacing(18)
        label = QLabel("Projects")
        label.setObjectName("sidebarSection")
        layout.addWidget(label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a project…")
        self.search.setAccessibleName("Find a project in sidebar")
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self.refresh)
        layout.addWidget(self.search)
        self.projects = QListWidget()
        self.projects.setObjectName("sidebarProjects")
        self.projects.setIconSize(QSize(16, 16))
        self.projects.setAccessibleName("Project conversations")
        self.projects.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.projects.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.projects.itemClicked.connect(self._open)
        self.projects.itemActivated.connect(self._open)
        layout.addWidget(self.projects, 1)
        self.empty = QLabel("Create your first project to start.")
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty)
        self.menu_button = QToolButton()
        self.menu_button.setText("Workspace")
        self.menu_button.setIcon(icon("properties"))
        self.menu_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu_button.hide()
        layout.addWidget(self.menu_button)
        self.footer = QLabel("Local workspace")
        self.footer.setObjectName("sidebarSection")
        layout.addWidget(self.footer)
        self.refresh()

    def refresh(self):
        query = self.search.text().casefold()
        self.projects.clear()
        for entry in self.recent.entries():
            if query not in f"{entry.name} {entry.file}".casefold():
                continue
            path = Path(entry.file)
            item = QListWidgetItem(icon("chat"), entry.name, self.projects)
            item.setData(Qt.ItemDataRole.UserRole, entry.file)
            item.setToolTip(str(path.parent) + ("\nFile missing" if not path.is_file() else ""))
            if not path.is_file():
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            if self.current and path == self.current.file:
                self.projects.setCurrentItem(item)
        self.empty.setVisible(self.projects.count() == 0)
        self.empty.setText("No matching projects." if query else "Create a project to start.")

    def _open(self, item):
        file = item.data(Qt.ItemDataRole.UserRole)
        if self.current is None or Path(file) != self.current.file:
            self.project_requested.emit(file)
