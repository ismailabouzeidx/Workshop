"""Project navigation backed by the existing local recent-project registry."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from .icons import icon


class ProjectSidebar(QFrame):
    delete_requested = Signal(str)
    renamed = Signal(str, str)
    new_requested = Signal()
    open_requested = Signal()
    project_requested = Signal(str)
    spawn_requested = Signal(str)

    def __init__(self, recent, *, current=None, spawn_action=None, parent=None):
        super().__init__(parent)
        self.recent, self.current = recent, current
        self.spawn_action = spawn_action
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
        self.new_button = QPushButton(icon("add"), "New chat")
        self.new_button.setObjectName("sidebarAction")
        self.new_button.clicked.connect(self.new_requested)
        layout.addWidget(self.new_button)
        self.open_button = QPushButton(icon("folder"), "Open project")
        self.open_button.setObjectName("sidebarAction")
        self.open_button.clicked.connect(self.open_requested)
        layout.addWidget(self.open_button)
        self.menagerie_button = QPushButton(icon("robot"), "Menagerie robots")
        self.menagerie_button.setObjectName("sidebarAction")
        self.menagerie_button.clicked.connect(self._browse_robots)
        layout.addWidget(self.menagerie_button)
        layout.addSpacing(18)
        label = QLabel("Chats")
        label.setObjectName("sidebarSection")
        layout.addWidget(label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a chat…")
        self.search.setAccessibleName("Find a chat in sidebar")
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
        self.projects.setSpacing(2)
        self.projects.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.projects.customContextMenuRequested.connect(self._chat_menu)
        self.projects.itemClicked.connect(self._open)
        self.projects.itemActivated.connect(self._open)
        layout.addWidget(self.projects, 1)
        self.empty = QLabel()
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

    def _browse_robots(self):
        from .menagerie import MenagerieDialog

        dialog = MenagerieDialog(self.window(), spawn_action=self.spawn_action)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.accepted.connect(lambda: self.spawn_requested.emit(dialog.selected_asset))
        dialog.open()

    def refresh(self):
        query = self.search.text().casefold()
        self.projects.clear()
        for entry in self.recent.entries():
            if query not in f"{entry.name} {entry.file}".casefold():
                continue
            path = Path(entry.file)
            item = QListWidgetItem(icon("chat"), entry.name, self.projects)
            item.setSizeHint(QSize(0, max(36, self.projects.fontMetrics().height() + 16)))
            item.setData(Qt.ItemDataRole.UserRole, entry.file)
            item.setToolTip(f"{entry.name}\n{path.parent}\nRight-click to rename or delete.")
            if self.current and path == self.current.file:
                self.projects.setCurrentItem(item)
        self.empty.setVisible(self.projects.count() == 0)
        self.empty.setText("No matching chats." if query else "Your chats will appear here.")

    def _chat_menu(self, point):
        item = self.projects.itemAt(point)
        if item is None:
            return
        file = item.data(Qt.ItemDataRole.UserRole)
        name = item.text()
        menu = QMenu(self)
        menu.addAction("Rename chat…", lambda: self._rename(file, name))
        menu.addAction("Delete chat…", lambda: self._confirm_delete(file, name))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.projects.viewport().mapToGlobal(point))

    def _rename(self, file, name):
        title, accepted = QInputDialog.getText(self, "Rename chat", "Chat name", text=name)
        if accepted and title.strip():
            self.recent.rename(file, title.strip())
            self.refresh()
            self.renamed.emit(file, title.strip())

    def _confirm_delete(self, file, name):
        answer = QMessageBox.question(
            self,
            "Delete chat?",
            f"Delete the conversation “{name}”? The scene and project files are kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_requested.emit(file)

    def _open(self, item):
        file = item.data(Qt.ItemDataRole.UserRole)
        if self.current is None or Path(file) != self.current.file:
            self.project_requested.emit(file)
