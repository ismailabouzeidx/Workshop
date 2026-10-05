"""Flat editor chrome, using ordinary Qt widgets and resizable docks."""

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

STYLESHEET = """
QMainWindow, QWidget { background: #303030; color: #d0d0d0; }
QMenuBar { background: #252525; padding: 2px; }
QMenuBar::item { padding: 4px 9px; }
QMenuBar::item:selected, QMenu::item:selected { background: #4772b3; }
QMenu { background: #282828; border: 1px solid #161616; padding: 4px; }
QMenu::item { padding: 5px 26px 5px 12px; }
QToolBar { background: #303030; border: 0; border-bottom: 1px solid #1c1c1c; spacing: 3px; }
QToolButton, QPushButton { border: 1px solid transparent; border-radius: 2px; padding: 4px; }
QToolButton:hover, QPushButton:hover { background: #454545; border-color: #525252; }
QToolButton:checked { background: #4772b3; border-color: #6d8fc2; }
QToolButton:disabled, QLabel:disabled { color: #777777; }
QToolButton#workspaceTab { background: #3e3e3e; padding: 5px 18px; border-radius: 0; }
QWidget#viewportHeader, QWidget#transportHeader { background: #303030; }
QLabel#headerLabel { padding: 4px 6px; }
QLabel#muted { color: #999999; }
QDockWidget::title { background: #303030; padding: 6px; border-bottom: 1px solid #1c1c1c; }
QMainWindow::separator { background: #202020; width: 5px; height: 5px; }
QMainWindow::separator:hover { background: #4772b3; }
QTreeWidget { background: #282828; border: 0; outline: 0; padding: 3px 0; }
QTreeWidget::item { height: 23px; }
QTreeWidget::item:selected { background: #4772b3; }
QTreeWidget::item:hover:!selected { background: #373737; }
QTreeWidget::branch { background: transparent; }
QGroupBox { border: 0; border-top: 1px solid #202020; margin-top: 20px; padding-top: 9px; }
QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 3px; }
QLabel#field { background: #252525; border: 1px solid #202020; border-radius: 2px;
  padding: 3px 6px; font-family: monospace; }
QScrollArea { border: 0; }
QTextEdit { background: #252525; border: 0; font-family: monospace; font-size: 11px; }
QStatusBar { background: #252525; border-top: 1px solid #1c1c1c; }
QStatusBar::item { border: 0; }
QComboBox { background: #252525; border: 1px solid #1c1c1c; border-radius: 2px; padding: 3px 7px; }
QComboBox QAbstractItemView { background: #282828; selection-background-color: #4772b3; }
QToolTip { background: #202020; color: #dddddd; border: 1px solid #555555; padding: 4px; }
QMessageBox QLabel { min-width: 300px; }
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(QFont("DejaVu Sans", 9))
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, "#303030"),
        (QPalette.ColorRole.Base, "#282828"),
        (QPalette.ColorRole.Button, "#303030"),
        (QPalette.ColorRole.Text, "#d0d0d0"),
        (QPalette.ColorRole.WindowText, "#d0d0d0"),
        (QPalette.ColorRole.ButtonText, "#d0d0d0"),
        (QPalette.ColorRole.Highlight, "#4772b3"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
