"""A restrained contemporary editor theme for native Qt widgets."""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

STYLESHEET = """
QMainWindow, QWidget { background: #202022; color: #d4d4d8; }
QLabel { background: transparent; }
QMenuBar { background: #18181b; padding: 3px 8px; border-bottom: 1px solid #282e38; }
QMenuBar::item { padding: 5px 10px; border-radius: 4px; }
QMenuBar::item:selected, QMenu::item:selected { background: #3f3f46; color: #eef3fa; }
QMenu { background: #27272a; border: 1px solid #343d49; padding: 5px; }
QMenu::item { padding: 7px 28px 7px 12px; border-radius: 3px; }
QMenu::separator { height: 1px; background: #333b46; margin: 5px 8px; }
QToolBar { background: #202022; border: 0; border-bottom: 1px solid #333336;
  spacing: 5px; padding: 6px 12px; }
QToolBar::separator { width: 1px; background: #343b46; margin: 5px 10px; }
QToolButton, QPushButton { background: transparent; border: 1px solid transparent;
  border-radius: 4px; padding: 6px; }
QToolButton:hover, QPushButton:hover { background: #333336; }
QToolButton:pressed, QPushButton:pressed { background: #263343; }
QToolButton:checked { background: #3f3f46; color: #e4e4e7; }
QToolButton:disabled, QPushButton:disabled, QLabel:disabled { color: #647080; }
QToolButton#playButton { background: #e4e4e7; color: #18181b; padding: 6px 14px; }
QToolButton#playButton:hover { background: #fafafa; }
QToolButton#playButton:disabled { background: #303033; color: #71717a; }
QPushButton#primaryButton { background: #e4e4e7; color: #18181b;
  padding: 9px 14px; border: 1px solid #e4e4e7; }
QPushButton#primaryButton:hover { background: #fafafa; }
QPushButton#primaryButton:disabled { background: #303033; border-color: #303033;
  color: #71717a; }
QPushButton#hubButton { background: #242c37; border: 1px solid #394453;
  padding: 9px 12px; }
QPushButton#hubButton:hover { background: #303b49; }
QLineEdit { background: #242427; border: 1px solid #3d3d42; border-radius: 5px;
  padding: 8px 10px; selection-background-color: #424247; }
QLineEdit:focus { border-color: #71717a; }
QRadioButton { spacing: 10px; padding: 4px 0; }
QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid #71717a;
  border-radius: 8px; background: #242427; }
QRadioButton::indicator:checked { border-color: #e4e4e7; background: qradialgradient(
  cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5, stop: 0 #e4e4e7, stop: 0.45 #e4e4e7,
  stop: 0.55 #242427, stop: 1 #242427); }
QRadioButton::indicator:disabled { border-color: #3d3d42; }
QFrame#hubSidebar { background: #18181b; border-right: 1px solid #333336; }
QFrame#hubNavigation { background: #24364b; border-radius: 5px; }
QFrame#hubNavigation QLabel { color: #b9d1ee; }
QLabel#hubBrand { font-size: 17px; font-weight: 600; }
QLabel#hubHeading { font-size: 28px; font-weight: 600; color: #f4f4f5; }
QLabel#dialogHeading { font-size: 20px; font-weight: 600; color: #f4f4f5; }
QLabel#emptyHeading { font-size: 18px; font-weight: 500; padding: 10px 0 4px; }
QLabel#errorMessage { color: #e49a8a; }
QTreeWidget#projectList { background: #202022; padding: 0; }
QTreeWidget#projectList::item { height: 54px; padding: 4px 10px; }
QTreeWidget#projectList QHeaderView::section { background: #202022; color: #929297;
  border: 0; border-bottom: 1px solid #333336; padding: 10px; font-size: 11px; }
QLabel#brandLabel { font-size: 14px; font-weight: 600; padding: 0 12px 0 6px; }
QLabel#sceneLabel { color: #dce4ef; padding: 0 12px; }
QWidget#viewportHeader, QWidget#transportHeader { background: #27272a; }
QFrame#viewportTransport { background: #27272a; border: 1px solid #424c5a;
  border-radius: 9px; }
QProgressBar#preparationProgress { background: #27272a; border: 0; }
QProgressBar#preparationProgress::chunk { background: #e4e4e7; }
QLabel#headerLabel { color: #dce4ef; font-weight: 500; padding: 5px 6px; }
QLabel#muted { color: #929297; }
QFrame#entityRail, QFrame#agentPanel { background: #202022; }
QWidget#agentBody, QFrame#taskSurface, QWidget#agentHero,
QWidget#taskStarters, QWidget#taskActivity { background: #202022; }
QLabel#agentWelcomeTitle { font-size: 32px; font-weight: 600; color: #f4f4f5; }
QFrame#agentComposer { background: #2b2b2e; border: 1px solid #45454a;
  border-radius: 12px; }
QPlainTextEdit#taskPrompt { background: #2b2b2e; border: 0; border-radius: 0;
  font-size: 14px; padding: 2px; }
QFrame#agentComposer QComboBox { background: #2b2b2e; border: 0; padding: 5px 3px; }
QPushButton#taskStarter { border: 1px solid #3d3d42; border-radius: 7px;
  padding: 8px 12px; color: #b6c1cf; }
QToolButton#workspaceTab { padding: 7px 16px; border-radius: 6px; }
QToolButton#workspaceTab:checked { background: #333336; color: #f4f4f5; }
QFrame#divider { background: #333336; }
QLabel#panelHeading { font-size: 19px; font-weight: 600; color: #f4f4f5; }
QLabel#railHeading { font-size: 13px; font-weight: 600; color: #f4f4f5; padding-left: 6px; }
QLabel#taskHeading { font-size: 22px; font-weight: 600; color: #f4f4f5; }
QLabel#eyebrow { font-size: 10px; color: #929297; letter-spacing: 1px; }
QFrame#agentQuestion { background: #303033; border: 1px solid #57575e; border-radius: 6px; }
QFrame#agentQuestion QLabel { color: #e8eef6; font-weight: 600; }
QPushButton#questionOption { text-align: left; padding: 6px 10px; background: #1b2633;
  border: 1px solid #36506f; }
QPushButton#questionOption:hover { background: #2a3d55; border-color: #71717a; }
QTextBrowser#agentReply { background: transparent; color: #dfe6ee; padding: 0; }
QLabel#runSummary { padding: 12px 0; border-top: 1px solid #333336;
  border-bottom: 1px solid #333336; }
QLabel#stageMarker { font-size: 11px; color: #929297; }
QLabel#measurement { color: #b7c5d6; padding: 14px 0 4px; line-height: 180%; }
QSplitter::handle { background: #333336; width: 1px; }
QSplitter::handle:hover { background: #71717a; }
QTreeWidget#entityList { background: #202022; padding: 0; }
QTreeWidget#entityList::item { height: 34px; }
QTabWidget#agentTabs::pane { border: 0; }
QTabBar::tab { background: transparent; color: #929297; padding: 10px 12px;
  border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #f4f4f5; border-bottom-color: #e4e4e7; }
QTabBar::tab:hover { color: #f4f4f5; }
QLabel#viewportMessage { background: #202022; color: #929297; }
QLabel#objectName { color: #eef3fa; font-size: 15px; font-weight: 600; padding-bottom: 3px; }
QDockWidget { font-weight: 500; }
QDockWidget::title { background: #27272a; color: #d6dfeb; padding: 9px 12px;
  border-bottom: 1px solid #333336; }
QDockWidget::close-button, QDockWidget::float-button { border: none;
  border-radius: 3px; padding: 0; }
QDockWidget::close-button:hover, QDockWidget::float-button:hover { background: #343d49; }
QMainWindow::separator { background: #12161c; width: 4px; height: 4px; }
QMainWindow::separator:hover { background: #3e6fa6; }
QTreeWidget { background: #202022; border: 0; outline: 0; padding: 8px 3px; }
QTreeWidget::item { height: 28px; padding-left: 3px; border-radius: 3px; }
QTreeWidget::item:selected { background: #3f3f46; color: #eef4fc; }
QTreeWidget::item:hover:!selected { background: #252d37; }
QTreeWidget::branch { background: transparent; }
QGroupBox { border: 0; border-top: 1px solid #333336; margin-top: 20px; padding-top: 0; }
QGroupBox::title { subcontrol-origin: margin; left: 0; color: #e0e7f1;
  padding: 0 3px; font-weight: 500; }
QWidget#valueCell { background: #242427; border: 1px solid #303845; border-radius: 4px; }
QLabel#value { background: transparent; color: #dce5f1; padding: 6px 5px 6px 0; }
QLabel#axis { background: transparent; color: #8899ad; padding: 6px 0 6px 6px; font-size: 11px; }
QLabel#field { background: #242427; border: 1px solid #303845; border-radius: 4px;
  color: #dce5f1; padding: 5px 10px; }
QScrollArea { border: 0; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #414c5a; border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QTextEdit { background: #242427; border: 0; font-family: monospace; font-size: 11px; padding: 8px; }
QPlainTextEdit { background: #242427; border: 1px solid #3d3d42; border-radius: 5px;
  padding: 8px; selection-background-color: #424247; }
QPlainTextEdit:focus { border-color: #71717a; }
QStatusBar { background: #18181b; border-top: 1px solid #333336; padding: 2px 8px; }
QStatusBar QLabel { color: #929297; font-size: 11px; }
QStatusBar::item { border: 0; }
QComboBox { background: #27272a; border: 1px solid #3d3d42; border-radius: 4px;
  padding: 5px 9px; min-width: 105px; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox QAbstractItemView { background: #27272a; border: 1px solid #3d3d42;
  selection-background-color: #424247; }
QDoubleSpinBox { background: #242427; border: 1px solid #3d3d42; border-radius: 4px;
  padding: 5px 6px; selection-background-color: #424247; }
QDoubleSpinBox:disabled { color: #647080; }
QToolTip { background: #242d38; color: #e0e9f5; border: 1px solid #414d5d;
  padding: 7px; }
QMessageBox QLabel { min-width: 300px; }
QFrame#projectSidebar { background: #18181b; border-right: 1px solid #303033; }
QLabel#sidebarBrand { font-size: 16px; font-weight: 600; color: #f4f4f5; }
QLabel#sidebarSection { color: #85858d; font-size: 11px; padding: 4px 6px; }
QPushButton#sidebarAction { text-align: left; padding: 9px 10px; border-radius: 7px; }
QPushButton#sidebarAction:hover { background: #27272a; }
QFrame#projectSidebar QLineEdit { background: transparent; border: 0; font-size: 12px;
  padding: 7px 4px; }
QListWidget#sidebarProjects { background: #18181b; border: 0; outline: 0; }
QListWidget#sidebarProjects::item { padding: 11px 10px; border-radius: 7px; }
QListWidget#sidebarProjects::item:selected { background: #303033; color: #fafafa; }
QListWidget#sidebarProjects::item:hover:!selected { background: #252528; }
QLabel#conversationHeading { font-size: 13px; font-weight: 500; color: #a1a1aa; }
QTextBrowser#conversation { background: #202022; border: 0; padding: 8px 0;
  font-family: Inter, sans-serif; font-size: 14px; }
QToolBar#workspace { background: #202022; padding: 10px 14px;
  border-bottom: 1px solid #333336; }
QWidget#viewportHeader { background: #202022; border-bottom: 1px solid #333336; }
QPushButton#taskStarter { background: transparent; color: #a1a1aa; border: 0; }
QPushButton#taskStarter:hover { background: #2b2b2e; }
QFrame#agentComposer { border-radius: 12px; }
QPushButton#composerModel { padding: 4px 6px; color: #a1a1aa; text-align: left; }
QPushButton#sendButton { background: #e4e4e7; border: 0; border-radius: 8px; padding: 0; }
QPushButton#sendButton:hover { background: #fafafa; }
QPushButton#sendButton:disabled { background: #38383d; }
QPushButton#taskStarter { padding: 4px 8px; font-size: 12px; }
QToolBar#workspace::separator { margin: 4px 8px; }
QLabel#agentWelcomeTitle { font-size: 28px; font-weight: 500; }
QPushButton#primaryButton { border-radius: 8px; padding: 7px 16px; }

"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font_path = Path(__file__).resolve().parents[3] / "resources/fonts/InterVariable.ttf"
    font_id = QFontDatabase.addApplicationFont(str(font_path))
    families = QFontDatabase.applicationFontFamilies(font_id)
    font = QFont(families[0] if families else "Sans Serif")
    font.setPixelSize(13)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, "#202022"),
        (QPalette.ColorRole.Base, "#202022"),
        (QPalette.ColorRole.Button, "#27272a"),
        (QPalette.ColorRole.Text, "#d4d4d8"),
        (QPalette.ColorRole.WindowText, "#d4d4d8"),
        (QPalette.ColorRole.ButtonText, "#d4d4d8"),
        (QPalette.ColorRole.Highlight, "#3f3f46"),
        (QPalette.ColorRole.HighlightedText, "#eef4fc"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
