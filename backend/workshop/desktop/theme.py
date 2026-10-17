"""A restrained contemporary editor theme for native Qt widgets."""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

STYLESHEET = """
QMainWindow, QWidget { background: #1c2128; color: #cbd3de; }
QLabel { background: transparent; }
QMenuBar { background: #161a20; padding: 3px 8px; border-bottom: 1px solid #282e38; }
QMenuBar::item { padding: 5px 10px; border-radius: 4px; }
QMenuBar::item:selected, QMenu::item:selected { background: #293b53; color: #eef3fa; }
QMenu { background: #20262f; border: 1px solid #343d49; padding: 5px; }
QMenu::item { padding: 7px 28px 7px 12px; border-radius: 3px; }
QMenu::separator { height: 1px; background: #333b46; margin: 5px 8px; }
QToolBar { background: #1b2027; border: 0; border-bottom: 1px solid #303742;
  spacing: 5px; padding: 6px 12px; }
QToolBar::separator { width: 1px; background: #343b46; margin: 5px 10px; }
QToolButton, QPushButton { background: transparent; border: 1px solid transparent;
  border-radius: 4px; padding: 6px; }
QToolButton:hover, QPushButton:hover { background: #303844; }
QToolButton:pressed, QPushButton:pressed { background: #263343; }
QToolButton:checked { background: #263b54; color: #8ab9f6; }
QToolButton:disabled, QPushButton:disabled, QLabel:disabled { color: #647080; }
QToolButton#playButton { background: #3477c9; color: #ffffff; padding: 6px 14px; }
QToolButton#playButton:hover { background: #4288dd; }
QToolButton#playButton:disabled { background: #293749; color: #8190a2; }
QPushButton#primaryButton { background: #3477c9; color: #ffffff;
  padding: 9px 14px; border: 1px solid #3477c9; }
QPushButton#primaryButton:hover { background: #4288dd; }
QPushButton#primaryButton:disabled { background: #293749; border-color: #293749;
  color: #8190a2; }
QPushButton#hubButton { background: #242c37; border: 1px solid #394453;
  padding: 9px 12px; }
QPushButton#hubButton:hover { background: #303b49; }
QLineEdit { background: #171c23; border: 1px solid #343e4b; border-radius: 5px;
  padding: 8px 10px; selection-background-color: #293e58; }
QLineEdit:focus { border-color: #4b86ce; }
QFrame#hubSidebar { background: #161a20; border-right: 1px solid #303742; }
QFrame#hubNavigation { background: #24364b; border-radius: 5px; }
QFrame#hubNavigation QLabel { color: #b9d1ee; }
QLabel#hubBrand { font-size: 17px; font-weight: 600; }
QLabel#hubHeading { font-size: 28px; font-weight: 600; color: #edf2f9; }
QLabel#dialogHeading { font-size: 20px; font-weight: 600; color: #edf2f9; }
QLabel#emptyHeading { font-size: 18px; font-weight: 500; padding: 10px 0 4px; }
QLabel#errorMessage { color: #e49a8a; }
QTreeWidget#projectList { background: #1c2128; padding: 0; }
QTreeWidget#projectList::item { height: 54px; padding: 4px 10px; }
QTreeWidget#projectList QHeaderView::section { background: #1c2128; color: #8795a6;
  border: 0; border-bottom: 1px solid #303742; padding: 10px; font-size: 11px; }
QLabel#brandLabel { font-size: 14px; font-weight: 600; padding: 0 12px 0 6px; }
QLabel#sceneLabel { color: #dce4ef; padding: 0 12px; }
QWidget#viewportHeader, QWidget#transportHeader { background: #20262e; }
QFrame#viewportTransport { background: #20262e; border: 1px solid #424c5a;
  border-radius: 9px; }
QProgressBar#preparationProgress { background: #20262e; border: 0; }
QProgressBar#preparationProgress::chunk { background: #3477c9; }
QLabel#headerLabel { color: #dce4ef; font-weight: 500; padding: 5px 6px; }
QLabel#muted { color: #8795a6; }
QFrame#entityRail, QFrame#agentPanel { background: #191e25; }
QWidget#agentBody, QFrame#taskSurface, QWidget#agentHero,
QWidget#taskStarters, QWidget#taskActivity { background: #191e25; }
QLabel#agentWelcomeTitle { font-size: 32px; font-weight: 600; color: #edf2f9; }
QFrame#agentComposer { background: #232a33; border: 1px solid #3b4553;
  border-radius: 12px; }
QPlainTextEdit#taskPrompt { background: #232a33; border: 0; border-radius: 0;
  font-size: 14px; padding: 2px; }
QFrame#agentComposer QComboBox { background: #232a33; border: 0; padding: 5px 3px; }
QPushButton#taskStarter { border: 1px solid #343e4b; border-radius: 7px;
  padding: 8px 12px; color: #b6c1cf; }
QToolButton#workspaceTab { padding: 7px 16px; border-radius: 6px; }
QToolButton#workspaceTab:checked { background: #303844; color: #edf2f9; }
QFrame#divider { background: #303742; }
QLabel#panelHeading { font-size: 19px; font-weight: 600; color: #edf2f9; }
QLabel#railHeading { font-size: 13px; font-weight: 600; color: #edf2f9; padding-left: 6px; }
QLabel#taskHeading { font-size: 22px; font-weight: 600; color: #edf2f9; }
QLabel#eyebrow { font-size: 10px; color: #8795a6; letter-spacing: 1px; }
QFrame#agentQuestion { background: #233041; border: 1px solid #3d6a9c; border-radius: 6px; }
QFrame#agentQuestion QLabel { color: #e8eef6; font-weight: 600; }
QPushButton#questionOption { text-align: left; padding: 6px 10px; background: #1b2633;
  border: 1px solid #36506f; }
QPushButton#questionOption:hover { background: #2a3d55; border-color: #4b86ce; }
QTextBrowser#agentReply { background: transparent; color: #dfe6ee; }
QLabel#agentAssumptions { background: #2d2a1e; border: 1px solid #806a35; border-radius: 6px;
  padding: 8px 10px; color: #f0e2bf; }
QLabel#runSummary { padding: 12px 0; border-top: 1px solid #303742;
  border-bottom: 1px solid #303742; }
QLabel#stageMarker { font-size: 11px; color: #8795a6; }
QLabel#measurement { color: #b7c5d6; padding: 14px 0 4px; line-height: 180%; }
QSplitter::handle { background: #303742; width: 1px; }
QSplitter::handle:hover { background: #4b86ce; }
QTreeWidget#entityList { background: #191e25; padding: 0; }
QTreeWidget#entityList::item { height: 34px; }
QTabWidget#agentTabs::pane { border: 0; }
QTabBar::tab { background: transparent; color: #8795a6; padding: 10px 12px;
  border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #edf2f9; border-bottom-color: #8ab9f6; }
QTabBar::tab:hover { color: #edf2f9; }
QLabel#viewportMessage { background: #1c2128; color: #8795a6; }
QLabel#objectName { color: #eef3fa; font-size: 15px; font-weight: 600; padding-bottom: 3px; }
QDockWidget { font-weight: 500; }
QDockWidget::title { background: #20262e; color: #d6dfeb; padding: 9px 12px;
  border-bottom: 1px solid #303742; }
QDockWidget::close-button, QDockWidget::float-button { border: none;
  border-radius: 3px; padding: 0; }
QDockWidget::close-button:hover, QDockWidget::float-button:hover { background: #343d49; }
QMainWindow::separator { background: #12161c; width: 4px; height: 4px; }
QMainWindow::separator:hover { background: #3e6fa6; }
QTreeWidget { background: #1b2027; border: 0; outline: 0; padding: 8px 3px; }
QTreeWidget::item { height: 28px; padding-left: 3px; border-radius: 3px; }
QTreeWidget::item:selected { background: #273c56; color: #eef4fc; }
QTreeWidget::item:hover:!selected { background: #252d37; }
QTreeWidget::branch { background: transparent; }
QGroupBox { border: 0; border-top: 1px solid #303742; margin-top: 20px; padding-top: 0; }
QGroupBox::title { subcontrol-origin: margin; left: 0; color: #e0e7f1;
  padding: 0 3px; font-weight: 500; }
QWidget#valueCell { background: #171c23; border: 1px solid #303845; border-radius: 4px; }
QLabel#value { background: transparent; color: #dce5f1; padding: 6px 5px 6px 0; }
QLabel#axis { background: transparent; color: #8899ad; padding: 6px 0 6px 6px; font-size: 11px; }
QLabel#field { background: #171c23; border: 1px solid #303845; border-radius: 4px;
  color: #dce5f1; padding: 5px 10px; }
QScrollArea { border: 0; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #414c5a; border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QTextEdit { background: #171c23; border: 0; font-family: monospace; font-size: 11px; padding: 8px; }
QPlainTextEdit { background: #171c23; border: 1px solid #343e4b; border-radius: 5px;
  padding: 8px; selection-background-color: #293e58; }
QPlainTextEdit:focus { border-color: #4b86ce; }
QStatusBar { background: #161a20; border-top: 1px solid #303742; padding: 2px 8px; }
QStatusBar QLabel { color: #8795a6; font-size: 11px; }
QStatusBar::item { border: 0; }
QComboBox { background: #20262e; border: 1px solid #343e4b; border-radius: 4px;
  padding: 5px 9px; min-width: 105px; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox QAbstractItemView { background: #20262e; border: 1px solid #343e4b;
  selection-background-color: #293e58; }
QDoubleSpinBox { background: #171c23; border: 1px solid #343e4b; border-radius: 4px;
  padding: 5px 6px; selection-background-color: #293e58; }
QDoubleSpinBox:disabled { color: #647080; }
QToolTip { background: #242d38; color: #e0e9f5; border: 1px solid #414d5d;
  padding: 7px; }
QMessageBox QLabel { min-width: 300px; }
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
        (QPalette.ColorRole.Window, "#1c2128"),
        (QPalette.ColorRole.Base, "#1b2027"),
        (QPalette.ColorRole.Button, "#20262e"),
        (QPalette.ColorRole.Text, "#cbd3de"),
        (QPalette.ColorRole.WindowText, "#cbd3de"),
        (QPalette.ColorRole.ButtonText, "#cbd3de"),
        (QPalette.ColorRole.Highlight, "#273c56"),
        (QPalette.ColorRole.HighlightedText, "#eef4fc"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
