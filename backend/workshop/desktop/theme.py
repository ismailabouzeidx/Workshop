"""A restrained contemporary editor theme for native Qt widgets.

Corners come in two sizes, 8 px for controls and 10-12 px for panels and popups, and the
lines between regions are near-black hairlines rather than edges.
"""

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QMenu

from ..locations import data_root

STYLESHEET = """
QMainWindow, QWidget { background: #000000; color: #f1f3f7; }
QLabel { background: transparent; }
QMenuBar { background: #000000; padding: 3px 8px; border-bottom: 1px solid #161618; }
QMenuBar::item { padding: 5px 10px; border-radius: 6px; }
QMenuBar::item:selected, QMenu::item:selected { background: #26272c; color: #eef3fa; }
QMenu { background: #121214; border: 1px solid #2a2a2f; border-radius: 10px; padding: 6px; }
QMenu::item { padding: 7px 28px 7px 12px; border-radius: 6px; }
QMenu::separator { height: 1px; background: #26262b; margin: 5px 8px; }
QToolBar { background: #000000; border: 0; border-bottom: 1px solid #161618;
  spacing: 5px; padding: 6px 12px; }
QToolBar::separator { width: 1px; background: #232327; margin: 6px 10px; }
QToolButton, QPushButton { background: transparent; border: 1px solid transparent;
  border-radius: 8px; padding: 6px; }
QToolButton:hover, QPushButton:hover { background: #1f1f23; }
QToolButton:pressed, QPushButton:pressed { background: #263343; }
QToolButton:checked { background: #26272c; color: #e4e4e7; }
QToolButton:disabled, QPushButton:disabled, QLabel:disabled { color: #647080; }
QToolButton#playButton { background: #e4e4e7; color: #000000; padding: 6px 14px; }
QToolButton#playButton:hover { background: #fafafa; }
QToolButton#playButton:disabled { background: #232428; color: #71717a; }
QPushButton#primaryButton { background: #e4e4e7; color: #000000;
  padding: 9px 14px; border: 1px solid #e4e4e7; }
QPushButton#primaryButton:hover { background: #fafafa; }
QPushButton#primaryButton:disabled { background: #232428; border-color: #232428;
  color: #71717a; }
QLineEdit { background: #121214; border: 1px solid #2c2c31; border-radius: 8px;
  padding: 8px 10px; selection-background-color: #424247; }
QLineEdit:focus, QPushButton:focus, QToolButton:focus { border-color: #6994ff; }
QRadioButton { spacing: 10px; padding: 4px 0; }
QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid #71717a;
  border-radius: 8px; background: #242427; }
QRadioButton::indicator:checked { border-color: #e4e4e7; background: qradialgradient(
  cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5, stop: 0 #e4e4e7, stop: 0.45 #e4e4e7,
  stop: 0.55 #242427, stop: 1 #242427); }
QRadioButton::indicator:disabled { border-color: #3d3d42; }
QFrame#hubSidebar { background: #18181b; border-right: 1px solid #1c1c1f; }
QFrame#hubNavigation { background: #24364b; border-radius: 8px; }
QFrame#hubNavigation QLabel { color: #b9d1ee; }
QLabel#hubBrand { font-size: 17px; font-weight: 600; }
QLabel#hubHeading { font-size: 28px; font-weight: 600; color: #f4f4f5; }
QLabel#dialogHeading { font-size: 20px; font-weight: 600; color: #f4f4f5; }
QLabel#errorMessage { color: #f87171; }
QLabel#brandLabel { font-size: 14px; font-weight: 600; padding: 0 12px 0 6px; }
QLabel#sceneLabel { color: #dce4ef; padding: 0 12px; }
QWidget#viewportHeader, QWidget#transportHeader { background: #121212; }
QFrame#viewportTransport { background: #121214; border: 1px solid #2c2c31;
  border-radius: 12px; }
QProgressBar#preparationProgress { background: #121212; border: 0; }
QProgressBar#preparationProgress::chunk { background: #e4e4e7; border-radius: 2px; }
QLabel#headerLabel { color: #dce4ef; font-weight: 500; padding: 5px 6px; }
QLabel#muted { color: #a3a3a3; }
QFrame#entityRail, QFrame#agentPanel { background: #000000; }
QWidget#agentBody, QFrame#taskSurface, QWidget#agentHero,
QWidget#taskStarters, QWidget#taskActivity { background: #000000; }
QLabel#agentWelcomeTitle { font-size: 32px; font-weight: 600; color: #f4f4f5; }
QFrame#agentComposer { background: #121214; border: 1px solid #2c2c31;
  border-radius: 14px; }
QFrame#agentComposer[editing="true"] { border-color: #657caf; }
QPlainTextEdit#taskPrompt:focus { selection-background-color: #385bb0; }
QPlainTextEdit#taskPrompt { background: #121214; border: 0; border-radius: 0;
  font-size: 14px; padding: 2px; }
QFrame#agentComposer QComboBox { background: #121214; border: 0; padding: 5px 3px; }
QFrame#agentComposer QDoubleSpinBox { background: #1a1a1e; border: 0; padding: 5px 9px; }
QFrame#agentComposer QDoubleSpinBox::up-button,
QFrame#agentComposer QDoubleSpinBox::down-button { width: 0; border: 0; }
QFrame#agentComposer QDoubleSpinBox::up-arrow,
QFrame#agentComposer QDoubleSpinBox::down-arrow { image: none; width: 0; height: 0; }
QPushButton#taskStarter { border: 1px solid #2c2c31; border-radius: 8px;
  padding: 8px 12px; color: #b6c1cf; }
QToolButton#workspaceTab { padding: 7px 16px; border-radius: 8px; }
QToolButton#workspaceTab:checked { background: #1f1f23; color: #f4f4f5; }
QFrame#divider { background: #19191c; }
QLabel#panelHeading { font-size: 19px; font-weight: 600; color: #f4f4f5; }
QLabel#railHeading { font-size: 13px; font-weight: 600; color: #f4f4f5; padding-left: 6px; }
QLabel#taskHeading { font-size: 22px; font-weight: 600; color: #f4f4f5; }
QLabel#eyebrow { font-size: 10px; color: #a3a3a3; letter-spacing: 1px; }
QFrame#agentQuestion { background: #1c1c20; border: 1px solid #2c2c31; border-radius: 12px; }
QFrame#agentQuestion QLabel { color: #e8eef6; font-weight: 600; }
QPushButton#questionOption { text-align: left; padding: 6px 10px; background: #1b2633;
  border: 1px solid #36506f; }
QPushButton#questionOption:hover { background: #2a3d55; border-color: #71717a; }
QTextBrowser#agentReply { background: transparent; color: #dfe6ee; padding: 0; }
QLabel#runSummary { padding: 12px 0; border-top: 1px solid #19191c;
  border-bottom: 1px solid #19191c; }
QLabel#stageMarker { font-size: 11px; color: #a3a3a3; }
QLabel#measurement { color: #b7c5d6; padding: 14px 0 4px; line-height: 180%; }
QSplitter::handle { background: #141416; width: 1px; }
QSplitter::handle:hover { background: #52525b; }
QTreeWidget#entityList { background: #000000; padding: 0; }
QTreeWidget#entityList::item { height: 34px; }
QTabWidget#agentTabs::pane { border: 0; }
QTabBar::tab { background: transparent; color: #a3a3a3; padding: 10px 12px;
  border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #f4f4f5; border-bottom-color: #e4e4e7; }
QTabBar::tab:hover { color: #f4f4f5; }
QLabel#viewportMessage { background: #000000; color: #a3a3a3; }
QLabel#objectName { color: #eef3fa; font-size: 15px; font-weight: 600; padding-bottom: 3px; }
QDockWidget { font-weight: 500; }
QDockWidget::title { background: #121214; color: #d6dfeb; padding: 9px 12px;
  border-bottom: 1px solid #19191c; }
QDockWidget::close-button, QDockWidget::float-button { border: none;
  border-radius: 6px; padding: 0; }
QDockWidget::close-button:hover, QDockWidget::float-button:hover { background: #2c2c31; }
QMainWindow::separator { background: #0c0c0e; width: 4px; height: 4px; }
QMainWindow::separator:hover { background: #3e6fa6; }
QTreeWidget { background: #000000; border: 0; outline: 0; padding: 8px 3px; }
QTreeWidget::item { height: 28px; padding-left: 3px; border-radius: 6px; }
QTreeWidget::item:selected { background: #26272c; color: #eef4fc; }
QTreeWidget::item:hover:!selected { background: #1c1c21; }
QTreeWidget#menagerieList { padding: 0; }
QTreeWidget#menagerieList::item { padding: 0 7px; border-radius: 6px; }
QTreeWidget#menagerieList QHeaderView::section { color: #a1a1aa; background: #121214;
  border: 0; border-bottom: 1px solid #232327; padding: 7px; }
QTreeWidget::branch { background: transparent; }
QGroupBox { border: 0; border-top: 1px solid #19191c; margin-top: 20px; padding-top: 0; }
QGroupBox::title { subcontrol-origin: margin; left: 0; color: #e0e7f1;
  padding: 0 3px; font-weight: 500; }
QWidget#valueCell { background: #121214; border: 1px solid #2a2a2f; border-radius: 6px; }
QLabel#value { background: transparent; color: #dce5f1; padding: 6px 5px 6px 0; }
QLabel#axis { background: transparent; color: #8899ad; padding: 6px 0 6px 6px; font-size: 11px; }
QLabel#field { background: #121214; border: 1px solid #2a2a2f; border-radius: 6px;
  color: #dce5f1; padding: 5px 10px; }
QScrollArea { border: 0; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #2a2a2f; border-radius: 3px; min-height: 28px; }
QScrollBar::handle:horizontal { background: #2a2a2f; border-radius: 3px; min-width: 28px; }
QScrollBar::handle:hover { background: #3f3f46; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QTextEdit { background: #121214; border: 0; border-radius: 8px; font-family: monospace;
  font-size: 11px; padding: 8px; }
QPlainTextEdit { background: #121214; border: 1px solid #2c2c31; border-radius: 8px;
  padding: 8px; selection-background-color: #424247; }
QPlainTextEdit:focus { border-color: #71717a; }
QStatusBar { background: #000000; border-top: 1px solid #161618; padding: 2px 8px; }
QStatusBar QLabel { color: #a3a3a3; font-size: 11px; }
QStatusBar::item { border: 0; }
QComboBox { background: #121214; border: 1px solid #2c2c31; border-radius: 8px;
  padding: 5px 9px; min-width: 105px; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox QAbstractItemView { background: #121214; border: 1px solid #2a2a2f;
  border-radius: 10px; padding: 4px; outline: 0; selection-background-color: #26272c; }
QDoubleSpinBox { background: #121214; border: 1px solid #2c2c31; border-radius: 8px;
  padding: 5px 6px; selection-background-color: #424247; }
QDoubleSpinBox:disabled { color: #647080; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { border: 0; background: transparent;
  width: 16px; }
QToolTip { background: #18181b; color: #e4e4e7; border: 1px solid #2c2c31;
  border-radius: 8px; padding: 6px 9px; }
QMessageBox QLabel { min-width: 300px; }
QFrame#projectSidebar { background: #000000; border-right: 1px solid #161618; }
QLabel#sidebarBrand { font-size: 16px; font-weight: 600; color: #f4f4f5; }
QLabel#sidebarSection { color: #85858d; font-size: 11px; padding: 4px 6px; }
QPushButton#sidebarAction { text-align: left; padding: 9px 10px; border-radius: 8px; }
QPushButton#sidebarAction:hover { background: #121214; }
QFrame#projectSidebar QLineEdit { background: transparent; border: 0; font-size: 12px;
  padding: 7px 4px; }
QListWidget#sidebarProjects { background: #000000; border: 0; outline: 0; }
QListWidget#sidebarProjects::item { padding: 0 8px; border-radius: 8px; }
QListWidget#sidebarProjects::item:selected { background: #1f1f23; color: #fafafa; }
QListWidget#sidebarProjects::item:hover:!selected { background: #17171a; }
QLabel#conversationHeading { font-size: 13px; font-weight: 500; color: #a1a1aa; }
QTextBrowser#conversation { background: #000000; color: #e4e4e7; border: 0; padding: 8px 0;
  font-family: Inter, sans-serif; font-size: 14px; }
QToolBar#workspace { background: #000000; padding: 10px 14px;
  border-bottom: 1px solid #161618; }
QWidget#viewportHeader { background: #000000; border-bottom: 1px solid #161618; }
QPushButton#taskStarter { background: transparent; color: #a1a1aa; border: 0; }
QPushButton#taskStarter:hover { background: #121214; }

QPushButton#composerModel { padding: 4px 6px; color: #a1a1aa; text-align: left; }
QToolButton#composerToggle { padding: 4px 9px; color: #71717a; }
QToolButton#composerToggle:checked { background: #1f1f23; color: #e4e4e7; }
QPushButton#sendButton { background: #4169eb; border: 0; border-radius: 8px; padding: 0; }
QPushButton#sendButton:hover { background: #557bf2; }
QPushButton#sendButton:disabled { background: #38383d; }
QPushButton#taskStarter { padding: 4px 8px; font-size: 12px; }
QToolBar#workspace::separator { margin: 4px 8px; }
QLabel#agentWelcomeTitle { font-size: 28px; font-weight: 500; }
QPushButton#primaryButton { border-radius: 8px; padding: 7px 16px; }

"""
# Chevrons for spin boxes: a styled spin button draws no arrow of its own, and a stylesheet
# takes images only from files.
ARROWS = {"up": "M2 6.5 5 3.5l3 3", "down": "M2 3.5 5 6.5l3-3"}
# Popups are windows of their own: a rounded menu, tooltip or dropdown list would show the
# square corners of its window. Transparent windows show the stylesheet's rounding instead.
POPUPS = ("QTipLabel", "QComboBoxPrivateContainer")


class RoundedPopups(QObject):
    def eventFilter(self, watched, event):
        translucent = Qt.WidgetAttribute.WA_TranslucentBackground
        if (
            event.type() == QEvent.Type.Polish
            and rounded_popup(watched)
            and not watched.testAttribute(translucent)
        ):
            watched.setAttribute(translucent)
            watched.setWindowFlag(Qt.WindowType.FramelessWindowHint)
            watched.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint)
        return False


def rounded_popup(widget) -> bool:
    return isinstance(widget, QMenu) or any(widget.inherits(name) for name in POPUPS)


def arrow_rules() -> str:
    """Stylesheet rules drawing the spin boxes' chevrons from files in Workshop's data
    folder; none, and so no arrows, where that folder cannot be written."""
    folder = data_root() / "theme"
    rules = []
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, path in ARROWS.items():
            file = folder / f"spin-{name}.svg"
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" '
                f'viewBox="0 0 10 10"><path d="{path}" fill="none" stroke="#a1a1aa" '
                'stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
            )
            if not file.is_file() or file.read_text() != svg:
                file.write_text(svg)
            rules.append(
                f'QDoubleSpinBox::{name}-arrow {{ image: url("{file.as_posix()}"); '
                "width: 10px; height: 10px; }"
            )
    except OSError:
        return ""
    return "\n".join(rules)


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
        (QPalette.ColorRole.Window, "#000000"),
        (QPalette.ColorRole.Base, "#000000"),
        (QPalette.ColorRole.Button, "#121212"),
        (QPalette.ColorRole.Text, "#f1f3f7"),
        (QPalette.ColorRole.WindowText, "#f1f3f7"),
        (QPalette.ColorRole.ButtonText, "#f1f3f7"),
        (QPalette.ColorRole.Highlight, "#282c34"),
        (QPalette.ColorRole.HighlightedText, "#eef4fc"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET + arrow_rules())
    app.installEventFilter(RoundedPopups(app))
    app.focusChanged.connect(_focus_composer)


def _focus_composer(previous, current):
    for widget, focused in ((previous, False), (current, True)):
        if widget is not None and widget.objectName() == "taskPrompt":
            frame = widget.parentWidget()
            frame.setProperty("editing", focused)
            frame.style().unpolish(frame)
            frame.style().polish(frame)
            frame.update()
