"""The editor theme rounds popups as well as widgets inside windows."""

import pytest

pytest.importorskip("PySide6", reason="the theme needs Qt")


def test_menus_and_tooltips_get_transparent_corners_for_their_rounding(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMenu, QWidget

    menu = QMenu()
    menu.ensurePolished()
    assert menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert menu.windowFlags() & Qt.WindowType.FramelessWindowHint
    window = QWidget()
    window.ensurePolished()  # An ordinary window keeps its own background.
    assert not window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)


def test_spin_boxes_draw_chevrons_from_files_in_the_data_folder(tmp_path, monkeypatch):
    from workshop.desktop import theme

    monkeypatch.setattr(theme, "data_root", lambda: tmp_path)
    rules = theme.arrow_rules()
    for name in ("up", "down"):
        assert (tmp_path / "theme" / f"spin-{name}.svg").is_file()
        assert f"QDoubleSpinBox::{name}-arrow" in rules
