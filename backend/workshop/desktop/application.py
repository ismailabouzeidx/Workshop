"""Qt application setup shared by the launcher and integration tests."""

from PySide6.QtWidgets import QApplication

from .theme import apply_theme


def create_application(argv: list[str]) -> QApplication:
    # MuJoCo's renderer (workshop.filament) makes its own graphics context, so Qt needs
    # no OpenGL setup.
    app = QApplication(argv)
    app.setApplicationName("Workshop")
    app.setOrganizationName("Workshop")
    app.setDesktopFileName("workshop")
    apply_theme(app)
    return app
