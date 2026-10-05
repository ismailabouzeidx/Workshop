"""Qt application and graphics setup shared by the launcher and integration tests."""

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .theme import apply_theme


def create_application(argv: list[str]) -> QApplication:
    # MuJoCo's renderer uses compatibility OpenGL. Qt owns the graphics context.
    surface = QSurfaceFormat()
    surface.setVersion(2, 1)
    surface.setDepthBufferSize(24)
    surface.setStencilBufferSize(8)
    surface.setAlphaBufferSize(0)
    surface.setSamples(4)
    surface.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(surface)
    app = QApplication(argv)
    app.setApplicationName("Workshop")
    app.setOrganizationName("Workshop")
    app.setDesktopFileName("workshop")
    apply_theme(app)
    return app
