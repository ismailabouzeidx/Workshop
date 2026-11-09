"""Qt application and graphics setup shared by the launcher and integration tests."""

from PySide6.QtCore import QCoreApplication, Qt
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
    # The editor's three.js view runs in Qt WebEngine, which needs its URL scheme
    # declared and OpenGL contexts shared before the application exists.
    from .display_view import register_scheme

    register_scheme()
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(argv)
    app.setApplicationName("Workshop")
    app.setOrganizationName("Workshop")
    app.setDesktopFileName("workshop")
    apply_theme(app)
    return app
