"""Application bootstrap for Studio One."""

from __future__ import annotations

import os
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

try:
    # Must be imported before QApplication is created for Chromium WebEngine support
    from PyQt6 import QtWebEngineWidgets as _qt_webengine  # noqa: F401
except Exception:
    _qt_webengine = None

from pyobs import __app_name__, __version__
from pyobs.ui.main_window import MainWindow, _make_app_icon
from pyobs.ui.theme import get_theme_qss


def main() -> int:
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Hasn215.StudioOne.Desktop")
        except Exception:
            pass

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    app = QApplication(sys.argv or ["studio-one"])
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setWindowIcon(_make_app_icon())

    window = MainWindow()
    app.setStyleSheet(get_theme_qss(window.project.theme))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
