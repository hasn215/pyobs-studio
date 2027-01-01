"""Application bootstrap for Studio One."""

from __future__ import annotations

import os
import sys

from PyQt6.QtWidgets import QApplication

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

    app = QApplication(sys.argv)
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
