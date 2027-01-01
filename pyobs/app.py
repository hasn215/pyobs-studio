"""Application bootstrap for PyOBS Studio."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from pyobs import __app_name__, __version__
from pyobs.ui.main_window import MainWindow
from pyobs.ui.theme import OBS_DARK_QSS


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(OBS_DARK_QSS)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
