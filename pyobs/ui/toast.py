"""Non-intrusive, click-through Floating Corner HUD Toast for Studio One.

Shows crisp notifications (e.g. '⏪ Replay Saved!', '📋 Copied for Discord!', '🎙 Voice: Woman')
in the corner of the screen WITHOUT stealing focus from fullscreen or borderless games.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QWidget


class FloatingToastOverlay(QWidget):
    """Click-through, focus-free floating notification pill in the top-right screen corner."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self._pill = QLabel("")
        self._pill.setStyleSheet(
            "background-color: rgba(15, 20, 32, 232); "
            "color: #f8fafc; "
            "border: 1.5px solid #f97316; "
            "border-radius: 12px; "
            "padding: 10px 18px; "
            "font-size: 13px; "
            "font-weight: 700;"
        )
        lay.addWidget(self._pill)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def show_toast(self, message: str, accent_color: str = "#f97316", duration_ms: int = 2400) -> None:
        if not message:
            return
        self._pill.setText(message)
        self._pill.setStyleSheet(
            f"background-color: rgba(15, 20, 32, 235); "
            f"color: #f8fafc; "
            f"border: 1.5px solid {accent_color}; "
            f"border-radius: 12px; "
            f"padding: 10px 18px; "
            f"font-size: 13px; "
            f"font-weight: 700;"
        )
        self.adjustSize()

        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.right() - self.width() - 24
            y = geo.top() + 24
            self.move(max(0, x), max(0, y))

        self.show()
        self._hide_timer.start(max(600, int(duration_ms)))
