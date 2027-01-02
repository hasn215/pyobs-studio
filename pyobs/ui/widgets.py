"""Modern, user-friendly UI primitives: Crust-style Pill ToggleSwitch, SettingsCard, and DualRangeSlider."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class ToggleSwitch(QCheckBox):
    """Smooth modern iOS / Crust-style pill toggle switch."""

    def __init__(self, checked: bool = False, accent_hex: str = "#f97316", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._accent = QColor(accent_hex)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(44, 24)

    def set_accent(self, hex_color: str) -> None:
        self._accent = QColor(hex_color)
        self.update()

    def hitButton(self, pos) -> bool:
        return self.contentsRect().contains(pos)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        track = QRectF(1, 1, w - 2, h - 2)
        bg = self._accent if self.isChecked() else QColor("#363d4f")
        if not self.isEnabled():
            bg = QColor("#252a38")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(track, h / 2.0, h / 2.0)

        r = h - 6
        kx = (w - r - 3) if self.isChecked() else 3
        p.setBrush(QColor("#ffffff") if self.isEnabled() else QColor("#7b849b"))
        p.drawEllipse(QRectF(kx, 3, r, r))
        p.end()


class SettingsCard(QFrame):
    """Clean rounded card with spacious divider-separated setting rows (Crust-inspired)."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._outer.setSpacing(6)

        if title:
            lbl = QLabel(title)
            lbl.setStyleSheet("color: #8c96b0; font-size: 12px; font-weight: 600; padding-left: 4px; background: transparent;")
            self._outer.addWidget(lbl)

        self._box = QFrame()
        self._box.setObjectName("settingsCardBox")
        self._box_lay = QVBoxLayout(self._box)
        self._box_lay.setContentsMargins(16, 6, 16, 6)
        self._box_lay.setSpacing(0)
        self._outer.addWidget(self._box)
        self._row_count = 0

    def _add_divider(self) -> None:
        if self._row_count > 0:
            line = QFrame()
            line.setFixedHeight(1)
            line.setStyleSheet("background-color: #252c3f; border: none;")
            self._box_lay.addWidget(line)

    def add_row(self, label: str, control: QWidget, subtitle: str = "") -> None:
        self._add_divider()
        row = QWidget()
        row.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 12, 0, 12)
        lay.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(2)
        lbl = QLabel(label)
        lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #eef2fb; background: transparent;")
        left.addWidget(lbl)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setWordWrap(True)
            sub.setStyleSheet("font-size: 11px; color: #838ea8; background: transparent;")
            left.addWidget(sub)

        lay.addLayout(left, 1)
        lay.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._box_lay.addWidget(row)
        self._row_count += 1

    def add_widget_block(self, widget: QWidget) -> None:
        self._add_divider()
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 12, 0, 12)
        lay.addWidget(widget)
        self._box_lay.addWidget(wrap)
        self._row_count += 1


class DualRangeSlider(QWidget):
    """Crust-style dual-handle video trim scrubber with live playhead marker."""

    range_changed = pyqtSignal(float, float)    # (start_sec, end_sec)
    seek_requested = pyqtSignal(float)          # playhead_sec

    def __init__(self, duration_sec: float = 60.0, accent_hex: str = "#f97316", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._duration = max(0.5, float(duration_sec))
        self._start = 0.0
        self._end = self._duration
        self._playhead = 0.0
        self._accent = QColor(accent_hex)
        self._markers: list[float] = []
        self._dragging: Optional[str] = None    # "start" | "end" | "playhead"
        self.setFixedHeight(36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_markers(self, markers_sec: list[float]) -> None:
        self._markers = [float(m) for m in markers_sec if 0.0 <= float(m) <= self._duration]
        self.update()

    def set_duration(self, duration_sec: float) -> None:
        self._duration = max(0.5, float(duration_sec))
        self._start = 0.0
        self._end = self._duration
        self._playhead = 0.0
        self._markers = []
        self.update()

    def set_range(self, start_sec: float, end_sec: float) -> None:
        min_gap = min(0.5, self._duration * 0.05)
        s = max(0.0, min(self._duration - min_gap, float(start_sec)))
        e = max(s + min_gap, min(self._duration, float(end_sec)))
        self._start = s
        self._end = e
        self._playhead = max(self._start, min(self._end, self._playhead))
        self.range_changed.emit(self._start, self._end)
        self.update()

    def set_playhead(self, sec: float) -> None:
        self._playhead = max(0.0, min(self._duration, float(sec)))
        self.update()

    def values(self) -> tuple[float, float]:
        return self._start, self._end

    def _sec_to_x(self, sec: float) -> float:
        pad = 12.0
        usable = max(1.0, self.width() - pad * 2)
        return pad + (max(0.0, min(self._duration, sec)) / self._duration) * usable

    def _x_to_sec(self, x: float) -> float:
        pad = 12.0
        usable = max(1.0, self.width() - pad * 2)
        ratio = max(0.0, min(1.0, (x - pad) / usable))
        return ratio * self._duration

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        cy = h / 2.0

        # Background rail
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#333a4d"))
        p.drawRoundedRect(QRectF(10, cy - 3, w - 20, 6), 3, 3)

        # Selected orange trim bar
        x1 = self._sec_to_x(self._start)
        x2 = self._sec_to_x(self._end)
        p.setBrush(self._accent)
        p.drawRoundedRect(QRectF(x1, cy - 3, max(2.0, x2 - x1), 6), 3, 3)

        # Audio-spike hype moment markers (bright gold ticks above the rail)
        if self._markers:
            p.setBrush(QColor("#facc15"))
            for m_sec in self._markers:
                mx = self._sec_to_x(m_sec)
                p.drawRoundedRect(QRectF(mx - 2.0, 2.0, 4.0, 8.0), 2, 2)

        # Playhead indicator
        xp = self._sec_to_x(self._playhead)
        p.setPen(QPen(QColor("#7dd3fc"), 2.0))
        p.drawLine(int(xp), 4, int(xp), h - 4)

        # Start & End vertical pill handles
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff"))
        for hx in (x1, x2):
            p.drawRoundedRect(QRectF(hx - 5, cy - 12, 10, 24), 4, 4)
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x = event.position().x()
        x1 = self._sec_to_x(self._start)
        x2 = self._sec_to_x(self._end)
        d1 = abs(x - x1)
        d2 = abs(x - x2)
        if d1 <= 14 and (d1 <= d2 or d2 > 14):
            self._dragging = "start"
        elif d2 <= 14:
            self._dragging = "end"
        else:
            self._dragging = "playhead"
            sec = self._x_to_sec(x)
            self._playhead = max(self._start, min(self._end, sec))
            self.seek_requested.emit(self._playhead)
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        sec = self._x_to_sec(event.position().x())
        min_gap = min(0.5, self._duration * 0.05)
        if self._dragging == "start":
            self._start = max(0.0, min(self._end - min_gap, sec))
            self._playhead = self._start
            self.range_changed.emit(self._start, self._end)
            self.seek_requested.emit(self._playhead)
        elif self._dragging == "end":
            self._end = min(self._duration, max(self._start + min_gap, sec))
            self._playhead = self._end
            self.range_changed.emit(self._start, self._end)
            self.seek_requested.emit(self._playhead)
        else:
            self._playhead = max(self._start, min(self._end, sec))
            self.seek_requested.emit(self._playhead)
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._dragging = None
