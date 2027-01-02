"""Interactive broadcast preview/program canvas with drag, resize, snapping, and context menu."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QImage, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QMenu, QSizePolicy, QWidget

from pyobs.models import SceneConfig, SourceConfig

HANDLE_SIZE = 9.0
SNAP_THRESHOLD = 10.0


class BroadcastCanvasWidget(QWidget):
    """Displays a live video canvas and (when interactive) lets users move/resize sources."""

    source_selected = pyqtSignal(str)           # source_id (or "" for none)
    source_transformed = pyqtSignal(str)        # source_id
    action_requested = pyqtSignal(str, str)     # (action_name, source_id)
    canvas_action_requested = pyqtSignal(str)   # action_name on empty canvas

    def __init__(self, interactive: bool = True, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.interactive = interactive
        self.show_grid: bool = False
        self._last_src_frame: Optional[np.ndarray] = None
        self._last_disp_size: Tuple[int, int] = (0, 0)
        self._frame_buf: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._canvas_w: int = 1280
        self._canvas_h: int = 720
        self._scene: Optional[SceneConfig] = None
        self._selected_source_id: str = ""

        # Cached paint resources
        self._label_font = QFont("DejaVu Sans", 8)
        self._label_font.setBold(True)

        # Drag / resize interaction state
        self._drag_mode: Optional[str] = None  # "move" or handle key ("tl","t","tr","r","br","b","bl","l")
        self._drag_start_canvas: QPointF = QPointF()
        self._orig_rect: Tuple[float, float, float, float] = (0.0, 0.0, 100.0, 100.0)
        self._snap_x: Optional[float] = None
        self._snap_y: Optional[float] = None

        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def hideEvent(self, event) -> None:
        self._last_src_frame = None
        super().hideEvent(event)

    def set_scene(self, scene: Optional[SceneConfig], canvas_w: int, canvas_h: int) -> None:
        self._scene = scene
        self._canvas_w = max(64, int(canvas_w))
        self._canvas_h = max(64, int(canvas_h))
        self.update()

    def set_selected_source(self, source_id: str) -> None:
        self._selected_source_id = source_id or ""
        self.update()

    def update_frame(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        fh, fw = frame_bgr.shape[:2]
        self._canvas_h, self._canvas_w = fh, fw

        # Compute exact widget display pixel size so Qt does a fast 1:1 blit instead of CPU scaling 1080p
        vr = self._video_rect()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        disp_w = max(2, min(fw, int(round(vr.width() * dpr))))
        disp_h = max(2, min(fh, int(round(vr.height() * dpr))))

        # Skip redundant work when compositor hasn't produced a new frame and widget wasn't resized
        if frame_bgr is self._last_src_frame and (disp_w, disp_h) == self._last_disp_size:
            return
        self._last_src_frame = frame_bgr
        self._last_disp_size = (disp_w, disp_h)

        if disp_w < fw or disp_h < fh:
            preview_bgr = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
        else:
            preview_bgr = frame_bgr

        self._frame_buf = np.ascontiguousarray(preview_bgr)
        h, w, ch = self._frame_buf.shape
        self._qimage = QImage(self._frame_buf.data, w, h, ch * w, QImage.Format.Format_BGR888)
        self.update()

    def _video_rect(self) -> QRectF:
        """Compute letterboxed destination rectangle inside widget coordinates."""
        ww = max(1, self.width() - 12)
        wh = max(1, self.height() - 12)
        aspect = self._canvas_w / float(max(1, self._canvas_h))
        if ww / float(wh) > aspect:
            vh = float(wh)
            vw = vh * aspect
        else:
            vw = float(ww)
            vh = vw / aspect
        vx = (self.width() - vw) / 2.0
        vy = (self.height() - vh) / 2.0
        return QRectF(vx, vy, vw, vh)

    def _canvas_to_widget(self, cx: float, cy: float) -> QPointF:
        vr = self._video_rect()
        sx = vr.width() / float(self._canvas_w)
        sy = vr.height() / float(self._canvas_h)
        return QPointF(vr.left() + cx * sx, vr.top() + cy * sy)

    def _widget_to_canvas(self, pt: QPointF) -> QPointF:
        vr = self._video_rect()
        cx = (pt.x() - vr.left()) * (self._canvas_w / max(1.0, vr.width()))
        cy = (pt.y() - vr.top()) * (self._canvas_h / max(1.0, vr.height()))
        return QPointF(cx, cy)

    def _selected_source(self) -> Optional[SourceConfig]:
        if self._scene is None or not self._selected_source_id:
            return None
        for s in self._scene.sources:
            if s.id == self._selected_source_id:
                return s
        return None

    def _source_widget_rect(self, src: SourceConfig) -> QRectF:
        tl = self._canvas_to_widget(src.x, src.y)
        br = self._canvas_to_widget(src.x + src.width, src.y + src.height)
        return QRectF(tl, br)

    def _handle_rects(self, rect: QRectF) -> dict[str, QRectF]:
        hs = HANDLE_SIZE
        h2 = hs / 2.0
        cx = rect.center().x()
        cy = rect.center().y()
        pts = {
            "tl": (rect.left(), rect.top()),
            "t": (cx, rect.top()),
            "tr": (rect.right(), rect.top()),
            "r": (rect.right(), cy),
            "br": (rect.right(), rect.bottom()),
            "b": (cx, rect.bottom()),
            "bl": (rect.left(), rect.bottom()),
            "l": (rect.left(), cy),
        }
        return {k: QRectF(px - h2, py - h2, hs, hs) for k, (px, py) in pts.items()}

    def _hit_test_source(self, canvas_pt: QPointF) -> Optional[SourceConfig]:
        if self._scene is None:
            return None
        # Check foreground to background (reverse of render order)
        for src in reversed(self._scene.sources):
            if not src.visible:
                continue
            if (
                src.x <= canvas_pt.x() <= src.x + src.width
                and src.y <= canvas_pt.y() <= src.y + src.height
            ):
                return src
        return None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d1017"))

        vr = self._video_rect()
        # Subtle stage border
        painter.fillRect(vr, QColor("#000000"))
        if self._qimage is not None:
            # Image is already pre-scaled to display pixels; fast 1:1 blit avoids slow Qt software resampling
            dpr = max(1.0, float(self.devicePixelRatioF()))
            needs_smooth = (
                abs(self._qimage.width() - vr.width() * dpr) > 2.0
                or abs(self._qimage.height() - vr.height() * dpr) > 2.0
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, needs_smooth)
            painter.drawImage(vr, self._qimage)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if getattr(self, "show_grid", False):
            painter.setPen(QPen(QColor(255, 255, 255, 38), 1, Qt.PenStyle.DashLine))
            for frac in (1 / 3, 2 / 3):
                gx = vr.left() + vr.width() * frac
                gy = vr.top() + vr.height() * frac
                painter.drawLine(QPointF(gx, vr.top()), QPointF(gx, vr.bottom()))
                painter.drawLine(QPointF(vr.left(), gy), QPointF(vr.right(), gy))

        painter.setPen(QPen(QColor("#2c3448"), 1))
        painter.drawRect(vr)

        # Selection box, handles, and snapping guides (interactive canvas only)
        if self.interactive and self._scene is not None:
            # Draw snap guides if actively snapping
            if self._snap_x is not None:
                p1 = self._canvas_to_widget(self._snap_x, 0)
                p2 = self._canvas_to_widget(self._snap_x, self._canvas_h)
                painter.setPen(QPen(QColor("#38d9ff"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(p1, p2)
            if self._snap_y is not None:
                p1 = self._canvas_to_widget(0, self._snap_y)
                p2 = self._canvas_to_widget(self._canvas_w, self._snap_y)
                painter.setPen(QPen(QColor("#38d9ff"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(p1, p2)

            src = self._selected_source()
            if src is not None and src.visible:
                rect = self._source_widget_rect(src)
                border_color = QColor("#8c96ad") if src.locked else QColor("#ff3b3b")
                pen_style = Qt.PenStyle.DashLine if src.locked else Qt.PenStyle.SolidLine
                painter.setPen(QPen(border_color, 2.0, pen_style))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect)

                # Source label pill
                painter.setFont(self._label_font)
                tag = f"🔒 {src.name}" if src.locked else src.name
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(tag) + 12
                th = fm.height() + 4
                pill_rect = QRectF(rect.left(), max(vr.top(), rect.top() - th - 2), tw, th)
                painter.fillRect(pill_rect, QColor(20, 22, 30, 215))
                painter.setPen(QColor("#ffffff"))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, tag)

                # 8 OBS-style resize handles
                if not src.locked:
                    painter.setPen(QPen(QColor("#14161d"), 1.0))
                    painter.setBrush(QColor("#ff4242"))
                    for hr in self._handle_rects(rect).values():
                        painter.drawRect(hr)

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self.interactive or self._scene is None:
            return
        pos = event.position()

        if event.button() == Qt.MouseButton.RightButton:
            cpt = self._widget_to_canvas(pos)
            hit = self._hit_test_source(cpt)
            if hit is not None:
                self._selected_source_id = hit.id
                self.source_selected.emit(hit.id)
                self.update()
            else:
                self._selected_source_id = ""
                self.source_selected.emit("")
                self.update()
            self._show_context_menu(event.globalPosition().toPoint())
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        # First check resize handles of currently selected source
        sel = self._selected_source()
        if sel is not None and sel.visible and not sel.locked:
            rect = self._source_widget_rect(sel)
            for key, hr in self._handle_rects(rect).items():
                if hr.adjusted(-3, -3, 3, 3).contains(pos):
                    self._drag_mode = key
                    self._drag_start_canvas = self._widget_to_canvas(pos)
                    self._orig_rect = (sel.x, sel.y, sel.width, sel.height)
                    return

        # Otherwise hit test sources foreground-to-background
        cpt = self._widget_to_canvas(pos)
        hit = self._hit_test_source(cpt)
        if hit is not None:
            self._selected_source_id = hit.id
            self.source_selected.emit(hit.id)
            if not hit.locked:
                self._drag_mode = "move"
                self._drag_start_canvas = cpt
                self._orig_rect = (hit.x, hit.y, hit.width, hit.height)
            self.update()
        else:
            self._selected_source_id = ""
            self.source_selected.emit("")
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self.interactive or self._scene is None:
            return
        pos = event.position()
        sel = self._selected_source()

        if self._drag_mode is None:
            # Update hover cursor
            cursor = Qt.CursorShape.ArrowCursor
            if sel is not None and sel.visible and not sel.locked:
                rect = self._source_widget_rect(sel)
                cursor_map = {
                    "tl": Qt.CursorShape.SizeFDiagCursor,
                    "br": Qt.CursorShape.SizeFDiagCursor,
                    "tr": Qt.CursorShape.SizeBDiagCursor,
                    "bl": Qt.CursorShape.SizeBDiagCursor,
                    "t": Qt.CursorShape.SizeVerCursor,
                    "b": Qt.CursorShape.SizeVerCursor,
                    "l": Qt.CursorShape.SizeHorCursor,
                    "r": Qt.CursorShape.SizeHorCursor,
                }
                for key, hr in self._handle_rects(rect).items():
                    if hr.adjusted(-3, -3, 3, 3).contains(pos):
                        cursor = cursor_map[key]
                        break
                else:
                    if rect.contains(pos):
                        cursor = Qt.CursorShape.SizeAllCursor
            self.setCursor(cursor)
            return

        if sel is None or sel.locked:
            return

        cpt = self._widget_to_canvas(pos)
        dx = cpt.x() - self._drag_start_canvas.x()
        dy = cpt.y() - self._drag_start_canvas.y()
        ox, oy, ow, oh = self._orig_rect
        self._snap_x = None
        self._snap_y = None

        if self._drag_mode == "move":
            nx = ox + dx
            ny = oy + dy
            # Magnetic snapping to canvas edges & center (unless Alt held)
            if not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                nx, self._snap_x = self._apply_snap_1d(nx, ow, self._canvas_w)
                ny, self._snap_y = self._apply_snap_1d(ny, oh, self._canvas_h)
            sel.x = round(nx, 1)
            sel.y = round(ny, 1)
        else:
            nx, ny, nw, nh = ox, oy, ow, oh
            min_sz = 24.0
            mode = self._drag_mode
            if "l" in mode:
                nw = max(min_sz, ow - dx)
                nx = ox + (ow - nw)
            if "r" in mode:
                nw = max(min_sz, ow + dx)
            if "t" in mode:
                nh = max(min_sz, oh - dy)
                ny = oy + (oh - nh)
            if "b" in mode:
                nh = max(min_sz, oh + dy)

            # Shift locks original aspect ratio on corner drag
            if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) and len(mode) == 2 and oh > 0:
                aspect = ow / oh
                if abs(nw - ow) >= abs(nh - oh):
                    nh = max(min_sz, nw / aspect)
                    if "t" in mode:
                        ny = oy + (oh - nh)
                else:
                    nw = max(min_sz, nh * aspect)
                    if "l" in mode:
                        nx = ox + (ow - nw)

            sel.x = round(nx, 1)
            sel.y = round(ny, 1)
            sel.width = round(nw, 1)
            sel.height = round(nh, 1)

        self.source_transformed.emit(sel.id)
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_mode = None
        self._snap_x = None
        self._snap_y = None
        self.update()

    @staticmethod
    def _apply_snap_1d(pos: float, length: float, canvas_len: float) -> Tuple[float, Optional[float]]:
        candidates = [
            (0.0, 0.0),
            (canvas_len - length, float(canvas_len)),
            ((canvas_len - length) / 2.0, canvas_len / 2.0),
        ]
        for target_pos, guide_line in candidates:
            if abs(pos - target_pos) <= SNAP_THRESHOLD:
                return target_pos, guide_line
        return pos, None

    def _show_context_menu(self, global_pos) -> None:
        sel = self._selected_source()
        menu = QMenu(self)

        if sel is None:
            def _add_c(parent_menu: QMenu, label: str, action_key: str) -> None:
                act = QAction(label, menu)
                act.triggered.connect(lambda: self.canvas_action_requested.emit(action_key))
                parent_menu.addAction(act)

            _add_c(menu, "+  Add Source...", "add_source")
            q_menu = menu.addMenu("⚡  Quick Add Layer")
            _add_c(q_menu, "🖥  Display / Screen Capture", "quick_add:screen")
            _add_c(q_menu, "📷  Webcam / Camera", "quick_add:webcam")
            _add_c(q_menu, "🌐  Browser Source (Alerts / Chat)", "quick_add:browser")
            _add_c(q_menu, "▶  Video / Starting Soon", "quick_add:media")
            _add_c(q_menu, "T  Text Overlay", "quick_add:text")
            _add_c(q_menu, "🖼  Image / Logo", "quick_add:image")
            menu.addSeparator()
            act_grid = QAction("⊞  Hide Composition Grid" if self.show_grid else "⊞  Show Rule-of-Thirds Grid", menu)
            act_grid.triggered.connect(lambda: (setattr(self, "show_grid", not self.show_grid), self.update()))
            menu.addAction(act_grid)
            _add_c(menu, "⇆  Toggle Dual Stage", "toggle_studio_mode")
            _add_c(menu, "📱  Toggle 9:16 Vertical Mode", "toggle_vertical")
            menu.addSeparator()
            _add_c(menu, "📸  Take Screenshot", "take_snapshot")
            _add_c(menu, "⏪  Save Instant Replay", "save_replay")
            menu.addSeparator()
            _add_c(menu, "↶  Undo", "undo")
            _add_c(menu, "↷  Redo", "redo")
            menu.exec(global_pos)
            return

        def _add(parent_menu: QMenu, label: str, action_key: str) -> None:
            act = QAction(label, menu)
            act.triggered.connect(lambda: self.action_requested.emit(action_key, sel.id))
            parent_menu.addAction(act)

        if sel.source_type == "browser":
            _add(menu, "🔄  Reload Browser Page", "reload_browser")
            _add(menu, "🖱  Interact with Browser...", "interact_browser")
            menu.addSeparator()

        _add(menu, "⚙  Properties...", "properties")
        _add(menu, "✨  Filters && Effects...", "filters")
        fx_menu = menu.addMenu("⚡  Quick Add Effect")
        _add(fx_menu, "🟩  Green Screen (Chroma Key)", "quick_filter:chroma_key")
        _add(fx_menu, "⭕  Circle / Rounded Cam Mask", "quick_filter:shape_mask")
        _add(fx_menu, "🎨  Color Correction", "quick_filter:color_correction")
        _add(fx_menu, "🌫  Background Blur", "quick_filter:bg_blur")
        _add(fx_menu, "🎬  Cinematic Vignette", "quick_filter:vignette")
        _add(menu, "✎  Rename Source...", "rename")
        menu.addSeparator()

        t_menu = menu.addMenu("📐  Transform")
        _add(t_menu, "Fit to Screen", "fit_screen")
        _add(t_menu, "Stretch to Screen", "stretch_screen")
        _add(t_menu, "Center on Screen", "center_screen")
        _add(t_menu, "Rotate 90° CW", "rotate_cw")
        _add(t_menu, "Rotate 90° CCW", "rotate_ccw")
        _add(t_menu, "Reset Transform", "reset_transform")

        o_menu = menu.addMenu("↕  Order")
        _add(o_menu, "Move Up", "move_up")
        _add(o_menu, "Move Down", "move_down")
        _add(o_menu, "Move to Top", "move_top")
        _add(o_menu, "Move to Bottom", "move_bottom")

        menu.addSeparator()
        _add(menu, "🔓  Unlock Source" if sel.locked else "🔒  Lock Source", "toggle_lock")
        _add(menu, "🙈  Hide Source" if sel.visible else "👁  Show Source", "toggle_visible")
        _add(menu, "⧉  Duplicate Source", "duplicate")
        menu.addSeparator()
        _add(menu, "🗑  Remove Source", "remove")

        menu.exec(global_pos)
