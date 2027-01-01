"""OBS-style dialogs: Add Source, Source Properties, Filters (Chroma Key etc.), and Settings."""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pyobs.core.compositor import SceneCompositor
from pyobs.core.filters import apply_filters
from pyobs.core.sources import ScreenCaptureSource, WebcamSource, create_source_backend
from pyobs.models import (
    FilterConfig,
    FilterType,
    SourceConfig,
    SourceType,
    StudioProject,
)

SOURCE_CATALOG: List[Tuple[SourceType, str, str]] = [
    (SourceType.SCREEN, "Display Capture (Screen)", "Capture a desktop monitor in real time"),
    (SourceType.WEBCAM, "Video Capture Device (Webcam)", "Capture from a connected camera"),
    (SourceType.IMAGE, "Image", "PNG, JPG, WEBP overlay or background with alpha"),
    (SourceType.TEXT, "Text (Broadcast Overlay)", "Styled lower-thirds, titles, and banners"),
    (SourceType.COLOR, "Color Source", "Solid color or vertical gradient backdrop"),
    (SourceType.MEDIA, "Media Source (Video)", "Play local MP4 / MOV / MKV / WEBM video files"),
    (SourceType.TEST_PATTERN, "Broadcast Test Feed", "SMPTE bars, Studio Cam, or Green Screen test"),
]

STREAM_SERVICES: Dict[str, str] = {
    "Twitch": "rtmp://live.twitch.tv/app",
    "YouTube - RTMPS": "rtmps://a.rtmps.youtube.com/live2",
    "YouTube - RTMP": "rtmp://a.rtmp.youtube.com/live2",
    "Kick": "rtmps://fa723fc1b171.global-contribute.live-video.net/app",
    "Custom RTMP": "rtmp://localhost/live",
}


class ColorPickerButton(QPushButton):
    """Compact hex color swatch button that opens QColorDialog."""

    def __init__(self, initial_hex: str, on_change: Callable[[str], None], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._hex = initial_hex or "#ffffff"
        self._on_change = on_change
        self.setFixedHeight(26)
        self.clicked.connect(self._pick)
        self._refresh()

    def _refresh(self) -> None:
        self.setText(self._hex.upper())
        c = QColor(self._hex)
        lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        fg = "#111111" if lum > 150 else "#ffffff"
        self.setStyleSheet(
            f"QPushButton {{ background-color: {self._hex}; color: {fg}; "
            f"border: 1px solid #555c70; font-weight: 600; padding: 3px 10px; }}"
        )

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._hex), self, "Select Color")
        if chosen.isValid():
            self.set_hex(chosen.name())
            self._on_change(self._hex)

    def set_hex(self, hex_str: str) -> None:
        self._hex = hex_str
        self._refresh()


class AddSourceDialog(QDialog):
    """Dialog for picking a new source type and name."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Add Source")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select a source type to add to the active scene:"))

        self.list_widget = QListWidget()
        for stype, title, desc in SOURCE_CATALOG:
            item = QListWidgetItem(f"{title}  —  {desc}")
            item.setData(Qt.ItemDataRole.UserRole, stype)
            self.list_widget.addItem(item)
        self.list_widget.setCurrentRow(0)
        self.list_widget.currentRowChanged.connect(self._sync_default_name)
        self.list_widget.itemDoubleClicked.connect(lambda _: self.accept())
        layout.addWidget(self.list_widget)

        form = QFormLayout()
        self.name_edit = QLineEdit("Display Capture")
        form.addRow("Source Name:", self.name_edit)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._user_edited_name = False
        self.name_edit.textEdited.connect(lambda _: setattr(self, "_user_edited_name", True))
        self._sync_default_name(0)

    def _sync_default_name(self, row: int) -> None:
        if self._user_edited_name or row < 0 or row >= len(SOURCE_CATALOG):
            return
        self.name_edit.setText(SOURCE_CATALOG[row][1].split(" (")[0])

    def selected_source(self) -> Tuple[SourceType, str]:
        item = self.list_widget.currentItem()
        stype = item.data(Qt.ItemDataRole.UserRole) if item else SourceType.COLOR
        name = self.name_edit.text().strip() or stype.value.title()
        return stype, name


class SourcePropertiesDialog(QDialog):
    """Live properties & transform editor for any SourceConfig."""

    def __init__(self, source: SourceConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.source = source
        self._snapshot = copy.deepcopy(source.to_dict())
        self.setWindowTitle(f"Properties for '{source.name}'")
        self.setMinimumWidth(480)

        root = QVBoxLayout(self)

        # General name row
        top_form = QFormLayout()
        self.name_edit = QLineEdit(source.name)
        self.name_edit.textChanged.connect(lambda t: setattr(self.source, "name", t.strip() or self.source.name))
        top_form.addRow("Source Name:", self.name_edit)
        root.addLayout(top_form)

        # Source-specific group
        spec_box = QGroupBox("Source Settings")
        spec_form = QFormLayout(spec_box)
        self._build_type_fields(spec_form)
        root.addWidget(spec_box)

        # Transform group
        tf_box = QGroupBox("Transform & Blending")
        tf_form = QFormLayout(tf_box)

        pos_row = QHBoxLayout()
        self.x_spin = self._dbl(-4000, 4000, source.x, lambda v: setattr(self.source, "x", v))
        self.y_spin = self._dbl(-4000, 4000, source.y, lambda v: setattr(self.source, "y", v))
        pos_row.addWidget(QLabel("X:"))
        pos_row.addWidget(self.x_spin)
        pos_row.addWidget(QLabel("Y:"))
        pos_row.addWidget(self.y_spin)
        tf_form.addRow("Position:", pos_row)

        sz_row = QHBoxLayout()
        self.w_spin = self._dbl(16, 7680, source.width, lambda v: setattr(self.source, "width", v))
        self.h_spin = self._dbl(16, 4320, source.height, lambda v: setattr(self.source, "height", v))
        sz_row.addWidget(QLabel("W:"))
        sz_row.addWidget(self.w_spin)
        sz_row.addWidget(QLabel("H:"))
        sz_row.addWidget(self.h_spin)
        tf_form.addRow("Size:", sz_row)

        self.rot_spin = self._dbl(-360, 360, source.rotation, lambda v: setattr(self.source, "rotation", v))
        self.rot_spin.setSuffix(" °")
        tf_form.addRow("Rotation:", self.rot_spin)

        op_row = QHBoxLayout()
        self.op_slider = QSlider(Qt.Orientation.Horizontal)
        self.op_slider.setRange(0, 100)
        self.op_slider.setValue(int(round(source.opacity * 100)))
        op_lbl = QLabel(f"{self.op_slider.value()}%")

        def _on_op(val: int):
            self.source.opacity = val / 100.0
            op_lbl.setText(f"{val}%")

        self.op_slider.valueChanged.connect(_on_op)
        op_row.addWidget(self.op_slider, 1)
        op_row.addWidget(op_lbl)
        tf_form.addRow("Opacity:", op_row)
        root.addWidget(tf_box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self._cancel_and_revert)
        root.addWidget(buttons)

    @staticmethod
    def _dbl(lo: float, hi: float, val: float, cb: Callable[[float], None]) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(1)
        sp.setValue(float(val))
        sp.valueChanged.connect(cb)
        return sp

    def _set_setting(self, key: str, value) -> None:
        self.source.settings[key] = value

    def _build_type_fields(self, form: QFormLayout) -> None:
        st = self.source.source_type
        s = self.source.settings

        if st == SourceType.SCREEN.value:
            combo = QComboBox()
            monitors = ScreenCaptureSource.list_monitors()
            if monitors:
                for m in monitors:
                    label = "All Monitors (Combined)" if m["index"] == 0 else f"Monitor {m['index']} ({m['width']}x{m['height']})"
                    combo.addItem(label, m["index"])
            else:
                for idx in (1, 0, 2):
                    combo.addItem(f"Monitor {idx}", idx)
            cur = int(s.get("monitor_index", 1))
            i = combo.findData(cur)
            if i >= 0:
                combo.setCurrentIndex(i)
            combo.currentIndexChanged.connect(lambda _: self._set_setting("monitor_index", int(combo.currentData())))
            form.addRow("Display:", combo)

        elif st == SourceType.WEBCAM.value:
            dev_spin = QSpinBox()
            dev_spin.setRange(0, 10)
            dev_spin.setValue(int(s.get("device_index", 0)))
            dev_spin.valueChanged.connect(lambda v: self._set_setting("device_index", v))

            res_combo = QComboBox()
            presets = [(1920, 1080), (1280, 720), (854, 480), (640, 480)]
            for w, h in presets:
                res_combo.addItem(f"{w}x{h}", (w, h))
            cur_res = (int(s.get("width", 1280)), int(s.get("height", 720)))
            idx = res_combo.findData(cur_res)
            if idx >= 0:
                res_combo.setCurrentIndex(idx)

            def _on_res(_):
                w, h = res_combo.currentData()
                self._set_setting("width", w)
                self._set_setting("height", h)

            res_combo.currentIndexChanged.connect(_on_res)
            form.addRow("Camera Index:", dev_spin)
            form.addRow("Capture Resolution:", res_combo)

        elif st == SourceType.IMAGE.value:
            path_row = QHBoxLayout()
            path_edit = QLineEdit(str(s.get("path", "")))
            path_edit.textChanged.connect(lambda t: self._set_setting("path", t))
            browse = QPushButton("Browse...")

            def _browse():
                fn, _ = QFileDialog.getOpenFileName(
                    self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)"
                )
                if fn:
                    path_edit.setText(fn)

            browse.clicked.connect(_browse)
            path_row.addWidget(path_edit, 1)
            path_row.addWidget(browse)
            form.addRow("Image File:", path_row)

            aspect_cb = QCheckBox("Maintain original aspect ratio")
            aspect_cb.setChecked(bool(s.get("keep_aspect", True)))
            aspect_cb.toggled.connect(lambda v: self._set_setting("keep_aspect", v))
            form.addRow("", aspect_cb)

        elif st == SourceType.TEXT.value:
            txt = QPlainTextEdit(str(s.get("text", "LIVE")))
            txt.setFixedHeight(78)
            txt.textChanged.connect(lambda: self._set_setting("text", txt.toPlainText()))
            form.addRow("Text:", txt)

            fsize = QSpinBox()
            fsize.setRange(10, 220)
            fsize.setValue(int(s.get("font_size", 48)))
            fsize.valueChanged.connect(lambda v: self._set_setting("font_size", v))
            form.addRow("Font Size:", fsize)

            align = QComboBox()
            for a in ("left", "center", "right"):
                align.addItem(a.title(), a)
            idx = align.findData(str(s.get("align", "center")))
            if idx >= 0:
                align.setCurrentIndex(idx)
            align.currentIndexChanged.connect(lambda _: self._set_setting("align", align.currentData()))
            form.addRow("Alignment:", align)

            bold_cb = QCheckBox("Bold typography")
            bold_cb.setChecked(bool(s.get("bold", True)))
            bold_cb.toggled.connect(lambda v: self._set_setting("bold", v))
            form.addRow("", bold_cb)

            fg_btn = ColorPickerButton(str(s.get("color", "#ffffff")), lambda c: self._set_setting("color", c))
            bg_btn = ColorPickerButton(str(s.get("bg_color", "#000000")), lambda c: self._set_setting("bg_color", c))
            out_btn = ColorPickerButton(str(s.get("outline_color", "#000000")), lambda c: self._set_setting("outline_color", c))
            form.addRow("Text Color:", fg_btn)
            form.addRow("Background Color:", bg_btn)

            bg_op = QSlider(Qt.Orientation.Horizontal)
            bg_op.setRange(0, 100)
            bg_op.setValue(int(round(float(s.get("bg_opacity", 0.45)) * 100)))
            bg_op.valueChanged.connect(lambda v: self._set_setting("bg_opacity", v / 100.0))
            form.addRow("Background Opacity:", bg_op)

            form.addRow("Outline Color:", out_btn)
            out_w = QSpinBox()
            out_w.setRange(0, 12)
            out_w.setValue(int(s.get("outline_width", 2)))
            out_w.valueChanged.connect(lambda v: self._set_setting("outline_width", v))
            form.addRow("Outline Width:", out_w)

        elif st == SourceType.COLOR.value:
            c1 = ColorPickerButton(str(s.get("color", "#1d2b44")), lambda c: self._set_setting("color", c))
            grad_cb = QCheckBox("Enable vertical gradient")
            grad_cb.setChecked(bool(s.get("gradient", False)))
            c2 = ColorPickerButton(str(s.get("color2", "#0e1525")), lambda c: self._set_setting("color2", c))
            c2.setEnabled(grad_cb.isChecked())

            def _on_grad(v: bool):
                self._set_setting("gradient", v)
                c2.setEnabled(v)

            grad_cb.toggled.connect(_on_grad)
            form.addRow("Primary Color:", c1)
            form.addRow("", grad_cb)
            form.addRow("Secondary Color:", c2)

        elif st == SourceType.MEDIA.value:
            path_row = QHBoxLayout()
            path_edit = QLineEdit(str(s.get("path", "")))
            path_edit.textChanged.connect(lambda t: self._set_setting("path", t))
            browse = QPushButton("Browse...")

            def _browse():
                fn, _ = QFileDialog.getOpenFileName(
                    self, "Select Video File", "", "Videos (*.mp4 *.mkv *.mov *.avi *.webm *.flv)"
                )
                if fn:
                    path_edit.setText(fn)

            browse.clicked.connect(_browse)
            path_row.addWidget(path_edit, 1)
            path_row.addWidget(browse)
            form.addRow("Video File:", path_row)

            loop_cb = QCheckBox("Loop playback")
            loop_cb.setChecked(bool(s.get("loop", True)))
            loop_cb.toggled.connect(lambda v: self._set_setting("loop", v))
            form.addRow("", loop_cb)

            spd = self._dbl(0.25, 4.0, float(s.get("speed", 1.0)), lambda v: self._set_setting("speed", v))
            spd.setSingleStep(0.25)
            spd.setSuffix("x")
            form.addRow("Playback Speed:", spd)

        elif st == SourceType.TEST_PATTERN.value:
            mode_combo = QComboBox()
            mode_combo.addItem("SMPTE Color Bars + Timecode", "smpte")
            mode_combo.addItem("Studio Camera Placeholder", "studio_cam")
            mode_combo.addItem("Green Screen Subject (Chroma Key Test)", "green_screen")
            idx = mode_combo.findData(str(s.get("mode", "smpte")))
            if idx >= 0:
                mode_combo.setCurrentIndex(idx)
            mode_combo.currentIndexChanged.connect(lambda _: self._set_setting("mode", mode_combo.currentData()))
            form.addRow("Pattern Mode:", mode_combo)

            lbl_edit = QLineEdit(str(s.get("label", "PYOBS STUDIO")))
            lbl_edit.textChanged.connect(lambda t: self._set_setting("label", t))
            form.addRow("Overlay Label:", lbl_edit)

            clk_cb = QCheckBox("Show live broadcast timecode")
            clk_cb.setChecked(bool(s.get("show_clock", True)))
            clk_cb.toggled.connect(lambda v: self._set_setting("show_clock", v))
            form.addRow("", clk_cb)

    def _cancel_and_revert(self) -> None:
        restored = SourceConfig.from_dict(self._snapshot)
        self.source.name = restored.name
        self.source.x = restored.x
        self.source.y = restored.y
        self.source.width = restored.width
        self.source.height = restored.height
        self.source.rotation = restored.rotation
        self.source.opacity = restored.opacity
        self.source.settings = restored.settings
        self.reject()


class FiltersDialog(QDialog):
    """OBS-style Effect Filters manager with live filtered preview (including Chroma Key)."""

    def __init__(self, source: SourceConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.source = source
        self.setWindowTitle(f"Filters for '{source.name}'")
        self.resize(780, 520)

        # Dedicated preview backend so user sees Chroma Key alpha checkerboard live
        self._preview_backend = create_source_backend(source)
        self._checker = self._make_checkerboard(420, 236)

        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left pane: filter list + toolbar
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 4, 0)
        left_lay.addWidget(QLabel("Effect Filters (applied top to bottom):"))

        self.filter_list = QListWidget()
        self.filter_list.currentRowChanged.connect(self._on_select_filter)
        self.filter_list.itemChanged.connect(self._on_item_checked)
        left_lay.addWidget(self.filter_list, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        add_btn = QPushButton("+ Add")
        add_btn.setObjectName("toolBtn")
        add_btn.clicked.connect(self._show_add_menu)
        rem_btn = QPushButton("−")
        rem_btn.setObjectName("toolBtn")
        rem_btn.clicked.connect(self._remove_filter)
        up_btn = QPushButton("▲")
        up_btn.setObjectName("toolBtn")
        up_btn.clicked.connect(lambda: self._move_filter(-1))
        dn_btn = QPushButton("▼")
        dn_btn.setObjectName("toolBtn")
        dn_btn.clicked.connect(lambda: self._move_filter(1))
        btn_row.addWidget(add_btn)
        btn_row.addWidget(rem_btn)
        btn_row.addWidget(up_btn)
        btn_row.addWidget(dn_btn)
        btn_row.addStretch(1)
        left_lay.addLayout(btn_row)
        splitter.addWidget(left)

        # Right pane: live preview + parameter editor
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(6, 0, 0, 0)

        self.preview_lbl = QLabel()
        self.preview_lbl.setFixedSize(420, 236)
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setStyleSheet("background-color: #111319; border: 1px solid #353b4d;")
        right_lay.addWidget(self.preview_lbl, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.params_box = QGroupBox("Filter Parameters")
        self.params_layout = QFormLayout(self.params_box)
        right_lay.addWidget(self.params_box, 1)
        splitter.addWidget(right)
        splitter.setSizes([260, 500])

        root.addWidget(splitter, 1)

        close_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_box.rejected.connect(self.accept)
        root.addWidget(close_box)

        self._rebuild_list()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_preview)
        self._timer.start(66)

    @staticmethod
    def _make_checkerboard(w: int, h: int, cell: int = 12) -> np.ndarray:
        yy, xx = np.indices((h, w))
        board = ((xx // cell) + (yy // cell)) % 2
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[board == 0] = (54, 58, 70)
        img[board == 1] = (34, 37, 46)
        return img

    def _refresh_preview(self) -> None:
        w, h = 420, 236
        frame = self._preview_backend.get_frame(w, h)
        if frame is None:
            return
        filtered = apply_filters(frame, self.source.filters)
        if filtered.shape[1] != w or filtered.shape[0] != h:
            filtered = cv2.resize(filtered, (w, h), interpolation=cv2.INTER_LINEAR)

        # Alpha-composite over transparency checkerboard so Chroma Key is crystal clear
        alpha = (filtered[:, :, 3:4].astype(np.float32)) / 255.0
        comp_bgr = filtered[:, :, :3].astype(np.float32) * alpha + self._checker.astype(np.float32) * (1.0 - alpha)
        rgb = cv2.cvtColor(np.clip(comp_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        self.preview_lbl.setPixmap(QPixmap.fromImage(qimg))

    def _rebuild_list(self, select_row: int = 0) -> None:
        self.filter_list.blockSignals(True)
        self.filter_list.clear()
        for flt in self.source.filters:
            item = QListWidgetItem(flt.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if flt.enabled else Qt.CheckState.Unchecked)
            self.filter_list.addItem(item)
        self.filter_list.blockSignals(False)
        if self.source.filters:
            row = max(0, min(select_row, len(self.source.filters) - 1))
            self.filter_list.setCurrentRow(row)
            self._build_params_ui(self.source.filters[row])
        else:
            self._clear_params_ui("Click '+ Add' to attach Chroma Key, Color Correction, Blur, etc.")

    def _on_item_checked(self, item: QListWidgetItem) -> None:
        row = self.filter_list.row(item)
        if 0 <= row < len(self.source.filters):
            self.source.filters[row].enabled = item.checkState() == Qt.CheckState.Checked

    def _on_select_filter(self, row: int) -> None:
        if 0 <= row < len(self.source.filters):
            self._build_params_ui(self.source.filters[row])
        else:
            self._clear_params_ui("Select a filter to edit its parameters.")

    def _show_add_menu(self) -> None:
        menu = QMenu(self)
        choices = [
            (FilterType.CHROMA_KEY, "Chroma Key (Green / Blue Screen)"),
            (FilterType.COLOR_CORRECTION, "Color Correction"),
            (FilterType.BLUR, "Gaussian Blur"),
            (FilterType.SHARPEN, "Sharpen"),
            (FilterType.CROP, "Crop / Pad"),
            (FilterType.FLIP, "Flip / Mirror"),
            (FilterType.VIGNETTE, "Vignette"),
        ]
        actions = {}
        for ftype, label in choices:
            actions[menu.addAction(label)] = ftype
        chosen = menu.exec(self.cursor().pos())
        if chosen in actions:
            flt = FilterConfig.create_default(actions[chosen])
            self.source.filters.append(flt)
            self._rebuild_list(len(self.source.filters) - 1)

    def _remove_filter(self) -> None:
        row = self.filter_list.currentRow()
        if 0 <= row < len(self.source.filters):
            self.source.filters.pop(row)
            self._rebuild_list(max(0, row - 1))

    def _move_filter(self, delta: int) -> None:
        row = self.filter_list.currentRow()
        nxt = row + delta
        if 0 <= row < len(self.source.filters) and 0 <= nxt < len(self.source.filters):
            self.source.filters[row], self.source.filters[nxt] = (
                self.source.filters[nxt],
                self.source.filters[row],
            )
            self._rebuild_list(nxt)

    def _clear_params_ui(self, placeholder: str = "") -> None:
        while self.params_layout.rowCount() > 0:
            self.params_layout.removeRow(0)
        if placeholder:
            lbl = QLabel(placeholder)
            lbl.setStyleSheet("color: #8c95ad;")
            self.params_layout.addRow(lbl)

    def _add_slider(
        self,
        label: str,
        flt: FilterConfig,
        key: str,
        min_val: float,
        max_val: float,
        scale: float = 1.0,
        suffix: str = "",
    ) -> None:
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(int(round(min_val * scale)), int(round(max_val * scale)))
        cur = float(flt.params.get(key, min_val))
        slider.setValue(int(round(cur * scale)))
        val_lbl = QLabel(f"{cur:.2f}{suffix}" if scale > 1 else f"{int(round(cur))}{suffix}")
        val_lbl.setMinimumWidth(52)

        def _on_val(iv: int):
            v = iv / scale if scale > 1 else iv
            flt.params[key] = v
            val_lbl.setText(f"{v:.2f}{suffix}" if scale > 1 else f"{int(v)}{suffix}")

        slider.valueChanged.connect(_on_val)
        row.addWidget(slider, 1)
        row.addWidget(val_lbl)
        self.params_layout.addRow(label, row)

    def _build_params_ui(self, flt: FilterConfig) -> None:
        self._clear_params_ui()
        ft = flt.filter_type
        self.params_box.setTitle(f"Parameters — {flt.name}")

        if ft == FilterType.CHROMA_KEY.value:
            color_row = QHBoxLayout()
            picker = ColorPickerButton(
                str(flt.params.get("key_color", "#00ff00")),
                lambda c: flt.params.__setitem__("key_color", c),
            )
            color_row.addWidget(picker)
            for label, hx in (("Green", "#00ff00"), ("Blue", "#0000ff"), ("Magenta", "#ff00ff")):
                b = QPushButton(label)
                b.setObjectName("toolBtn")

                def _set(hex_c=hx):
                    flt.params["key_color"] = hex_c
                    picker.set_hex(hex_c)

                b.clicked.connect(_set)
                color_row.addWidget(b)
            self.params_layout.addRow("Key Color:", color_row)
            self._add_slider("Similarity:", flt, "similarity", 1, 100, 1)
            self._add_slider("Smoothness:", flt, "smoothness", 0, 100, 1)
            self._add_slider("Spill Reduction:", flt, "spill_reduction", 0, 100, 1)

        elif ft == FilterType.COLOR_CORRECTION.value:
            self._add_slider("Brightness:", flt, "brightness", -1.0, 1.0, 100)
            self._add_slider("Contrast:", flt, "contrast", 0.0, 3.0, 100)
            self._add_slider("Saturation:", flt, "saturation", 0.0, 3.0, 100)
            self._add_slider("Gamma:", flt, "gamma", 0.2, 3.0, 100)
            self._add_slider("Hue Shift:", flt, "hue_shift", -180, 180, 1, "°")
            self._add_slider("Opacity:", flt, "opacity", 0.0, 1.0, 100)

        elif ft == FilterType.BLUR.value:
            self._add_slider("Blur Radius:", flt, "strength", 1, 51, 1, " px")

        elif ft == FilterType.SHARPEN.value:
            self._add_slider("Sharpen Amount:", flt, "amount", 0.0, 3.0, 100)

        elif ft == FilterType.CROP.value:
            for side in ("left", "right", "top", "bottom"):
                sp = QSpinBox()
                sp.setRange(0, 2000)
                sp.setSuffix(" px")
                sp.setValue(int(flt.params.get(side, 0)))
                sp.valueChanged.connect(lambda v, k=side: flt.params.__setitem__(k, v))
                self.params_layout.addRow(f"Crop {side.title()}:", sp)

        elif ft == FilterType.FLIP.value:
            h_cb = QCheckBox("Flip Horizontal (Mirror)")
            h_cb.setChecked(bool(flt.params.get("horizontal", True)))
            h_cb.toggled.connect(lambda v: flt.params.__setitem__("horizontal", v))
            v_cb = QCheckBox("Flip Vertical")
            v_cb.setChecked(bool(flt.params.get("vertical", False)))
            v_cb.toggled.connect(lambda v: flt.params.__setitem__("vertical", v))
            self.params_layout.addRow("", h_cb)
            self.params_layout.addRow("", v_cb)

        elif ft == FilterType.VIGNETTE.value:
            self._add_slider("Vignette Strength:", flt, "strength", 0.0, 1.0, 100)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._preview_backend.close()
        super().closeEvent(event)

    def accept(self) -> None:
        self._timer.stop()
        self._preview_backend.close()
        super().accept()


class SettingsDialog(QDialog):
    """Tabbed OBS-style Studio Settings dialog (Stream, Output, Video, Audio, Hotkeys)."""

    def __init__(self, project: StudioProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("PyOBS Studio Settings")
        self.resize(620, 480)

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_stream_tab()
        self._build_output_tab()
        self._build_video_tab()
        self._build_audio_tab()
        self._build_hotkeys_tab()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._apply_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _build_stream_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        st = self.project.stream

        self.stream_service = QComboBox()
        for name in STREAM_SERVICES:
            self.stream_service.addItem(name)
        idx = self.stream_service.findText(st.service)
        if idx >= 0:
            self.stream_service.setCurrentIndex(idx)

        self.stream_url = QLineEdit(st.server_url)
        self.stream_service.currentTextChanged.connect(
            lambda svc: self.stream_url.setText(STREAM_SERVICES.get(svc, self.stream_url.text()))
        )

        key_row = QHBoxLayout()
        self.stream_key = QLineEdit(st.stream_key)
        self.stream_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.stream_key.setPlaceholderText("Paste your Twitch / YouTube / RTMP stream key")
        show_btn = QPushButton("Show")
        show_btn.setCheckable(True)
        show_btn.toggled.connect(
            lambda c: (
                self.stream_key.setEchoMode(QLineEdit.EchoMode.Normal if c else QLineEdit.EchoMode.Password),
                show_btn.setText("Hide" if c else "Show"),
            )
        )
        key_row.addWidget(self.stream_key, 1)
        key_row.addWidget(show_btn)

        self.stream_vbr = QSpinBox()
        self.stream_vbr.setRange(500, 30000)
        self.stream_vbr.setSingleStep(500)
        self.stream_vbr.setSuffix(" kbps")
        self.stream_vbr.setValue(st.video_bitrate_kbps)

        self.stream_abr = QComboBox()
        for br in (96, 128, 160, 192, 256, 320):
            self.stream_abr.addItem(f"{br} kbps", br)
        ai = self.stream_abr.findData(st.audio_bitrate_kbps)
        if ai >= 0:
            self.stream_abr.setCurrentIndex(ai)

        self.stream_preset = QComboBox()
        for p in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium"):
            self.stream_preset.addItem(p)
        self.stream_preset.setCurrentText(st.preset)

        self.stream_keyint = QSpinBox()
        self.stream_keyint.setRange(1, 10)
        self.stream_keyint.setSuffix(" sec")
        self.stream_keyint.setValue(st.keyframe_interval_sec)

        form.addRow("Service:", self.stream_service)
        form.addRow("Server URL:", self.stream_url)
        form.addRow("Stream Key:", key_row)
        form.addRow("Video Bitrate:", self.stream_vbr)
        form.addRow("Audio Bitrate:", self.stream_abr)
        form.addRow("Encoder Preset:", self.stream_preset)
        form.addRow("Keyframe Interval:", self.stream_keyint)
        self.tabs.addTab(tab, "Stream")

    def _build_output_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        rec = self.project.recording

        dir_row = QHBoxLayout()
        self.rec_dir = QLineEdit(rec.output_dir)
        browse = QPushButton("Browse...")

        def _pick_dir():
            d = QFileDialog.getExistingDirectory(self, "Select Recordings Folder", self.rec_dir.text())
            if d:
                self.rec_dir.setText(d)

        browse.clicked.connect(_pick_dir)
        dir_row.addWidget(self.rec_dir, 1)
        dir_row.addWidget(browse)

        self.rec_format = QComboBox()
        for fmt in ("mp4", "mkv", "mov", "flv"):
            self.rec_format.addItem(fmt.upper(), fmt)
        fi = self.rec_format.findData(rec.container)
        if fi >= 0:
            self.rec_format.setCurrentIndex(fi)

        self.rec_codec = QComboBox()
        for c in ("libx264", "libx265", "h264_nvenc", "h264_vaapi"):
            self.rec_codec.addItem(c)
        self.rec_codec.setCurrentText(rec.video_codec)

        self.rec_preset = QComboBox()
        for p in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium"):
            self.rec_preset.addItem(p)
        self.rec_preset.setCurrentText(rec.preset)

        self.rec_vbr = QSpinBox()
        self.rec_vbr.setRange(1000, 50000)
        self.rec_vbr.setSingleStep(500)
        self.rec_vbr.setSuffix(" kbps")
        self.rec_vbr.setValue(rec.video_bitrate_kbps)

        self.rec_abr = QComboBox()
        for br in (128, 160, 192, 256, 320):
            self.rec_abr.addItem(f"{br} kbps", br)
        ai = self.rec_abr.findData(rec.audio_bitrate_kbps)
        if ai >= 0:
            self.rec_abr.setCurrentIndex(ai)

        self.rec_pattern = QLineEdit(rec.filename_pattern)

        form.addRow("Recording Path:", dir_row)
        form.addRow("Recording Format:", self.rec_format)
        form.addRow("Video Encoder:", self.rec_codec)
        form.addRow("Encoder Preset:", self.rec_preset)
        form.addRow("Video Bitrate:", self.rec_vbr)
        form.addRow("Audio Bitrate:", self.rec_abr)
        form.addRow("Filename Pattern:", self.rec_pattern)
        self.tabs.addTab(tab, "Output (Recording)")

    def _build_video_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        v = self.project.video

        res_list = [(2560, 1440), (1920, 1080), (1280, 720), (854, 480), (640, 360)]
        self.canvas_res = QComboBox()
        self.output_res = QComboBox()
        for w, h in res_list:
            self.canvas_res.addItem(f"{w}x{h}", (w, h))
            self.output_res.addItem(f"{w}x{h}", (w, h))

        ci = self.canvas_res.findData((v.canvas_width, v.canvas_height))
        if ci >= 0:
            self.canvas_res.setCurrentIndex(ci)
        oi = self.output_res.findData((v.output_width, v.output_height))
        if oi >= 0:
            self.output_res.setCurrentIndex(oi)

        self.fps_combo = QComboBox()
        for fps in (24, 30, 48, 60):
            self.fps_combo.addItem(f"{fps} FPS", fps)
        fi = self.fps_combo.findData(v.fps)
        if fi >= 0:
            self.fps_combo.setCurrentIndex(fi)

        form.addRow("Base (Canvas) Resolution:", self.canvas_res)
        form.addRow("Output (Scaled) Resolution:", self.output_res)
        form.addRow("Common FPS Values:", self.fps_combo)
        self.tabs.addTab(tab, "Video")

    def _build_audio_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        a = self.project.audio

        self.sr_combo = QComboBox()
        for sr in (44100, 48000):
            self.sr_combo.addItem(f"{sr} Hz", sr)
        si = self.sr_combo.findData(a.sample_rate)
        if si >= 0:
            self.sr_combo.setCurrentIndex(si)

        self.ch_combo = QComboBox()
        self.ch_combo.addItem("Stereo (2 ch)", 2)
        self.ch_combo.addItem("Mono (1 ch)", 1)
        ci = self.ch_combo.findData(a.channels)
        if ci >= 0:
            self.ch_combo.setCurrentIndex(ci)

        form.addRow("Sample Rate:", self.sr_combo)
        form.addRow("Channels:", self.ch_combo)
        self.tabs.addTab(tab, "Audio")

    def _build_hotkeys_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        hk = self.project.hotkeys

        self.hk_rec = QKeySequenceEdit(QKeySequence(hk.toggle_recording))
        self.hk_stream = QKeySequenceEdit(QKeySequence(hk.toggle_streaming))
        self.hk_studio = QKeySequenceEdit(QKeySequence(hk.toggle_studio_mode))
        self.hk_trans = QKeySequenceEdit(QKeySequence(hk.trigger_transition))
        self.hk_mute = QKeySequenceEdit(QKeySequence(hk.mute_all))

        form.addRow("Start / Stop Recording:", self.hk_rec)
        form.addRow("Start / Stop Streaming:", self.hk_stream)
        form.addRow("Toggle Studio Mode:", self.hk_studio)
        form.addRow("Studio Mode Transition:", self.hk_trans)
        form.addRow("Mute / Unmute All Audio:", self.hk_mute)
        self.tabs.addTab(tab, "Hotkeys")

    def _apply_and_accept(self) -> None:
        st = self.project.stream
        st.service = self.stream_service.currentText()
        st.server_url = self.stream_url.text().strip()
        st.stream_key = self.stream_key.text().strip()
        st.video_bitrate_kbps = self.stream_vbr.value()
        st.audio_bitrate_kbps = int(self.stream_abr.currentData())
        st.preset = self.stream_preset.currentText()
        st.keyframe_interval_sec = self.stream_keyint.value()

        rec = self.project.recording
        rec.output_dir = self.rec_dir.text().strip()
        rec.container = str(self.rec_format.currentData())
        rec.video_codec = self.rec_codec.currentText()
        rec.preset = self.rec_preset.currentText()
        rec.video_bitrate_kbps = self.rec_vbr.value()
        rec.audio_bitrate_kbps = int(self.rec_abr.currentData())
        rec.filename_pattern = self.rec_pattern.text().strip() or "recording_%Y-%m-%d_%H-%M-%S"

        v = self.project.video
        v.canvas_width, v.canvas_height = self.canvas_res.currentData()
        v.output_width, v.output_height = self.output_res.currentData()
        v.fps = int(self.fps_combo.currentData())

        a = self.project.audio
        a.sample_rate = int(self.sr_combo.currentData())
        a.channels = int(self.ch_combo.currentData())

        hk = self.project.hotkeys
        hk.toggle_recording = self.hk_rec.keySequence().toString()
        hk.toggle_streaming = self.hk_stream.keySequence().toString()
        hk.toggle_studio_mode = self.hk_studio.keySequence().toString()
        hk.trigger_transition = self.hk_trans.keySequence().toString()
        hk.mute_all = self.hk_mute.keySequence().toString()

        self.accept()
