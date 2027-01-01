"""Crust-inspired Clips Gallery, Inline Lossless Video Trimmer, and Screenshots Gallery."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from typing import List, Optional, Set

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from pyobs.core.clips import (
    MediaItem,
    copy_file_to_clipboard,
    list_categories,
    prepare_discord_copy,
    scan_clips,
    scan_screenshots,
    trim_video_lossless,
)
from pyobs.core.compressor import probe_video_info
from pyobs.ui.widgets import DualRangeSlider


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    r = sec - m * 60
    return f"{m}:{r:04.1f}"


def _open_folder(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    try:
        if sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", folder])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        elif os.name == "nt":
            os.startfile(folder)  # type: ignore[attr-defined]
    except Exception:
        pass


class _DiscordCopyWorker(QThread):
    done = pyqtSignal(str, bool)
    failed = pyqtSignal(str)

    def __init__(self, path: str, max_mb: float):
        super().__init__()
        self.path = path
        self.max_mb = max_mb

    def run(self) -> None:
        try:
            ready, compressed = prepare_discord_copy(self.path, max_mb=self.max_mb)
            self.done.emit(ready, compressed)
        except Exception as exc:
            self.failed.emit(str(exc))


class ClipTrimmerWidget(QWidget):
    """Crust-style inline video player + dual-handle lossless FFmpeg trimmer."""

    back_requested = pyqtSignal()
    clip_saved = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._path = ""
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps = 30.0
        self._duration = 10.0
        self._orig_size_mb = 1.0
        self._cur_sec = 0.0
        self._playing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        title = QLabel("Trim clip")
        title.setObjectName("pageTitle")
        self.file_lbl = QLabel("")
        self.file_lbl.setStyleSheet("color: #8e99b3;")
        hdr.addWidget(title)
        hdr.addWidget(self.file_lbl, 1)
        root.addLayout(hdr)

        # Video viewport
        self.video_lbl = QLabel("Loading video...")
        self.video_lbl.setMinimumHeight(340)
        self.video_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_lbl.setStyleSheet("background-color: #080b12; border-radius: 12px; border: 1px solid #262f45;")
        self.video_lbl.mousePressEvent = lambda _e: self.toggle_play()
        root.addWidget(self.video_lbl, 1)

        # Time & size estimation readout
        info_row = QHBoxLayout()
        self.lbl_start = QLabel("0:00.0")
        self.lbl_mid = QLabel("0:10.0 long, about 0 MB")
        self.lbl_mid.setStyleSheet("color: #8e99b3; font-weight: 600;")
        self.lbl_mid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_end = QLabel("0:10.0")
        self.lbl_end.setAlignment(Qt.AlignmentFlag.AlignRight)
        info_row.addWidget(self.lbl_start)
        info_row.addWidget(self.lbl_mid, 1)
        info_row.addWidget(self.lbl_end)
        root.addLayout(info_row)

        self.scrubber = DualRangeSlider(duration_sec=10.0)
        self.scrubber.range_changed.connect(self._on_range_changed)
        self.scrubber.seek_requested.connect(self._seek_to)
        root.addWidget(self.scrubber)

        # Bottom controls
        foot = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.clicked.connect(self.toggle_play)
        tip = QLabel("Drag the white handles to trim. Space plays/pauses. Saves losslessly in ~1 second.")
        tip.setStyleSheet("color: #8e99b3; font-size: 12px;")

        btn_back = QPushButton("Back")
        btn_back.clicked.connect(self._go_back)

        self.btn_save = QPushButton("Save clip")
        self.btn_save.setObjectName("accentActionBtn")
        self.btn_save.clicked.connect(self._save_trimmed)

        foot.addWidget(self.play_btn)
        foot.addWidget(tip, 1)
        foot.addWidget(btn_back)
        foot.addWidget(self.btn_save)
        root.addLayout(foot)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_play_tick)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def load_video(self, path: str) -> None:
        self._stop_playback()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self._path = path
        self.file_lbl.setText(os.path.basename(path))
        info = probe_video_info(path)
        self._duration = max(0.5, info.duration_sec)
        self._orig_size_mb = max(0.1, info.size_mb)

        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            self._fps = fps if fps and 5.0 <= fps <= 240.0 else 30.0
            self._cap = cap
        else:
            cap.release()
        self.scrubber.set_duration(self._duration)
        self._on_range_changed(0.0, self._duration)
        self._seek_to(0.0)
        self.setFocus()

    def _render_frame(self, bgr) -> None:
        if bgr is None or bgr.size == 0:
            return
        h, w = bgr.shape[:2]
        tw = max(320, self.video_lbl.width() - 8)
        th = max(180, self.video_lbl.height() - 8)
        scale = min(tw / w, th / h)
        if abs(scale - 1.0) > 0.01:
            bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        bgr = np.ascontiguousarray(bgr[:, :, :3])
        h, w = bgr.shape[:2]
        qimg = QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888)
        self.video_lbl.setPixmap(QPixmap.fromImage(qimg))

    def cleanup(self) -> None:
        self._stop_playback()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def hideEvent(self, event) -> None:
        self._stop_playback()
        super().hideEvent(event)

    def _seek_to(self, sec: float) -> None:
        self._cur_sec = max(0.0, min(self._duration, sec))
        if self._cap is not None and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_POS_MSEC, self._cur_sec * 1000.0)
            ok, frame = self._cap.read()
            if ok:
                self._render_frame(frame)
        self.scrubber.set_playhead(self._cur_sec)

    def _on_range_changed(self, s: float, e: float) -> None:
        self.lbl_start.setText(_fmt_time(s))
        self.lbl_end.setText(_fmt_time(e))
        span = max(0.1, e - s)
        est_mb = self._orig_size_mb * (span / max(0.1, self._duration))
        self.lbl_mid.setText(f"{_fmt_time(span)} long, about {est_mb:.1f} MB")

    def toggle_play(self) -> None:
        if self._playing:
            self._stop_playback()
        else:
            s, e = self.scrubber.values()
            if self._cur_sec < s or self._cur_sec >= e - 0.08:
                self._seek_to(s)
            self._playing = True
            self.play_btn.setText("⏸  Pause")
            self._timer.start(max(16, int(1000.0 / min(60.0, self._fps))))

    def _stop_playback(self) -> None:
        self._playing = False
        self._timer.stop()
        self.play_btn.setText("▶  Play")

    def _on_play_tick(self) -> None:
        if not self._playing or self._cap is None:
            return
        s, e = self.scrubber.values()
        ok, frame = self._cap.read()
        pos_sec = (self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        if not ok or pos_sec >= e:
            self._seek_to(s)
            self._stop_playback()
            return
        self._cur_sec = pos_sec
        self.scrubber.set_playhead(pos_sec)
        self._render_frame(frame)

    def _save_trimmed(self) -> None:
        self._stop_playback()
        s, e = self.scrubber.values()
        try:
            out = trim_video_lossless(self._path, s, e)
            self.clip_saved.emit(out)
            self._go_back()
        except Exception as exc:
            QMessageBox.critical(self, "Trim Error", str(exc))

    def _go_back(self) -> None:
        self._stop_playback()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.back_requested.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            self.toggle_play()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._go_back()
            return
        super().keyPressEvent(event)


class ClipsGalleryPage(QWidget):
    """Crust-style visual Clips gallery with inline lossless Trimmer & 1-click Copy for Discord."""

    status_message = pyqtSignal(str)
    compress_requested = pyqtSignal(str)

    def __init__(self, get_dir_fn, get_discord_mb_fn, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._get_dir = get_dir_fn
        self._get_discord_mb = get_discord_mb_fn
        self._select_mode = False
        self._selected_paths: Set[str] = set()
        self._workers: List[_DiscordCopyWorker] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack)

        # Page 0: Gallery grid
        gal = QWidget()
        g_lay = QVBoxLayout(gal)
        g_lay.setContentsMargins(24, 18, 24, 18)
        g_lay.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel("Clips")
        title.setObjectName("pageTitle")
        self.cat_combo = QComboBox()
        self.cat_combo.setMinimumWidth(140)
        self.cat_combo.currentTextChanged.connect(self.refresh)

        open_btn = QPushButton("Open folder")
        open_btn.setObjectName("linkBtn")
        open_btn.clicked.connect(lambda: _open_folder(self._get_dir()))

        refresh_btn = QPushButton("↻ Refresh")
        refresh_btn.setObjectName("toolBtn")
        refresh_btn.clicked.connect(self.refresh)

        top.addWidget(title)
        top.addSpacing(12)
        top.addWidget(self.cat_combo)
        top.addStretch(1)
        top.addWidget(open_btn)
        top.addWidget(refresh_btn)
        g_lay.addLayout(top)

        sub = QHBoxLayout()
        self.count_lbl = QLabel("0 clips")
        self.count_lbl.setStyleSheet("color: #8e99b3;")
        self.btn_batch_del = QPushButton("🗑 Delete selected")
        self.btn_batch_del.setVisible(False)
        self.btn_batch_del.clicked.connect(self._delete_selected)
        self.btn_select = QPushButton("Select")
        self.btn_select.setObjectName("linkBtn")
        self.btn_select.clicked.connect(self._toggle_select_mode)
        sub.addWidget(self.count_lbl)
        sub.addStretch(1)
        sub.addWidget(self.btn_batch_del)
        sub.addWidget(self.btn_select)
        g_lay.addLayout(sub)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 4, 0)
        self._grid.setSpacing(14)
        self._scroll.setWidget(self._grid_host)
        g_lay.addWidget(self._scroll, 1)

        # Page 1: Inline Trimmer
        self.trimmer = ClipTrimmerWidget()
        self.trimmer.back_requested.connect(lambda: (self.stack.setCurrentIndex(0), self.refresh()))
        self.trimmer.clip_saved.connect(
            lambda out: self.status_message.emit(f"✂ Trimmed clip saved: {os.path.basename(out)}")
        )

        self.stack.addWidget(gal)
        self.stack.addWidget(self.trimmer)

    def refresh(self) -> None:
        base_dir = self._get_dir()
        cats = list_categories(base_dir)
        cur_cat = self.cat_combo.currentText() or "All"
        self.cat_combo.blockSignals(True)
        self.cat_combo.clear()
        for c in cats:
            self.cat_combo.addItem("All games" if c == "All" else c, c)
        idx = self.cat_combo.findData(cur_cat if cur_cat != "All games" else "All")
        self.cat_combo.setCurrentIndex(max(0, idx))
        self.cat_combo.blockSignals(False)

        filter_cat = str(self.cat_combo.currentData() or "All")
        items = scan_clips(base_dir, category_filter=filter_cat)
        self.count_lbl.setText(f"{len(items)} clip{'s' if len(items) != 1 else ''}")

        while self._grid.count() > 0:
            it = self._grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()

        if not items:
            empty = QLabel("No clips yet.\nHit Record or Save Replay (Ctrl+F10) — your clips will appear here ready to watch, trim, or paste straight into Discord!")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            empty.setStyleSheet("color: #7c87a3; font-size: 14px; padding: 60px 24px;")
            self._grid.addWidget(empty, 0, 0, 1, 2)
            return

        cols = 2
        for i, item in enumerate(items):
            self._grid.addWidget(self._build_clip_card(item), i // cols, i % cols)
        self._grid.setRowStretch((len(items) + cols - 1) // cols, 1)

    def _build_clip_card(self, item: MediaItem) -> QFrame:
        card = QFrame()
        card.setObjectName("mediaCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # Thumbnail with size badge overlay
        thumb_lbl = QLabel()
        thumb_lbl.setFixedHeight(175)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet("background-color: #0b0e16; border-radius: 8px;")
        if item.thumb_path and os.path.isfile(item.thumb_path):
            pix = QPixmap(item.thumb_path).scaled(
                340, 175, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation
            )
            thumb_lbl.setPixmap(pix)
        else:
            thumb_lbl.setText("🎬 Video Clip")
        thumb_lbl.mousePressEvent = lambda _e, p=item.path: self._open_trimmer(p)
        thumb_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        lay.addWidget(thumb_lbl)

        # Bottom metadata + action icons (Trim, Copy for Discord, Compress, Delete)
        foot = QHBoxLayout()
        foot.setSpacing(6)

        if self._select_mode:
            cb = QCheckBox()
            cb.setChecked(item.path in self._selected_paths)
            cb.toggled.connect(lambda c, p=item.path: self._toggle_select_item(p, c))
            foot.addWidget(cb)

        meta = QVBoxLayout()
        meta.setSpacing(1)
        title_lbl = QLabel(f"{item.category}  •  {item.size_mb:.1f} MB")
        title_lbl.setStyleSheet("font-weight: 700; font-size: 13px; background: transparent;")
        dt_str = datetime.fromtimestamp(item.mtime).strftime("%b %d, %Y  %H:%M")
        sub_lbl = QLabel(f"{dt_str}  •  {item.name[:24]}")
        sub_lbl.setStyleSheet("color: #8490ab; font-size: 11px; background: transparent;")
        meta.addWidget(title_lbl)
        meta.addWidget(sub_lbl)
        foot.addLayout(meta, 1)

        for icon, tip, cb in (
            ("✂", "Play & Trim clip losslessly", lambda _c=False, p=item.path: self._open_trimmer(p)),
            ("📋", "Copy for Discord (auto-fits under Discord limit -> Ctrl+V)", lambda _c=False, p=item.path: self.copy_for_discord(p)),
            ("🗜", "Open full Video Compressor", lambda _c=False, p=item.path: self.compress_requested.emit(p)),
            ("🗑", "Delete clip permanently", lambda _c=False, p=item.path: self._delete_clip(p)),
        ):
            b = QPushButton(icon)
            b.setObjectName("toolBtn")
            b.setFixedSize(32, 30)
            b.setToolTip(tip)
            b.clicked.connect(cb)
            foot.addWidget(b)

        lay.addLayout(foot)
        return card

    def _open_trimmer(self, path: str) -> None:
        self.trimmer.load_video(path)
        self.stack.setCurrentIndex(1)

    def copy_for_discord(self, path: str) -> None:
        max_mb = float(self._get_discord_mb())
        self.status_message.emit(f"Preparing Discord copy (< {max_mb:.0f} MB)...")
        worker = _DiscordCopyWorker(path, max_mb)

        def _ok(ready_path: str, compressed: bool):
            copy_file_to_clipboard(ready_path)
            tag = "Compressed & copied" if compressed else "Copied"
            self.status_message.emit(f"📋 {tag} for Discord! Press Ctrl+V in Discord to paste.")

        worker.done.connect(_ok)
        worker.failed.connect(lambda err: self.status_message.emit(f"Copy for Discord failed: {err}"))
        self._workers.append(worker)

        def _cleanup() -> None:
            if worker in self._workers:
                self._workers.remove(worker)
            worker.deleteLater()

        worker.finished.connect(_cleanup)
        worker.start()

    def shutdown(self) -> None:
        try:
            self.trimmer.cleanup()
        except Exception:
            pass
        for w in list(self._workers):
            w.wait(3000)
        self._workers.clear()

    def _delete_clip(self, path: str) -> None:
        try:
            if os.path.isfile(path):
                os.remove(path)
            self.refresh()
            self.status_message.emit("Clip deleted")
        except Exception as exc:
            QMessageBox.warning(self, "Delete Failed", str(exc))

    def _toggle_select_mode(self) -> None:
        self._select_mode = not self._select_mode
        self._selected_paths.clear()
        self.btn_select.setText("Cancel" if self._select_mode else "Select")
        self.btn_batch_del.setVisible(self._select_mode)
        self.refresh()

    def _toggle_select_item(self, path: str, checked: bool) -> None:
        if checked:
            self._selected_paths.add(path)
        else:
            self._selected_paths.discard(path)

    def _delete_selected(self) -> None:
        for p in list(self._selected_paths):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass
        self._selected_paths.clear()
        self._select_mode = False
        self.btn_select.setText("Select")
        self.btn_batch_del.setVisible(False)
        self.refresh()
        self.status_message.emit("Selected clips deleted")


class ScreenshotsGalleryPage(QWidget):
    """Crust-style visual Screenshots gallery with 1-click Copy Image to Clipboard."""

    status_message = pyqtSignal(str)

    def __init__(self, get_dir_fn, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._get_dir = get_dir_fn

        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(14)

        top = QHBoxLayout()
        title = QLabel("Screenshots")
        title.setObjectName("pageTitle")
        open_btn = QPushButton("Open folder")
        open_btn.setObjectName("linkBtn")
        open_btn.clicked.connect(lambda: _open_folder(self._get_dir()))
        refresh_btn = QPushButton("↻ Refresh")
        refresh_btn.setObjectName("toolBtn")
        refresh_btn.clicked.connect(self.refresh)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(open_btn)
        top.addWidget(refresh_btn)
        lay.addLayout(top)

        self.count_lbl = QLabel("0 screenshots")
        self.count_lbl.setStyleSheet("color: #8e99b3;")
        lay.addWidget(self.count_lbl)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 4, 0)
        self._grid.setSpacing(14)
        self._scroll.setWidget(self._grid_host)
        lay.addWidget(self._scroll, 1)

    def refresh(self) -> None:
        items = scan_screenshots(self._get_dir())
        self.count_lbl.setText(f"{len(items)} screenshot{'s' if len(items) != 1 else ''}")

        while self._grid.count() > 0:
            it = self._grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()

        if not items:
            empty = QLabel("No screenshots yet.\nPress Ctrl+F11 or click Snap to capture a crisp PNG screenshot—it'll show up here with 1-click Copy for Discord!")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            empty.setStyleSheet("color: #7c87a3; font-size: 14px; padding: 60px 24px;")
            self._grid.addWidget(empty, 0, 0, 1, 2)
            return

        cols = 2
        for i, item in enumerate(items):
            card = QFrame()
            card.setObjectName("mediaCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 10, 10, 10)
            c_lay.setSpacing(8)

            img_lbl = QLabel()
            img_lbl.setFixedHeight(175)
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setStyleSheet("background-color: #0b0e16; border-radius: 8px;")
            pix = QPixmap(item.path).scaled(
                340, 175, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation
            )
            img_lbl.setPixmap(pix)
            c_lay.addWidget(img_lbl)

            foot = QHBoxLayout()
            meta = QVBoxLayout()
            meta.setSpacing(1)
            t_lbl = QLabel(f"{item.category}  •  {item.size_mb:.1f} MB")
            t_lbl.setStyleSheet("font-weight: 700; font-size: 13px; background: transparent;")
            dt_str = datetime.fromtimestamp(item.mtime).strftime("%b %d, %Y  %H:%M")
            s_lbl = QLabel(dt_str)
            s_lbl.setStyleSheet("color: #8490ab; font-size: 11px; background: transparent;")
            meta.addWidget(t_lbl)
            meta.addWidget(s_lbl)
            foot.addLayout(meta, 1)

            copy_b = QPushButton("📋")
            copy_b.setObjectName("toolBtn")
            copy_b.setFixedSize(32, 30)
            copy_b.setToolTip("Copy screenshot to clipboard (Ctrl+V into Discord)")
            copy_b.clicked.connect(lambda _c=False, p=item.path: self._copy_img(p))

            del_b = QPushButton("🗑")
            del_b.setObjectName("toolBtn")
            del_b.setFixedSize(32, 30)
            del_b.setToolTip("Delete screenshot")
            del_b.clicked.connect(lambda _c=False, p=item.path: self._delete_img(p))

            foot.addWidget(copy_b)
            foot.addWidget(del_b)
            c_lay.addLayout(foot)
            self._grid.addWidget(card, i // cols, i % cols)
        self._grid.setRowStretch((len(items) + cols - 1) // cols, 1)

    def _copy_img(self, path: str) -> None:
        if copy_file_to_clipboard(path):
            self.status_message.emit("📋 Screenshot copied to clipboard — press Ctrl+V anywhere!")

    def _delete_img(self, path: str) -> None:
        try:
            if os.path.isfile(path):
                os.remove(path)
            self.refresh()
            self.status_message.emit("Screenshot deleted")
        except Exception:
            pass
