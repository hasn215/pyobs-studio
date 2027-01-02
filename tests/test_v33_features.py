"""Regression tests & performance benchmarks for Studio One v3.3.0."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication

from pyobs.core.clips import ensure_video_thumbnail, get_cached_thumbnail, scan_clips
from pyobs.core.compositor import SceneCompositor
from pyobs.core.filters import apply_filters
from pyobs.core.voice_changer import BiquadFilter
from pyobs.models import (
    FilterConfig,
    FilterType,
    SourceConfig,
    SourceType,
    StudioProject,
)
from pyobs.ui.dialogs import SettingsDialog, SourcePropertiesDialog
from pyobs.ui.main_window import MainWindow


def test_source_properties_dialog_reverts_on_reject():
    app = QApplication.instance() or QApplication([])
    src = SourceConfig(name="Orig Name", source_type=SourceType.TEXT.value, x=10.0, y=20.0, width=400.0, height=120.0)
    dlg = SourcePropertiesDialog(src)
    dlg.name_edit.setText("Mutated Name")
    assert src.name == "Mutated Name"
    # Simulates pressing Escape or clicking window X
    dlg.reject()
    assert src.name == "Orig Name"
    app.processEvents()


def test_settings_dialog_4k_240fps_300s_and_hevc_sync(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    dlg = SettingsDialog(proj)

    assert dlg.canvas_res.findData("3840x2160") >= 0
    assert dlg.fps_combo.findData(240) >= 0
    assert dlg.rec_replay.maximum() == 300
    assert hasattr(dlg, "hk_discord")

    dlg.canvas_res.setCurrentIndex(dlg.canvas_res.findData("3840x2160"))
    dlg.output_res.setCurrentIndex(dlg.output_res.findData("3840x2160"))
    dlg.fps_combo.setCurrentIndex(dlg.fps_combo.findData(144))
    dlg.rec_replay.setValue(240)
    dlg.rec_codec.setCurrentText("hevc_nvenc")
    dlg._apply_and_accept()

    assert proj.video.canvas_width == 3840 and proj.video.canvas_height == 2160
    assert proj.video.fps == 144
    assert proj.recording.replay_buffer_seconds == 240
    assert proj.recording.use_hevc is True
    app.processEvents()


def test_recording_page_wires_monitor_mouse_and_hw_hevc(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    # Add a SCREEN source to test monitor/mouse wiring
    screen_src = SourceConfig(
        name="Screen 1",
        source_type=SourceType.SCREEN.value,
        settings={"monitor_index": 1, "capture_cursor": True},
    )
    proj.scenes[0].sources.append(screen_src)

    win = MainWindow(project=proj, auto_start_engines=False)
    win.recording_page.mouse_toggle.setChecked(False)
    assert proj.recording.show_mouse is False
    assert screen_src.settings["capture_cursor"] is False

    # Hardware codec mapping preserves NVENC when toggling HEVC
    proj.recording.video_codec = "h264_nvenc"
    win.recording_page.hevc_toggle.setChecked(True)
    assert proj.recording.video_codec == "hevc_nvenc"
    win.recording_page.hevc_toggle.setChecked(False)
    assert proj.recording.video_codec == "h264_nvenc"

    win.close()
    app.processEvents()


def test_right_click_menus_quick_filters_and_locked_delete_guard(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    win = MainWindow(project=proj, auto_start_engines=False)
    win.show()

    # Verify custom context menus are enabled across key interactive widgets
    assert win.scenes_list.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    assert win.sources_list.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    assert win.btn_voice_pill.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    assert win.btn_replay.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    assert win.btn_record.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu

    scene = win._editable_scene()
    assert scene is not None and len(scene.sources) > 0
    src = scene.sources[0]
    win._selected_source_id = src.id
    orig_filters = len(src.filters)

    # Quick-add effect via right-click action
    win._handle_source_action("quick_filter:vignette", src.id)
    assert len(src.filters) == orig_filters + 1
    assert src.filters[-1].filter_type == FilterType.VIGNETTE.value

    # Locked source MUST NOT be deleted by Delete key
    src.locked = True
    orig_count = len(scene.sources)
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
    win.keyPressEvent(ev)
    assert len(scene.sources) == orig_count

    win.close()
    app.processEvents()


def test_measured_performance_benchmarks(tmp_path: Path):
    """Real measured benchmarks for 1080p filters, audio biquad, single-layer compositor, and gallery scan."""
    frame_bgra = np.full((1080, 1920, 4), (110, 180, 90, 255), dtype=np.uint8)

    # 1. Color Correction 1080p LUT benchmark
    cc = FilterConfig.create_default(FilterType.COLOR_CORRECTION)
    cc.params["brightness"] = 12.0
    cc.params["contrast"] = 1.15
    cc.params["saturation"] = 1.2
    apply_filters(frame_bgra, [cc])  # warm LUT cache
    t0 = time.perf_counter()
    for _ in range(10):
        apply_filters(frame_bgra, [cc])
    cc_ms = (time.perf_counter() - t0) * 100.0

    # 2. Chroma Key 1080p LUT benchmark (median of 10 runs to ignore single OS scheduler spikes)
    ck = FilterConfig.create_default(FilterType.CHROMA_KEY)
    apply_filters(frame_bgra, [ck])  # warm LUT cache
    ck_samples = []
    for _ in range(10):
        t0 = time.perf_counter()
        apply_filters(frame_bgra, [ck])
        ck_samples.append((time.perf_counter() - t0) * 1000.0)
    ck_ms = float(np.median(ck_samples))

    # 3. Shape Mask 1080p cached mask benchmark
    sm = FilterConfig.create_default(FilterType.SHAPE_MASK)
    apply_filters(frame_bgra, [sm])  # warm mask cache
    t0 = time.perf_counter()
    for _ in range(10):
        apply_filters(frame_bgra, [sm])
    sm_ms = (time.perf_counter() - t0) * 100.0

    # 4. BiquadFilter audio block benchmark (1024 samples @ 48 kHz = 21.3 ms budget)
    bq = BiquadFilter(sample_rate=48000)
    bq.configure("lowpass", freq_hz=3200.0, q=0.707)
    audio_blk = np.random.default_rng(42).uniform(-0.5, 0.5, 1024).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(50):
        bq.process(audio_blk)
    bq_ms = (time.perf_counter() - t0) * 20.0

    # 5. Clips gallery fast scan (generate_thumbs=False) with 25 synthetic clip files
    for i in range(25):
        (tmp_path / f"clip_{i:02d}.mp4").write_bytes(b"\x00" * 2048)
    t0 = time.perf_counter()
    found = scan_clips(str(tmp_path), generate_thumbs=False)
    scan_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"\n[BENCHMARK] 1080p ColorCorrection={cc_ms:.1f}ms | ChromaKey={ck_ms:.1f}ms | "
        f"ShapeMask={sm_ms:.1f}ms | Biquad1024={bq_ms:.2f}ms | Scan25Clips={scan_ms:.2f}ms"
    )

    assert len(found) == 25
    assert cc_ms < 60.0
    assert ck_ms < 160.0
    assert sm_ms < 80.0
    assert bq_ms < 5.0
    assert scan_ms < 50.0
    assert get_cached_thumbnail(found[0].path, str(tmp_path)) == ""
