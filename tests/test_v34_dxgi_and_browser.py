"""Tests for Studio One v3.4.0 — Windows DXGI GPU capture engine & live Chromium Browser Source."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyobs.core.browser_source import BROWSER_WIDGET_PRESETS, BrowserSource, HAS_WEBENGINE
from pyobs.core.dxgi_capture import DXGICaptureManager, _enumerate_dxgi_outputs
from pyobs.core.sources import ScreenCaptureSource, create_source_backend
from pyobs.models import SourceConfig, SourceType, StudioProject
from pyobs.ui.dialogs import SOURCE_CATALOG, AddSourceDialog, SourcePropertiesDialog
from pyobs.ui.main_window import MainWindow


class _FakeCam:
    def __init__(self, frames, fail=False):
        self._frames = list(frames)
        self._idx = 0
        self._fail = fail
        self.released = False
        self.is_capturing = False

    def grab(self):
        if self._fail:
            raise RuntimeError("Simulated DXGI access lost")
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f
        # Static desktop: bettercam returns None when no pixels changed
        return None

    def stop(self):
        self.is_capturing = False

    def release(self):
        self.released = True


class _FakeBetterCam:
    def __init__(self, frames=None, fail=False):
        self.frames = frames or []
        self.fail = fail
        self.created = []
        # Adapter 0 has non-primary output 0; Adapter 1 has primary output 0 + secondary output 1
        setattr(
            self,
            "__factory",
            SimpleNamespace(
                outputs=[
                    [SimpleNamespace(devicename="DISPLAY_SEC")],
                    [SimpleNamespace(devicename="DISPLAY_PRI"), SimpleNamespace(devicename="DISPLAY_TER")],
                ],
                output_metadata={
                    "DISPLAY_SEC": ("Monitor B", False),
                    "DISPLAY_PRI": ("Monitor A", True),
                    "DISPLAY_TER": ("Monitor C", False),
                },
            ),
        )

    def create(self, device_idx=0, output_idx=0, output_color="BGR", max_buffer_len=4):
        cam = _FakeCam(self.frames, fail=self.fail)
        self.created.append((device_idx, output_idx, output_color, cam))
        return cam


def test_dxgi_manager_primary_sorting_refcount_and_static_desktop():
    sample_bgr = np.full((120, 160, 3), 180, dtype=np.uint8)
    fake_mod = _FakeBetterCam(frames=[sample_bgr, None, None])

    outputs = _enumerate_dxgi_outputs(fake_mod)
    assert outputs[0] == (1, 0, True)  # Primary monitor sorted first
    assert len(outputs) == 3

    mgr = DXGICaptureManager(mod=fake_mod)
    assert mgr.resolve_monitor(0) is None  # Monitor 0 ("All Monitors") uses MSS
    assert mgr.resolve_monitor(1) == (1, 0)
    assert mgr.resolve_monitor(2) == (0, 0)

    res1 = mgr.acquire(1, target_fps=60)
    assert res1 is not None
    key1, worker1 = res1
    assert key1 == (1, 0)

    # Second consumer on same monitor shares the single DXGI duplicator & upgrades FPS
    res2 = mgr.acquire(1, target_fps=144)
    assert res2 is not None
    key2, worker2 = res2
    assert key2 == key1 and worker2 is worker1
    assert worker1.target_fps == 144

    # Wait briefly for worker thread to grab the initial frame + static-desktop Nones
    deadline = time.perf_counter() + 2.0
    frame = None
    seq = 0
    while time.perf_counter() < deadline:
        frame, seq, err, failed = worker1.get_latest()
        if frame is not None and seq >= 1:
            break
        time.sleep(0.01)

    assert len(fake_mod.created) == 1
    assert fake_mod.created[0][:3] == (1, 0, "BGR")
    assert frame is not None and frame.shape == (120, 160, 3)
    assert seq == 1  # Static desktop Nones keep last frame without error
    assert err is None and failed is False

    # Releasing first consumer must NOT release the underlying DXGI camera yet
    cam = fake_mod.created[0][3]
    mgr.release(key1)
    assert cam.released is False

    # Releasing last consumer stops thread and calls cam.release()
    mgr.release(key2)
    assert cam.released is True
    mgr.shutdown()


def test_dxgi_failure_automatically_falls_back_to_mss():
    fake_mod = _FakeBetterCam(fail=True)
    mgr = DXGICaptureManager(mod=fake_mod)

    cfg = SourceConfig(
        name="Primary Display",
        source_type=SourceType.SCREEN.value,
        settings={"monitor_index": 1, "capture_backend": "auto", "target_fps": 60},
    )

    with (
        patch.object(ScreenCaptureSource, "is_dxgi_available", staticmethod(lambda: True)),
        patch("pyobs.core.dxgi_capture.get_dxgi_manager", return_value=mgr),
    ):
        src = ScreenCaptureSource(cfg)
        assert src.active_backend == "DXGI GPU"

        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline and src.active_backend != "MSS":
            _ = src.get_frame(320, 180)
            time.sleep(0.04)

        assert src.active_backend == "MSS"
        assert src._dxgi_disabled is True
        src.close()
    mgr.shutdown()


def test_browser_source_ui_dialogs_and_right_click_actions(tmp_path: Path):
    app = QApplication.instance() or QApplication(["studio-one-test"])

    # Source catalog + AddSourceDialog expose Browser Source
    assert any(st == SourceType.BROWSER for st, _, _ in SOURCE_CATALOG)
    add_dlg = AddSourceDialog()
    assert add_dlg.list_widget.count() == len(SOURCE_CATALOG)
    add_dlg.close()

    # SourcePropertiesDialog supports Browser Source + reverts on reject
    src_cfg = SourceConfig(
        name="Alert Box",
        source_type=SourceType.BROWSER.value,
        x=100.0,
        y=80.0,
        width=800.0,
        height=450.0,
        settings=SourceConfig.default_settings(SourceType.BROWSER),
    )
    assert src_cfg.settings["transparent"] is True
    assert src_cfg.settings["width"] == 800
    assert src_cfg.settings["height"] == 450

    backend = create_source_backend(src_cfg)
    assert isinstance(backend, BrowserSource)
    placeholder = backend.get_frame(320, 180)
    assert placeholder is not None and placeholder.shape == (180, 320, 4)
    backend.close()

    dlg = SourcePropertiesDialog(src_cfg)
    assert hasattr(dlg, "browser_preset_combo")
    assert hasattr(dlg, "browser_url_edit")
    assert hasattr(dlg, "browser_css_edit")
    dlg.browser_url_edit.setText("https://example.com/overlay")
    assert src_cfg.settings["url"] == "https://example.com/overlay"
    dlg.reject()
    assert src_cfg.settings["url"] == ""

    # MainWindow wiring: reload_browser right-click action & RecordingQualityPage capture backend
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.scenes[0].sources.append(src_cfg)
    screen_cfg = SourceConfig(
        name="Game Monitor",
        source_type=SourceType.SCREEN.value,
        settings={"monitor_index": 1, "capture_backend": "auto", "target_fps": 60},
    )
    proj.scenes[0].sources.append(screen_cfg)

    win = MainWindow(project=proj, auto_start_engines=False)
    before_nonce = int(src_cfg.settings.get("reload_nonce", 0))
    win._handle_source_action("reload_browser", src_cfg.id)
    assert int(src_cfg.settings.get("reload_nonce", 0)) == before_nonce + 1

    # Capture engine selector syncs to Screen sources
    assert hasattr(win.recording_page, "cap_engine_combo")
    idx_mss = win.recording_page.cap_engine_combo.findData("mss")
    assert idx_mss >= 0
    win.recording_page.cap_engine_combo.setCurrentIndex(idx_mss)
    assert screen_cfg.settings["capture_backend"] == "mss"

    win.close()
    app.processEvents()


def test_browser_source_live_chromium_transparent_alpha():
    """Verify real offscreen Chromium BrowserSource renders transparent BGRA alert frames."""
    if not HAS_WEBENGINE:
        return

    script = r"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")

from PyQt6.QtCore import Qt
import PyQt6.QtWebEngineWidgets  # noqa: F401
from PyQt6.QtWidgets import QApplication

QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
app = QApplication(["studio-one"])

from pyobs.core.browser_source import BROWSER_WIDGET_PRESETS, BrowserSource, is_webengine_ready
from pyobs.models import SourceConfig, SourceType

assert is_webengine_ready(), "WebEngine should be ready with non-empty argv"
cfg = SourceConfig(
    name="Live Alert",
    source_type=SourceType.BROWSER.value,
    settings={
        "url": "",
        "html": BROWSER_WIDGET_PRESETS[1][3],
        "width": 800,
        "height": 450,
        "fps": 30,
        "transparent": True,
        "mute_audio": True,
        "custom_css": "",
    },
)
src = BrowserSource(cfg)
deadline = time.perf_counter() + 12.0
frame = None
while time.perf_counter() < deadline:
    app.processEvents()
    if src._frame_seq >= 1:
        frame = src.get_frame(800, 450)
        if frame is not None and frame.shape == (450, 800, 4):
            a = frame[:, :, 3]
            if int(a.min()) == 0 and int(a.max()) == 255:
                break
    time.sleep(0.05)

assert frame is not None, "Chromium BrowserSource did not produce a live frame"
assert frame.shape == (450, 800, 4), f"Unexpected shape: {frame.shape}"
alpha = frame[:, :, 3]
min_a, max_a = int(alpha.min()), int(alpha.max())
transparent_px = int((alpha == 0).sum())
opaque_px = int((alpha > 200).sum())
print(f"CHROMIUM_OK shape={frame.shape} min_a={min_a} max_a={max_a} transparent_px={transparent_px} opaque_px={opaque_px}")
assert min_a == 0, f"Expected transparent background pixels, got min_a={min_a}"
assert max_a == 255, f"Expected opaque alert pixels, got max_a={max_a}"
assert transparent_px > 50000
assert opaque_px > 5000
src.close()
app.processEvents()
"""
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Chromium subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CHROMIUM_OK" in proc.stdout
