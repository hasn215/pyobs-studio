"""Comprehensive v2.0 tests: Voice Changer (12 presets), Audio DSP, Soundboard, Discord Compressor, Replay Buffer, New Sources/Filters, Web Remote, Custom UI."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

from pyobs.core.audio import AudioMixer
from pyobs.core.audio_dsp import AudioDSPProcessor
from pyobs.core.compositor import SceneCompositor
from pyobs.core.compressor import compress_video, probe_video_info
from pyobs.core.filters import apply_filters
from pyobs.core.output import OutputManager
from pyobs.core.remote import RemoteDeckServer
from pyobs.core.replay import ReplayBuffer
from pyobs.core.sources import create_source_backend
from pyobs.core.voice_changer import VOICE_PRESETS, VoiceChangerProcessor, synthesize_voice_preview_clip
from pyobs.models import (
    AudioChannelConfig,
    AudioDSPConfig,
    FilterConfig,
    FilterType,
    QualityMode,
    SourceConfig,
    SourceType,
    StudioProject,
    VoiceChangerConfig,
    default_soundboard_pads,
)
from pyobs.ui.main_window import MainWindow
from pyobs.ui.panels import AudioDSPDialog, VideoCompressorDialog
from pyobs.ui.theme import get_theme_qss


def test_all_12_voice_changer_presets():
    sr = 48000
    t = np.linspace(0, 1024 / sr, 1024, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)

    for pid, _lbl, _em, _desc, _p in VOICE_PRESETS:
        proc = VoiceChangerProcessor(sr)
        cfg = VoiceChangerConfig(enabled=(pid != "normal"), preset=pid, mix=1.0)
        out = proc.process(stereo, cfg)
        assert out.shape == stereo.shape
        assert np.isfinite(out).all()
        assert np.max(np.abs(out)) <= 1.01

    clip = synthesize_voice_preview_clip("robot", sample_rate=sr, duration_sec=0.4)
    assert clip.ndim == 2 and clip.shape[1] == 2 and len(clip) > 1000


def test_audio_dsp_gate_compressor_eq_sync():
    dsp = AudioDSPProcessor(48000, 2)
    quiet = np.full((1024, 2), 0.001, dtype=np.float32)
    cfg = AudioDSPConfig(
        noise_gate_enabled=True,
        noise_gate_db=-30.0,
        compressor_enabled=True,
        high_pass_enabled=True,
        eq_low_db=3.0,
        eq_high_db=2.0,
        sync_offset_ms=25,
    )
    out = dsp.process(quiet, cfg)
    assert out.shape == (1024, 2)
    assert np.isfinite(out).all()


def test_soundboard_all_builtin_pads_mix():
    mixer = AudioMixer([], sample_rate=48000, num_channels=2)
    for pad in default_soundboard_pads():
        assert mixer.trigger_soundpad(pad) is True
        mix, _ = mixer.mix_block(1024)
        assert float(np.max(np.abs(mix))) > 0.01
        mixer.soundboard.stop_all()
    mixer.stop()


def test_new_sources_and_smart_filters(tmp_path: Path):
    # Create 2 images for Slideshow
    Image.new("RGB", (64, 64), (200, 40, 40)).save(tmp_path / "slide1.png")
    Image.new("RGB", (64, 64), (40, 120, 220)).save(tmp_path / "slide2.png")

    for cfg in (
        SourceConfig(name="Timer", source_type=SourceType.TIMER.value, settings=SourceConfig.default_settings(SourceType.TIMER)),
        SourceConfig(name="Ticker", source_type=SourceType.TICKER.value, settings=SourceConfig.default_settings(SourceType.TICKER)),
        SourceConfig(name="Slides", source_type=SourceType.SLIDESHOW.value, settings={"folder": str(tmp_path), "interval_sec": 2.0}),
    ):
        be = create_source_backend(cfg)
        frame = be.get_frame(400, 120)
        assert frame is not None and frame.shape == (120, 400, 4)
        be.close()

    # Smart filters: Shape Mask (circle), BG Blur, Face Track
    img = np.full((180, 320, 4), (90, 130, 210, 255), dtype=np.uint8)
    circle_mask = FilterConfig.create_default(FilterType.SHAPE_MASK)
    circle_mask.params["shape"] = "circle"
    out_mask = apply_filters(img, [circle_mask])
    assert out_mask[2, 2, 3] == 0        # corner masked transparent
    assert out_mask[90, 160, 3] == 255   # center opaque

    out_smart = apply_filters(
        img,
        [
            FilterConfig.create_default(FilterType.BG_BLUR),
            FilterConfig.create_default(FilterType.FACE_TRACK),
        ],
    )
    assert out_smart.shape == img.shape


def test_quality_mode_and_discord_compressor_and_replay(tmp_path: Path):
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.apply_quality_mode(QualityMode.ULTRA_1080P60.value)
    assert proj.video.canvas_width == 1920 and proj.video.fps == 60
    proj.apply_quality_mode(QualityMode.PERFORMANCE_720P30.value)
    assert proj.video.canvas_width == 1280 and proj.video.fps == 30

    # Use compact 480x270 for fast CI test
    proj.video.canvas_width = 480
    proj.video.canvas_height = 270
    proj.video.output_width = 480
    proj.video.output_height = 270
    proj.video.fps = 20
    proj.recording.preset = "ultrafast"
    proj.audio_channels = [AudioChannelConfig(name="Tone", channel_type="test_tone", volume=0.7)]

    comp = SceneCompositor(proj)
    mixer = AudioMixer(proj.audio_channels, sample_rate=48000, num_channels=2, voice_changer=proj.voice_changer)
    outputs = OutputManager(comp, mixer)
    replay = ReplayBuffer(comp, mixer, duration_sec=10)

    comp.start()
    mixer.start()
    replay.start(proj.video, duration_sec=10)
    raw_mp4 = tmp_path / "raw_recording.mp4"
    outputs.start_recording(proj.video, proj.recording, proj.audio, explicit_path=str(raw_mp4))
    time.sleep(0.85)
    outputs.stop_recording()

    replay_mp4 = tmp_path / "replay_clip.mp4"
    replay.save_replay(proj.video, proj.recording, proj.audio, explicit_path=str(replay_mp4))
    replay.stop()
    comp.stop()
    mixer.stop()

    assert raw_mp4.is_file() and raw_mp4.stat().st_size > 4000
    assert replay_mp4.is_file() and replay_mp4.stat().st_size > 4000

    # Compress for Discord < 10 MB
    res = compress_video(str(raw_mp4), preset_id="discord_10mb")
    assert os.path.isfile(res.output_path)
    assert res.compressed_bytes < 10 * 1024 * 1024
    info = probe_video_info(res.output_path)
    assert info.duration_sec > 0.3


def test_phone_web_remote_server():
    actions_received = []
    srv = RemoteDeckServer(
        get_state=lambda: {"is_recording": False, "is_streaming": False, "scenes": [], "voices": [], "pads": []},
        dispatch_action=lambda a, d: actions_received.append((a, d)),
        port=0,
    )
    srv.start()
    assert srv._httpd is not None
    actual_port = srv._httpd.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{actual_port}/", timeout=3) as r:
            assert r.status == 200
            assert b"Studio Remote Deck" in r.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{actual_port}/api/state", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8"))
            assert data["is_recording"] is False
        req = urllib.request.Request(
            f"http://127.0.0.1:{actual_port}/api/action",
            data=json.dumps({"action": "set_voice", "preset": "robot"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            assert r.status == 200
        assert actions_received == [("set_voice", {"action": "set_voice", "preset": "robot"})]
    finally:
        srv.stop()


def test_custom_v2_ui_layout_and_dialogs(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(get_theme_qss("midnight"))

    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    win = MainWindow(project=proj, auto_start_engines=False)
    win.show()
    win.compositor.render_tick()
    win.mixer.mix_block()
    win._on_ui_tick()
    app.processEvents()

    # Toggle Voice Changer to Robot
    win.voice_panel._select_preset("robot")
    assert win.project.voice_changer.enabled is True
    assert win.project.voice_changer.preset == "robot"

    # Toggle Quality Mode & Theme
    win.project.apply_quality_mode(QualityMode.BALANCED_720P60.value)
    win._on_theme_changed()

    # Open Audio DSP & Compressor dialogs cleanly
    dsp_dlg = AudioDSPDialog(proj.audio_channels[0], win)
    dsp_dlg.accept()

    cmp_dlg = VideoCompressorDialog("", parent=win)
    cmp_dlg.accept()

    # Snapshot PNG
    win.take_snapshot()
    snaps = list(tmp_path.rglob("snapshot_*.png"))
    assert len(snaps) == 1

    win.close()
    app.processEvents()
