"""Tests for Studio One v3.0 Crust-inspired features: Clips Gallery, Lossless Trimmer, Screenshots, Copy for Discord, Sidebar UI."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from pyobs.core.audio import AudioMixer
from pyobs.core.clips import (
    copy_file_to_clipboard,
    list_categories,
    prepare_discord_copy,
    scan_clips,
    scan_screenshots,
    trim_video_lossless,
)
from pyobs.core.compositor import SceneCompositor
from pyobs.core.compressor import probe_video_info
from pyobs.core.output import OutputManager
from pyobs.models import AudioChannelConfig, StudioProject
from pyobs.ui.main_window import MainWindow
from pyobs.ui.theme import get_theme_qss


def test_clips_scanner_lossless_trim_and_discord_copy(tmp_path: Path):
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.video.canvas_width = 480
    proj.video.canvas_height = 270
    proj.video.output_width = 480
    proj.video.output_height = 270
    proj.video.fps = 20
    proj.recording.preset = "ultrafast"
    proj.audio_channels = [AudioChannelConfig(name="Tone", channel_type="test_tone", volume=0.6)]

    game_dir = tmp_path / "VALORANT"
    game_dir.mkdir(parents=True, exist_ok=True)
    clip_path = game_dir / "ace_clutch.mp4"

    comp = SceneCompositor(proj)
    mixer = AudioMixer(proj.audio_channels, sample_rate=48000, num_channels=2)
    outputs = OutputManager(comp, mixer)
    comp.start()
    mixer.start()
    outputs.start_recording(proj.video, proj.recording, proj.audio, explicit_path=str(clip_path))
    time.sleep(1.1)
    outputs.stop_recording()
    comp.stop()
    mixer.stop()

    assert clip_path.is_file()
    cats = list_categories(str(tmp_path))
    assert "VALORANT" in cats

    clips = scan_clips(str(tmp_path), category_filter="VALORANT")
    assert len(clips) == 1
    assert clips[0].category == "VALORANT"
    assert clips[0].thumb_path and os.path.isfile(clips[0].thumb_path)

    # Lossless trim
    trimmed = trim_video_lossless(str(clip_path), 0.1, 0.7)
    assert os.path.isfile(trimmed)
    info = probe_video_info(trimmed)
    assert info.duration_sec >= 0.3

    # Copy for Discord check
    ready, _compressed = prepare_discord_copy(str(clip_path), max_mb=9.5)
    assert os.path.isfile(ready)


def test_v3_sidebar_pages_trimmer_and_screenshots(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(get_theme_qss("ember"))

    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    win = MainWindow(project=proj, auto_start_engines=False)
    win.show()

    win.compositor.render_tick()
    win.mixer.mix_block()
    win._on_ui_tick()

    # Take a screenshot and verify it appears on the Screenshots page
    win.take_snapshot()
    snaps = scan_screenshots(str(tmp_path))
    assert len(snaps) == 1
    assert copy_file_to_clipboard(snaps[0].path) is True

    # Visit all 7 sidebar pages cleanly
    for idx in range(7):
        win._switch_page(idx)
        app.processEvents()
        assert win.pages.currentIndex() == idx

    # Toggle pill switches on Recording & Settings pages
    win.recording_page.hevc_toggle.setChecked(True)
    assert proj.recording.video_codec == "libx265"
    win.recording_page.hevc_toggle.setChecked(False)
    assert proj.recording.video_codec == "libx264"

    win.close()
    app.processEvents()
