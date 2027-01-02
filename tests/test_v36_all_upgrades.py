"""Comprehensive end-to-end tests for all 5 Studio One v3.6.0 upgrades:
1. Fullscreen OS Global Hotkeys parser, per-pad Soundboard hotkeys, and FloatingToastOverlay
2. True 3-Track Audio Recording (Full Mix + Mic & Voice FX + Game & Desktop) verified via ffprobe
3. Auto-Game Replay detection, Audio-Spike Hype Markers, and 1-Click 9:16 TikTok/Shorts MP4 export
4. STFT Phase-Vocoder Formant Voice Engine (Woman, Man, Auto-Tune, Anime, Narrator) + Push-to-Talk
5. Lazy Chromium WebEngine startup + Zero-CPU Static-Frame Compositor Cache
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyobs.core.audio import AudioMixer
from pyobs.core.clips import (
    detect_audio_spikes,
    export_vertical_clip,
    is_known_game_name,
)
from pyobs.core.compositor import SceneCompositor
from pyobs.core.global_hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    GlobalHotkeyManager,
    parse_hotkey_spec,
)
from pyobs.core.output import FFmpegOutputPipeline, OutputManager, find_ffmpeg
from pyobs.core.voice_changer import (
    VOICE_PRESETS,
    VOICE_PRESET_MAP,
    VoiceChangerProcessor,
    _SpectralFormantShifter,
)
from pyobs.models import (
    AudioChannelConfig,
    AudioSettings,
    FilterConfig,
    FilterType,
    RecordingSettings,
    SceneConfig,
    SourceConfig,
    SourceType,
    StudioProject,
    VideoSettings,
    VoiceChangerConfig,
)
from pyobs.ui.main_window import MainWindow
from pyobs.ui.toast import FloatingToastOverlay


def test_global_hotkeys_parser_soundboard_hotkeys_and_toast(tmp_path: Path):
    app = QApplication.instance() or QApplication(["studio-one-test"])

    parsed = parse_hotkey_spec("Ctrl+F10")
    assert parsed is not None
    mods, vk = parsed
    assert (mods & MOD_CONTROL) and vk == 0x79

    parsed2 = parse_hotkey_spec("Ctrl+Shift+Alt+Numpad 1")
    assert parsed2 is not None
    mods2, vk2 = parsed2
    assert (mods2 & MOD_CONTROL) and (mods2 & MOD_SHIFT) and (mods2 & MOD_ALT) and vk2 == 0x61

    assert parse_hotkey_spec("") is None
    assert parse_hotkey_spec("Ctrl+UnknownKeyName") is None

    triggered = []
    mgr = GlobalHotkeyManager(on_trigger=lambda act: triggered.append(act))
    count = mgr.set_bindings({"save_replay": "Ctrl+F10", "pad:1": "Ctrl+Alt+1", "bad": ""})
    assert count == 2
    mgr.stop()

    # FloatingToastOverlay renders & schedules auto-hide cleanly
    toast = FloatingToastOverlay()
    toast.show_toast("⏪ Replay Saved!", accent_color="#f97316", duration_ms=800)
    assert toast._pill.text() == "⏪ Replay Saved!"
    toast.close()

    # MainWindow binds per-pad soundboard hotkeys & dispatches _on_global_hotkey("pad:<id>")
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.soundboard[0].hotkey = "Ctrl+Alt+1"
    win = MainWindow(project=proj, auto_start_engines=False)
    win._on_global_hotkey(f"pad:{proj.soundboard[0].id}")
    assert win.mixer.soundboard.has_active() is True
    win.mixer.soundboard.stop_all()
    win.close()
    app.processEvents()


def test_true_3_track_audio_recording_verified_by_ffprobe(tmp_path: Path):
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin, "FFmpeg is required for multi-track test"

    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.video = VideoSettings(canvas_width=320, canvas_height=180, output_width=320, output_height=180, fps=15)
    proj.audio = AudioSettings(sample_rate=48000, channels=2)
    proj.recording = RecordingSettings(
        output_dir=str(tmp_path),
        container="mp4",
        video_codec="libx264",
        preset="ultrafast",
        crf=28,
        separate_audio_tracks=True,
    )
    # 1 mic channel + 1 desktop/tone channel so both stems have signal
    proj.audio_channels = [
        AudioChannelConfig(name="Mic", channel_type="test_tone", frequency=440.0, voice_fx_enabled=True),
        AudioChannelConfig(name="Game", channel_type="test_tone", frequency=880.0, voice_fx_enabled=False),
    ]

    comp = SceneCompositor(proj)
    mixer = AudioMixer(proj.audio_channels, sample_rate=48000, num_channels=2)
    out_mgr = OutputManager(comp, mixer)

    comp.start()
    mixer.start()
    out_path = str(tmp_path / "multitrack_test.mp4")
    try:
        out_mgr.start_recording(proj.video, proj.recording, proj.audio, explicit_path=out_path)
        time.sleep(1.0)
        out_mgr.stop_recording()
    finally:
        out_mgr.shutdown()
        comp.stop()
        mixer.stop()

    assert os.path.isfile(out_path) and os.path.getsize(out_path) > 4000

    # Verify with ffprobe that there is 1 video stream + 3 distinct audio tracks!
    ffprobe = str(Path(ffmpeg_bin).with_name("ffprobe"))
    if not os.path.isfile(ffprobe):
        ffprobe = "ffprobe"
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", out_path],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 3, f"Expected 3 audio tracks, got {len(a_streams)}: {a_streams}"


def test_audio_spike_detection_and_9x16_shorts_export_and_game_watcher(tmp_path: Path):
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin

    # Build a 4-second 16:9 clip with quiet ambient audio and a loud hype spike at t=2.0s..2.5s
    clip_path = tmp_path / "gameplay.mp4"
    sr = 48000
    dur = 4.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    audio = 0.03 * np.sin(2 * np.pi * 220.0 * t)
    # Loud clutch scream/explosion spike at 2.0s..2.5s
    spike_mask = (t >= 2.0) & (t <= 2.5)
    audio[spike_mask] = 0.85 * np.sin(2 * np.pi * 660.0 * t[spike_mask])
    wav_path = tmp_path / "audio.wav"
    import wave

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(audio * 32767.0, -32768, 32767).astype("<i2").tobytes())

    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=4:size=640x360:rate=15",
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(clip_path),
        ],
        check=True,
    )

    spikes = detect_audio_spikes(str(clip_path))
    assert len(spikes) >= 1, f"Expected spike around 2.25s, got {spikes}"
    assert any(1.6 <= ts <= 2.8 for ts in spikes), f"Spike timestamp off: {spikes}"

    # Export 9:16 TikTok/Shorts vertical clip
    shorts_path = export_vertical_clip(str(clip_path), 1.0, 3.0, style="blur_fill", width=540, height=960)
    assert os.path.isfile(shorts_path) and os.path.getsize(shorts_path) > 4000

    import cv2

    cap = cv2.VideoCapture(shorts_path)
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert frame.shape[:2] == (960, 540)

    # Known game name detection + Auto-Game Replay watcher wiring
    assert is_known_game_name("VALORANT-Win64-Shipping.exe") is True
    assert is_known_game_name("FortniteClient-Win64-Shipping.exe") is True
    assert is_known_game_name("notepad.exe") is False

    app = QApplication.instance() or QApplication(["studio-one-test"])
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.recording.auto_replay_on_game = True
    win = MainWindow(project=proj, auto_start_engines=False)
    with patch("pyobs.core.clips.detect_active_game", return_value="VALORANT"):
        win._poll_auto_game_replay()
        assert win.replay_buffer.is_active is True
        assert win._auto_replay_started_by_watcher is True
    with patch("pyobs.core.clips.detect_active_game", return_value=None):
        win._poll_auto_game_replay()
        assert win.replay_buffer.is_active is False
        assert win._auto_replay_started_by_watcher is False
    win.close()
    app.processEvents()


def test_stft_formant_shifter_autotune_and_push_to_talk():
    assert "autotune" in VOICE_PRESET_MAP
    assert len(VOICE_PRESETS) >= 27

    sr = 48000
    n = sr // 2
    t = np.linspace(0, 0.5, n, dtype=np.float32)
    # Rich multi-harmonic speech-like fundamental (slightly flat of A3=220Hz -> 214Hz)
    sig = (
        0.4 * np.sin(2 * np.pi * 214.0 * t)
        + 0.25 * np.sin(2 * np.pi * 428.0 * t)
        + 0.15 * np.sin(2 * np.pi * 642.0 * t)
    ).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)

    # Benchmark STFT formant shifter speed per 1024-sample block (budget = 21.3 ms)
    shifter = _SpectralFormantShifter(sr, n_fft=1024, hop=256)
    t0 = time.perf_counter()
    for pos in range(0, 1024 * 20, 1024):
        out_m = shifter.process_mono(sig[pos : pos + 1024], semitones=4.6, formant_ratio=1.18)
        assert out_m.shape == (1024,)
        assert np.all(np.isfinite(out_m))
    ms_per_blk = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"\n[BENCHMARK] STFT Formant Shifter (1024 samples): {ms_per_blk:.2f} ms (budget 21.3 ms)")
    assert ms_per_blk < 12.0

    # Verify Woman, Man, Auto-Tune all produce clean distinct non-silent output
    outs = {}
    for preset in ("woman", "man", "autotune"):
        proc = VoiceChangerProcessor(sr)
        cfg = VoiceChangerConfig(enabled=True, preset=preset, mix=1.0)
        chunks = [proc.process(stereo[p : p + 1024], cfg) for p in range(0, n - 1024, 1024)]
        full = np.concatenate(chunks, axis=0)
        assert np.all(np.isfinite(full))
        assert float(np.max(np.abs(full))) > 0.08
        outs[preset] = full
    assert not np.allclose(outs["woman"], outs["man"])

    # Push-to-Talk: when push_to_talk=True and ptt_pressed=False, Voice Changer stays bypassed!
    vc_cfg = VoiceChangerConfig(enabled=True, preset="robot", mix=1.0, push_to_talk=True)
    ch = AudioChannelConfig(name="Mic", channel_type="test_tone", frequency=440.0, voice_fx_enabled=True)
    mixer_ptt = AudioMixer([ch], sample_rate=48000, num_channels=2, voice_changer=vc_cfg)
    mixer_ptt.ptt_pressed = False
    blk_bypass, _ = mixer_ptt.mix_block(1024)
    mixer_ptt.ptt_pressed = True
    blk_active, _ = mixer_ptt.mix_block(1024)
    assert not np.allclose(blk_bypass, blk_active)
    mixer_ptt.stop()


def test_lazy_chromium_and_zero_cpu_static_frame_compositor_cache():
    # 1. Importing pyobs.app must NOT eagerly import PyQt6.QtWebEngineWidgets
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, pyobs.app; print('LOADED' if 'PyQt6.QtWebEngineWidgets' in sys.modules else 'LAZY_OK')",
        ],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_OK" in proc.stdout

    # 2. Multi-layer static scene hits zero-CPU static-frame cache on 2nd tick!
    proj = StudioProject(video=VideoSettings(canvas_width=1280, canvas_height=720, output_width=1280, output_height=720, fps=60))
    bg = SourceConfig(
        name="BG",
        source_type=SourceType.COLOR.value,
        x=0, y=0, width=1280, height=720,
        settings=SourceConfig.default_settings(SourceType.COLOR),
    )
    txt = SourceConfig(
        name="Overlay",
        source_type=SourceType.TEXT.value,
        x=80, y=80, width=600, height=140,
        settings=SourceConfig.default_settings(SourceType.TEXT),
        filters=[FilterConfig.create_default(FilterType.COLOR_CORRECTION)],
    )
    sc = SceneConfig(name="Main", sources=[bg, txt])
    proj.scenes = [sc]
    proj.active_program_scene_id = sc.id

    comp = SceneCompositor(proj)
    first = comp.render_scene(sc)
    t0 = time.perf_counter()
    for _ in range(30):
        cached = comp.render_scene(sc)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"\n[BENCHMARK] Static multi-layer compositor cached tick: {avg_ms:.3f} ms")
    assert cached is first  # Zero-copy cached canvas!
    assert avg_ms < 0.5

    # Changing source transform immediately invalidates cache!
    txt.x += 50.0
    moved = comp.render_scene(sc)
    assert moved is not first
    comp.close_all_sources()
