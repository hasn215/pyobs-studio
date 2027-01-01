"""End-to-end FFmpeg recording pipeline integration test (video + stereo audio muxing)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.core.output import OutputManager
from pyobs.models import AudioChannelConfig, StudioProject


def test_ffmpeg_mp4_recording_with_video_and_audio(tmp_path: Path):
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.video.canvas_width = 640
    proj.video.canvas_height = 360
    proj.video.output_width = 640
    proj.video.output_height = 360
    proj.video.fps = 24
    proj.recording.preset = "ultrafast"
    proj.recording.container = "mp4"
    proj.audio_channels = [
        AudioChannelConfig(name="Test Tone", channel_type="test_tone", volume=0.75, frequency=440.0)
    ]

    comp = SceneCompositor(proj)
    mixer = AudioMixer(proj.audio_channels, sample_rate=48000, num_channels=2)
    outputs = OutputManager(comp, mixer)

    comp.start()
    mixer.start()
    time.sleep(0.15)

    out_file = tmp_path / "test_broadcast.mp4"
    outputs.start_recording(proj.video, proj.recording, proj.audio, explicit_path=str(out_file))
    assert outputs.is_recording

    # Record ~0.8s, trigger scene transition mid-recording, pause briefly, resume
    time.sleep(0.45)
    comp.trigger_transition(proj.scenes[1].id, duration_ms=150)
    time.sleep(0.35)
    assert outputs.toggle_pause_recording() is True
    time.sleep(0.15)
    assert outputs.toggle_pause_recording() is False
    time.sleep(0.35)

    saved = outputs.stop_recording()
    comp.stop()
    mixer.stop()

    assert saved == str(out_file)
    assert out_file.is_file()
    assert out_file.stat().st_size > 10_000

    # Verify both H.264 video and AAC audio streams exist via ffprobe
    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,channels",
            "-show_entries", "format=duration",
            "-of", "json",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    assert len(video_streams) == 1
    assert video_streams[0]["codec_name"] == "h264"
    assert video_streams[0]["width"] == 640
    assert video_streams[0]["height"] == 360

    assert len(audio_streams) == 1
    assert audio_streams[0]["codec_name"] == "aac"
    assert audio_streams[0]["channels"] == 2

    duration = float(info["format"]["duration"])
    assert duration >= 0.5
