"""Unit and integration tests for PyOBS core engine (sources, filters, transitions, compositor, audio, persistence)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.core.filters import apply_filters
from pyobs.core.sources import create_source_backend
from pyobs.core.transitions import blend_transition
from pyobs.models import (
    AudioChannelConfig,
    FilterConfig,
    FilterType,
    SceneConfig,
    SourceConfig,
    SourceType,
    StudioProject,
    TransitionType,
)
from pyobs.persistence import load_project, save_project


def test_chroma_key_removes_green_keeps_subject():
    src = SourceConfig(
        name="Green Test",
        source_type=SourceType.TEST_PATTERN.value,
        width=320,
        height=180,
        settings={"mode": "green_screen", "label": "TEST"},
    )
    backend = create_source_backend(src)
    frame = backend.get_frame(320, 180)
    assert frame is not None and frame.shape == (180, 320, 4)
    # Top-left corner is pure green background
    assert frame[5, 5, 1] == 255 and frame[5, 5, 3] == 255

    chroma = FilterConfig.create_default(FilterType.CHROMA_KEY)
    keyed = apply_filters(frame, [chroma])
    # Green background corner should now be transparent
    assert keyed[5, 5, 3] < 15
    # Center subject head should stay opaque
    assert keyed[90, 160, 3] > 200
    backend.close()


def test_all_other_filters_pipeline():
    img = np.full((120, 160, 4), (80, 140, 200, 255), dtype=np.uint8)
    filters = [
        FilterConfig.create_default(FilterType.COLOR_CORRECTION),
        FilterConfig.create_default(FilterType.BLUR),
        FilterConfig.create_default(FilterType.SHARPEN),
        FilterConfig.create_default(FilterType.FLIP),
        FilterConfig.create_default(FilterType.VIGNETTE),
        FilterConfig(
            name="Crop",
            filter_type=FilterType.CROP.value,
            enabled=True,
            params={"left": 10, "right": 10, "top": 5, "bottom": 5},
        ),
    ]
    out = apply_filters(img, filters)
    assert out.shape == (110, 140, 4)
    assert out.dtype == np.uint8


def test_sources_image_text_color_patterns(tmp_path: Path):
    # Create an RGBA PNG with transparent margin
    png_path = tmp_path / "logo.png"
    pil_img = Image.new("RGBA", (64, 64), (255, 60, 40, 200))
    pil_img.save(png_path)

    for cfg in (
        SourceConfig(name="Color", source_type=SourceType.COLOR.value, settings={"color": "#112233", "gradient": True, "color2": "#445566"}),
        SourceConfig(name="Img", source_type=SourceType.IMAGE.value, settings={"path": str(png_path), "keep_aspect": True}),
        SourceConfig(name="Txt", source_type=SourceType.TEXT.value, settings={"text": "HELLO OBS", "font_size": 28}),
        SourceConfig(name="SMPTE", source_type=SourceType.TEST_PATTERN.value, settings={"mode": "smpte"}),
        SourceConfig(name="CamMock", source_type=SourceType.TEST_PATTERN.value, settings={"mode": "studio_cam"}),
    ):
        be = create_source_backend(cfg)
        frame = be.get_frame(320, 180)
        assert frame is not None
        assert frame.shape == (180, 320, 4)
        be.close()


def test_all_transitions_blend():
    a = np.full((180, 320, 3), (20, 20, 220), dtype=np.uint8)
    b = np.full((180, 320, 3), (220, 40, 20), dtype=np.uint8)
    for t in TransitionType:
        mid = blend_transition(a, b, 0.5, t.value)
        assert mid.shape == (180, 320, 3)
        end = blend_transition(a, b, 1.0, t.value)
        assert np.array_equal(end, b)


def test_compositor_studio_mode_and_transitions():
    proj = StudioProject.create_default()
    proj.video.canvas_width = 640
    proj.video.canvas_height = 360
    proj.studio_mode = True
    proj.transition.transition_type = TransitionType.FADE.value
    proj.transition.duration_ms = 120

    comp = SceneCompositor(proj)
    prog1, prev1 = comp.render_tick()
    assert prog1.shape == (360, 640, 3)
    assert prev1.shape == (360, 640, 3)
    # Scene 1 and Scene 2 look different in Studio Mode
    assert not np.array_equal(prog1, prev1)

    old_prog_id = proj.active_program_scene_id
    old_prev_id = proj.active_preview_scene_id
    comp.transition_preview_to_program(swap=True)
    assert comp.is_transitioning
    assert proj.active_preview_scene_id == old_prog_id

    # Wait for transition to complete
    time.sleep(0.16)
    comp.render_tick()
    assert not comp.is_transitioning
    assert proj.active_program_scene_id == old_prev_id
    comp.close_all_sources()


def test_audio_mixer_tone_metering_and_mute():
    ch = AudioChannelConfig(name="Tone", channel_type="test_tone", volume=0.8, muted=False, frequency=440.0)
    mixer = AudioMixer([ch], sample_rate=48000, num_channels=2)
    mix, pcm = mixer.mix_block(1024)
    assert mix.shape == (1024, 2)
    assert len(pcm) == 1024 * 2 * 2  # stereo int16
    meter = mixer.get_meter(ch.id)
    assert meter.left_db > -30.0
    assert meter.right_db > -30.0

    # Mute silences output
    ch.muted = True
    mix2, _ = mixer.mix_block(1024)
    assert np.allclose(mix2, 0.0)
    mixer.stop()


def test_persistence_roundtrip(tmp_path: Path):
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    proj.studio_mode = True
    proj.stream.service = "YouTube - RTMPS"
    proj.stream.stream_key = "demo-key-123"
    proj.scenes[0].sources[0].filters.append(FilterConfig.create_default(FilterType.CHROMA_KEY))

    file_path = tmp_path / "collection.json"
    save_project(proj, file_path)
    loaded = load_project(file_path)

    assert loaded.collection_name == proj.collection_name
    assert loaded.studio_mode is True
    assert loaded.stream.stream_key == "demo-key-123"
    assert len(loaded.scenes) == len(proj.scenes)
    assert len(loaded.scenes[0].sources[0].filters) == 1
    assert loaded.scenes[0].sources[0].filters[0].filter_type == FilterType.CHROMA_KEY.value
