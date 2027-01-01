"""Performance and non-blocking playback regression tests for MediaSource, Compositor, and Canvas."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np

from pyobs.core.compositor import SceneCompositor
from pyobs.core.output import find_ffmpeg
from pyobs.models import SourceConfig, SourceType, StudioProject


def _make_1080p_video(path: Path, seconds: float = 1.5, fps: int = 30) -> None:
    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate={fps}:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def test_1080p_media_source_compositor_is_non_blocking_and_fast(tmp_path: Path):
    vid = tmp_path / "starting_soon.mp4"
    _make_1080p_video(vid, seconds=1.5, fps=30)

    proj = StudioProject.create_default()
    proj.video.canvas_width = 1920
    proj.video.canvas_height = 1080
    proj.video.fps = 30
    scene = proj.scenes[0]
    scene.sources = [
        SourceConfig(
            name="Starting Soon Video",
            source_type=SourceType.MEDIA,
            x=0,
            y=0,
            width=1920,
            height=1080,
            settings={"path": str(vid), "loop": True, "speed": 1.0, "paused": False},
        )
    ]

    comp = SceneCompositor(proj)
    try:
        # Warm up first frame
        prog, _ = comp.render_tick()
        assert prog.shape == (1080, 1920, 3)
        assert int(prog.sum()) > 0

        # Measure 20 consecutive 1080p render ticks — must not stall on video decode
        times_ms = []
        for _ in range(20):
            t0 = time.perf_counter()
            comp.render_tick()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.01)

        median_ms = sorted(times_ms)[len(times_ms) // 2]
        print(f"1080p MediaSource compositor median tick: {median_ms:.2f} ms")
        assert median_ms < 25.0, f"Compositor tick too slow with 1080p video: {median_ms:.2f} ms"

        # Verify get_latest_frames() never blocks even while render lock is held
        with comp._lock:
            t0 = time.perf_counter()
            lp, _ = comp.get_latest_frames()
            wait_ms = (time.perf_counter() - t0) * 1000.0
        assert lp is not None
        assert wait_ms < 5.0, f"get_latest_frames blocked on compositor lock ({wait_ms:.2f} ms)"
    finally:
        comp.close_all_sources()


def test_canvas_update_frame_skips_duplicates_and_uses_bgr888():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtGui import QImage
    from PyQt6.QtWidgets import QApplication
    from pyobs.ui.canvas import BroadcastCanvasWidget

    app = QApplication.instance() or QApplication([])
    canvas = BroadcastCanvasWidget(interactive=True)
    canvas.resize(800, 450)
    frame = np.full((1080, 1920, 3), 80, dtype=np.uint8)

    t0 = time.perf_counter()
    canvas.update_frame(frame)
    first_ms = (time.perf_counter() - t0) * 1000.0
    assert canvas._qimage is not None
    assert canvas._qimage.format() == QImage.Format.Format_BGR888
    assert canvas._qimage.width() <= 800

    # Calling again with identical frame reference must skip resize immediately
    prev_qimg = canvas._qimage
    t1 = time.perf_counter()
    canvas.update_frame(frame)
    dup_ms = (time.perf_counter() - t1) * 1000.0
    assert canvas._qimage is prev_qimg
    print(f"Canvas update_frame: first={first_ms:.2f} ms, duplicate_skip={dup_ms:.3f} ms")
    assert dup_ms < 2.0
    canvas.close()
    app.processEvents()
