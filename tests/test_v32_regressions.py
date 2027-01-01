"""v3.2.0 regression tests for the wide bug sweep."""
from __future__ import annotations

import time

import numpy as np

from pyobs.core.filters import apply_filters
from pyobs.models import FilterConfig, FilterType, StreamSettings


def test_filters_preserve_bgr_fast_path():
    bgr = np.full((120, 200, 3), 100, dtype=np.uint8)
    out = apply_filters(bgr, [])
    assert out.shape[2] in (3, 4)


def test_shape_mask_exact_and_fast():
    img = np.full((1080, 1920, 4), 200, dtype=np.uint8)
    flt = FilterConfig.create_default(FilterType.SHAPE_MASK)
    apply_filters(img, [flt])  # warm cache
    t0 = time.perf_counter()
    for _ in range(10):
        out = apply_filters(img, [flt])
    per = (time.perf_counter() - t0) / 10
    assert out[540, 960, 3] == 200
    assert per < 0.25


def test_filters_dialog_preview_on_bgr_source(qtbot=None):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from pyobs.ui import dialogs

    class _FakeBackend:
        def get_frame(self, w, h):
            return np.full((h, w, 3), 80, dtype=np.uint8)

        def close(self):
            pass

    class _Dummy:
        pass

    dlg = _Dummy()
    dlg._preview_backend = _FakeBackend()
    dlg.source = type("S", (), {"filters": []})()
    dlg._checker = dialogs.FiltersDialog._make_checkerboard(420, 236)
    from PyQt6.QtWidgets import QLabel
    dlg.preview_lbl = QLabel()
    dialogs.FiltersDialog._refresh_preview(dlg)  # must not raise
    assert not dlg.preview_lbl.pixmap().isNull()
    app.processEvents()


def test_active_urls_reject_empty_key():
    s = StreamSettings()
    s.stream_key = ""
    urls = s.active_urls()
    assert all(u.strip() for u in urls)
