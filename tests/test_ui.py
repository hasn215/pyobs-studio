"""Offscreen PyQt6 UI verification tests for MainWindow, Studio Mode, and dialogs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from pyobs.models import StudioProject
from pyobs.ui.dialogs import FiltersDialog, SettingsDialog, SourcePropertiesDialog
from pyobs.ui.main_window import MainWindow
from pyobs.ui.theme import OBS_DARK_QSS


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyle("Fusion")
        app.setStyleSheet(OBS_DARK_QSS)
    return app


def test_main_window_standard_and_studio_mode(tmp_path: Path):
    app = _get_app()
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    win = MainWindow(project=proj, auto_start_engines=False)
    win.show()

    # Render one frame tick synchronously and update UI
    win.compositor.render_tick()
    win.mixer.mix_block()
    win._on_ui_tick()
    app.processEvents()

    assert win.scenes_list.count() == 3
    assert win.sources_list.count() == 4
    assert not win.program_panel.isVisible()

    # Toggle Studio Mode on
    win.set_studio_mode(True)
    win.compositor.render_tick()
    win._on_ui_tick()
    app.processEvents()
    assert win.project.studio_mode is True
    assert win.program_panel.isVisible()
    assert win.studio_mid_panel.isVisible()

    # Add Green Screen Chroma Key demo and verify FiltersDialog instantiates cleanly
    win._add_greenscreen_demo()
    app.processEvents()
    scene = win._editable_scene()
    assert scene is not None
    demo_src = scene.sources[-1]
    assert demo_src.filters[0].filter_type == "chroma_key"

    flt_dlg = FiltersDialog(demo_src, win)
    flt_dlg._refresh_preview()
    app.processEvents()
    flt_dlg.accept()

    prop_dlg = SourcePropertiesDialog(demo_src, win)
    app.processEvents()
    prop_dlg.reject()

    set_dlg = SettingsDialog(proj, win)
    app.processEvents()
    set_dlg.reject()

    win.close()
    app.processEvents()
