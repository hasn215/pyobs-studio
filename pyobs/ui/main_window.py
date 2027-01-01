"""Main OBS-inspired docked broadcast studio window."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from typing import List, Optional

import psutil
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from pyobs import __app_name__, __version__
from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.core.output import OutputManager, find_ffmpeg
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
from pyobs.persistence import default_recordings_dir, load_project, save_project
from pyobs.ui.audio_mixer_widget import AudioMixerWidget
from pyobs.ui.canvas import BroadcastCanvasWidget
from pyobs.ui.dialogs import AddSourceDialog, FiltersDialog, SettingsDialog, SourcePropertiesDialog


TRANSITION_LABELS = [
    ("Cut", TransitionType.CUT.value),
    ("Fade", TransitionType.FADE.value),
    ("Slide Left", TransitionType.SLIDE_LEFT.value),
    ("Slide Right", TransitionType.SLIDE_RIGHT.value),
    ("Slide Up", TransitionType.SLIDE_UP.value),
    ("Slide Down", TransitionType.SLIDE_DOWN.value),
    ("Wipe Left", TransitionType.WIPE_LEFT.value),
    ("Wipe Right", TransitionType.WIPE_RIGHT.value),
    ("Dip to Black", TransitionType.DIP_TO_BLACK.value),
    ("Zoom", TransitionType.ZOOM.value),
]


def _format_hms(seconds: float) -> str:
    sec = max(0, int(seconds))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


class _SourceRowWidget(QWidget):
    """Custom list row for Sources dock with visibility eye, lock, and filter count badge."""

    def __init__(self, source: SourceConfig, on_toggle_vis, on_toggle_lock, parent=None):
        super().__init__(parent)
        self.source = source
        self.setMinimumHeight(28)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 4, 2)
        lay.setSpacing(5)

        type_icons = {
            SourceType.SCREEN.value: "🖥",
            SourceType.WEBCAM.value: "📷",
            SourceType.IMAGE.value: "🖼",
            SourceType.TEXT.value: "T",
            SourceType.COLOR.value: "■",
            SourceType.MEDIA.value: "▶",
            SourceType.TEST_PATTERN.value: "▤",
        }
        icon_lbl = QLabel(type_icons.get(source.source_type, "•"))
        icon_lbl.setFixedWidth(16)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("color: #7ea7ff; background: transparent; font-weight: 700;")

        self.name_lbl = QLabel(source.name)
        self.name_lbl.setMinimumWidth(40)
        self.name_lbl.setStyleSheet(
            f"background: transparent; color: {'#e6eaf5' if source.visible else '#6e758a'};"
        )

        lay.addWidget(icon_lbl)
        lay.addWidget(self.name_lbl, 1)

        enabled_fx = sum(1 for f in source.filters if f.enabled)
        if enabled_fx > 0:
            fx_lbl = QLabel(f"{enabled_fx} fx")
            fx_lbl.setStyleSheet(
                "background-color: #2f3b5c; color: #9fc0ff; border-radius: 3px; "
                "padding: 1px 5px; font-size: 10px; font-weight: 600;"
            )
            lay.addWidget(fx_lbl)

        self.vis_btn = QPushButton("👁" if source.visible else "✕")
        self.vis_btn.setFixedSize(24, 20)
        self.vis_btn.setToolTip("Toggle Visibility")
        self.vis_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: "
            + ("#b8c2db" if source.visible else "#636a7d")
            + "; padding: 0; } QPushButton:hover { color: #ffffff; }"
        )
        self.vis_btn.clicked.connect(lambda: on_toggle_vis(source.id))

        self.lock_btn = QPushButton("🔒" if source.locked else "🔓")
        self.lock_btn.setFixedSize(24, 20)
        self.lock_btn.setToolTip("Toggle Lock")
        self.lock_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: "
            + ("#f0a64c" if source.locked else "#6e768c")
            + "; padding: 0; } QPushButton:hover { color: #ffffff; }"
        )
        self.lock_btn.clicked.connect(lambda: on_toggle_lock(source.id))

        lay.addWidget(self.vis_btn)
        lay.addWidget(self.lock_btn)


class MainWindow(QMainWindow):
    """Classic OBS-style broadcast studio window."""

    def __init__(self, project: Optional[StudioProject] = None, auto_start_engines: bool = True):
        super().__init__()
        self.project = project or load_project()
        if not self.project.recording.output_dir:
            self.project.recording.output_dir = default_recordings_dir()

        self.compositor = SceneCompositor(self.project)
        self.mixer = AudioMixer(
            self.project.audio_channels,
            sample_rate=self.project.audio.sample_rate,
            num_channels=self.project.audio.channels,
        )
        self.outputs = OutputManager(self.compositor, self.mixer)

        self._selected_source_id: str = ""
        self._shortcuts: List[QShortcut] = []
        self._proc_monitor = psutil.Process(os.getpid())
        self._proc_monitor.cpu_percent(interval=None)
        self._last_cpu_pct: float = 0.0
        self._cpu_tick: int = 0

        self.setWindowTitle(f"{__app_name__} {__version__} — {self.project.collection_name}")
        self.resize(1440, 880)
        self.setDockNestingEnabled(True)

        self._build_menu_bar()
        self._build_central_stage()
        self._build_docks()
        self._build_status_bar()
        self._bind_hotkeys()

        self._refresh_all_ui()
        self._apply_studio_mode_layout()

        if auto_start_engines:
            self.compositor.start()
            self.mixer.start()

        # UI refresh timer (~30Hz preview + VU meters + status bar)
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(33)

    # ------------------------------------------------------------------
    # Menu bar
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        # File menu
        m_file = mb.addMenu("&File")
        self._add_action(m_file, "Show Recordings Folder", self._open_recordings_folder)
        m_file.addSeparator()
        self._add_action(m_file, "Save Scene Collection", self._save_project_now, "Ctrl+S")
        self._add_action(m_file, "Export Scene Collection...", self._export_project)
        self._add_action(m_file, "Import Scene Collection...", self._import_project)
        self._add_action(m_file, "Reset to Default Studio", self._reset_default_project)
        m_file.addSeparator()
        self._add_action(m_file, "Settings...", self._open_settings, "Ctrl+,")
        m_file.addSeparator()
        self._add_action(m_file, "Exit", self.close, "Ctrl+Q")

        # Edit menu
        m_edit = mb.addMenu("&Edit")
        self._add_action(m_edit, "Source Properties...", lambda: self._handle_source_action("properties", self._selected_source_id))
        self._add_action(m_edit, "Source Filters...", lambda: self._handle_source_action("filters", self._selected_source_id))
        m_edit.addSeparator()
        m_tf = m_edit.addMenu("Transform")
        self._add_action(m_tf, "Fit to Screen", lambda: self._handle_source_action("fit_screen", self._selected_source_id), "Ctrl+F")
        self._add_action(m_tf, "Stretch to Screen", lambda: self._handle_source_action("stretch_screen", self._selected_source_id))
        self._add_action(m_tf, "Center on Screen", lambda: self._handle_source_action("center_screen", self._selected_source_id), "Ctrl+D")
        self._add_action(m_tf, "Reset Transform", lambda: self._handle_source_action("reset_transform", self._selected_source_id), "Ctrl+R")
        self._add_action(m_edit, "Duplicate Selected Source", lambda: self._handle_source_action("duplicate", self._selected_source_id))

        # View menu
        m_view = mb.addMenu("&View")
        self._act_studio_mode = QAction("Studio Mode (Preview + Program)", self, checkable=True)
        self._act_studio_mode.setChecked(self.project.studio_mode)
        self._act_studio_mode.triggered.connect(self.set_studio_mode)
        m_view.addAction(self._act_studio_mode)
        self._add_action(m_view, "Reset Dock Layout", self._reset_dock_layout)
        self._add_action(m_view, "Toggle Fullscreen", self._toggle_fullscreen, "F11")

        # Tools menu
        m_tools = mb.addMenu("&Tools")
        self._add_action(m_tools, "Add Chroma Key Green Screen Demo", self._add_greenscreen_demo)
        self._add_action(m_tools, "Add Broadcast Test Tone Audio", self._add_test_tone_channel)

        # Help menu
        m_help = mb.addMenu("&Help")
        self._add_action(m_help, "About PyOBS Studio", self._show_about)

    def _add_action(self, menu, title: str, slot, shortcut: Optional[str] = None) -> QAction:
        act = QAction(title, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    # ------------------------------------------------------------------
    # Central Stage (Standard single viewport + Studio Mode dual viewport)
    # ------------------------------------------------------------------
    def _build_central_stage(self) -> None:
        stage = QWidget()
        stage_lay = QHBoxLayout(stage)
        stage_lay.setContentsMargins(8, 8, 8, 6)
        stage_lay.setSpacing(8)

        # Left / Primary Preview Canvas wrapper
        self.preview_panel = QFrame()
        self.preview_panel.setStyleSheet("QFrame { background-color: #111319; border: 1px solid #2c3140; border-radius: 4px; }")
        prev_lay = QVBoxLayout(self.preview_panel)
        prev_lay.setContentsMargins(0, 0, 0, 0)
        prev_lay.setSpacing(0)

        self.preview_header = QLabel("PREVIEW")
        self.preview_header.setObjectName("viewportHeaderPreview")
        self.preview_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prev_lay.addWidget(self.preview_header)

        self.preview_canvas = BroadcastCanvasWidget(interactive=True)
        self.preview_canvas.source_selected.connect(self._on_canvas_source_selected)
        self.preview_canvas.source_transformed.connect(self._on_canvas_source_transformed)
        self.preview_canvas.action_requested.connect(self._handle_source_action)
        prev_lay.addWidget(self.preview_canvas, 1)

        # Middle Studio Mode transition column
        self.studio_mid_panel = QFrame()
        self.studio_mid_panel.setFixedWidth(136)
        self.studio_mid_panel.setStyleSheet("QFrame { background-color: #1c1f28; border: 1px solid #2f3444; border-radius: 4px; }")
        mid_lay = QVBoxLayout(self.studio_mid_panel)
        mid_lay.setContentsMargins(8, 16, 8, 16)
        mid_lay.setSpacing(10)
        mid_lay.addStretch(1)

        self.btn_studio_transition = QPushButton("Transition ➔")
        self.btn_studio_transition.setObjectName("transitionBtn")
        self.btn_studio_transition.clicked.connect(self.trigger_studio_transition)
        mid_lay.addWidget(self.btn_studio_transition)

        self.btn_studio_cut = QPushButton("Quick Cut")
        self.btn_studio_cut.clicked.connect(self._trigger_quick_cut)
        mid_lay.addWidget(self.btn_studio_cut)

        self.chk_swap_scenes = QCheckBox("Swap Scenes")
        self.chk_swap_scenes.setChecked(True)
        self.chk_swap_scenes.setToolTip("Swap Preview and Program scenes after transitioning")
        mid_lay.addWidget(self.chk_swap_scenes)

        self.lbl_mid_trans = QLabel("Fade (450 ms)")
        self.lbl_mid_trans.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_mid_trans.setStyleSheet("color: #8f99b3; font-size: 11px; border: none;")
        mid_lay.addWidget(self.lbl_mid_trans)
        mid_lay.addStretch(1)

        # Right Program Canvas wrapper (visible in Studio Mode)
        self.program_panel = QFrame()
        self.program_panel.setStyleSheet("QFrame { background-color: #111319; border: 1px solid #2c3140; border-radius: 4px; }")
        prog_lay = QVBoxLayout(self.program_panel)
        prog_lay.setContentsMargins(0, 0, 0, 0)
        prog_lay.setSpacing(0)

        self.program_header = QLabel("PROGRAM  •  LIVE OUTPUT")
        self.program_header.setObjectName("viewportHeaderProgram")
        self.program_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prog_lay.addWidget(self.program_header)

        self.program_canvas = BroadcastCanvasWidget(interactive=False)
        prog_lay.addWidget(self.program_canvas, 1)

        stage_lay.addWidget(self.preview_panel, 1)
        stage_lay.addWidget(self.studio_mid_panel)
        stage_lay.addWidget(self.program_panel, 1)

        self.setCentralWidget(stage)

    # ------------------------------------------------------------------
    # Dockable OBS Studio bottom panels
    # ------------------------------------------------------------------
    def _wrap_dock(self, title: str, widget: QWidget, obj_name: str) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(obj_name)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        frame = QFrame()
        frame.setObjectName("dockBody")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(widget)
        dock.setWidget(frame)
        return dock

    def _build_docks(self) -> None:
        # 1. Scenes Dock
        scenes_w = QWidget()
        s_lay = QVBoxLayout(scenes_w)
        s_lay.setContentsMargins(6, 6, 6, 6)
        s_lay.setSpacing(6)
        self.scenes_list = QListWidget()
        self.scenes_list.itemClicked.connect(self._on_scene_clicked)
        self.scenes_list.itemDoubleClicked.connect(self._on_scene_double_clicked)
        s_lay.addWidget(self.scenes_list, 1)

        s_bar = QHBoxLayout()
        s_bar.setSpacing(4)
        for text, tip, cb in (
            ("+", "Add Scene", self._add_scene),
            ("−", "Remove Scene", self._remove_scene),
            ("⧉", "Duplicate Scene", self._duplicate_scene),
            ("✎", "Rename Scene", self._rename_scene),
            ("▲", "Move Scene Up", lambda: self._move_scene(-1)),
            ("▼", "Move Scene Down", lambda: self._move_scene(1)),
        ):
            b = QPushButton(text)
            b.setObjectName("toolBtn")
            b.setToolTip(tip)
            b.clicked.connect(cb)
            s_bar.addWidget(b)
        s_bar.addStretch(1)
        s_lay.addLayout(s_bar)
        self.dock_scenes = self._wrap_dock("Scenes", scenes_w, "dock_scenes")

        # 2. Sources Dock
        sources_w = QWidget()
        src_lay = QVBoxLayout(sources_w)
        src_lay.setContentsMargins(6, 6, 6, 6)
        src_lay.setSpacing(6)
        self.sources_list = QListWidget()
        self.sources_list.setObjectName("sourcesList")
        self.sources_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sources_list.currentRowChanged.connect(self._on_source_row_changed)
        self.sources_list.itemDoubleClicked.connect(
            lambda _: self._handle_source_action("properties", self._selected_source_id)
        )
        src_lay.addWidget(self.sources_list, 1)

        src_bar = QHBoxLayout()
        src_bar.setSpacing(4)
        for text, tip, cb in (
            ("+", "Add Source", self._add_source),
            ("−", "Remove Source", lambda: self._handle_source_action("remove", self._selected_source_id)),
            ("⚙", "Source Properties", lambda: self._handle_source_action("properties", self._selected_source_id)),
            ("✨", "Filters (Chroma Key, Color...)", lambda: self._handle_source_action("filters", self._selected_source_id)),
            ("▲", "Bring Forward", lambda: self._handle_source_action("move_up", self._selected_source_id)),
            ("▼", "Send Backward", lambda: self._handle_source_action("move_down", self._selected_source_id)),
        ):
            b = QPushButton(text)
            b.setObjectName("toolBtn")
            b.setToolTip(tip)
            b.clicked.connect(cb)
            src_bar.addWidget(b)
        src_bar.addStretch(1)
        src_lay.addLayout(src_bar)
        self.dock_sources = self._wrap_dock("Sources", sources_w, "dock_sources")

        # 3. Audio Mixer Dock
        self.audio_mixer_widget = AudioMixerWidget(self.mixer, self.project.audio_channels)
        self.dock_audio = self._wrap_dock("Audio Mixer", self.audio_mixer_widget, "dock_audio")

        # 4. Scene Transitions Dock
        trans_w = QWidget()
        t_lay = QVBoxLayout(trans_w)
        t_lay.setContentsMargins(8, 8, 8, 8)
        t_lay.setSpacing(8)
        t_lay.addWidget(QLabel("Transition Effect:"))
        self.trans_combo = QComboBox()
        for label, val in TRANSITION_LABELS:
            self.trans_combo.addItem(label, val)
        self.trans_combo.currentIndexChanged.connect(self._on_transition_changed)
        t_lay.addWidget(self.trans_combo)

        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Duration:"))
        self.trans_dur_spin = QSpinBox()
        self.trans_dur_spin.setRange(50, 5000)
        self.trans_dur_spin.setSingleStep(50)
        self.trans_dur_spin.setSuffix(" ms")
        self.trans_dur_spin.valueChanged.connect(self._on_transition_changed)
        dur_row.addWidget(self.trans_dur_spin, 1)
        t_lay.addLayout(dur_row)

        preview_trans_btn = QPushButton("Trigger Transition")
        preview_trans_btn.clicked.connect(self.trigger_studio_transition)
        t_lay.addWidget(preview_trans_btn)
        t_lay.addStretch(1)
        self.dock_transitions = self._wrap_dock("Scene Transitions", trans_w, "dock_transitions")

        # 5. Controls Dock
        ctrl_w = QWidget()
        c_lay = QVBoxLayout(ctrl_w)
        c_lay.setContentsMargins(8, 8, 8, 8)
        c_lay.setSpacing(7)

        self.btn_stream = QPushButton("Start Streaming")
        self.btn_stream.setObjectName("controlBtn")
        self.btn_stream.clicked.connect(self.toggle_streaming)
        c_lay.addWidget(self.btn_stream)

        rec_row = QHBoxLayout()
        rec_row.setSpacing(4)
        self.btn_record = QPushButton("Start Recording")
        self.btn_record.setObjectName("controlBtn")
        self.btn_record.clicked.connect(self.toggle_recording)
        self.btn_pause_rec = QPushButton("⏸")
        self.btn_pause_rec.setObjectName("toolBtn")
        self.btn_pause_rec.setFixedWidth(34)
        self.btn_pause_rec.setToolTip("Pause / Resume Recording")
        self.btn_pause_rec.setVisible(False)
        self.btn_pause_rec.clicked.connect(self._toggle_pause_recording)
        rec_row.addWidget(self.btn_record, 1)
        rec_row.addWidget(self.btn_pause_rec)
        c_lay.addLayout(rec_row)

        self.btn_studio_mode = QPushButton("Studio Mode")
        self.btn_studio_mode.setObjectName("controlBtn")
        self.btn_studio_mode.setCheckable(True)
        self.btn_studio_mode.setChecked(self.project.studio_mode)
        self.btn_studio_mode.clicked.connect(self.set_studio_mode)
        c_lay.addWidget(self.btn_studio_mode)

        self.btn_settings = QPushButton("Settings")
        self.btn_settings.setObjectName("controlBtn")
        self.btn_settings.clicked.connect(self._open_settings)
        c_lay.addWidget(self.btn_settings)

        self.btn_exit = QPushButton("Exit")
        self.btn_exit.setObjectName("controlBtn")
        self.btn_exit.clicked.connect(self.close)
        c_lay.addWidget(self.btn_exit)
        c_lay.addStretch(1)
        self.dock_controls = self._wrap_dock("Controls", ctrl_w, "dock_controls")

        self._reset_dock_layout()

    def _reset_dock_layout(self) -> None:
        docks = [
            self.dock_scenes,
            self.dock_sources,
            self.dock_audio,
            self.dock_transitions,
            self.dock_controls,
        ]
        for d in docks:
            d.setFloating(False)
            d.show()
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, d)

        # Place side-by-side horizontally across the bottom dock area (classic OBS layout)
        self.splitDockWidget(self.dock_scenes, self.dock_sources, Qt.Orientation.Horizontal)
        self.splitDockWidget(self.dock_sources, self.dock_audio, Qt.Orientation.Horizontal)
        self.splitDockWidget(self.dock_audio, self.dock_transitions, Qt.Orientation.Horizontal)
        self.splitDockWidget(self.dock_transitions, self.dock_controls, Qt.Orientation.Horizontal)

        self.resizeDocks(docks, [205, 250, 320, 195, 190], Qt.Orientation.Horizontal)
        self.resizeDocks(docks, [240, 240, 240, 240, 240], Qt.Orientation.Vertical)

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------
    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)

        self.lbl_status_msg = QLabel("Ready")
        self.lbl_status_msg.setStyleSheet("color: #9ba5bf; padding-left: 6px;")
        sb.addWidget(self.lbl_status_msg, 1)

        self.lbl_live = QLabel("● LIVE: 00:00:00")
        self.lbl_live.setStyleSheet("color: #6b7285; font-weight: 700; padding: 0 10px;")
        self.lbl_rec = QLabel("● REC: 00:00:00")
        self.lbl_rec.setStyleSheet("color: #6b7285; font-weight: 700; padding: 0 10px;")
        self.lbl_cpu = QLabel("CPU: 0.0%")
        self.lbl_cpu.setStyleSheet("padding: 0 10px;")
        self.lbl_fps = QLabel(f"FPS: 0.0 / {self.project.video.fps}")
        self.lbl_fps.setStyleSheet("padding: 0 10px;")
        self.lbl_dropped = QLabel("Dropped: 0")
        self.lbl_dropped.setStyleSheet("padding: 0 10px;")

        for w in (self.lbl_live, self.lbl_rec, self.lbl_cpu, self.lbl_fps, self.lbl_dropped):
            sb.addPermanentWidget(w)

    # ------------------------------------------------------------------
    # Hotkeys
    # ------------------------------------------------------------------
    def _bind_hotkeys(self) -> None:
        for sc in self._shortcuts:
            sc.setEnabled(False)
            sc.deleteLater()
        self._shortcuts.clear()

        hk = self.project.hotkeys
        bindings = [
            (hk.toggle_recording, self.toggle_recording),
            (hk.toggle_streaming, self.toggle_streaming),
            (hk.toggle_studio_mode, lambda: self.set_studio_mode(not self.project.studio_mode)),
            (hk.trigger_transition, self.trigger_studio_transition),
            (hk.mute_all, self.audio_mixer_widget.toggle_mute_all),
        ]
        for seq_str, slot in bindings:
            if seq_str:
                sc = QShortcut(QKeySequence(seq_str), self)
                sc.activated.connect(slot)
                self._shortcuts.append(sc)

    # ------------------------------------------------------------------
    # Active editable scene helpers
    # ------------------------------------------------------------------
    def _editable_scene(self) -> Optional[SceneConfig]:
        sid = (
            self.project.active_preview_scene_id
            if self.project.studio_mode
            else self.project.active_program_scene_id
        )
        return self.project.get_scene(sid)

    def _refresh_all_ui(self) -> None:
        self._refresh_scenes_list()
        self._refresh_sources_list()
        self._refresh_transition_controls()
        self._sync_canvas_scene()

    def _sync_canvas_scene(self) -> None:
        scene = self._editable_scene()
        self.preview_canvas.set_scene(
            scene,
            self.project.video.canvas_width,
            self.project.video.canvas_height,
        )
        self.preview_canvas.set_selected_source(self._selected_source_id)

    def _refresh_scenes_list(self) -> None:
        self.scenes_list.blockSignals(True)
        self.scenes_list.clear()
        editable_id = (
            self.project.active_preview_scene_id
            if self.project.studio_mode
            else self.project.active_program_scene_id
        )
        sel_row = 0
        for idx, sc in enumerate(self.project.scenes):
            badges = []
            if sc.id == self.project.active_program_scene_id:
                badges.append("LIVE")
            if self.project.studio_mode and sc.id == self.project.active_preview_scene_id:
                badges.append("PRV")
            suffix = f"   [{' / '.join(badges)}]" if badges else ""
            item = QListWidgetItem(f"{sc.name}{suffix}")
            item.setData(Qt.ItemDataRole.UserRole, sc.id)
            self.scenes_list.addItem(item)
            if sc.id == editable_id:
                sel_row = idx
        if self.scenes_list.count() > 0:
            self.scenes_list.setCurrentRow(sel_row)
        self.scenes_list.blockSignals(False)

    def _refresh_sources_list(self) -> None:
        scene = self._editable_scene()
        self.sources_list.blockSignals(True)
        self.sources_list.clear()
        sel_row = -1
        if scene is not None:
            # Display foreground-first (reversed z-order), matching OBS Studio
            ordered = list(reversed(scene.sources))
            for row_idx, src in enumerate(ordered):
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, src.id)
                row_w = _SourceRowWidget(
                    src,
                    on_toggle_vis=lambda sid: self._handle_source_action("toggle_visible", sid),
                    on_toggle_lock=lambda sid: self._handle_source_action("toggle_lock", sid),
                )
                item.setSizeHint(QSize(0, 30))
                self.sources_list.addItem(item)
                self.sources_list.setItemWidget(item, row_w)
                if src.id == self._selected_source_id:
                    sel_row = row_idx
        if sel_row >= 0:
            self.sources_list.setCurrentRow(sel_row)
        else:
            self._selected_source_id = ""
        self.sources_list.blockSignals(False)
        self.preview_canvas.set_selected_source(self._selected_source_id)

    def _refresh_transition_controls(self) -> None:
        t = self.project.transition
        self.trans_combo.blockSignals(True)
        idx = self.trans_combo.findData(t.transition_type)
        if idx >= 0:
            self.trans_combo.setCurrentIndex(idx)
        self.trans_combo.blockSignals(False)

        self.trans_dur_spin.blockSignals(True)
        self.trans_dur_spin.setValue(int(t.duration_ms))
        self.trans_dur_spin.blockSignals(False)
        self.lbl_mid_trans.setText(f"{self.trans_combo.currentText()} ({t.duration_ms} ms)")

    # ------------------------------------------------------------------
    # Studio Mode & Transitions
    # ------------------------------------------------------------------
    def set_studio_mode(self, enabled: bool) -> None:
        self.project.studio_mode = bool(enabled)
        self.btn_studio_mode.blockSignals(True)
        self.btn_studio_mode.setChecked(self.project.studio_mode)
        self.btn_studio_mode.blockSignals(False)
        self._act_studio_mode.blockSignals(True)
        self._act_studio_mode.setChecked(self.project.studio_mode)
        self._act_studio_mode.blockSignals(False)
        self._apply_studio_mode_layout()
        self._refresh_all_ui()

    def _apply_studio_mode_layout(self) -> None:
        is_studio = self.project.studio_mode
        self.studio_mid_panel.setVisible(is_studio)
        self.program_panel.setVisible(is_studio)
        self.preview_header.setVisible(is_studio)
        if is_studio:
            self.preview_header.setText("PREVIEW  •  STAGE & EDIT")

    def _on_transition_changed(self) -> None:
        self.project.transition.transition_type = str(self.trans_combo.currentData())
        self.project.transition.duration_ms = int(self.trans_dur_spin.value())
        self.lbl_mid_trans.setText(
            f"{self.trans_combo.currentText()} ({self.project.transition.duration_ms} ms)"
        )

    def trigger_studio_transition(self) -> None:
        if self.project.studio_mode:
            self.compositor.transition_preview_to_program(swap=self.chk_swap_scenes.isChecked())
        else:
            # In standard mode, cycle to the next scene for quick testing
            if len(self.project.scenes) > 1:
                ids = [s.id for s in self.project.scenes]
                cur = ids.index(self.project.active_program_scene_id) if self.project.active_program_scene_id in ids else 0
                nxt = ids[(cur + 1) % len(ids)]
                self.compositor.trigger_transition(nxt)
        self._refresh_all_ui()

    def _trigger_quick_cut(self) -> None:
        if self.project.studio_mode:
            old_prog = self.project.active_program_scene_id
            self.compositor.trigger_transition(
                self.project.active_preview_scene_id,
                transition_type=TransitionType.CUT.value,
                duration_ms=0,
            )
            if self.chk_swap_scenes.isChecked() and old_prog:
                self.project.active_preview_scene_id = old_prog
            self._refresh_all_ui()

    # ------------------------------------------------------------------
    # Scene CRUD
    # ------------------------------------------------------------------
    def _on_scene_clicked(self, item: QListWidgetItem) -> None:
        sid = str(item.data(Qt.ItemDataRole.UserRole))
        if self.project.studio_mode:
            self.project.active_preview_scene_id = sid
        else:
            self.compositor.trigger_transition(sid)
            self.project.active_preview_scene_id = sid
        self._selected_source_id = ""
        self._refresh_all_ui()

    def _on_scene_double_clicked(self, item: QListWidgetItem) -> None:
        sid = str(item.data(Qt.ItemDataRole.UserRole))
        if self.project.studio_mode:
            self.project.active_preview_scene_id = sid
            self.trigger_studio_transition()

    def _add_scene(self) -> None:
        name, ok = QInputDialog.getText(
            self, "Add Scene", "Scene name:", text=f"Scene {len(self.project.scenes) + 1}"
        )
        if not ok or not name.strip():
            return
        sc = SceneConfig(name=name.strip())
        self.project.scenes.append(sc)
        if self.project.studio_mode:
            self.project.active_preview_scene_id = sc.id
        else:
            self.compositor.trigger_transition(sc.id)
        self._selected_source_id = ""
        self._refresh_all_ui()

    def _remove_scene(self) -> None:
        if len(self.project.scenes) <= 1:
            QMessageBox.information(self, "Cannot Remove", "At least one scene must remain.")
            return
        item = self.scenes_list.currentItem()
        if not item:
            return
        sid = str(item.data(Qt.ItemDataRole.UserRole))
        self.project.scenes = [s for s in self.project.scenes if s.id != sid]
        fallback = self.project.scenes[0].id
        if self.project.active_program_scene_id == sid:
            self.project.active_program_scene_id = fallback
        if self.project.active_preview_scene_id == sid:
            self.project.active_preview_scene_id = fallback
        self.compositor.prune_unused_sources()
        self._selected_source_id = ""
        self._refresh_all_ui()

    def _duplicate_scene(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        clone_dict = copy.deepcopy(scene.to_dict())
        clone_dict.pop("id", None)
        clone_dict["name"] = f"{scene.name} (Copy)"
        for s in clone_dict.get("sources", []):
            s.pop("id", None)
        cloned = SceneConfig.from_dict(clone_dict)
        self.project.scenes.append(cloned)
        if self.project.studio_mode:
            self.project.active_preview_scene_id = cloned.id
        else:
            self.compositor.trigger_transition(cloned.id)
        self._refresh_all_ui()

    def _rename_scene(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Scene", "New name:", text=scene.name)
        if ok and name.strip():
            scene.name = name.strip()
            self._refresh_scenes_list()

    def _move_scene(self, delta: int) -> None:
        row = self.scenes_list.currentRow()
        nxt = row + delta
        if 0 <= row < len(self.project.scenes) and 0 <= nxt < len(self.project.scenes):
            self.project.scenes[row], self.project.scenes[nxt] = (
                self.project.scenes[nxt],
                self.project.scenes[row],
            )
            self._refresh_scenes_list()

    # ------------------------------------------------------------------
    # Source CRUD & Transform actions
    # ------------------------------------------------------------------
    def _on_source_row_changed(self, row: int) -> None:
        item = self.sources_list.item(row)
        self._selected_source_id = str(item.data(Qt.ItemDataRole.UserRole)) if item else ""
        self.preview_canvas.set_selected_source(self._selected_source_id)

    def _on_canvas_source_selected(self, source_id: str) -> None:
        self._selected_source_id = source_id
        self.sources_list.blockSignals(True)
        matched = -1
        for i in range(self.sources_list.count()):
            if str(self.sources_list.item(i).data(Qt.ItemDataRole.UserRole)) == source_id:
                matched = i
                break
        if matched >= 0:
            self.sources_list.setCurrentRow(matched)
        else:
            self.sources_list.clearSelection()
        self.sources_list.blockSignals(False)

    def _on_canvas_source_transformed(self, source_id: str) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        src = next((s for s in scene.sources if s.id == source_id), None)
        if src is not None:
            self.lbl_status_msg.setText(
                f"{src.name}  —  X:{src.x:.0f}  Y:{src.y:.0f}  W:{src.width:.0f}  H:{src.height:.0f}"
            )

    def _add_source(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        dlg = AddSourceDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        stype, name = dlg.selected_source()
        cw = self.project.video.canvas_width
        ch = self.project.video.canvas_height
        # Smart default sizing per source type
        if stype in (SourceType.SCREEN, SourceType.COLOR):
            x, y, w, h = 0.0, 0.0, float(cw), float(ch)
        elif stype == SourceType.TEXT:
            w, h = min(760.0, cw * 0.65), 110.0
            x, y = (cw - w) / 2.0, ch - h - 48.0
        elif stype == SourceType.WEBCAM:
            w, h = 384.0, 216.0
            x, y = cw - w - 32.0, ch - h - 32.0
        else:
            w, h = cw * 0.6, ch * 0.6
            x, y = (cw - w) / 2.0, (ch - h) / 2.0

        src = SourceConfig(
            name=name,
            source_type=stype.value,
            x=x,
            y=y,
            width=w,
            height=h,
            settings=SourceConfig.default_settings(stype),
        )
        scene.sources.append(src)
        self._selected_source_id = src.id
        self._refresh_sources_list()

        # Immediately open properties for types that benefit from configuration
        if stype in (SourceType.IMAGE, SourceType.MEDIA, SourceType.TEXT, SourceType.COLOR, SourceType.WEBCAM):
            prop_dlg = SourcePropertiesDialog(src, self)
            prop_dlg.exec()
            self._refresh_sources_list()

    def _handle_source_action(self, action: str, source_id: str) -> None:
        scene = self._editable_scene()
        if scene is None or not source_id:
            return
        idx = next((i for i, s in enumerate(scene.sources) if s.id == source_id), -1)
        if idx < 0:
            return
        src = scene.sources[idx]
        cw = float(self.project.video.canvas_width)
        ch = float(self.project.video.canvas_height)

        if action == "properties":
            dlg = SourcePropertiesDialog(src, self)
            dlg.exec()
        elif action == "filters":
            dlg = FiltersDialog(src, self)
            dlg.exec()
        elif action == "fit_screen":
            aspect = src.width / max(1.0, src.height)
            if cw / ch > aspect:
                src.height = ch
                src.width = round(ch * aspect, 1)
            else:
                src.width = cw
                src.height = round(cw / aspect, 1)
            src.x = round((cw - src.width) / 2.0, 1)
            src.y = round((ch - src.height) / 2.0, 1)
        elif action == "stretch_screen":
            src.x, src.y, src.width, src.height = 0.0, 0.0, cw, ch
        elif action == "center_screen":
            src.x = round((cw - src.width) / 2.0, 1)
            src.y = round((ch - src.height) / 2.0, 1)
        elif action == "rotate_cw":
            src.rotation = (src.rotation + 90.0) % 360.0
        elif action == "rotate_ccw":
            src.rotation = (src.rotation - 90.0) % 360.0
        elif action == "reset_transform":
            src.x, src.y, src.width, src.height, src.rotation, src.opacity = 0.0, 0.0, cw, ch, 0.0, 1.0
        elif action == "move_up" and idx < len(scene.sources) - 1:
            scene.sources[idx], scene.sources[idx + 1] = scene.sources[idx + 1], scene.sources[idx]
        elif action == "move_down" and idx > 0:
            scene.sources[idx], scene.sources[idx - 1] = scene.sources[idx - 1], scene.sources[idx]
        elif action == "move_top":
            scene.sources.append(scene.sources.pop(idx))
        elif action == "move_bottom":
            scene.sources.insert(0, scene.sources.pop(idx))
        elif action == "toggle_lock":
            src.locked = not src.locked
        elif action == "toggle_visible":
            src.visible = not src.visible
        elif action == "duplicate":
            d = copy.deepcopy(src.to_dict())
            d.pop("id", None)
            d["name"] = f"{src.name} (Copy)"
            d["x"] = src.x + 24.0
            d["y"] = src.y + 24.0
            dup = SourceConfig.from_dict(d)
            scene.sources.append(dup)
            self._selected_source_id = dup.id
        elif action == "remove":
            scene.sources.pop(idx)
            self.compositor.prune_unused_sources()
            self._selected_source_id = ""

        self._refresh_sources_list()
        self._sync_canvas_scene()

    # ------------------------------------------------------------------
    # Recording & Live Streaming
    # ------------------------------------------------------------------
    def toggle_recording(self) -> None:
        if self.outputs.is_recording:
            path = self.outputs.stop_recording()
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Recording saved: {path}")
            return

        if not find_ffmpeg():
            QMessageBox.critical(self, "FFmpeg Missing", "FFmpeg is required to record. Please install ffmpeg on PATH.")
            return
        try:
            path = self.outputs.start_recording(
                self.project.video, self.project.recording, self.project.audio
            )
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Recording to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Recording Error", str(exc))

    def _toggle_pause_recording(self) -> None:
        paused = self.outputs.toggle_pause_recording()
        self.btn_pause_rec.setText("▶" if paused else "⏸")
        self.lbl_status_msg.setText("Recording paused" if paused else "Recording resumed")

    def toggle_streaming(self) -> None:
        if self.outputs.is_streaming:
            self.outputs.stop_streaming()
            self._update_output_buttons()
            self.lbl_status_msg.setText("Stream stopped")
            return

        if not find_ffmpeg():
            QMessageBox.critical(self, "FFmpeg Missing", "FFmpeg is required to stream. Please install ffmpeg on PATH.")
            return

        if not self.project.stream.server_url.strip():
            QMessageBox.warning(
                self,
                "Stream Not Configured",
                "Please enter your RTMP Server URL and Stream Key in Settings → Stream.",
            )
            self._open_settings(initial_tab=0)
            return

        try:
            self.outputs.start_streaming(
                self.project.video, self.project.stream, self.project.audio
            )
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Streaming live to {self.project.stream.service}")
        except Exception as exc:
            QMessageBox.critical(self, "Streaming Error", str(exc))

    def _update_output_buttons(self) -> None:
        if self.outputs.is_recording:
            self.btn_record.setText("Stop Recording")
            self.btn_record.setObjectName("controlBtnActiveRec")
            self.btn_pause_rec.setVisible(True)
            self.btn_pause_rec.setText("▶" if self.outputs.is_recording_paused else "⏸")
        else:
            self.btn_record.setText("Start Recording")
            self.btn_record.setObjectName("controlBtn")
            self.btn_pause_rec.setVisible(False)
        self.btn_record.style().unpolish(self.btn_record)
        self.btn_record.style().polish(self.btn_record)

        if self.outputs.is_streaming:
            self.btn_stream.setText("Stop Streaming")
            self.btn_stream.setObjectName("controlBtnActiveStream")
        else:
            self.btn_stream.setText("Start Streaming")
            self.btn_stream.setObjectName("controlBtn")
        self.btn_stream.style().unpolish(self.btn_stream)
        self.btn_stream.style().polish(self.btn_stream)

    # ------------------------------------------------------------------
    # Tools, Settings, Persistence
    # ------------------------------------------------------------------
    def _open_settings(self, initial_tab: int = 0) -> None:
        dlg = SettingsDialog(self.project, self)
        if isinstance(initial_tab, int):
            dlg.tabs.setCurrentIndex(initial_tab)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._bind_hotkeys()
            self._sync_canvas_scene()
            save_project(self.project)
            self.lbl_status_msg.setText("Settings saved")

    def _add_greenscreen_demo(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        chroma = FilterConfig.create_default(FilterType.CHROMA_KEY, name="Chroma Key (Green)")
        src = SourceConfig(
            name="Green Screen Host (Demo)",
            source_type=SourceType.TEST_PATTERN.value,
            x=860.0,
            y=340.0,
            width=380.0,
            height=340.0,
            settings={"mode": "green_screen", "label": "CHROMA KEY DEMO", "show_clock": False},
            filters=[chroma],
        )
        scene.sources.append(src)
        self._selected_source_id = src.id
        self._refresh_sources_list()
        self.lbl_status_msg.setText("Added Green Screen demo with Chroma Key filter — click ✨ Filters to tune it!")

    def _add_test_tone_channel(self) -> None:
        cfg = AudioChannelConfig(
            name="Broadcast Tone (440 Hz)",
            channel_type="test_tone",
            volume=0.65,
            muted=False,
            frequency=440.0,
        )
        self.project.audio_channels.append(cfg)
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.lbl_status_msg.setText("Added 440 Hz stereo test tone to Audio Mixer")

    def _save_project_now(self) -> None:
        path = save_project(self.project)
        self.lbl_status_msg.setText(f"Saved scene collection to {path}")

    def _export_project(self) -> None:
        fn, _ = QFileDialog.getSaveFileName(self, "Export Scene Collection", "studio_collection.json", "JSON (*.json)")
        if fn:
            save_project(self.project, fn)
            self.lbl_status_msg.setText(f"Exported to {fn}")

    def _import_project(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Import Scene Collection", "", "JSON (*.json)")
        if not fn:
            return
        self.project = load_project(fn)
        self.compositor.set_project(self.project)
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.set_studio_mode(self.project.studio_mode)
        self._bind_hotkeys()
        self._refresh_all_ui()
        self.setWindowTitle(f"{__app_name__} {__version__} — {self.project.collection_name}")
        self.lbl_status_msg.setText(f"Loaded scene collection: {os.path.basename(fn)}")

    def _reset_default_project(self) -> None:
        self.project = StudioProject.create_default(recordings_dir=default_recordings_dir())
        self.compositor.set_project(self.project)
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.set_studio_mode(False)
        self._bind_hotkeys()
        self._refresh_all_ui()
        self.lbl_status_msg.setText("Reset to default multi-scene broadcast preset")

    def _open_recordings_folder(self) -> None:
        folder = self.project.recording.output_dir or default_recordings_dir()
        os.makedirs(folder, exist_ok=True)
        try:
            if sys.platform.startswith("linux"):
                subprocess.Popen(["xdg-open", folder])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            elif os.name == "nt":
                os.startfile(folder)  # type: ignore[attr-defined]
        except Exception:
            QMessageBox.information(self, "Recordings Folder", f"Recordings are saved to:\n{folder}")

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _show_about(self) -> None:
        hk = self.project.hotkeys
        QMessageBox.about(
            self,
            f"About {__app_name__}",
            f"<h3>{__app_name__} v{__version__}</h3>"
            "<p>Open-source Python broadcast & recording studio built with PyQt6, OpenCV, NumPy, and FFmpeg.</p>"
            "<p><b>Keyboard Shortcuts:</b><br>"
            f"• Record: <code>{hk.toggle_recording}</code><br>"
            f"• Stream: <code>{hk.toggle_streaming}</code><br>"
            f"• Studio Mode: <code>{hk.toggle_studio_mode}</code><br>"
            f"• Transition: <code>{hk.trigger_transition}</code><br>"
            f"• Mute All: <code>{hk.mute_all}</code></p>",
        )

    # ------------------------------------------------------------------
    # Live UI Tick (~30Hz)
    # ------------------------------------------------------------------
    def _on_ui_tick(self) -> None:
        prog, prev = self.compositor.get_latest_frames()
        if self.project.studio_mode:
            if prev is not None:
                self.preview_canvas.update_frame(prev)
            if prog is not None:
                self.program_canvas.update_frame(prog)
        else:
            if prog is not None:
                self.preview_canvas.update_frame(prog)

        self.audio_mixer_widget.refresh_meters()

        # Check for unexpected FFmpeg output errors (e.g. invalid RTMP URL)
        err = self.outputs.check_errors()
        if err:
            self._update_output_buttons()
            self.lbl_status_msg.setText(err)

        # Update status bar metrics
        if self.outputs.is_streaming:
            self.lbl_live.setText(f"● LIVE: {_format_hms(self.outputs.streaming_elapsed)}")
            self.lbl_live.setStyleSheet("color: #34d378; font-weight: 700; padding: 0 10px;")
        else:
            self.lbl_live.setText("● LIVE: 00:00:00")
            self.lbl_live.setStyleSheet("color: #6b7285; font-weight: 700; padding: 0 10px;")

        if self.outputs.is_recording:
            paused = self.outputs.is_recording_paused
            tag = "PAUSED" if paused else "REC"
            col = "#f0b429" if paused else "#ff4d5a"
            self.lbl_rec.setText(f"● {tag}: {_format_hms(self.outputs.recording_elapsed)}")
            self.lbl_rec.setStyleSheet(f"color: {col}; font-weight: 700; padding: 0 10px;")
        else:
            self.lbl_rec.setText("● REC: 00:00:00")
            self.lbl_rec.setStyleSheet("color: #6b7285; font-weight: 700; padding: 0 10px;")

        self._cpu_tick += 1
        if self._cpu_tick % 15 == 0:
            try:
                cores = max(1, psutil.cpu_count() or 1)
                self._last_cpu_pct = self._proc_monitor.cpu_percent(interval=None) / cores
            except Exception:
                pass
            self.lbl_cpu.setText(f"CPU: {self._last_cpu_pct:.1f}%")

        self.lbl_fps.setText(f"FPS: {self.compositor.actual_fps:.1f} / {self.project.video.fps}")
        self.lbl_dropped.setText(f"Dropped: {self.outputs.dropped_frames}")

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        try:
            save_project(self.project)
        except Exception:
            pass
        self.outputs.shutdown()
        self.compositor.stop()
        self.mixer.stop()
        super().closeEvent(event)
