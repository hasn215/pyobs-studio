"""Bespoke Custom Studio Layout — Top Command Bar, Left Scene/Layer Rail, Hero Stage, Right Multi-Tool Deck, Bottom Transport Console."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import psutil
from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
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
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pyobs import __app_name__, __version__
from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.core.output import OutputManager, find_ffmpeg
from pyobs.core.remote import RemoteDeckServer
from pyobs.core.replay import ReplayBuffer
from pyobs.core.voice_changer import VOICE_PRESETS, VOICE_PRESET_MAP
from pyobs.models import (
    QUALITY_MODE_PRESETS,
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
from pyobs.ui.audio_mixer_widget import AudioMixerWidget, StereoVUMeterWidget
from pyobs.ui.canvas import BroadcastCanvasWidget
from pyobs.ui.dialogs import AddSourceDialog, FiltersDialog, SettingsDialog, SourcePropertiesDialog
from pyobs.ui.panels import (
    LiveStatsRemotePanel,
    SoundboardPanel,
    VideoCompressorDialog,
    VoiceChangerPanel,
)
from pyobs.ui.theme import THEME_PALETTES, get_theme_qss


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
    """Compact layer row with icon, name, FX badge, visibility eye, and lock button."""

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
            SourceType.TIMER.value: "⏱",
            SourceType.TICKER.value: "📰",
            SourceType.SLIDESHOW.value: "🎞",
        }
        icon_lbl = QLabel(type_icons.get(source.source_type, "•"))
        icon_lbl.setFixedWidth(18)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("color: #60a5fa; background: transparent; font-weight: 700;")

        self.name_lbl = QLabel(source.name)
        self.name_lbl.setMinimumWidth(40)
        self.name_lbl.setStyleSheet(
            f"background: transparent; color: {'#ecf1fb' if source.visible else '#69758f'};"
        )
        lay.addWidget(icon_lbl)
        lay.addWidget(self.name_lbl, 1)

        enabled_fx = sum(1 for f in source.filters if f.enabled)
        if enabled_fx > 0:
            fx_lbl = QLabel(f"{enabled_fx} fx")
            fx_lbl.setStyleSheet(
                "background-color: #253457; color: #7dd3fc; border-radius: 4px; "
                "padding: 1px 5px; font-size: 10px; font-weight: 700;"
            )
            lay.addWidget(fx_lbl)

        self.vis_btn = QPushButton("👁" if source.visible else "✕")
        self.vis_btn.setFixedSize(22, 20)
        self.vis_btn.setToolTip("Show / Hide Layer")
        self.vis_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: "
            + ("#b8c2db" if source.visible else "#5d667c")
            + "; padding: 0; } QPushButton:hover { color: #ffffff; }"
        )
        self.vis_btn.clicked.connect(lambda: on_toggle_vis(source.id))

        self.lock_btn = QPushButton("🔒" if source.locked else "🔓")
        self.lock_btn.setFixedSize(22, 20)
        self.lock_btn.setToolTip("Lock / Unlock Layer")
        self.lock_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: "
            + ("#f59e0b" if source.locked else "#5d667c")
            + "; padding: 0; } QPushButton:hover { color: #ffffff; }"
        )
        self.lock_btn.clicked.connect(lambda: on_toggle_lock(source.id))

        lay.addWidget(self.vis_btn)
        lay.addWidget(self.lock_btn)


class MainWindow(QMainWindow):
    """Original Studio One creator workspace — sleek, modular, and faster than classic OBS."""

    _remote_action_sig = pyqtSignal(str, dict)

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
            voice_changer=self.project.voice_changer,
        )
        self.outputs = OutputManager(self.compositor, self.mixer)
        self.replay_buffer = ReplayBuffer(
            self.compositor, self.mixer, duration_sec=self.project.recording.replay_buffer_seconds
        )
        self.remote_server = RemoteDeckServer(
            get_state=self._build_remote_state,
            dispatch_action=lambda act, data: self._remote_action_sig.emit(act, data),
            port=self.project.remote_port,
        )
        self._remote_action_sig.connect(self._handle_remote_action)

        self._selected_source_id: str = ""
        self._shortcuts: List[QShortcut] = []
        self._undo_stack: List[Dict[str, Any]] = []
        self._redo_stack: List[Dict[str, Any]] = []

        self._proc_monitor = psutil.Process(os.getpid())
        self._proc_monitor.cpu_percent(interval=None)
        self._last_cpu_pct: float = 0.0
        self._cpu_tick: int = 0

        self.setWindowTitle(f"{__app_name__} v{__version__} — {self.project.collection_name}")
        self.resize(1500, 910)

        self._build_menu_bar()
        self._build_custom_workspace()
        self._bind_hotkeys()

        self._refresh_all_ui()
        self._apply_studio_mode_layout()
        self._update_voice_pill()

        if auto_start_engines:
            self.compositor.start()
            self.mixer.start()

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(33)

    # ------------------------------------------------------------------
    # Menu Bar
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        m_file = mb.addMenu("&File")
        self._add_action(m_file, "Open Recordings Folder", self._open_recordings_folder)
        self._add_action(m_file, "Compress Video for Discord...", lambda: self.open_compressor_dialog(""))
        m_file.addSeparator()
        self._add_action(m_file, "Save Studio Project", self._save_project_now, "Ctrl+S")
        self._add_action(m_file, "Export Collection...", self._export_project)
        self._add_action(m_file, "Import Collection...", self._import_project)
        self._add_action(m_file, "Reset Default Studio", self._reset_default_project)
        m_file.addSeparator()
        self._add_action(m_file, "Settings...", self._open_settings, "Ctrl+,")
        m_file.addSeparator()
        self._add_action(m_file, "Exit", self.close, "Ctrl+Q")

        m_edit = mb.addMenu("&Edit")
        self._add_action(m_edit, "Undo", self.undo, "Ctrl+Z")
        self._add_action(m_edit, "Redo", self.redo, "Ctrl+Y")
        m_edit.addSeparator()
        self._add_action(m_edit, "Layer Properties...", lambda: self._handle_source_action("properties", self._selected_source_id))
        self._add_action(m_edit, "Layer Effects / Filters...", lambda: self._handle_source_action("filters", self._selected_source_id))
        self._add_action(m_edit, "Fit Layer to Screen", lambda: self._handle_source_action("fit_screen", self._selected_source_id), "Ctrl+F")
        self._add_action(m_edit, "Center Layer", lambda: self._handle_source_action("center_screen", self._selected_source_id), "Ctrl+D")
        self._add_action(m_edit, "Duplicate Layer", lambda: self._handle_source_action("duplicate", self._selected_source_id))

        m_tools = mb.addMenu("&Tools")
        self._add_action(m_tools, "Add Chroma Key Green Screen Demo", self._add_greenscreen_demo)
        self._add_action(m_tools, "Add Countdown Timer Overlay", lambda: self._quick_add_widget(SourceType.TIMER, "Countdown Timer"))
        self._add_action(m_tools, "Add Scrolling News Ticker", lambda: self._quick_add_widget(SourceType.TICKER, "Live Ticker"))
        self._add_action(m_tools, "Add Broadcast Test Tone Audio", self._add_test_tone_channel)

        m_help = mb.addMenu("&Help")
        self._add_action(m_help, "About & Shortcuts", self._show_about)

    def _add_action(self, menu, title: str, slot, shortcut: Optional[str] = None) -> QAction:
        act = QAction(title, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    # ------------------------------------------------------------------
    # Bespoke Custom Studio Layout (3-Column Workspace + Command Bar + Floating Transport)
    # ------------------------------------------------------------------
    def _build_custom_workspace(self) -> None:
        shell = QWidget()
        shell_lay = QVBoxLayout(shell)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)

        # 1. TOP STUDIO COMMAND BAR
        shell_lay.addWidget(self._build_top_command_bar())

        # 2. MAIN 3-COLUMN WORKSPACE (Left Rail | Hero Stage | Right Multi-Tool Deck)
        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(10, 10, 10, 10)
        body_lay.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(6)

        splitter.addWidget(self._build_left_rail())
        splitter.addWidget(self._build_center_stage())
        splitter.addWidget(self._build_right_command_deck())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([255, 875, 345])

        body_lay.addWidget(splitter, 1)
        shell_lay.addWidget(body, 1)

        # 3. BOTTOM FLOATING BROADCAST TRANSPORT CONSOLE
        shell_lay.addWidget(self._build_bottom_transport_bar())

        self.setCentralWidget(shell)

    def _build_top_command_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("commandBar")
        bar.setFixedHeight(50)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(10)

        brand = QLabel(f"◈  {__app_name__.upper()}")
        brand.setObjectName("brandPill")
        lay.addWidget(brand)

        # Quality Mode quick selector (fixes blurry desktop sharing in 1 click!)
        q_lbl = QLabel("Quality:")
        q_lbl.setStyleSheet("color: #8896b3; font-weight: 700; background: transparent;")
        self.quality_combo = QComboBox()
        self.quality_combo.setMinimumWidth(185)
        for qkey, info in QUALITY_MODE_PRESETS.items():
            self.quality_combo.addItem(info["label"], qkey)
        self.quality_combo.currentIndexChanged.connect(self._on_quality_mode_changed)
        lay.addWidget(q_lbl)
        lay.addWidget(self.quality_combo)

        # Quick workspace mode toggles
        self.btn_studio_mode = QPushButton("Dual Stage")
        self.btn_studio_mode.setCheckable(True)
        self.btn_studio_mode.setChecked(self.project.studio_mode)
        self.btn_studio_mode.setToolTip("Toggle Studio Mode (Preview + Program)")
        self.btn_studio_mode.clicked.connect(self.set_studio_mode)
        lay.addWidget(self.btn_studio_mode)

        self.btn_vertical = QPushButton("9:16 Vertical")
        self.btn_vertical.setCheckable(True)
        self.btn_vertical.setChecked(self.project.video.vertical_mode)
        self.btn_vertical.setToolTip("Switch between 16:9 Widescreen and 9:16 TikTok/Shorts/Reels canvas")
        self.btn_vertical.clicked.connect(self._toggle_vertical_mode)
        lay.addWidget(self.btn_vertical)

        self.btn_grid = QPushButton("Grid")
        self.btn_grid.setCheckable(True)
        self.btn_grid.setToolTip("Show Rule-of-Thirds alignment grid on canvas")
        self.btn_grid.clicked.connect(self._toggle_grid)
        lay.addWidget(self.btn_grid)

        lay.addStretch(1)

        # Live telemetry pills
        self.lbl_live = QLabel("● OFFLINE")
        self.lbl_live.setStyleSheet("color: #6b7285; font-weight: 800; padding: 0 6px; background: transparent;")
        self.lbl_rec = QLabel("● IDLE")
        self.lbl_rec.setStyleSheet("color: #6b7285; font-weight: 800; padding: 0 6px; background: transparent;")
        self.lbl_fps = QLabel("0 FPS")
        self.lbl_fps.setStyleSheet("color: #7dd3fc; font-weight: 700; padding: 0 6px; background: transparent;")
        self.lbl_cpu = QLabel("CPU 0%")
        self.lbl_cpu.setStyleSheet("color: #9ba8c4; font-weight: 600; padding: 0 6px; background: transparent;")
        for w in (self.lbl_live, self.lbl_rec, self.lbl_fps, self.lbl_cpu):
            lay.addWidget(w)

        # Theme switcher
        self.theme_combo = QComboBox()
        self.theme_combo.setFixedWidth(135)
        for key, pal in THEME_PALETTES.items():
            self.theme_combo.addItem(pal["label"], key)
        ti = self.theme_combo.findData(self.project.theme)
        if ti >= 0:
            self.theme_combo.setCurrentIndex(ti)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        lay.addWidget(self.theme_combo)

        btn_settings = QPushButton("⚙ Settings")
        btn_settings.clicked.connect(lambda: self._open_settings(0))
        lay.addWidget(btn_settings)

        return bar

    def _build_left_rail(self) -> QWidget:
        rail = QWidget()
        rail.setMinimumWidth(230)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # SCENES card
        sc_card = QFrame()
        sc_card.setObjectName("sideCard")
        sc_lay = QVBoxLayout(sc_card)
        sc_lay.setContentsMargins(10, 10, 10, 10)
        sc_lay.setSpacing(6)

        sc_hdr = QHBoxLayout()
        lbl_sc = QLabel("SCENES")
        lbl_sc.setObjectName("sectionTitle")
        add_sc_btn = QPushButton("+ New")
        add_sc_btn.setObjectName("toolBtn")
        add_sc_btn.clicked.connect(self._add_scene)
        sc_hdr.addWidget(lbl_sc)
        sc_hdr.addStretch(1)
        sc_hdr.addWidget(add_sc_btn)
        sc_lay.addLayout(sc_hdr)

        self.scenes_list = QListWidget()
        self.scenes_list.itemClicked.connect(self._on_scene_clicked)
        self.scenes_list.itemDoubleClicked.connect(self._on_scene_double_clicked)
        sc_lay.addWidget(self.scenes_list, 1)

        s_bar = QHBoxLayout()
        s_bar.setSpacing(4)
        for text, tip, cb in (
            ("⧉", "Duplicate Scene", self._duplicate_scene),
            ("✎", "Rename Scene", self._rename_scene),
            ("▲", "Move Up", lambda: self._move_scene(-1)),
            ("▼", "Move Down", lambda: self._move_scene(1)),
            ("🗑", "Delete Scene", self._remove_scene),
        ):
            b = QPushButton(text)
            b.setObjectName("toolBtn")
            b.setToolTip(tip)
            b.clicked.connect(cb)
            s_bar.addWidget(b)
        s_bar.addStretch(1)
        sc_lay.addLayout(s_bar)

        # LAYERS (Sources) card
        ly_card = QFrame()
        ly_card.setObjectName("sideCard")
        ly_lay = QVBoxLayout(ly_card)
        ly_lay.setContentsMargins(10, 10, 10, 10)
        ly_lay.setSpacing(6)

        ly_hdr = QHBoxLayout()
        lbl_ly = QLabel("LAYERS")
        lbl_ly.setObjectName("sectionTitle")
        add_ly_btn = QPushButton("+ Add Layer")
        add_ly_btn.setObjectName("toolBtn")
        add_ly_btn.clicked.connect(self._add_source)
        ly_hdr.addWidget(lbl_ly)
        ly_hdr.addStretch(1)
        ly_hdr.addWidget(add_ly_btn)
        ly_lay.addLayout(ly_hdr)

        self.sources_list = QListWidget()
        self.sources_list.setObjectName("sourcesList")
        self.sources_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sources_list.currentRowChanged.connect(self._on_source_row_changed)
        self.sources_list.itemDoubleClicked.connect(
            lambda _: self._handle_source_action("properties", self._selected_source_id)
        )
        ly_lay.addWidget(self.sources_list, 1)

        src_bar = QHBoxLayout()
        src_bar.setSpacing(4)
        for text, tip, cb in (
            ("⚙", "Properties", lambda: self._handle_source_action("properties", self._selected_source_id)),
            ("✨", "Effects & Chroma Key", lambda: self._handle_source_action("filters", self._selected_source_id)),
            ("▲", "Bring Forward", lambda: self._handle_source_action("move_up", self._selected_source_id)),
            ("▼", "Send Backward", lambda: self._handle_source_action("move_down", self._selected_source_id)),
            ("🗑", "Remove Layer", lambda: self._handle_source_action("remove", self._selected_source_id)),
        ):
            b = QPushButton(text)
            b.setObjectName("toolBtn")
            b.setToolTip(tip)
            b.clicked.connect(cb)
            src_bar.addWidget(b)
        src_bar.addStretch(1)
        ly_lay.addLayout(src_bar)

        lay.addWidget(sc_card, 4)
        lay.addWidget(ly_card, 6)
        return rail

    def _build_center_stage(self) -> QWidget:
        stage_wrap = QWidget()
        wrap_lay = QVBoxLayout(stage_wrap)
        wrap_lay.setContentsMargins(0, 0, 0, 0)
        wrap_lay.setSpacing(8)

        # Dual/Single hero viewport
        viewport_row = QHBoxLayout()
        viewport_row.setSpacing(8)

        self.preview_panel = QFrame()
        self.preview_panel.setObjectName("sideCard")
        prev_lay = QVBoxLayout(self.preview_panel)
        prev_lay.setContentsMargins(2, 2, 2, 2)
        prev_lay.setSpacing(0)

        self.preview_header = QLabel("PREVIEW  •  STAGE & EDIT")
        self.preview_header.setObjectName("viewportHeaderPreview")
        self.preview_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prev_lay.addWidget(self.preview_header)

        self.preview_canvas = BroadcastCanvasWidget(interactive=True)
        self.preview_canvas.source_selected.connect(self._on_canvas_source_selected)
        self.preview_canvas.source_transformed.connect(self._on_canvas_source_transformed)
        self.preview_canvas.action_requested.connect(self._handle_source_action)
        prev_lay.addWidget(self.preview_canvas, 1)

        # Center Studio Mode transition column
        self.studio_mid_panel = QFrame()
        self.studio_mid_panel.setObjectName("sideCard")
        self.studio_mid_panel.setFixedWidth(132)
        mid_lay = QVBoxLayout(self.studio_mid_panel)
        mid_lay.setContentsMargins(8, 16, 8, 16)
        mid_lay.setSpacing(10)
        mid_lay.addStretch(1)

        self.btn_studio_transition = QPushButton("Transition ➔")
        self.btn_studio_transition.setObjectName("transitionBtn")
        self.btn_studio_transition.clicked.connect(self.trigger_studio_transition)
        mid_lay.addWidget(self.btn_studio_transition)

        self.btn_studio_cut = QPushButton("Instant Cut")
        self.btn_studio_cut.clicked.connect(self._trigger_quick_cut)
        mid_lay.addWidget(self.btn_studio_cut)

        self.chk_swap_scenes = QCheckBox("Swap Scenes")
        self.chk_swap_scenes.setChecked(True)
        mid_lay.addWidget(self.chk_swap_scenes)

        self.lbl_mid_trans = QLabel("Fade (420 ms)")
        self.lbl_mid_trans.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_mid_trans.setStyleSheet("color: #8896b3; font-size: 11px; border: none;")
        mid_lay.addWidget(self.lbl_mid_trans)
        mid_lay.addStretch(1)

        # Program viewport
        self.program_panel = QFrame()
        self.program_panel.setObjectName("sideCard")
        prog_lay = QVBoxLayout(self.program_panel)
        prog_lay.setContentsMargins(2, 2, 2, 2)
        prog_lay.setSpacing(0)

        self.program_header = QLabel("PROGRAM  •  LIVE OUTPUT")
        self.program_header.setObjectName("viewportHeaderProgram")
        self.program_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prog_lay.addWidget(self.program_header)

        self.program_canvas = BroadcastCanvasWidget(interactive=False)
        prog_lay.addWidget(self.program_canvas, 1)

        viewport_row.addWidget(self.preview_panel, 1)
        viewport_row.addWidget(self.studio_mid_panel)
        viewport_row.addWidget(self.program_panel, 1)
        wrap_lay.addLayout(viewport_row, 1)

        # Compact Stage Action & Transition Bar under canvas
        stage_bar = QFrame()
        stage_bar.setObjectName("stageBar")
        stage_bar.setFixedHeight(44)
        sb_lay = QHBoxLayout(stage_bar)
        sb_lay.setContentsMargins(10, 5, 10, 5)
        sb_lay.setSpacing(6)

        for label, tip, cb in (
            ("Fit", "Fit selected layer to screen (Ctrl+F)", lambda: self._handle_source_action("fit_screen", self._selected_source_id)),
            ("Center", "Center selected layer (Ctrl+D)", lambda: self._handle_source_action("center_screen", self._selected_source_id)),
            ("↻ 90°", "Rotate 90° CW", lambda: self._handle_source_action("rotate_cw", self._selected_source_id)),
            ("✨ Effects", "Chroma Key, Shape Mask, BG Blur, Face Track", lambda: self._handle_source_action("filters", self._selected_source_id)),
            ("↶", "Undo (Ctrl+Z)", self.undo),
            ("↷", "Redo (Ctrl+Y)", self.redo),
        ):
            b = QPushButton(label)
            b.setObjectName("toolBtn")
            b.setToolTip(tip)
            b.clicked.connect(cb)
            sb_lay.addWidget(b)

        sb_lay.addStretch(1)

        t_lbl = QLabel("Transition:")
        t_lbl.setStyleSheet("color: #8896b3; font-weight: 700; background: transparent;")
        self.trans_combo = QComboBox()
        for label, val in TRANSITION_LABELS:
            self.trans_combo.addItem(label, val)
        self.trans_combo.currentIndexChanged.connect(self._on_transition_changed)

        self.trans_dur_spin = QSpinBox()
        self.trans_dur_spin.setRange(50, 5000)
        self.trans_dur_spin.setSingleStep(50)
        self.trans_dur_spin.setSuffix(" ms")
        self.trans_dur_spin.setFixedWidth(86)
        self.trans_dur_spin.valueChanged.connect(self._on_transition_changed)

        go_trans = QPushButton("Switch ➔")
        go_trans.setObjectName("toolBtn")
        go_trans.clicked.connect(self.trigger_studio_transition)

        sb_lay.addWidget(t_lbl)
        sb_lay.addWidget(self.trans_combo)
        sb_lay.addWidget(self.trans_dur_spin)
        sb_lay.addWidget(go_trans)

        wrap_lay.addWidget(stage_bar)
        return stage_wrap

    def _build_right_command_deck(self) -> QTabWidget:
        self.right_deck = QTabWidget()
        self.right_deck.setMinimumWidth(320)

        # Tab 1: Built-in Real-Time Voice Changer (12 Voices!)
        self.voice_panel = VoiceChangerPanel(self.mixer, self.project.voice_changer)
        self.voice_panel.changed.connect(self._on_voice_changed)
        self.right_deck.addTab(self.voice_panel, "🎙 Voice FX")

        # Tab 2: Audio Mixer + Per-Channel DSP
        self.audio_mixer_widget = AudioMixerWidget(self.mixer, self.project.audio_channels)
        self.right_deck.addTab(self.audio_mixer_widget, "🎚 Mixer")

        # Tab 3: Broadcast Soundboard
        self.soundboard_panel = SoundboardPanel(self.mixer, self.project.soundboard)
        self.soundboard_panel.pad_triggered.connect(
            lambda name: self.lbl_status_msg.setText(f"🔊 Fired Soundboard SFX: {name}")
        )
        self.right_deck.addTab(self.soundboard_panel, "🎛 Pads")

        # Tab 4: Live Telemetry Graphs, Multi-RTMP & Phone Remote
        self.stats_panel = LiveStatsRemotePanel()
        self.stats_panel.toggle_remote_requested.connect(self._toggle_remote_server)
        self.stats_panel.open_stream_settings_requested.connect(lambda: self._open_settings(0))
        self.right_deck.addTab(self.stats_panel, "📊 Live")

        return self.right_deck

    def _build_bottom_transport_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("transportBar")
        bar.setFixedHeight(64)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(10)

        # Left: Voice FX Quick Pill + Status toast
        self.btn_voice_pill = QPushButton("🎙 Voice FX: Off")
        self.btn_voice_pill.setObjectName("voicePillOff")
        self.btn_voice_pill.setToolTip("Click to toggle Voice Changer ON/OFF")
        self.btn_voice_pill.clicked.connect(self.toggle_voice_changer)
        lay.addWidget(self.btn_voice_pill)

        self.lbl_status_msg = QLabel("Ready — 1080p Studio Sharp Mode")
        self.lbl_status_msg.setStyleSheet("color: #8896b3; font-size: 11px; background: transparent;")
        self.lbl_status_msg.setMaximumWidth(260)
        lay.addWidget(self.lbl_status_msg)

        lay.addStretch(1)

        # Center: Primary Broadcast Controls
        self.btn_stream = QPushButton("📡  GO LIVE")
        self.btn_stream.setObjectName("primaryStreamBtn")
        self.btn_stream.clicked.connect(self.toggle_streaming)

        self.btn_record = QPushButton("⏺  RECORD")
        self.btn_record.setObjectName("primaryRecordBtn")
        self.btn_record.clicked.connect(self.toggle_recording)

        self.btn_pause_rec = QPushButton("⏸")
        self.btn_pause_rec.setObjectName("toolBtn")
        self.btn_pause_rec.setFixedSize(36, 36)
        self.btn_pause_rec.setVisible(False)
        self.btn_pause_rec.setToolTip("Pause / Resume Recording")
        self.btn_pause_rec.clicked.connect(self._toggle_pause_recording)

        self.btn_replay = QPushButton(f"⏪  REPLAY ({self.project.recording.replay_buffer_seconds}s)")
        self.btn_replay.setObjectName("replayBtn")
        self.btn_replay.setToolTip("Click once to arm Replay Buffer; click again to save the last N seconds!")
        self.btn_replay.clicked.connect(self.handle_replay_button)

        self.btn_stop_replay = QPushButton("✕")
        self.btn_stop_replay.setObjectName("toolBtn")
        self.btn_stop_replay.setFixedSize(30, 36)
        self.btn_stop_replay.setVisible(False)
        self.btn_stop_replay.setToolTip("Disarm / Stop Replay Buffer")
        self.btn_stop_replay.clicked.connect(self._stop_replay_buffer)

        self.btn_snapshot = QPushButton("📸  SNAP")
        self.btn_snapshot.setToolTip("Save instant PNG screenshot of live output")
        self.btn_snapshot.clicked.connect(self.take_snapshot)

        self.btn_compress = QPushButton("🗜  COMPRESS")
        self.btn_compress.setObjectName("compressBtn")
        self.btn_compress.setToolTip("Compress any recorded video for Discord (10/25/50/100MB) or custom size")
        self.btn_compress.clicked.connect(lambda: self.open_compressor_dialog(self.outputs.last_recording_path))

        for w in (
            self.btn_stream, self.btn_record, self.btn_pause_rec,
            self.btn_replay, self.btn_stop_replay, self.btn_snapshot, self.btn_compress,
        ):
            lay.addWidget(w)

        lay.addStretch(1)

        # Right: Master Output Meter
        m_wrap = QVBoxLayout()
        m_wrap.setSpacing(1)
        m_lbl = QLabel("MASTER OUT")
        m_lbl.setStyleSheet("color: #7c8aa6; font-size: 9px; font-weight: 800; letter-spacing: 1px; background: transparent;")
        self.master_meter = StereoVUMeterWidget()
        self.master_meter.setFixedWidth(165)
        m_wrap.addWidget(m_lbl)
        m_wrap.addWidget(self.master_meter)
        lay.addLayout(m_wrap)

        return bar

    # ------------------------------------------------------------------
    # Undo / Redo
    # ------------------------------------------------------------------
    def _push_undo_state(self) -> None:
        snap = {
            "scenes": [s.to_dict() for s in self.project.scenes],
            "prog": self.project.active_program_scene_id,
            "prev": self.project.active_preview_scene_id,
        }
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 35:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _apply_snapshot(self, snap: Dict[str, Any]) -> None:
        self.project.scenes = [SceneConfig.from_dict(d) for d in snap["scenes"]]
        self.project.active_program_scene_id = snap["prog"]
        self.project.active_preview_scene_id = snap["prev"]
        self.compositor.prune_unused_sources()
        self._refresh_all_ui()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        cur = {
            "scenes": [s.to_dict() for s in self.project.scenes],
            "prog": self.project.active_program_scene_id,
            "prev": self.project.active_preview_scene_id,
        }
        self._redo_stack.append(cur)
        self._apply_snapshot(self._undo_stack.pop())
        self.lbl_status_msg.setText("Undid last edit")

    def redo(self) -> None:
        if not self._redo_stack:
            return
        cur = {
            "scenes": [s.to_dict() for s in self.project.scenes],
            "prog": self.project.active_program_scene_id,
            "prev": self.project.active_preview_scene_id,
        }
        self._undo_stack.append(cur)
        self._apply_snapshot(self._redo_stack.pop())
        self.lbl_status_msg.setText("Redid edit")

    # ------------------------------------------------------------------
    # Quality Mode, Theme, Vertical Mode, Grid, Voice FX
    # ------------------------------------------------------------------
    def _on_quality_mode_changed(self) -> None:
        qkey = str(self.quality_combo.currentData())
        if qkey and qkey != self.project.video.quality_mode:
            self.project.apply_quality_mode(qkey)
            self._sync_canvas_scene()
            label = QUALITY_MODE_PRESETS.get(qkey, {}).get("label", qkey)
            self.lbl_status_msg.setText(f"Quality Mode → {label}")

    def _on_theme_changed(self) -> None:
        tkey = str(self.theme_combo.currentData())
        self.project.theme = tkey
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_theme_qss(tkey))

    def _toggle_vertical_mode(self, enabled: bool) -> None:
        self._push_undo_state()
        self.project.video.vertical_mode = bool(enabled)
        self.project.apply_quality_mode(self.project.video.quality_mode)
        self._sync_canvas_scene()
        self.lbl_status_msg.setText(
            f"Canvas switched to {self.project.video.canvas_width}x{self.project.video.canvas_height}"
        )

    def _toggle_grid(self, enabled: bool) -> None:
        self.preview_canvas.show_grid = bool(enabled)
        self.preview_canvas.update()

    def _on_voice_changed(self) -> None:
        self._update_voice_pill()
        vc = self.project.voice_changer
        info = VOICE_PRESET_MAP.get(vc.preset)
        if vc.enabled and info:
            self.lbl_status_msg.setText(f"Voice Changer Active: {info[2]} {info[1]}")
        else:
            self.lbl_status_msg.setText("Voice Changer Bypassed (Normal)")

    def toggle_voice_changer(self) -> None:
        vc = self.project.voice_changer
        vc.enabled = not vc.enabled
        if vc.enabled and vc.preset == "normal":
            vc.preset = "studio_host"
        self.voice_panel.sync_from_config(vc)
        self._on_voice_changed()

    def _update_voice_pill(self) -> None:
        vc = self.project.voice_changer
        info = VOICE_PRESET_MAP.get(vc.preset)
        if vc.enabled and info:
            self.btn_voice_pill.setText(f"{info[2]} {info[1]}")
            self.btn_voice_pill.setObjectName("voicePillOn")
        else:
            self.btn_voice_pill.setText("🎙 Voice FX: Off")
            self.btn_voice_pill.setObjectName("voicePillOff")
        self.btn_voice_pill.style().unpolish(self.btn_voice_pill)
        self.btn_voice_pill.style().polish(self.btn_voice_pill)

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
            (hk.save_replay, self.handle_replay_button),
            (hk.take_snapshot, self.take_snapshot),
            (hk.toggle_voice_changer, self.toggle_voice_changer),
        ]
        for seq_str, slot in bindings:
            if seq_str:
                sc = QShortcut(QKeySequence(seq_str), self)
                sc.activated.connect(slot)
                self._shortcuts.append(sc)

    # ------------------------------------------------------------------
    # Scene / Layer Sync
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
        self._refresh_quality_combo()
        self._sync_canvas_scene()

    def _refresh_quality_combo(self) -> None:
        self.quality_combo.blockSignals(True)
        idx = self.quality_combo.findData(self.project.video.quality_mode)
        if idx >= 0:
            self.quality_combo.setCurrentIndex(idx)
        self.quality_combo.blockSignals(False)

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
            for row_idx, src in enumerate(reversed(scene.sources)):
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
        self._apply_studio_mode_layout()
        self._refresh_all_ui()

    def _apply_studio_mode_layout(self) -> None:
        is_studio = self.project.studio_mode
        self.studio_mid_panel.setVisible(is_studio)
        self.program_panel.setVisible(is_studio)
        self.preview_header.setVisible(is_studio)

    def _on_transition_changed(self) -> None:
        self.project.transition.transition_type = str(self.trans_combo.currentData())
        self.project.transition.duration_ms = int(self.trans_dur_spin.value())
        self.lbl_mid_trans.setText(
            f"{self.trans_combo.currentText()} ({self.project.transition.duration_ms} ms)"
        )

    def trigger_studio_transition(self) -> None:
        if self.project.studio_mode:
            self.compositor.transition_preview_to_program(swap=self.chk_swap_scenes.isChecked())
        elif len(self.project.scenes) > 1:
            ids = [s.id for s in self.project.scenes]
            cur = ids.index(self.project.active_program_scene_id) if self.project.active_program_scene_id in ids else 0
            self.compositor.trigger_transition(ids[(cur + 1) % len(ids)])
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
        if self.project.studio_mode:
            self.project.active_preview_scene_id = str(item.data(Qt.ItemDataRole.UserRole))
            self.trigger_studio_transition()

    def _add_scene(self) -> None:
        name, ok = QInputDialog.getText(self, "New Scene", "Scene name:", text=f"Scene {len(self.project.scenes) + 1}")
        if not ok or not name.strip():
            return
        self._push_undo_state()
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
            return
        item = self.scenes_list.currentItem()
        if not item:
            return
        self._push_undo_state()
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
        self._push_undo_state()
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
            self._push_undo_state()
            self.project.scenes[row], self.project.scenes[nxt] = self.project.scenes[nxt], self.project.scenes[row]
            self._refresh_scenes_list()

    # ------------------------------------------------------------------
    # Source CRUD & Transform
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
            self.lbl_status_msg.setText(f"{src.name}  ({src.x:.0f}, {src.y:.0f}) {src.width:.0f}x{src.height:.0f}")

    def _add_source(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        dlg = AddSourceDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        stype, name = dlg.selected_source()
        self._quick_add_widget(stype, name, open_props=True)

    def _quick_add_widget(self, stype: SourceType, name: str, open_props: bool = False) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        self._push_undo_state()
        cw = float(self.project.video.canvas_width)
        ch = float(self.project.video.canvas_height)
        if stype in (SourceType.SCREEN, SourceType.COLOR):
            x, y, w, h = 0.0, 0.0, cw, ch
        elif stype == SourceType.TICKER:
            w, h = cw - 96.0, 74.0
            x, y = 48.0, ch - h - 36.0
        elif stype == SourceType.TIMER:
            w, h = min(760.0, cw * 0.5), 160.0
            x, y = (cw - w) / 2.0, (ch - h) / 2.0
        elif stype == SourceType.TEXT:
            w, h = min(900.0, cw * 0.65), 130.0
            x, y = (cw - w) / 2.0, ch - h - 60.0
        elif stype == SourceType.WEBCAM:
            w, h = cw * 0.24, ch * 0.26
            x, y = cw - w - 42.0, ch - h - 120.0
        else:
            w, h = cw * 0.6, ch * 0.6
            x, y = (cw - w) / 2.0, (ch - h) / 2.0

        src = SourceConfig(
            name=name,
            source_type=stype.value,
            x=x, y=y, width=w, height=h,
            settings=SourceConfig.default_settings(stype),
        )
        scene.sources.append(src)
        self._selected_source_id = src.id
        self._refresh_sources_list()
        if open_props and stype in (
            SourceType.IMAGE, SourceType.MEDIA, SourceType.TEXT, SourceType.COLOR,
            SourceType.WEBCAM, SourceType.TIMER, SourceType.TICKER, SourceType.SLIDESHOW,
        ):
            SourcePropertiesDialog(src, self).exec()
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

        if action not in ("properties", "filters"):
            self._push_undo_state()

        if action == "properties":
            SourcePropertiesDialog(src, self).exec()
        elif action == "filters":
            FiltersDialog(src, self).exec()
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
            d["x"] = src.x + 28.0
            d["y"] = src.y + 28.0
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
    # Recording, Multi-RTMP Streaming, Replay Buffer, Snapshot & Compressor
    # ------------------------------------------------------------------
    def open_compressor_dialog(self, video_path: str = "", title: str = "Video Compressor — Discord or Normal") -> None:
        dlg = VideoCompressorDialog(video_path=video_path, title=title, parent=self, project=self.project)
        dlg.exec()

    def _stop_replay_buffer(self) -> None:
        self.replay_buffer.stop()
        self._update_output_buttons()
        self.lbl_status_msg.setText("Replay Buffer stopped")

    def keyPressEvent(self, event) -> None:
        # Don't steal keys when typing in text inputs
        fw = QApplication.focusWidget()
        if isinstance(fw, (QSpinBox,)):
            super().keyPressEvent(event)
            return
        if fw is not None and fw.metaObject().className() in ("QLineEdit", "QPlainTextEdit", "QKeySequenceEdit"):
            super().keyPressEvent(event)
            return

        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected_source_id:
            self._handle_source_action("remove", self._selected_source_id)
            return

        nudge = {
            Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_Down: (0, 1),
        }.get(key)
        if nudge and self._selected_source_id:
            scene = self._editable_scene()
            src = next((s for s in scene.sources if s.id == self._selected_source_id), None) if scene else None
            if src is not None and not src.locked:
                step = 10.0 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
                src.x = round(src.x + nudge[0] * step, 1)
                src.y = round(src.y + nudge[1] * step, 1)
                self._on_canvas_source_transformed(src.id)
                self.preview_canvas.update()
                return
        super().keyPressEvent(event)

    def toggle_recording(self) -> None:
        if self.outputs.is_recording:
            path = self.outputs.stop_recording()
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Saved: {os.path.basename(path)}")
            if self.project.recording.prompt_compress_on_finish and path and os.path.isfile(path):
                self.open_compressor_dialog(path, title="Recording Complete — Compress for Discord or Keep Normal")
            return

        if not find_ffmpeg():
            QMessageBox.critical(self, "FFmpeg Missing", "FFmpeg is required to record.")
            return
        try:
            path = self.outputs.start_recording(self.project.video, self.project.recording, self.project.audio)
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Recording → {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Recording Error", str(exc))

    def _toggle_pause_recording(self) -> None:
        paused = self.outputs.toggle_pause_recording()
        self.btn_pause_rec.setText("▶" if paused else "⏸")
        self.lbl_status_msg.setText("Recording paused" if paused else "Recording resumed")

    def toggle_streaming(self) -> None:
        if self.outputs.is_streaming:
            archived_path = self.outputs.stop_streaming()
            self._update_output_buttons()
            self.lbl_status_msg.setText("Stream ended")
            if archived_path and self.project.recording.prompt_compress_on_finish and os.path.isfile(archived_path):
                self.open_compressor_dialog(archived_path, title="Stream Archive Complete — Compress for Discord or Keep Normal")
            return

        if not find_ffmpeg():
            QMessageBox.critical(self, "FFmpeg Missing", "FFmpeg is required to stream.")
            return

        if not self.project.stream.active_urls():
            QMessageBox.warning(self, "Stream Not Configured", "Add your RTMP URL & Stream Key in Settings → Stream.")
            self._open_settings(0)
            return

        try:
            urls = self.outputs.start_streaming(
                self.project.video, self.project.stream, self.project.audio, rec=self.project.recording
            )
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"LIVE on {len(urls)} stream destination(s)")
        except Exception as exc:
            QMessageBox.critical(self, "Streaming Error", str(exc))

    def handle_replay_button(self) -> None:
        if not self.replay_buffer.is_active:
            self.replay_buffer.start(self.project.video, self.project.recording.replay_buffer_seconds)
            self._update_output_buttons()
            self.lbl_status_msg.setText(f"Replay Buffer armed ({self.project.recording.replay_buffer_seconds}s rolling)")
            return
        try:
            out_path = self.replay_buffer.save_replay(
                self.project.video, self.project.recording, self.project.audio
            )
            self.lbl_status_msg.setText(f"⏪ Replay saved: {os.path.basename(out_path)}")
            if self.project.recording.prompt_compress_on_finish and os.path.isfile(out_path):
                self.open_compressor_dialog(out_path, title="Replay Clip Saved — Compress for Discord or Keep Normal")
        except Exception as exc:
            self.lbl_status_msg.setText(str(exc))

    def take_snapshot(self) -> None:
        prog, _ = self.compositor.get_latest_frames()
        if prog is None:
            return
        out_dir = self.project.recording.output_dir or default_recordings_dir()
        os.makedirs(out_dir, exist_ok=True)
        fn = os.path.join(out_dir, datetime.now().strftime("snapshot_%Y-%m-%d_%H-%M-%S.png"))
        cv2.imwrite(fn, prog)
        self.lbl_status_msg.setText(f"📸 Snapshot saved: {os.path.basename(fn)}")

    def _update_output_buttons(self) -> None:
        if self.outputs.is_recording:
            self.btn_record.setText("⏹  STOP REC")
            self.btn_record.setObjectName("primaryRecordBtnActive")
            self.btn_pause_rec.setVisible(True)
            self.btn_pause_rec.setText("▶" if self.outputs.is_recording_paused else "⏸")
        else:
            self.btn_record.setText("⏺  RECORD")
            self.btn_record.setObjectName("primaryRecordBtn")
            self.btn_pause_rec.setVisible(False)
        self.btn_record.style().unpolish(self.btn_record)
        self.btn_record.style().polish(self.btn_record)

        if self.outputs.is_streaming:
            cnt = self.outputs.active_stream_count
            self.btn_stream.setText(f"⏹  END LIVE ({cnt})" if cnt > 1 else "⏹  END LIVE")
            self.btn_stream.setObjectName("primaryStreamBtnActive")
        else:
            self.btn_stream.setText("📡  GO LIVE")
            self.btn_stream.setObjectName("primaryStreamBtn")
        self.btn_stream.style().unpolish(self.btn_stream)
        self.btn_stream.style().polish(self.btn_stream)

        if self.replay_buffer.is_active:
            self.btn_replay.setText(f"💾  SAVE CLIP ({self.replay_buffer.buffered_seconds:.0f}s)")
            self.btn_replay.setObjectName("replayBtnActive")
            self.btn_stop_replay.setVisible(True)
        else:
            self.btn_replay.setText(f"⏪  REPLAY ({self.project.recording.replay_buffer_seconds}s)")
            self.btn_replay.setObjectName("replayBtn")
            self.btn_stop_replay.setVisible(False)
        self.btn_replay.style().unpolish(self.btn_replay)
        self.btn_replay.style().polish(self.btn_replay)

    # ------------------------------------------------------------------
    # Phone Wi-Fi Stream Deck Remote
    # ------------------------------------------------------------------
    def _toggle_remote_server(self, enable: bool) -> None:
        if enable:
            try:
                self.remote_server.port = self.project.remote_port
                url = self.remote_server.start()
                self.stats_panel.set_remote_state(True, url)
                self.lbl_status_msg.setText(f"📱 Remote Deck live at {url}")
            except Exception as exc:
                self.stats_panel.set_remote_state(False, "")
                QMessageBox.warning(self, "Remote Deck Error", str(exc))
        else:
            self.remote_server.stop()
            self.stats_panel.set_remote_state(False, "")
            self.lbl_status_msg.setText("Phone Remote Deck stopped")

    def _build_remote_state(self) -> Dict[str, Any]:
        vc = self.project.voice_changer
        return {
            "is_recording": self.outputs.is_recording,
            "is_streaming": self.outputs.is_streaming,
            "scenes": [
                {"id": s.id, "name": s.name, "active": s.id == self.project.active_program_scene_id}
                for s in self.project.scenes
            ],
            "voices": [
                {
                    "id": pid,
                    "short": label.split(" ")[0],
                    "emoji": emoji,
                    "active": (vc.enabled and vc.preset == pid) or (not vc.enabled and pid == "normal"),
                }
                for pid, label, emoji, _d, _p in VOICE_PRESETS[:9]
            ],
            "pads": [{"id": p.id, "name": p.name, "color": p.color} for p in self.project.soundboard],
        }

    def _handle_remote_action(self, action: str, data: Dict[str, Any]) -> None:
        if action == "toggle_recording":
            self.toggle_recording()
        elif action == "toggle_streaming":
            self.toggle_streaming()
        elif action == "save_replay":
            self.handle_replay_button()
        elif action == "take_snapshot":
            self.take_snapshot()
        elif action == "trigger_transition":
            self.trigger_studio_transition()
        elif action == "toggle_mute_all":
            self.audio_mixer_widget.toggle_mute_all()
        elif action == "select_scene":
            sid = str(data.get("id", ""))
            if sid:
                self.compositor.trigger_transition(sid)
                self._refresh_all_ui()
        elif action == "set_voice":
            preset = str(data.get("preset", "normal"))
            self.project.voice_changer.preset = preset
            self.project.voice_changer.enabled = preset != "normal"
            self.voice_panel.sync_from_config(self.project.voice_changer)
            self._on_voice_changed()
        elif action == "trigger_pad":
            pid = str(data.get("id", ""))
            pad = next((p for p in self.project.soundboard if p.id == pid), None)
            if pad:
                self.mixer.trigger_soundpad(pad)

    # ------------------------------------------------------------------
    # Settings, Tools, Persistence
    # ------------------------------------------------------------------
    def _open_settings(self, initial_tab: int = 0) -> None:
        dlg = SettingsDialog(self.project, self)
        if isinstance(initial_tab, int):
            dlg.tabs.setCurrentIndex(initial_tab)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._bind_hotkeys()
            self._refresh_quality_combo()
            self._sync_canvas_scene()
            self._update_output_buttons()
            save_project(self.project)
            self.lbl_status_msg.setText("Settings saved")

    def _add_greenscreen_demo(self) -> None:
        scene = self._editable_scene()
        if scene is None:
            return
        self._push_undo_state()
        chroma = FilterConfig.create_default(FilterType.CHROMA_KEY, name="Chroma Key (Green)")
        src = SourceConfig(
            name="Green Screen Host (Demo)",
            source_type=SourceType.TEST_PATTERN.value,
            x=1320.0, y=520.0, width=520.0, height=460.0,
            settings={"mode": "green_screen", "label": "CHROMA KEY DEMO", "show_clock": False},
            filters=[chroma],
        )
        scene.sources.append(src)
        self._selected_source_id = src.id
        self._refresh_sources_list()
        self.lbl_status_msg.setText("Added Green Screen demo with Chroma Key filter!")

    def _add_test_tone_channel(self) -> None:
        cfg = AudioChannelConfig(
            name="Broadcast Tone (440 Hz)",
            channel_type="test_tone",
            volume=0.65,
            muted=False,
            frequency=440.0,
            voice_fx_enabled=True,
        )
        self.project.audio_channels.append(cfg)
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.lbl_status_msg.setText("Added 440 Hz tone routed through Voice FX")

    def _save_project_now(self) -> None:
        path = save_project(self.project)
        self.lbl_status_msg.setText(f"Saved: {os.path.basename(str(path))}")

    def _export_project(self) -> None:
        fn, _ = QFileDialog.getSaveFileName(self, "Export Studio Collection", "studio_collection.json", "JSON (*.json)")
        if fn:
            save_project(self.project, fn)
            self.lbl_status_msg.setText(f"Exported to {os.path.basename(fn)}")

    def _import_project(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Import Studio Collection", "", "JSON (*.json)")
        if not fn:
            return
        self.project = load_project(fn)
        self.compositor.set_project(self.project)
        self.mixer.voice_changer = self.project.voice_changer
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.voice_panel.sync_from_config(self.project.voice_changer)
        self.soundboard_panel.rebuild(self.project.soundboard)
        self.set_studio_mode(self.project.studio_mode)
        self._bind_hotkeys()
        self._refresh_all_ui()
        self._update_voice_pill()

    def _reset_default_project(self) -> None:
        self.project = StudioProject.create_default(recordings_dir=default_recordings_dir())
        self.compositor.set_project(self.project)
        self.mixer.voice_changer = self.project.voice_changer
        self.audio_mixer_widget.rebuild(self.project.audio_channels)
        self.voice_panel.sync_from_config(self.project.voice_changer)
        self.soundboard_panel.rebuild(self.project.soundboard)
        self.set_studio_mode(False)
        self._bind_hotkeys()
        self._refresh_all_ui()
        self._update_voice_pill()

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

    def _show_about(self) -> None:
        hk = self.project.hotkeys
        QMessageBox.about(
            self,
            f"About {__app_name__}",
            f"<h3>{__app_name__} v{__version__}</h3>"
            "<p>Your custom broadcast, recording, voice-changing & video compression studio.</p>"
            "<p><b>Hotkeys:</b><br>"
            f"• Record: <code>{hk.toggle_recording}</code> | Stream: <code>{hk.toggle_streaming}</code><br>"
            f"• Save Replay: <code>{hk.save_replay}</code> | Snapshot: <code>{hk.take_snapshot}</code><br>"
            f"• Voice Changer: <code>{hk.toggle_voice_changer}</code> | Dual Stage: <code>{hk.toggle_studio_mode}</code><br>"
            f"• Transition: <code>{hk.trigger_transition}</code> | Undo/Redo: <code>Ctrl+Z / Ctrl+Y</code></p>",
        )

    # ------------------------------------------------------------------
    # Live UI Tick (~30 Hz)
    # ------------------------------------------------------------------
    def _on_ui_tick(self) -> None:
        prog, prev = self.compositor.get_latest_frames()
        if self.project.studio_mode:
            if prev is not None:
                self.preview_canvas.update_frame(prev)
            if prog is not None:
                self.program_canvas.update_frame(prog)
        elif prog is not None:
            self.preview_canvas.update_frame(prog)

        self.audio_mixer_widget.refresh_meters()
        self.master_meter.set_reading(self.mixer.get_master_meter())

        err = self.outputs.check_errors()
        if err:
            self._update_output_buttons()
            self.lbl_status_msg.setText(err)

        if self.outputs.is_streaming:
            self.lbl_live.setText(f"● LIVE {_format_hms(self.outputs.streaming_elapsed)}")
            self.lbl_live.setStyleSheet("color: #4ade80; font-weight: 800; padding: 0 6px; background: transparent;")
        else:
            self.lbl_live.setText("● OFFLINE")
            self.lbl_live.setStyleSheet("color: #6b7285; font-weight: 800; padding: 0 6px; background: transparent;")

        if self.outputs.is_recording:
            paused = self.outputs.is_recording_paused
            tag = "PAUSED" if paused else "REC"
            col = "#fbbf24" if paused else "#fb7185"
            self.lbl_rec.setText(f"● {tag} {_format_hms(self.outputs.recording_elapsed)}")
            self.lbl_rec.setStyleSheet(f"color: {col}; font-weight: 800; padding: 0 6px; background: transparent;")
        else:
            self.lbl_rec.setText("● IDLE")
            self.lbl_rec.setStyleSheet("color: #6b7285; font-weight: 800; padding: 0 6px; background: transparent;")

        if self.replay_buffer.is_active:
            self.btn_replay.setText(f"💾  SAVE CLIP ({self.replay_buffer.buffered_seconds:.0f}s)")

        self._cpu_tick += 1
        if self._cpu_tick % 12 == 0:
            try:
                cores = max(1, psutil.cpu_count() or 1)
                self._last_cpu_pct = self._proc_monitor.cpu_percent(interval=None) / cores
            except Exception:
                pass
            self.lbl_cpu.setText(f"CPU {self._last_cpu_pct:.1f}%")
            v = self.project.video
            urls = self.project.stream.active_urls()
            rtmp_txt = f"{len(urls)} active RTMP target(s): {self.project.stream.service}" + (
                f" + {len(urls) - 1} extra" if len(urls) > 1 else ""
            )
            self.stats_panel.update_stats(
                self.compositor.actual_fps,
                self.compositor.render_ms,
                f"{v.canvas_width}x{v.canvas_height} @ {v.fps} FPS",
                self.outputs.dropped_frames,
                rtmp_txt,
            )

        self.lbl_fps.setText(f"{self.compositor.actual_fps:.0f}/{self.project.video.fps} FPS")

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        try:
            save_project(self.project)
        except Exception:
            pass
        self.remote_server.stop()
        self.replay_buffer.stop()
        self.outputs.shutdown()
        self.compositor.stop()
        self.mixer.stop()
        super().closeEvent(event)
