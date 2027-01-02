"""OBS-style Audio Mixer dock with custom-painted stereoscopic dB VU meters."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyobs.core.audio import MIN_DB, AudioMixer, MeterReading
from pyobs.models import AudioChannelConfig


class StereoVUMeterWidget(QWidget):
    """Broadcast horizontal stereo L/R VU meter (-60 dB to 0 dB) with peak hold & clip indicator."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._reading = MeterReading()
        self._muted = False
        self.setFixedHeight(29)
        self.setMinimumWidth(140)

        # Cached paint objects (zero per-frame QColor/QFont/QGradient churn)
        self._bg_col = QColor("#14161c")
        self._trough_col = QColor("#1e222d")
        self._peak_hot_col = QColor("#ff4757")
        self._peak_ok_col = QColor("#eef2ff")
        self._tick_pen = QPen(QColor("#78829c"), 1)
        self._tick_font = QFont("DejaVu Sans", 6)
        self._grad_cache_key: tuple[int, bool] = (-1, False)
        self._grad_cache: Optional[QLinearGradient] = None

    def set_reading(self, reading: MeterReading, muted: bool = False) -> None:
        old = self._reading
        if (
            muted == self._muted
            and abs(reading.left_db - old.left_db) < 0.15
            and abs(reading.right_db - old.right_db) < 0.15
            and abs(reading.peak_left_db - old.peak_left_db) < 0.15
            and abs(reading.peak_right_db - old.peak_right_db) < 0.15
        ):
            return
        self._reading = reading
        self._muted = muted
        self.update()

    @staticmethod
    def _db_to_ratio(db: float) -> float:
        return max(0.0, min(1.0, (db - MIN_DB) / (0.0 - MIN_DB)))

    def _get_gradient(self, w: int) -> QLinearGradient:
        key = (w, self._muted)
        if self._grad_cache is None or self._grad_cache_key != key:
            grad = QLinearGradient(0, 0, w, 0)
            if self._muted:
                grad.setColorAt(0.0, QColor("#3e4454"))
                grad.setColorAt(1.0, QColor("#5c6478"))
            else:
                grad.setColorAt(0.00, QColor("#1f9e53"))
                grad.setColorAt(0.65, QColor("#39cc6b"))
                grad.setColorAt(0.76, QColor("#e3c12b"))
                grad.setColorAt(0.88, QColor("#f07829"))
                grad.setColorAt(1.00, QColor("#e83845"))
            self._grad_cache = grad
            self._grad_cache_key = key
        return self._grad_cache

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w = self.width()
        h = self.height()

        p.fillRect(0, 0, w, h, self._bg_col)

        bar_h = 6
        y_l = 2
        y_r = 10

        p.fillRect(1, y_l, w - 2, bar_h, self._trough_col)
        p.fillRect(1, y_r, w - 2, bar_h, self._trough_col)

        grad = self._get_gradient(w)
        for y_pos, level_db, peak_db in (
            (y_l, self._reading.left_db, self._reading.peak_left_db),
            (y_r, self._reading.right_db, self._reading.peak_right_db),
        ):
            r = self._db_to_ratio(level_db)
            bw = int((w - 2) * r)
            if bw > 0:
                p.fillRect(1, y_pos, bw, bar_h, grad)

            pr = self._db_to_ratio(peak_db)
            if pr > 0.01:
                px = min(w - 3, max(1, int((w - 2) * pr)))
                peak_col = self._peak_hot_col if peak_db >= -3.0 else self._peak_ok_col
                p.fillRect(px, y_pos, 2, bar_h, peak_col)
            if peak_db >= -0.5 and not self._muted:
                p.fillRect(w - 4, y_pos, 3, bar_h, self._peak_hot_col)

        p.setPen(self._tick_pen)
        p.setFont(self._tick_font)
        for db_tick in (-60, -40, -20, -9, 0):
            ratio = self._db_to_ratio(float(db_tick))
            tx = int(1 + (w - 4) * ratio)
            p.drawLine(tx, 17, tx, 20)
            label = str(db_tick)
            lx = max(1, min(w - 10, tx - (4 if db_tick != 0 else 6)))
            p.drawText(lx, 28, label)

        p.end()


class AudioChannelConfigDialog(QDialog):
    """Dialog to add or edit an AudioMixer channel (Mic, Desktop, Per-App Audio, or Test Tone)."""

    def __init__(
        self,
        channel: Optional[AudioChannelConfig] = None,
        parent: Optional[QWidget] = None,
        default_type: str = "microphone",
    ):
        super().__init__(parent)
        self.setWindowTitle("Audio Source Properties" if channel else "Add Audio Source")
        self.setMinimumWidth(420)
        self._devices = AudioMixer.list_input_devices()

        layout = QVBoxLayout(self)
        form = QFormLayout()

        init_type = channel.channel_type if channel else default_type
        default_name = "Game / App Audio" if init_type == "app_audio" else "Mic / Aux 2"
        self.name_edit = QLineEdit(channel.name if channel else default_name)
        self.type_combo = QComboBox()
        self.type_combo.addItem("🎙  Microphone / Line Input", "microphone")
        self.type_combo.addItem("🔊  Desktop / All System Audio", "desktop")
        self.type_combo.addItem("🎮  Per-App Audio Capture (Game / App Only — Exclude Discord)", "app_audio")
        self.type_combo.addItem("🎵  Broadcast Test Tone (Synth)", "test_tone")
        idx = self.type_combo.findData(init_type)
        if idx >= 0:
            self.type_combo.setCurrentIndex(idx)

        self.device_combo = QComboBox()
        self.device_combo.addItem("System Default", None)
        for d in self._devices:
            self.device_combo.addItem(f"[{d['index']}] {d['name']}", d["index"])
        if channel and channel.device_index is not None:
            idx = self.device_combo.findData(channel.device_index)
            if idx >= 0:
                self.device_combo.setCurrentIndex(idx)

        app_row = QHBoxLayout()
        self.app_combo = QComboBox()
        self.app_combo.setEditable(True)
        self.app_refresh_btn = QPushButton("🔄")
        self.app_refresh_btn.setFixedWidth(34)
        self.app_refresh_btn.setToolTip("Refresh running apps & Windows audio sessions")
        self.app_refresh_btn.clicked.connect(self._populate_apps)
        app_row.addWidget(self.app_combo, 1)
        app_row.addWidget(self.app_refresh_btn)
        self._populate_apps(initial_proc=channel.app_process_name if channel else "")

        self.freq_spin = QSpinBox()
        self.freq_spin.setRange(60, 2000)
        self.freq_spin.setSuffix(" Hz")
        self.freq_spin.setValue(int(channel.frequency) if channel else 440)

        form.addRow("Name:", self.name_edit)
        form.addRow("Type:", self.type_combo)
        form.addRow("Audio Device:", self.device_combo)
        form.addRow("Target App:", app_row)
        form.addRow("Tone Frequency:", self.freq_spin)
        layout.addLayout(form)

        self.type_combo.currentIndexChanged.connect(self._update_fields)
        self._update_fields()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_apps(self, initial_proc: str = "") -> None:
        from pyobs.core.app_audio import list_audio_applications

        cur_txt = initial_proc or self.app_combo.currentText().strip()
        self.app_combo.clear()
        apps = list_audio_applications()
        for a in apps:
            self.app_combo.addItem(a.display_name, (a.process_name, a.pid))
        if cur_txt:
            for i in range(self.app_combo.count()):
                data = self.app_combo.itemData(i)
                if data and data[0].lower() == cur_txt.lower():
                    self.app_combo.setCurrentIndex(i)
                    return
            self.app_combo.setEditText(cur_txt)

    def _update_fields(self) -> None:
        t = str(self.type_combo.currentData())
        is_tone = t == "test_tone"
        is_app = t == "app_audio"
        self.device_combo.setEnabled(not is_tone and not is_app)
        self.app_combo.setEnabled(is_app)
        self.app_refresh_btn.setEnabled(is_app)
        self.freq_spin.setEnabled(is_tone)

    def apply_to(self, channel: AudioChannelConfig) -> AudioChannelConfig:
        channel.name = self.name_edit.text().strip() or "Audio"
        channel.channel_type = str(self.type_combo.currentData())
        channel.device_index = self.device_combo.currentData()
        channel.frequency = float(self.freq_spin.value())
        if channel.channel_type == "app_audio":
            typed = self.app_combo.currentText().strip()
            idx = self.app_combo.currentIndex()
            data = self.app_combo.itemData(idx) if (idx >= 0 and self.app_combo.itemText(idx) == typed) else None
            if isinstance(data, tuple) and len(data) == 2:
                channel.app_process_name = str(data[0])
                channel.app_pid = int(data[1]) if data[1] else None
            else:
                channel.app_process_name = typed
                channel.app_pid = None
            if channel.name in ("Game / App Audio", "Audio") and channel.app_process_name:
                channel.name = f"🎮 {channel.app_process_name}"
        return channel


class _AudioStripWidget(QFrame):
    """Single channel strip inside the Audio Mixer deck."""

    changed = pyqtSignal()
    edit_requested = pyqtSignal(str)
    dsp_requested = pyqtSignal(str)
    remove_requested = pyqtSignal(str)

    def __init__(self, cfg: AudioChannelConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cfg = cfg
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("QFrame { background-color: #161b28; border: 1px solid #263046; border-radius: 8px; }")
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos: self._open_menu(self.mapToGlobal(pos)))

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 7, 8, 7)
        root.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(5)
        self.name_lbl = QLabel(cfg.name)
        self.name_lbl.setStyleSheet("font-weight: 700; color: #e8ecf8; border: none; background: transparent;")
        self.db_lbl = QLabel(self._format_db(cfg.volume))
        self.db_lbl.setStyleSheet("color: #8f9db8; font-size: 11px; border: none; background: transparent;")
        self.db_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.dsp_btn = QPushButton("DSP")
        self.dsp_btn.setObjectName("toolBtn")
        self.dsp_btn.setFixedSize(40, 26)
        self.dsp_btn.setToolTip("Noise Gate, Compressor, 3-Band EQ, Sync Delay, Voice FX routing")
        self.dsp_btn.clicked.connect(lambda: self.dsp_requested.emit(self.cfg.id))

        self.gear_btn = QPushButton("⚙")
        self.gear_btn.setObjectName("toolBtn")
        self.gear_btn.setFixedSize(28, 26)
        self.gear_btn.setToolTip("Channel options (or right-click anywhere on strip)")
        self.gear_btn.clicked.connect(lambda: self._open_menu(self.gear_btn.mapToGlobal(self.gear_btn.rect().bottomLeft())))

        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.db_lbl)
        top.addWidget(self.dsp_btn)
        top.addWidget(self.gear_btn)
        root.addLayout(top)

        self.meter = StereoVUMeterWidget()
        root.addWidget(self.meter)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 150)
        self.slider.setValue(int(round(cfg.volume * 100)))
        self.slider.valueChanged.connect(self._on_slider)

        self.mute_btn = QPushButton("🔇" if cfg.muted else "🔊")
        self.mute_btn.setObjectName("muteBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setChecked(cfg.muted)
        self.mute_btn.setFixedSize(34, 26)
        self.mute_btn.toggled.connect(self._on_mute)

        ctrl.addWidget(self.slider, 1)
        ctrl.addWidget(self.mute_btn)
        root.addLayout(ctrl)

    @staticmethod
    def _format_db(vol: float) -> str:
        if vol <= 0.001:
            return "-∞ dB"
        db = 20.0 * math.log10(vol)
        return f"{db:+.1f} dB"

    def _on_slider(self, value: int) -> None:
        self.cfg.volume = value / 100.0
        self.db_lbl.setText(self._format_db(self.cfg.volume))
        self.changed.emit()

    def _on_mute(self, checked: bool) -> None:
        self.cfg.muted = checked
        self.mute_btn.setText("🔇" if checked else "🔊")
        self.changed.emit()

    def _open_menu(self, global_pos=None) -> None:
        menu = QMenu(self)
        act_props = menu.addAction("⚙  Audio Properties...")
        act_dsp = menu.addAction("🎛  DSP Filters && EQ...")
        vfx_on = bool(getattr(self.cfg, "voice_fx_enabled", False))
        act_vfx = menu.addAction("🎙  Disable Voice Changer Routing" if vfx_on else "🎙  Route Through Voice Changer")
        menu.addSeparator()
        act_mute = menu.addAction("🔊  Unmute Channel" if self.cfg.muted else "🔇  Mute Channel")
        act_reset = menu.addAction("↺  Reset Volume (0.0 dB)")
        menu.addSeparator()
        act_del = menu.addAction("🗑  Remove Audio Channel")

        pos = global_pos if global_pos is not None else self.gear_btn.mapToGlobal(self.gear_btn.rect().bottomLeft())
        chosen = menu.exec(pos)
        if chosen == act_props:
            self.edit_requested.emit(self.cfg.id)
        elif chosen == act_dsp:
            self.dsp_requested.emit(self.cfg.id)
        elif chosen == act_vfx:
            self.cfg.voice_fx_enabled = not vfx_on
            self.changed.emit()
        elif chosen == act_mute:
            self.mute_btn.setChecked(not self.cfg.muted)
        elif chosen == act_reset:
            self.slider.setValue(100)
        elif chosen == act_del:
            self.remove_requested.emit(self.cfg.id)

    def sync_from_config(self) -> None:
        self.name_lbl.setText(self.cfg.name)
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(self.cfg.volume * 100)))
        self.slider.blockSignals(False)
        self.db_lbl.setText(self._format_db(self.cfg.volume))
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(self.cfg.muted)
        self.mute_btn.setText("🔇" if self.cfg.muted else "🔊")
        self.mute_btn.blockSignals(False)


class AudioMixerWidget(QWidget):
    """Dock widget body displaying all audio channels and live VU meters."""

    channels_changed = pyqtSignal()

    def __init__(self, mixer: AudioMixer, channels: List[AudioChannelConfig], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.mixer = mixer
        self.channels = channels
        self._strips: Dict[str, _AudioStripWidget] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._container = QWidget()
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(0, 0, 2, 0)
        self._container_layout.setSpacing(6)
        self._container_layout.addStretch(1)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, 1)

        bar = QHBoxLayout()
        bar.setSpacing(4)
        add_btn = QPushButton("+ Add Audio")
        add_btn.setObjectName("toolBtn")
        add_btn.clicked.connect(self._add_channel)
        app_btn = QPushButton("+ App Audio")
        app_btn.setObjectName("toolBtn")
        app_btn.setToolTip("Capture a single game or app's audio (exclude Discord/browser)")
        app_btn.clicked.connect(self._add_app_audio)
        mute_all_btn = QPushButton("Mute All")
        mute_all_btn.setObjectName("toolBtn")
        mute_all_btn.clicked.connect(self.toggle_mute_all)
        bar.addWidget(add_btn)
        bar.addWidget(app_btn)
        bar.addWidget(mute_all_btn)
        bar.addStretch(1)
        root.addLayout(bar)

        self.rebuild(channels, sync_mixer=False)

    def rebuild(self, channels: List[AudioChannelConfig], sync_mixer: bool = True) -> None:
        self.channels = channels
        for strip in self._strips.values():
            strip.setParent(None)
            strip.deleteLater()
        self._strips.clear()

        while self._container_layout.count() > 0:
            item = self._container_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        for cfg in self.channels:
            strip = _AudioStripWidget(cfg)
            strip.changed.connect(self.channels_changed.emit)
            strip.edit_requested.connect(self._edit_channel)
            strip.dsp_requested.connect(self._open_dsp)
            strip.remove_requested.connect(self._remove_channel)
            self._strips[cfg.id] = strip
            self._container_layout.addWidget(strip)

        self._container_layout.addStretch(1)
        if sync_mixer:
            self.mixer.sync_channels(self.channels)

    def _open_dsp(self, channel_id: str) -> None:
        from pyobs.ui.panels import AudioDSPDialog

        cfg = next((c for c in self.channels if c.id == channel_id), None)
        if cfg is None:
            return
        dlg = AudioDSPDialog(cfg, parent=self)
        dlg.exec()
        self.channels_changed.emit()

    def refresh_meters(self) -> None:
        for cfg in self.channels:
            strip = self._strips.get(cfg.id)
            if strip is not None:
                strip.meter.set_reading(self.mixer.get_meter(cfg.id), muted=cfg.muted)

    def _add_channel(self) -> None:
        dlg = AudioChannelConfigDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            cfg = dlg.apply_to(AudioChannelConfig())
            if hasattr(cfg, "voice_fx_enabled"):
                cfg.voice_fx_enabled = getattr(cfg, "channel_type", "microphone") == "microphone"
            self.channels.append(cfg)
            self.rebuild(self.channels)
            self.channels_changed.emit()

    def _add_app_audio(self) -> None:
        dlg = AudioChannelConfigDialog(parent=self, default_type="app_audio")
        if dlg.exec() == QDialog.DialogCode.Accepted:
            cfg = dlg.apply_to(AudioChannelConfig())
            cfg.voice_fx_enabled = False
            self.channels.append(cfg)
            self.rebuild(self.channels)
            self.channels_changed.emit()

    def _edit_channel(self, channel_id: str) -> None:
        cfg = next((c for c in self.channels if c.id == channel_id), None)
        if cfg is None:
            return
        dlg = AudioChannelConfigDialog(cfg, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            dlg.apply_to(cfg)
            self.mixer.sync_channels(self.channels)
            strip = self._strips.get(channel_id)
            if strip is not None:
                strip.sync_from_config()
            self.channels_changed.emit()

    def _remove_channel(self, channel_id: str) -> None:
        self.channels[:] = [c for c in self.channels if c.id != channel_id]
        self.rebuild(self.channels)
        self.channels_changed.emit()

    def toggle_mute_all(self) -> None:
        all_muted = all(c.muted for c in self.channels) if self.channels else False
        new_state = not all_muted
        for c in self.channels:
            c.muted = new_state
            strip = self._strips.get(c.id)
            if strip is not None:
                strip.sync_from_config()
        self.channels_changed.emit()
