"""Bespoke multi-theme stylesheet engine for the custom Studio layout (not OBS's gray dock look)."""

from __future__ import annotations

from typing import Dict

THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "ember": {
        "label": "Studio Ember",
        "bg": "#111521",
        "sidebar": "#0d101a",
        "surface": "#181d2c",
        "surface2": "#20273a",
        "elevated": "#273047",
        "border": "#262f45",
        "border_hi": "#394666",
        "text": "#f1f4fb",
        "muted": "#8e99b3",
        "accent": "#f97316",
        "accent_hover": "#fb923c",
        "accent2": "#ea580c",
        "voice": "#f97316",
        "voice_hover": "#fb923c",
    },
    "midnight": {
        "label": "Midnight Electric",
        "bg": "#0b0e14",
        "sidebar": "#080b10",
        "surface": "#121722",
        "surface2": "#181f2e",
        "elevated": "#1f283b",
        "border": "#263046",
        "border_hi": "#394869",
        "text": "#ecf1fb",
        "muted": "#8896b3",
        "accent": "#4f7cff",
        "accent_hover": "#668fff",
        "accent2": "#38bdf8",
        "voice": "#8b5cf6",
        "voice_hover": "#a78bfa",
    },
    "neon": {
        "label": "Cyber Neon",
        "bg": "#0d0914",
        "sidebar": "#090610",
        "surface": "#151022",
        "surface2": "#1d1630",
        "elevated": "#271e40",
        "border": "#332652",
        "border_hi": "#4e3a7d",
        "text": "#f3efff",
        "muted": "#9c8cb8",
        "accent": "#a855f7",
        "accent_hover": "#c084fc",
        "accent2": "#ec4899",
        "voice": "#ec4899",
        "voice_hover": "#f472b6",
    },
    "slate": {
        "label": "Emerald Slate",
        "bg": "#101317",
        "sidebar": "#0b0d11",
        "surface": "#171b21",
        "surface2": "#1f252d",
        "elevated": "#28303b",
        "border": "#313b48",
        "border_hi": "#465466",
        "text": "#eef3f8",
        "muted": "#909eb0",
        "accent": "#10b981",
        "accent_hover": "#34d399",
        "accent2": "#38bdf8",
        "voice": "#14b8a6",
        "voice_hover": "#2dd4bf",
    },
}


def get_theme_qss(theme_name: str = "ember") -> str:
    p = THEME_PALETTES.get(theme_name, THEME_PALETTES["ember"])
    sb = p.get("sidebar", p["bg"])
    return f"""
QMainWindow, QDialog, QWidget {{
    background-color: {p['bg']};
    color: {p['text']};
    font-family: "Segoe UI", "Inter", "DejaVu Sans", sans-serif;
    font-size: 13px;
}}

/* Calm Crust-style Left Navigation Sidebar */
QFrame#navSidebar {{
    background-color: {sb};
    border-right: 1px solid {p['border']};
}}
QPushButton#navItem {{
    background-color: transparent;
    color: {p['muted']};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 8px;
    padding: 10px 14px;
    text-align: left;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#navItem:hover {{
    background-color: {p['surface']};
    color: {p['text']};
}}
QPushButton#navItem:checked {{
    background-color: {p['surface2']};
    color: #ffffff;
    border-left: 3px solid {p['accent']};
    font-weight: 700;
}}

/* Rounded Settings & Media Cards */
QFrame#settingsCardBox {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}
QFrame#mediaCard {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}
QFrame#mediaCard:hover {{
    border-color: {p['border_hi']};
}}
QLabel#pageTitle {{
    font-size: 22px;
    font-weight: 700;
    color: {p['text']};
    background: transparent;
}}
QPushButton#accentActionBtn {{
    background-color: {p['accent']};
    border: none;
    color: #ffffff;
    border-radius: 9px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton#accentActionBtn:hover {{
    background-color: {p['accent_hover']};
}}
QPushButton#linkBtn {{
    background: transparent;
    border: none;
    color: {p['accent']};
    font-weight: 700;
    padding: 4px 8px;
}}
QPushButton#linkBtn:hover {{
    color: {p['accent_hover']};
}}

QMenuBar {{
    background-color: {p['bg']};
    color: {p['muted']};
    border-bottom: 1px solid {p['border']};
    padding: 2px 6px;
}}
QMenuBar::item {{
    padding: 4px 10px;
    border-radius: 5px;
}}
QMenuBar::item:selected {{
    background-color: {p['elevated']};
    color: {p['text']};
}}
QMenu {{
    background-color: {p['surface2']};
    color: {p['text']};
    border: 1px solid {p['border_hi']};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 22px 6px 12px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background-color: {p['accent']};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {p['border']};
    margin: 4px 8px;
}}

/* Top Studio Command Bar */
QFrame#commandBar {{
    background-color: {p['surface']};
    border-bottom: 1px solid {p['border']};
}}
QLabel#brandPill {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['accent']}, stop:1 {p['accent2']});
    color: #ffffff;
    font-weight: 800;
    font-size: 12px;
    letter-spacing: 0.8px;
    padding: 5px 12px;
    border-radius: 8px;
}}

/* Left Rail & Right Command Deck Cards */
QFrame#sideCard {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}
QLabel#sectionTitle {{
    color: {p['muted']};
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.2px;
    background: transparent;
}}

/* Bottom Floating Broadcast Transport Bar */
QFrame#transportBar {{
    background-color: {p['surface']};
    border-top: 1px solid {p['border']};
}}

/* Stage Toolbar under hero canvas */
QFrame#stageBar {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}

QListWidget {{
    background-color: {p['bg']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    padding: 7px 10px;
    border-radius: 6px;
    margin: 2px 0px;
    color: {p['text']};
}}
QListWidget::item:hover {{
    background-color: {p['surface2']};
}}
QListWidget::item:selected {{
    background-color: {p['accent']};
    color: #ffffff;
    font-weight: 600;
}}
QListWidget#sourcesList::item {{
    padding: 0px 2px;
}}

QPushButton {{
    background-color: {p['surface2']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {p['elevated']};
    border-color: {p['border_hi']};
}}
QPushButton:pressed {{
    background-color: {p['surface']};
}}
QPushButton:checked {{
    background-color: {p['accent']};
    border-color: {p['accent_hover']};
    color: #ffffff;
}}

QPushButton#toolBtn {{
    padding: 4px 8px;
    min-width: 28px;
    min-height: 26px;
    font-size: 12px;
    border-radius: 6px;
    background-color: {p['surface2']};
    border: 1px solid {p['border']};
}}
QPushButton#toolBtn:hover {{
    background-color: {p['elevated']};
    border-color: {p['border_hi']};
}}

QPushButton#primaryRecordBtn {{
    background-color: #241920;
    border: 1px solid #6b2630;
    color: #ff8c94;
    border-radius: 9px;
    padding: 9px 18px;
    font-size: 12px;
    font-weight: 800;
}}
QPushButton#primaryRecordBtn:hover {{
    background-color: #361e26;
    border-color: #e04654;
    color: #ffffff;
}}
QPushButton#primaryRecordBtnActive {{
    background-color: #dc2626;
    border: 1px solid #f87171;
    color: #ffffff;
    border-radius: 9px;
    padding: 9px 18px;
    font-size: 12px;
    font-weight: 800;
}}

QPushButton#primaryStreamBtn {{
    background-color: #132922;
    border: 1px solid #1e6149;
    color: #6ee7b7;
    border-radius: 9px;
    padding: 9px 18px;
    font-size: 12px;
    font-weight: 800;
}}
QPushButton#primaryStreamBtn:hover {{
    background-color: #183b2f;
    border-color: #10b981;
    color: #ffffff;
}}
QPushButton#primaryStreamBtnActive {{
    background-color: #16a34a;
    border: 1px solid #4ade80;
    color: #ffffff;
    border-radius: 9px;
    padding: 9px 18px;
    font-size: 12px;
    font-weight: 800;
}}

QPushButton#replayBtn {{
    background-color: #1b1930;
    border: 1px solid #453a82;
    color: #c4b5fd;
    border-radius: 9px;
    padding: 9px 14px;
    font-weight: 700;
}}
QPushButton#replayBtn:hover {{
    background-color: #282347;
    border-color: #8b5cf6;
    color: #ffffff;
}}
QPushButton#replayBtnActive {{
    background-color: #7c3aed;
    border: 1px solid #a78bfa;
    color: #ffffff;
    border-radius: 9px;
    padding: 9px 14px;
    font-weight: 700;
}}

QPushButton#compressBtn {{
    background-color: #142235;
    border: 1px solid #2b4e7a;
    color: #7dd3fc;
    border-radius: 9px;
    padding: 9px 14px;
    font-weight: 700;
}}
QPushButton#compressBtn:hover {{
    background-color: #1b314d;
    border-color: #38bdf8;
    color: #ffffff;
}}

QPushButton#voicePillOff {{
    background-color: {p['surface2']};
    border: 1px solid {p['border']};
    color: {p['muted']};
    border-radius: 14px;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 700;
}}
QPushButton#voicePillOn {{
    background-color: {p['voice']};
    border: 1px solid {p['voice_hover']};
    color: #ffffff;
    border-radius: 14px;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 800;
}}

QPushButton#voiceCard {{
    background-color: {p['bg']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 7px 8px;
    text-align: left;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#voiceCard:hover {{
    background-color: {p['elevated']};
    border-color: {p['border_hi']};
}}
QPushButton#voiceCard:checked {{
    background-color: {p['voice']};
    border-color: {p['voice_hover']};
    color: #ffffff;
}}

QPushButton#transitionBtn {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['accent']}, stop:1 {p['accent2']});
    border: none;
    color: #ffffff;
    font-weight: 800;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 12px;
}}
QPushButton#transitionBtn:hover {{
    background: {p['accent_hover']};
}}

QPushButton#muteBtn {{
    padding: 3px 7px;
    min-width: 30px;
    border-radius: 6px;
    background-color: {p['surface2']};
    border: 1px solid {p['border']};
}}
QPushButton#muteBtn:checked {{
    background-color: #c82d3b;
    border-color: #f87171;
    color: #ffffff;
}}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QKeySequenceEdit {{
    background-color: {p['bg']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 9px;
    selection-background-color: {p['accent']};
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QKeySequenceEdit:focus {{
    border-color: {p['accent']};
}}
QComboBox QAbstractItemView {{
    background-color: {p['surface2']};
    color: {p['text']};
    border: 1px solid {p['border_hi']};
    selection-background-color: {p['accent']};
}}

QSlider::groove:horizontal {{
    height: 5px;
    background: {p['bg']};
    border: 1px solid {p['border']};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {p['accent']};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: #eef3ff;
    border: 1px solid {p['border_hi']};
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 6px;
}}

QTabWidget::pane {{
    border: 1px solid {p['border']};
    background-color: {p['surface']};
    border-radius: 10px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {p['bg']};
    color: {p['muted']};
    padding: 8px 12px;
    border: 1px solid {p['border']};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 3px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background-color: {p['surface']};
    color: {p['text']};
    border-bottom: 2px solid {p['accent']};
    font-weight: 700;
}}

QCheckBox {{
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {p['border_hi']};
    background-color: {p['bg']};
}}
QCheckBox::indicator:checked {{
    background-color: {p['accent']};
    border-color: {p['accent_hover']};
}}

QGroupBox {{
    border: 1px solid {p['border']};
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 700;
    color: {p['muted']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}}

QProgressBar {{
    background-color: {p['bg']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    text-align: center;
    height: 18px;
    color: #ffffff;
    font-weight: 700;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p['accent']}, stop:1 {p['accent2']});
    border-radius: 5px;
}}

QLabel#viewportHeaderPreview {{
    background-color: {p['surface2']};
    color: {p['accent2']};
    font-weight: 800;
    font-size: 10px;
    letter-spacing: 1.4px;
    padding: 5px 10px;
    border-bottom: 2px solid {p['accent2']};
}}
QLabel#viewportHeaderProgram {{
    background-color: #26161c;
    color: #fb7185;
    font-weight: 800;
    font-size: 10px;
    letter-spacing: 1.4px;
    padding: 5px 10px;
    border-bottom: 2px solid #f43f5e;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
}}
QScrollBar::handle:vertical {{
    background: {p['border_hi']};
    min-height: 24px;
    border-radius: 4px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
}}
QScrollBar::handle:horizontal {{
    background: {p['border_hi']};
    min-width: 24px;
    border-radius: 4px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
"""


OBS_DARK_QSS = get_theme_qss("midnight")
