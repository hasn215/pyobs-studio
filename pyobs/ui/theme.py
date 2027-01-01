"""Classic pro broadcast dark studio theme (OBS Yami / Dark inspired)."""

OBS_DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #1d1f27;
    color: #e6e9f2;
    font-family: "Segoe UI", "Inter", "DejaVu Sans", sans-serif;
    font-size: 12px;
}

QMenuBar {
    background-color: #171920;
    color: #d8dce8;
    border-bottom: 1px solid #2b2f3d;
    padding: 2px 4px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 3px;
}
QMenuBar::item:selected {
    background-color: #2f3547;
    color: #ffffff;
}
QMenu {
    background-color: #222530;
    color: #e6e9f2;
    border: 1px solid #3a4052;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 3px;
}
QMenu::item:selected {
    background-color: #4c7ef3;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background: #353a4a;
    margin: 4px 8px;
}

QDockWidget {
    color: #dfe4f2;
    font-weight: 600;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}
QDockWidget::title {
    background-color: #252834;
    border: 1px solid #313646;
    border-bottom: 1px solid #383e50;
    padding: 6px 10px;
    text-align: left;
    font-weight: 600;
    color: #cfd6e8;
}

QFrame#dockBody {
    background-color: #1f222b;
    border: 1px solid #313646;
    border-top: none;
}

QListWidget {
    background-color: #181a21;
    border: 1px solid #2e3240;
    border-radius: 3px;
    padding: 2px;
    outline: none;
}
QListWidget::item {
    padding: 5px 8px;
    border-radius: 3px;
    margin: 1px 0px;
    color: #dce1ee;
}
QListWidget::item:hover {
    background-color: #282c3a;
}
QListWidget::item:selected {
    background-color: #365ec9;
    color: #ffffff;
}
QListWidget#sourcesList::item {
    padding: 0px 2px;
}

QPushButton {
    background-color: #2d3140;
    color: #e8ecf6;
    border: 1px solid #3f4558;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #383e50;
    border-color: #535b75;
}
QPushButton:pressed {
    background-color: #252936;
}
QPushButton:disabled {
    background-color: #222530;
    color: #6b7285;
    border-color: #2d3140;
}
QPushButton:checked {
    background-color: #3c6df0;
    border-color: #5a87ff;
    color: #ffffff;
}

QPushButton#toolBtn {
    padding: 3px 8px;
    min-width: 26px;
    min-height: 24px;
    font-size: 13px;
    font-weight: 600;
    background-color: #262a36;
    border: 1px solid #373c4d;
}
QPushButton#toolBtn:hover {
    background-color: #353b4d;
}

QPushButton#controlBtn {
    padding: 8px 14px;
    min-height: 20px;
    font-size: 12px;
    font-weight: 600;
    text-align: center;
}
QPushButton#controlBtnActiveRec {
    background-color: #c9333f;
    border-color: #eb525e;
    color: #ffffff;
    padding: 8px 14px;
    font-weight: 700;
}
QPushButton#controlBtnActiveRec:hover {
    background-color: #dd3d4a;
}
QPushButton#controlBtnActiveStream {
    background-color: #1f8a52;
    border-color: #32b36d;
    color: #ffffff;
    padding: 8px 14px;
    font-weight: 700;
}
QPushButton#controlBtnActiveStream:hover {
    background-color: #26a160;
}
QPushButton#transitionBtn {
    background-color: #3c6df0;
    border: 1px solid #5d8aff;
    color: #ffffff;
    font-weight: 700;
    padding: 10px 14px;
    font-size: 13px;
}
QPushButton#transitionBtn:hover {
    background-color: #4f7ef8;
}

QPushButton#muteBtn {
    padding: 3px 7px;
    min-width: 30px;
    background-color: #282c38;
    border: 1px solid #3c4254;
}
QPushButton#muteBtn:checked {
    background-color: #b8323e;
    border-color: #e34c59;
    color: #ffffff;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QKeySequenceEdit {
    background-color: #16181f;
    color: #eceff8;
    border: 1px solid #383e4f;
    border-radius: 3px;
    padding: 4px 8px;
    selection-background-color: #4c7ef3;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus {
    border-color: #4c7ef3;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #222632;
    color: #e6e9f2;
    border: 1px solid #3e4559;
    selection-background-color: #3b6de0;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #14161c;
    border: 1px solid #323747;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #4c7ef3;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #dde3f5;
    border: 1px solid #2b3040;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
}

QTabWidget::pane {
    border: 1px solid #34394a;
    background-color: #1f222b;
    border-radius: 3px;
}
QTabBar::tab {
    background-color: #252834;
    color: #b4bcd0;
    padding: 7px 14px;
    border: 1px solid #34394a;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #1f222b;
    color: #ffffff;
    border-bottom: 2px solid #4c7ef3;
    font-weight: 600;
}

QCheckBox {
    spacing: 6px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #4b5268;
    background-color: #171921;
}
QCheckBox::indicator:checked {
    background-color: #4c7ef3;
    border-color: #6b96ff;
}

QGroupBox {
    border: 1px solid #333848;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: #c7cfe3;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}

QStatusBar {
    background-color: #15171e;
    color: #bfc6d9;
    border-top: 1px solid #2b2f3d;
}
QStatusBar::item {
    border: none;
}

QLabel#viewportHeaderPreview {
    background-color: #232837;
    color: #8bb4ff;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 1px;
    padding: 4px 10px;
    border-bottom: 2px solid #4c7ef3;
}
QLabel#viewportHeaderProgram {
    background-color: #2b2025;
    color: #ff8089;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 1px;
    padding: 4px 10px;
    border-bottom: 2px solid #e04646;
}

QScrollBar:vertical {
    background: #181a21;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #3a4052;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #4e566e;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
