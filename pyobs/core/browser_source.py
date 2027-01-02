"""Live Chromium Browser Source for Studio One (StreamElements/Streamlabs alerts, chat, HTML/CSS/JS overlays).

Bridges an offscreen transparent QWebEngineView on the Qt GUI main thread with the
background SceneCompositor thread using lock-safe BGRA frames (zero RGB channel swap
on little-endian x86/ARM because Qt Format_ARGB32 is BGRA in memory).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pyobs.core.sources import BaseSource, _make_placeholder_card
from pyobs.models import SourceConfig

try:
    from PyQt6.QtCore import QMetaObject, QObject, Qt, QTimer, QUrl, pyqtSlot
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QApplication, QDialog, QHBoxLayout, QPushButton, QVBoxLayout
    from PyQt6.QtWebEngineCore import QWebEngineSettings
    from PyQt6.QtWebEngineWidgets import QWebEngineView

    HAS_WEBENGINE = True
except Exception:
    HAS_WEBENGINE = False


DEFAULT_BROWSER_CSS = (
    "body { background-color: rgba(0, 0, 0, 0) !important; margin: 0 auto; overflow: hidden; }"
)


# Built-in offline-ready transparent HTML/CSS/JS widgets so users can try Browser Sources in 1 click!
BROWSER_WIDGET_PRESETS: List[Tuple[str, str, str, str]] = [
    (
        "url",
        "🌐  Custom URL (StreamElements / Streamlabs / Alerts)",
        "",
        "",
    ),
    (
        "alert_demo",
        "🎉  Animated Stream Alert Demo (Transparent)",
        "",
        """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font-family:'Segoe UI',system-ui,sans-serif;overflow:hidden;display:flex;align-items:center;justify-content:center;height:100vh;}
.card{background:linear-gradient(135deg,rgba(19,24,38,0.92),rgba(29,21,42,0.92));border:2px solid #f97316;border-radius:18px;padding:18px 28px;color:#fff;box-shadow:0 12px 32px rgba(0,0,0,0.45);display:flex;align-items:center;gap:16px;animation:pop 3.2s ease-in-out infinite;}
.badge{width:54px;height:54px;border-radius:14px;background:linear-gradient(135deg,#f97316,#fb923c);display:flex;align-items:center;justify-content:center;font-size:28px;font-weight:900;}
.kicker{font-size:11px;letter-spacing:2px;color:#fb923c;font-weight:800;text-transform:uppercase;}
.name{font-size:24px;font-weight:800;margin-top:2px;}
.sub{font-size:13px;color:#cbd5e1;margin-top:2px;}
@keyframes pop{0%,100%{transform:translateY(0) scale(1);}50%{transform:translateY(-4px) scale(1.02);}}
</style></head><body><div class="card"><div class="badge">🔥</div><div><div class="kicker">NEW FOLLOWER</div><div class="name">StudioOneFan</div><div class="sub">Welcome to the stream!</div></div></div></body></html>""",
    ),
    (
        "neon_clock",
        "🕒  Live Glass Clock & Date Widget (Transparent)",
        "",
        """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font-family:'Segoe UI',system-ui,sans-serif;overflow:hidden;display:flex;align-items:center;justify-content:center;height:100vh;}
.pill{background:rgba(13,16,26,0.84);border:1.5px solid rgba(249,115,22,0.75);border-radius:16px;padding:14px 26px;text-align:center;color:#f8fafc;box-shadow:0 8px 24px rgba(0,0,0,0.35);}
#t{font-size:44px;font-weight:900;letter-spacing:2px;line-height:1;}
#d{font-size:13px;color:#fb923c;font-weight:700;letter-spacing:1.4px;margin-top:6px;text-transform:uppercase;}
</style></head><body><div class="pill"><div id="t">00:00:00</div><div id="d">LIVE</div></div>
<script>function u(){const n=new Date();document.getElementById('t').textContent=n.toLocaleTimeString([],{hour12:false});document.getElementById('d').textContent=n.toLocaleDateString([],{weekday:'short',month:'short',day:'numeric'});}u();setInterval(u,500);</script></body></html>""",
    ),
    (
        "goal_bar",
        "🎯  Follower / Sub Goal Progress Bar (Transparent)",
        "",
        """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font-family:'Segoe UI',system-ui,sans-serif;overflow:hidden;display:flex;align-items:center;justify-content:center;height:100vh;}
.box{width:92%;background:rgba(13,16,26,0.88);border:1.5px solid #334155;border-radius:14px;padding:14px 18px;color:#fff;}
.row{display:flex;justify-content:space-between;font-size:14px;font-weight:800;margin-bottom:8px;}
.rail{height:16px;background:#1e293b;border-radius:999px;overflow:hidden;}
.fill{width:74%;height:100%;background:linear-gradient(90deg,#f97316,#fb923c,#38bdf8);border-radius:999px;}
</style></head><body><div class="box"><div class="row"><span>🎯 FOLLOWER GOAL</span><span style="color:#fb923c;">74 / 100</span></div><div class="rail"><div class="fill"></div></div></div></body></html>""",
    ),
    (
        "chat_demo",
        "💬  Transparent Stream Chat Overlay Demo",
        "",
        """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:12px;background:transparent;font-family:'Segoe UI',system-ui,sans-serif;overflow:hidden;color:#fff;}
.msg{background:rgba(13,16,26,0.82);border-left:3px solid #f97316;border-radius:8px;padding:8px 12px;margin-bottom:8px;font-size:15px;}
.u{font-weight:800;margin-right:8px;}
</style></head><body>
<div class="msg"><span class="u" style="color:#fb923c;">Alex:</span>That clutch was INSANE 🔥</div>
<div class="msg" style="border-left-color:#38bdf8;"><span class="u" style="color:#38bdf8;">Maya:</span>Stream quality looks crisp at 60fps!</div>
<div class="msg" style="border-left-color:#a855f7;"><span class="u" style="color:#a855f7;">Kairo:</span>Clip that and drop it in Discord!</div>
</body></html>""",
    ),
]


def is_webengine_ready() -> bool:
    """Return True if PyQt6-WebEngine can safely initialize in the current Qt process."""
    if not HAS_WEBENGINE:
        return False
    app = QApplication.instance()
    if app is None:
        return False
    # Chromium's base::CommandLine aborts if QApplication was initialized with empty argv ([])
    try:
        args = app.arguments()
        if not args or not args[0]:
            return False
    except Exception:
        return False
    return True


if HAS_WEBENGINE:

    class _BrowserHost(QObject):
        """Lives strictly on the Qt GUI main thread; owns the hidden QWebEngineView and captures BGRA frames."""

        def __init__(self, owner: "BrowserSource"):
            super().__init__()
            self._owner = owner
            self._view: Optional[QWebEngineView] = None
            self._timer: Optional[QTimer] = None
            self._interact_dlg: Optional[QDialog] = None
            self._last_sig: Optional[Tuple[Any, ...]] = None
            self._last_reload_nonce: int = -1
            self._closed = False

        @pyqtSlot()
        def start_or_sync(self) -> None:
            if self._closed:
                return
            cfg = self._owner.config.settings
            url = str(cfg.get("url", "") or "").strip()
            html = str(cfg.get("html", "") or "")
            bw = max(64, min(3840, int(cfg.get("width", 800))))
            bh = max(48, min(2160, int(cfg.get("height", 450))))
            fps = max(1, min(60, int(cfg.get("fps", 30))))
            css = str(cfg.get("custom_css", DEFAULT_BROWSER_CSS) or "")
            transparent = bool(cfg.get("transparent", True))
            mute_audio = bool(cfg.get("mute_audio", False))
            reload_nonce = int(cfg.get("reload_nonce", 0))

            if self._view is None:
                view = QWebEngineView()
                view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
                view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                view.setStyleSheet("background: transparent;")
                page = view.page()
                s = page.settings()
                s.setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
                s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
                s.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
                view.loadFinished.connect(self._on_load_finished)
                self._view = view

                timer = QTimer(self)
                timer.timeout.connect(self._capture_tick)
                self._timer = timer

            view = self._view
            if view.width() != bw or view.height() != bh:
                view.resize(bw, bh)

            page = view.page()
            page.setBackgroundColor(Qt.GlobalColor.transparent if transparent else Qt.GlobalColor.black)
            page.setAudioMuted(mute_audio)

            if not view.isVisible():
                view.show()

            sig = (url, html, transparent)
            if sig != self._last_sig:
                self._last_sig = sig
                self._last_reload_nonce = reload_nonce
                if url:
                    target = url if "://" in url else f"https://{url}"
                    view.setUrl(QUrl(target))
                elif html:
                    view.setHtml(html, QUrl("https://studio-one.local/"))
                else:
                    view.setHtml(BROWSER_WIDGET_PRESETS[1][3], QUrl("https://studio-one.local/"))
            elif reload_nonce != self._last_reload_nonce:
                self._last_reload_nonce = reload_nonce
                if url:
                    view.reload()
                elif html:
                    view.setHtml(html, QUrl("https://studio-one.local/"))
                else:
                    view.reload()
            else:
                # Re-apply CSS if edited live
                self._inject_css(css)

            interval_ms = max(16, int(round(1000.0 / float(fps))))
            if self._timer is not None:
                if not self._timer.isActive() or self._timer.interval() != interval_ms:
                    self._timer.start(interval_ms)

        def _inject_css(self, css: str) -> None:
            if self._view is None or not css.strip():
                return
            js_css = json.dumps(css)
            js = (
                "(function(){"
                "var id='__studio_one_custom_css';"
                "var el=document.getElementById(id);"
                "if(!el){el=document.createElement('style');el.id=id;(document.head||document.documentElement).appendChild(el);}"
                f"el.textContent={js_css};"
                "})();"
            )
            try:
                self._view.page().runJavaScript(js)
            except Exception:
                pass

        @pyqtSlot(bool)
        def _on_load_finished(self, _ok: bool) -> None:
            if self._closed or self._view is None:
                return
            css = str(self._owner.config.settings.get("custom_css", DEFAULT_BROWSER_CSS) or "")
            self._inject_css(css)
            self._capture_tick()

        @pyqtSlot()
        def _capture_tick(self) -> None:
            if self._closed or self._view is None:
                return
            # Pause capture when compositor hasn't requested frames recently (inactive scene)
            if (time.perf_counter() - self._owner._last_access_time) > 1.2 and self._owner._frame_seq > 0:
                return
            try:
                sz = self._view.size()
                if sz.width() < 2 or sz.height() < 2:
                    return
                img = QImage(sz, QImage.Format.Format_ARGB32)
                transparent = bool(self._owner.config.settings.get("transparent", True))
                img.fill(Qt.GlobalColor.transparent if transparent else Qt.GlobalColor.black)
                painter = QPainter(img)
                self._view.render(painter)
                painter.end()

                ptr = img.constBits()
                ptr.setsize(img.sizeInBytes())
                # Qt Format_ARGB32 in memory on little-endian CPU is [B, G, R, A] -> direct BGRA!
                bgra = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.width(), 4)).copy()
                self._owner._store_frame(bgra)
            except Exception:
                pass

        @pyqtSlot()
        def open_interact(self) -> None:
            if self._closed:
                return
            self.start_or_sync()
            if self._view is None:
                return
            if self._interact_dlg is not None and self._interact_dlg.isVisible():
                self._interact_dlg.raise_()
                self._interact_dlg.activateWindow()
                return

            dlg = QDialog()
            dlg.setWindowTitle(f"Interact — {self._owner.config.name}")
            bw = max(480, min(1280, self._view.width() + 24))
            bh = max(320, min(760, self._view.height() + 64))
            dlg.resize(bw, bh)
            lay = QVBoxLayout(dlg)

            inter_view = QWebEngineView(dlg)
            inter_view.setPage(self._view.page())
            lay.addWidget(inter_view, 1)

            bar = QHBoxLayout()
            btn_reload = QPushButton("🔄 Reload")
            btn_reload.clicked.connect(inter_view.reload)
            btn_close = QPushButton("Done")
            btn_close.clicked.connect(dlg.accept)
            bar.addWidget(btn_reload)
            bar.addStretch(1)
            bar.addWidget(btn_close)
            lay.addLayout(bar)

            def _restore_page() -> None:
                if self._view is not None and not self._closed:
                    try:
                        self._view.setPage(inter_view.page())
                    except Exception:
                        pass
                self._interact_dlg = None

            dlg.finished.connect(lambda _r: _restore_page())
            self._interact_dlg = dlg
            dlg.show()

        @pyqtSlot()
        def shutdown(self) -> None:
            self._closed = True
            if self._timer is not None:
                self._timer.stop()
                self._timer = None
            if self._interact_dlg is not None:
                try:
                    self._interact_dlg.close()
                except Exception:
                    pass
                self._interact_dlg = None
            if self._view is not None:
                try:
                    self._view.stop()
                    self._view.close()
                    self._view.deleteLater()
                except Exception:
                    pass
                self._view = None
            self.deleteLater()


class BrowserSource(BaseSource):
    """Live Chromium Browser Source (StreamElements/Streamlabs alerts, chat, HTML/CSS/JS widgets)."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._lock = threading.Lock()
        self._latest_bgra: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._last_access_time: float = time.perf_counter()
        self._scaled_cache_key: Optional[Tuple[int, int, int]] = None
        self._scaled_cache: Optional[np.ndarray] = None
        self._placeholder_key: Optional[Tuple[int, int, str]] = None
        self._placeholder_frame: Optional[np.ndarray] = None
        self._host = None
        self._init_host()

    def _init_host(self) -> None:
        if not is_webengine_ready():
            return
        app = QApplication.instance()
        if app is None:
            return
        try:
            host = _BrowserHost(self)
            if host.thread() != app.thread():
                host.moveToThread(app.thread())
            self._host = host
            QMetaObject.invokeMethod(host, "start_or_sync", Qt.ConnectionType.QueuedConnection)
        except Exception:
            self._host = None

    def _store_frame(self, bgra: np.ndarray) -> None:
        with self._lock:
            self._latest_bgra = bgra
            self._frame_seq += 1

    def update_config(self, config: SourceConfig) -> None:
        super().update_config(config)
        if self._host is not None:
            try:
                QMetaObject.invokeMethod(self._host, "start_or_sync", Qt.ConnectionType.QueuedConnection)
            except Exception:
                pass

    def reload(self) -> None:
        self.config.settings["reload_nonce"] = int(self.config.settings.get("reload_nonce", 0)) + 1
        self.update_config(self.config)

    def open_interact_window(self) -> bool:
        if self._host is None:
            self._init_host()
        if self._host is None:
            return False
        try:
            QMetaObject.invokeMethod(self._host, "open_interact", Qt.ConnectionType.QueuedConnection)
            return True
        except Exception:
            return False

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        self._last_access_time = time.perf_counter()

        with self._lock:
            frame = self._latest_bgra
            seq = self._frame_seq

        if frame is None:
            url = str(self.config.settings.get("url", "") or "").strip()
            has_html = bool(str(self.config.settings.get("html", "") or "").strip())
            if is_webengine_ready():
                sub = f"Loading {url[:44]}..." if url else ("Rendering HTML widget..." if has_html else "Loading alert widget...")
            else:
                sub = url[:46] if url else "Install PyQt6-WebEngine for live Chromium overlays"
            pkey = (w, h, sub)
            if self._placeholder_key != pkey or self._placeholder_frame is None:
                self._placeholder_key = pkey
                self._placeholder_frame = _make_placeholder_card(w, h, "Browser Source", sub, accent_bgr=(248, 189, 56))
            return self._placeholder_frame

        ck = (seq, w, h)
        if self._scaled_cache_key == ck and self._scaled_cache is not None:
            return self._scaled_cache
        if frame.shape[1] == w and frame.shape[0] == h:
            out = frame
        else:
            interp = cv2.INTER_AREA if (w < frame.shape[1] or h < frame.shape[0]) else cv2.INTER_LINEAR
            out = cv2.resize(frame, (w, h), interpolation=interp)
        self._scaled_cache_key = ck
        self._scaled_cache = out
        return out

    def close(self) -> None:
        super().close()
        host = self._host
        self._host = None
        if host is not None:
            try:
                QMetaObject.invokeMethod(host, "shutdown", Qt.ConnectionType.QueuedConnection)
            except Exception:
                pass
