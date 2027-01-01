"""Built-in Wi-Fi Phone/Tablet 'Stream Deck' Web Remote HTTP Server."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

_REMOTE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"/>
<title>Studio Remote Deck</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0c0f17; color: #e8edf8; padding: 14px; }
  h1 { font-size: 16px; margin: 0 0 12px; display: flex; justify-content: space-between; align-items: center; }
  .pill { font-size: 11px; padding: 4px 10px; border-radius: 99px; background: #1c2233; color: #8fa3c8; font-weight: 700; }
  .pill.live { background: #16a34a; color: #fff; }
  .pill.rec { background: #dc2626; color: #fff; }
  .sec { margin-bottom: 16px; }
  .sec h2 { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: #7f8ea8; margin: 0 0 8px; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  button {
    background: #171c2b; color: #eef2ff; border: 1px solid #2b344d; border-radius: 10px;
    padding: 14px 10px; font-size: 13px; font-weight: 600; cursor: pointer; transition: transform .08s, background .15s;
  }
  button:active { transform: scale(0.96); }
  button.active { background: #2563eb; border-color: #60a5fa; color: #fff; }
  button.danger { background: #b91c1c; border-color: #f87171; color: #fff; }
  button.success { background: #15803d; border-color: #4ade80; color: #fff; }
  button.accent { background: #7c3aed; border-color: #a78bfa; color: #fff; }
</style>
</head>
<body>
  <h1>
    <span>Studio Remote Deck</span>
    <span id="badges"><span class="pill" id="b-live">OFFLINE</span> <span class="pill" id="b-rec">IDLE</span></span>
  </h1>

  <div class="sec">
    <h2>Broadcast Transport</h2>
    <div class="grid">
      <button id="btn-rec" onclick="act('toggle_recording')">⏺ Record</button>
      <button id="btn-stream" onclick="act('toggle_streaming')">📡 Go Live</button>
      <button class="accent" onclick="act('save_replay')">⏪ Save Replay</button>
      <button onclick="act('take_snapshot')">📸 Snapshot</button>
      <button onclick="act('trigger_transition')">✨ Transition</button>
      <button onclick="act('toggle_mute_all')">🔇 Mute All</button>
    </div>
  </div>

  <div class="sec">
    <h2>Scenes</h2>
    <div class="grid" id="scenes"></div>
  </div>

  <div class="sec">
    <h2>Voice Changer</h2>
    <div class="grid3" id="voices"></div>
  </div>

  <div class="sec">
    <h2>Soundboard</h2>
    <div class="grid" id="pads"></div>
  </div>

<script>
async function act(action, payload={}) {
  await fetch('/api/action', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({action, ...payload})
  });
  setTimeout(refresh, 120);
}
async function refresh() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    const bl = document.getElementById('b-live');
    bl.textContent = s.is_streaming ? 'LIVE' : 'OFFLINE';
    bl.className = 'pill' + (s.is_streaming ? ' live' : '');
    const br = document.getElementById('b-rec');
    br.textContent = s.is_recording ? 'REC' : 'IDLE';
    br.className = 'pill' + (s.is_recording ? ' rec' : '');
    document.getElementById('btn-rec').className = s.is_recording ? 'danger' : '';
    document.getElementById('btn-stream').className = s.is_streaming ? 'success' : '';

    document.getElementById('scenes').innerHTML = s.scenes.map(sc =>
      `<button class="${sc.active ? 'active' : ''}" onclick="act('select_scene',{id:'${sc.id}'})">${sc.name}</button>`
    ).join('');

    document.getElementById('voices').innerHTML = s.voices.map(v =>
      `<button class="${v.active ? 'accent' : ''}" onclick="act('set_voice',{preset:'${v.id}'})">${v.emoji} ${v.short}</button>`
    ).join('');

    document.getElementById('pads').innerHTML = s.pads.map(p =>
      `<button style="border-left:4px solid ${p.color}" onclick="act('trigger_pad',{id:'${p.id}'})">🔊 ${p.name}</button>`
    ).join('');
  } catch (e) {}
}
refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class RemoteDeckServer:
    """Runs a local HTTP server for phone/tablet touch control of the studio."""

    def __init__(
        self,
        get_state: Callable[[], Dict[str, Any]],
        dispatch_action: Callable[[str, Dict[str, Any]], None],
        port: int = 8765,
    ):
        self._get_state = get_state
        self._dispatch = dispatch_action
        self.port = int(port)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._httpd is not None

    @property
    def url(self) -> str:
        return f"http://{get_local_ip()}:{self.port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.url

        get_state_fn = self._get_state
        dispatch_fn = self._dispatch

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = _REMOTE_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/state":
                    body = json.dumps(get_state_fn()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/api/action":
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    try:
                        data = json.loads(raw.decode("utf-8"))
                        action = str(data.get("action", ""))
                        if action:
                            dispatch_fn(action, data)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{"ok":true}')
                    except Exception as exc:
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(str(exc).encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

        self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None
