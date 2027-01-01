"""Real-time BGRA video filter pipeline (Chroma Key, Color Correction, Shape Mask, BG Blur, Face Track)."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pyobs.models import FilterConfig, FilterType

# Lazy-loaded OpenCV Haar cascade for auto-frame face tracking
_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
_FACE_TRACK_STATE: Dict[str, Tuple[float, float, float]] = {}


import sys


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        candidates = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(os.path.join(meipass, "cv2", "data", "haarcascade_frontalface_default.xml"))
        try:
            candidates.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        except Exception:
            pass
        for xml in candidates:
            if os.path.isfile(xml):
                try:
                    _FACE_CASCADE = cv2.CascadeClassifier(xml)
                    break
                except Exception:
                    pass
    return _FACE_CASCADE


def parse_hex_color_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Parse '#RRGGBB' into (B, G, R) 0..255 tuple."""
    s = (hex_color or "#00ff00").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0, 255, 0)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (0, 255, 0)


def apply_chroma_key(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply YCbCr-based chroma key (green/blue/custom screen) with smooth alpha and spill reduction."""
    if frame_bgra.size == 0:
        return frame_bgra

    key_bgr = parse_hex_color_bgr(params.get("key_color", "#00ff00"))
    similarity = float(params.get("similarity", 40))
    smoothness = float(params.get("smoothness", 12))
    spill = float(params.get("spill_reduction", 35))

    out = frame_bgra.copy()
    bgr = out[:, :, :3]

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    key_pixel = np.uint8([[list(key_bgr)]])
    key_ycrcb = cv2.cvtColor(key_pixel, cv2.COLOR_BGR2YCrCb).astype(np.float32)[0, 0]

    d_cr = ycrcb[:, :, 1] - key_ycrcb[1]
    d_cb = ycrcb[:, :, 2] - key_ycrcb[2]
    dist = np.sqrt(d_cr * d_cr + d_cb * d_cb)

    sim_thresh = max(1.0, similarity * 1.45)
    smooth_band = max(1.0, smoothness * 1.25)

    alpha_mask = np.clip((dist - sim_thresh) / smooth_band, 0.0, 1.0)

    orig_alpha = out[:, :, 3].astype(np.float32) / 255.0
    final_alpha = np.clip(orig_alpha * alpha_mask, 0.0, 1.0)
    out[:, :, 3] = (final_alpha * 255.0).astype(np.uint8)

    if spill > 0.0:
        spill_band = sim_thresh + smooth_band * 1.8 + (spill * 0.9)
        spill_factor = np.clip((dist - sim_thresh) / max(1.0, spill_band - sim_thresh), 0.0, 1.0)
        strength = min(1.0, spill / 100.0)
        desat_weight = (1.0 - spill_factor) * strength
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bgr_f = bgr.astype(np.float32)
        for c in range(3):
            bgr_f[:, :, c] = bgr_f[:, :, c] * (1.0 - desat_weight) + gray * desat_weight
        out[:, :, :3] = np.clip(bgr_f, 0, 255).astype(np.uint8)

    return out


def apply_color_correction(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply brightness, contrast, saturation, gamma, hue shift, and opacity."""
    if frame_bgra.size == 0:
        return frame_bgra

    brightness = float(params.get("brightness", 0.0))
    contrast = float(params.get("contrast", 1.0))
    saturation = float(params.get("saturation", 1.0))
    gamma = max(0.1, float(params.get("gamma", 1.0)))
    hue_shift = float(params.get("hue_shift", 0.0))
    opacity = float(params.get("opacity", 1.0))

    out = frame_bgra.copy()
    bgr = out[:, :, :3].astype(np.float32)

    if contrast != 1.0 or brightness != 0.0:
        bgr = (bgr - 127.5) * contrast + 127.5 + (brightness * 255.0)
        bgr = np.clip(bgr, 0.0, 255.0)

    if abs(gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / gamma
        bgr = np.power(bgr / 255.0, inv_gamma) * 255.0

    bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)

    if abs(saturation - 1.0) > 1e-3 or abs(hue_shift) > 0.5:
        hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        if abs(hue_shift) > 0.5:
            hsv[:, :, 0] = (hsv[:, :, 0] + (hue_shift / 2.0)) % 180.0
        if abs(saturation - 1.0) > 1e-3:
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0.0, 255.0)
        bgr_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out[:, :, :3] = bgr_u8

    if opacity < 0.999:
        out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * max(0.0, opacity), 0, 255).astype(np.uint8)

    return out


def apply_blur(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    strength = int(params.get("strength", 9))
    k = max(1, strength)
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return frame_bgra
    return cv2.GaussianBlur(frame_bgra, (k, k), 0)


def apply_sharpen(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    amount = float(params.get("amount", 0.8))
    if amount <= 0.01:
        return frame_bgra
    out = frame_bgra.copy()
    bgr = out[:, :, :3]
    blurred = cv2.GaussianBlur(bgr, (0, 0), 1.6)
    out[:, :, :3] = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    return out


def apply_crop(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    h, w = frame_bgra.shape[:2]
    left = max(0, int(params.get("left", 0)))
    right = max(0, int(params.get("right", 0)))
    top = max(0, int(params.get("top", 0)))
    bottom = max(0, int(params.get("bottom", 0)))

    x1 = min(left, w - 2)
    x2 = max(x1 + 2, w - right)
    y1 = min(top, h - 2)
    y2 = max(y1 + 2, h - bottom)
    if x1 == 0 and y1 == 0 and x2 == w and y2 == h:
        return frame_bgra
    return frame_bgra[y1:y2, x1:x2].copy()


def apply_flip(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    horiz = bool(params.get("horizontal", True))
    vert = bool(params.get("vertical", False))
    if horiz and vert:
        return cv2.flip(frame_bgra, -1)
    if horiz:
        return cv2.flip(frame_bgra, 1)
    if vert:
        return cv2.flip(frame_bgra, 0)
    return frame_bgra


def apply_vignette(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    strength = float(params.get("strength", 0.45))
    if strength <= 0.01:
        return frame_bgra
    h, w = frame_bgra.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    norm_dist = np.sqrt(((xx - cx) / max(1.0, cx)) ** 2 + ((yy - cy) / max(1.0, cy)) ** 2)
    mask = np.clip(1.0 - (norm_dist ** 2) * strength * 0.65, 0.0, 1.0).astype(np.float32)
    out = frame_bgra.copy()
    out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
    return out


def apply_shape_mask(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Clip a webcam/overlay into a circle, rounded rectangle, hexagon, or diamond with optional border."""
    h, w = frame_bgra.shape[:2]
    if h < 8 or w < 8:
        return frame_bgra

    shape = str(params.get("shape", "rounded"))
    radius = max(4, min(min(w, h) // 2 - 2, int(params.get("corner_radius", 36))))
    border_w = max(0, min(24, int(params.get("border_width", 5))))
    border_bgr = parse_hex_color_bgr(params.get("border_color", "#5b8cff"))

    mask = np.zeros((h, w), dtype=np.uint8)
    border_mask = np.zeros((h, w), dtype=np.uint8)

    if shape == "circle":
        cx, cy = w // 2, h // 2
        r = max(4, min(w, h) // 2 - 2)
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        if border_w > 0:
            cv2.circle(border_mask, (cx, cy), max(2, r - border_w // 2), 255, border_w, cv2.LINE_AA)
    elif shape == "hexagon":
        cx, cy = w / 2.0, h / 2.0
        rx, ry = (w - 4) / 2.0, (h - 4) / 2.0
        pts = np.array(
            [
                [
                    int(cx + rx * np.cos(np.deg2rad(60 * i - 30))),
                    int(cy + ry * np.sin(np.deg2rad(60 * i - 30))),
                ]
                for i in range(6)
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        if border_w > 0:
            cv2.polylines(border_mask, [pts], True, 255, border_w, cv2.LINE_AA)
    elif shape == "diamond":
        pts = np.array(
            [[w // 2, 2], [w - 3, h // 2], [w // 2, h - 3], [2, h // 2]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        if border_w > 0:
            cv2.polylines(border_mask, [pts], True, 255, border_w, cv2.LINE_AA)
    else:
        # Rounded rectangle
        r = radius
        cv2.rectangle(mask, (r, 1), (w - r - 1, h - 2), 255, -1)
        cv2.rectangle(mask, (1, r), (w - 2, h - r - 1), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        if border_w > 0:
            inner = cv2.erode(mask, np.ones((border_w * 2 + 1, border_w * 2 + 1), np.uint8))
            border_mask = cv2.subtract(mask, inner)

    out = frame_bgra.copy()
    if border_w > 0:
        b_alpha = (border_mask.astype(np.float32) / 255.0)[:, :, None]
        col = np.array(border_bgr, dtype=np.float32)[None, None, :]
        out[:, :, :3] = np.clip(
            out[:, :, :3].astype(np.float32) * (1.0 - b_alpha) + col * b_alpha,
            0,
            255,
        ).astype(np.uint8)

    orig_a = out[:, :, 3].astype(np.float32) / 255.0
    m_a = mask.astype(np.float32) / 255.0
    out[:, :, 3] = np.clip(orig_a * m_a * 255.0, 0, 255).astype(np.uint8)
    return out


def apply_bg_blur(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Portrait bokeh background blur (uses face detection when present, or center portrait mask)."""
    h, w = frame_bgra.shape[:2]
    if h < 16 or w < 16:
        return frame_bgra

    blur_k = max(5, int(params.get("blur_strength", 25)))
    if blur_k % 2 == 0:
        blur_k += 1
    focus_r = max(0.25, min(0.95, float(params.get("focus_radius", 0.62))))

    cx, cy = w * 0.5, h * 0.56
    rx, ry = w * 0.34 * (focus_r / 0.62), h * 0.52 * (focus_r / 0.62)

    cascade = _get_face_cascade()
    if cascade is not None:
        small = cv2.resize(frame_bgra[:, :, :3], (max(64, w // 3), max(48, h // 3)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(24, 24))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            sx = w / float(small.shape[1])
            sy = h / float(small.shape[0])
            cx = (fx + fw * 0.5) * sx
            cy = (fy + fh * 0.95) * sy
            rx = max(w * 0.22, fw * sx * 1.45 * (focus_r / 0.62))
            ry = max(h * 0.36, fh * sy * 2.15 * (focus_r / 0.62))

    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
    fg_mask = np.clip(1.0 - (d - 0.72) / 0.48, 0.0, 1.0).astype(np.float32)[:, :, None]

    blurred_bgr = cv2.GaussianBlur(frame_bgra[:, :, :3], (blur_k, blur_k), 0)
    out = frame_bgra.copy()
    blended = frame_bgra[:, :, :3].astype(np.float32) * fg_mask + blurred_bgr.astype(np.float32) * (1.0 - fg_mask)
    out[:, :, :3] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def apply_face_track(frame_bgra: np.ndarray, params: dict, filter_id: str = "default") -> np.ndarray:
    """Auto-frame face tracking: smoothly zooms & pans to keep the speaker centered."""
    h, w = frame_bgra.shape[:2]
    if h < 32 or w < 32:
        return frame_bgra

    zoom = max(1.05, min(2.2, float(params.get("zoom", 1.35))))
    alpha = max(0.03, min(0.6, float(params.get("smoothing", 0.14))))

    prev_cx, prev_cy, prev_z = _FACE_TRACK_STATE.get(filter_id, (w * 0.5, h * 0.5, zoom))
    target_cx, target_cy = prev_cx, prev_cy

    cascade = _get_face_cascade()
    if cascade is not None:
        small = cv2.resize(frame_bgra[:, :, :3], (max(80, w // 3), max(60, h // 3)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=4, minSize=(24, 24))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            sx = w / float(small.shape[1])
            sy = h / float(small.shape[0])
            target_cx = (fx + fw * 0.5) * sx
            target_cy = (fy + fh * 0.55) * sy

    cur_cx = prev_cx + (target_cx - prev_cx) * alpha
    cur_cy = prev_cy + (target_cy - prev_cy) * alpha
    cur_z = prev_z + (zoom - prev_z) * alpha
    _FACE_TRACK_STATE[filter_id] = (cur_cx, cur_cy, cur_z)

    cw = max(16, int(round(w / cur_z)))
    ch = max(16, int(round(h / cur_z)))
    x1 = int(round(max(0, min(w - cw, cur_cx - cw / 2.0))))
    y1 = int(round(max(0, min(h - ch, cur_cy - ch / 2.0))))
    cropped = frame_bgra[y1 : y1 + ch, x1 : x1 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)


_FILTER_DISPATCH = {
    FilterType.CHROMA_KEY.value: apply_chroma_key,
    FilterType.COLOR_CORRECTION.value: apply_color_correction,
    FilterType.BLUR.value: apply_blur,
    FilterType.SHARPEN.value: apply_sharpen,
    FilterType.CROP.value: apply_crop,
    FilterType.FLIP.value: apply_flip,
    FilterType.VIGNETTE.value: apply_vignette,
    FilterType.SHAPE_MASK.value: apply_shape_mask,
    FilterType.BG_BLUR.value: apply_bg_blur,
}


def apply_filters(frame_bgra: np.ndarray, filters: List[FilterConfig]) -> np.ndarray:
    """Apply all enabled filters in order to a BGR or BGRA frame."""
    active = [flt for flt in filters if flt.enabled]
    if not active:
        return frame_bgra
    result = frame_bgra
    if result.ndim == 3 and result.shape[2] == 3:
        result = cv2.cvtColor(result, cv2.COLOR_BGR2BGRA)
    for flt in active:
        if flt.filter_type == FilterType.FACE_TRACK.value:
            result = apply_face_track(result, flt.params, filter_id=flt.id)
            continue
        fn = _FILTER_DISPATCH.get(flt.filter_type)
        if fn is not None:
            result = fn(result, flt.params)
    return result
