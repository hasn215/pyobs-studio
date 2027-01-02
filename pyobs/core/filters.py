"""Real-time BGRA video filter pipeline (Chroma Key, Color Correction, Shape Mask, BG Blur, Face Track)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pyobs.models import FilterConfig, FilterType

# Lazy-loaded OpenCV Haar cascade for auto-frame face tracking
_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
_CASCADE_CHECKED: bool = False
_FACE_TRACK_STATE: Dict[str, Tuple[float, float, float, int]] = {}
_BG_BLUR_FACE_STATE: Dict[Tuple[int, int], Tuple[float, float, float, float, int]] = {}

# Bounded caches for expensive per-pixel LUTs & geometry masks
_CHROMA_LUT_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
_VIGNETTE_CACHE: Dict[Tuple[int, int, float], np.ndarray] = {}
_SHAPE_MASK_CACHE: Dict[Tuple[int, int, str, int, int], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
_COLOR_LUT_CACHE: Dict[Tuple[float, float, float], np.ndarray] = {}


def _bounded_put(cache: dict, key: Any, value: Any, max_size: int = 24) -> None:
    if len(cache) >= max_size and key not in cache:
        cache.pop(next(iter(cache)), None)
    cache[key] = value


import sys


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _FACE_CASCADE, _CASCADE_CHECKED
    if not _CASCADE_CHECKED:
        _CASCADE_CHECKED = True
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
                    c = cv2.CascadeClassifier(xml)
                    if not c.empty():
                        _FACE_CASCADE = c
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


def _get_chroma_luts(
    key_bgr: Tuple[int, int, int], similarity: float, smoothness: float, spill: float
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    lut_key = (key_bgr, round(similarity, 1), round(smoothness, 1), round(spill, 1))
    cached = _CHROMA_LUT_CACHE.get(lut_key)
    if cached is not None:
        return cached

    key_pixel = np.uint8([[list(key_bgr)]])
    key_ycrcb = cv2.cvtColor(key_pixel, cv2.COLOR_BGR2YCrCb).astype(np.float32)[0, 0]
    cr_grid, cb_grid = np.mgrid[0:256, 0:256].astype(np.float32)
    dist = np.sqrt((cr_grid - key_ycrcb[1]) ** 2 + (cb_grid - key_ycrcb[2]) ** 2)

    sim_thresh = max(1.0, similarity * 1.45)
    smooth_band = max(1.0, smoothness * 1.25)
    alpha_lut = np.clip((dist - sim_thresh) / smooth_band * 255.0, 0.0, 255.0).astype(np.uint8)

    desat_lut: Optional[np.ndarray] = None
    if spill > 0.0:
        spill_band = sim_thresh + smooth_band * 1.8 + (spill * 0.9)
        spill_factor = np.clip((dist - sim_thresh) / max(1.0, spill_band - sim_thresh), 0.0, 1.0)
        strength = min(1.0, spill / 100.0)
        desat_lut = np.clip((1.0 - spill_factor) * strength * 255.0, 0.0, 255.0).astype(np.uint8)

    val = (alpha_lut, desat_lut)
    _bounded_put(_CHROMA_LUT_CACHE, lut_key, val, max_size=24)
    return val


def _div255_u16(val: np.ndarray) -> np.ndarray:
    """Exact rounded division by 255 for uint16 values in [0, 65025] without slow integer division."""
    t = val + 128
    return ((t + (t >> 8)) >> 8).astype(np.uint8)


def apply_chroma_key(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply YCbCr LUT-accelerated chroma key with contiguous OpenCV SIMD spill reduction (~13x faster at 1080p)."""
    if frame_bgra.size == 0:
        return frame_bgra

    key_bgr = parse_hex_color_bgr(params.get("key_color", "#00ff00"))
    similarity = float(params.get("similarity", 40))
    smoothness = float(params.get("smoothness", 12))
    spill = float(params.get("spill_reduction", 35))

    alpha_lut, desat_lut = _get_chroma_luts(key_bgr, similarity, smoothness, spill)

    has_alpha = frame_bgra.shape[2] == 4
    bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR) if has_alpha else frame_bgra
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    mask_u8 = alpha_lut[cr, cb]

    if desat_lut is not None:
        dw_u8 = desat_lut[cr, cb]
        if dw_u8.any():
            # Reuse Y luma directly as grayscale and blend using OpenCV C++ SIMD
            gray3 = cv2.cvtColor(ycrcb[:, :, 0], cv2.COLOR_GRAY2BGR)
            dw3 = cv2.cvtColor(dw_u8, cv2.COLOR_GRAY2BGR)
            inv3 = cv2.bitwise_not(dw3)
            bgr = cv2.add(
                cv2.multiply(bgr, inv3, scale=1.0 / 255.0),
                cv2.multiply(gray3, dw3, scale=1.0 / 255.0),
            )

    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    if has_alpha:
        out[:, :, 3] = cv2.multiply(frame_bgra[:, :, 3], mask_u8, scale=1.0 / 255.0)
    else:
        out[:, :, 3] = mask_u8
    return out


def apply_color_correction(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply brightness, contrast, saturation, gamma, hue shift, and opacity using contiguous OpenCV SIMD (~15x faster)."""
    if frame_bgra.size == 0:
        return frame_bgra

    brightness = float(params.get("brightness", 0.0))
    contrast = float(params.get("contrast", 1.0))
    saturation = float(params.get("saturation", 1.0))
    gamma = max(0.1, float(params.get("gamma", 1.0)))
    hue_shift = float(params.get("hue_shift", 0.0))
    opacity = float(params.get("opacity", 1.0))

    has_tone = (abs(contrast - 1.0) > 1e-3) or (abs(brightness) > 1e-3) or (abs(gamma - 1.0) > 1e-3)
    has_hue = abs(hue_shift) > 0.5
    has_sat = abs(saturation - 1.0) > 1e-3
    has_opacity = opacity < 0.999 and frame_bgra.shape[2] == 4
    if not has_tone and not has_hue and not has_sat and not has_opacity:
        return frame_bgra

    has_alpha = frame_bgra.shape[2] == 4
    bgr_u8 = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR) if has_alpha else frame_bgra

    if has_tone:
        c_key = ("tone", round(brightness, 3), round(contrast, 3), round(gamma, 3))
        lut = _COLOR_LUT_CACHE.get(c_key)
        if lut is None:
            x = np.arange(256, dtype=np.float32)
            x = np.clip((x - 127.5) * contrast + 127.5 + (brightness * 255.0), 0.0, 255.0)
            if abs(gamma - 1.0) > 1e-3:
                x = np.power(x / 255.0, 1.0 / gamma) * 255.0
            lut = np.clip(x, 0.0, 255.0).astype(np.uint8)
            _bounded_put(_COLOR_LUT_CACHE, c_key, lut, max_size=48)
        bgr_u8 = cv2.LUT(bgr_u8, lut)

    if has_sat and not has_hue:
        # Fast BGR saturation via luma interpolation (~8x faster than BGR->HSV->BGR!)
        gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY)
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bgr_u8 = cv2.addWeighted(bgr_u8, saturation, gray3, 1.0 - saturation, 0.0)
    elif has_hue:
        hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)
        shift = int(round(hue_shift / 2.0)) % 180
        h_key = ("hue", shift)
        h_lut = _COLOR_LUT_CACHE.get(h_key)
        if h_lut is None:
            h_lut = ((np.arange(256, dtype=np.int16) + shift) % 180).astype(np.uint8)
            _bounded_put(_COLOR_LUT_CACHE, h_key, h_lut, max_size=48)
        hsv[:, :, 0] = cv2.LUT(hsv[:, :, 0], h_lut)
        if has_sat:
            s_key = ("sat", round(saturation, 3))
            s_lut = _COLOR_LUT_CACHE.get(s_key)
            if s_lut is None:
                s_lut = np.clip(np.arange(256, dtype=np.float32) * saturation, 0.0, 255.0).astype(np.uint8)
                _bounded_put(_COLOR_LUT_CACHE, s_key, s_lut, max_size=48)
            hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], s_lut)
        bgr_u8 = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    if not has_alpha:
        return bgr_u8 if (has_tone or has_hue or has_sat) else frame_bgra.copy()

    out = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2BGRA)
    if has_opacity:
        op_lut_key = ("op", round(max(0.0, opacity), 3))
        op_lut = _COLOR_LUT_CACHE.get(op_lut_key)
        if op_lut is None:
            op_lut = np.clip(np.round(np.arange(256, dtype=np.float32) * max(0.0, opacity)), 0, 255).astype(np.uint8)
            _bounded_put(_COLOR_LUT_CACHE, op_lut_key, op_lut, max_size=48)
        out[:, :, 3] = cv2.LUT(frame_bgra[:, :, 3], op_lut)
    else:
        out[:, :, 3] = frame_bgra[:, :, 3]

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
    bgr = frame_bgra[:, :, :3]
    blurred = cv2.GaussianBlur(bgr, (0, 0), 1.6)
    if frame_bgra.shape[2] == 3:
        return cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    out = frame_bgra.copy()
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
    v_key = (w, h, round(strength, 3))
    mask_u8 = _VIGNETTE_CACHE.get(v_key)
    if mask_u8 is None:
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        dist_sq = ((xx - cx) / max(1.0, cx)) ** 2 + ((yy - cy) / max(1.0, cy)) ** 2
        mask = np.clip(1.0 - dist_sq * strength * 0.65, 0.0, 1.0)
        m1 = np.round(mask * 255.0).astype(np.uint8)
        mask_u8 = cv2.merge([m1, m1, m1])
        _bounded_put(_VIGNETTE_CACHE, v_key, mask_u8, max_size=16)
    if frame_bgra.shape[2] == 3:
        return cv2.multiply(frame_bgra, mask_u8, scale=1.0 / 255.0)
    out = frame_bgra.copy()
    out[:, :, :3] = cv2.multiply(out[:, :, :3], mask_u8, scale=1.0 / 255.0)
    return out


def _get_shape_masks(w: int, h: int, shape: str, radius: int, border_w: int):
    s_key = (w, h, shape, radius, border_w)
    cached = _SHAPE_MASK_CACHE.get(s_key)
    if cached is not None:
        return cached

    mask = np.zeros((h, w), dtype=np.uint8)
    border_mask: Optional[np.ndarray] = np.zeros((h, w), dtype=np.uint8) if border_w > 0 else None

    if shape == "circle":
        cx, cy = w // 2, h // 2
        r = max(4, min(w, h) // 2 - 2)
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        if border_mask is not None:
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
        if border_mask is not None:
            cv2.polylines(border_mask, [pts], True, 255, border_w, cv2.LINE_AA)
    elif shape == "diamond":
        pts = np.array(
            [[w // 2, 2], [w - 3, h // 2], [w // 2, h - 3], [2, h // 2]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        if border_mask is not None:
            cv2.polylines(border_mask, [pts], True, 255, border_w, cv2.LINE_AA)
    else:
        r = radius
        cv2.rectangle(mask, (r, 1), (w - r - 1, h - 2), 255, -1)
        cv2.rectangle(mask, (1, r), (w - 2, h - r - 1), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
        if border_mask is not None:
            inner = cv2.erode(mask, np.ones((border_w * 2 + 1, border_w * 2 + 1), np.uint8))
            border_mask = cv2.subtract(mask, inner)

    # Pre-index sparse border pixels (~1.5% of frame!) so border blending skips 98.5% of pixels!
    border_sparse = None
    if border_mask is not None:
        ys, xs = np.nonzero(border_mask)
        if ys.size > 0:
            ba = border_mask[ys, xs].astype(np.uint16)[:, None]
            border_sparse = (ys, xs, ba, 255 - ba)

    val = (mask, border_sparse)
    _bounded_put(_SHAPE_MASK_CACHE, s_key, val, max_size=24)
    return val


def apply_shape_mask(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Clip a webcam/overlay into a cached shape mask with sparse border blending (~25x faster)."""
    h, w = frame_bgra.shape[:2]
    if h < 8 or w < 8:
        return frame_bgra

    shape = str(params.get("shape", "rounded"))
    radius = max(4, min(min(w, h) // 2 - 2, int(params.get("corner_radius", 36))))
    border_w = max(0, min(24, int(params.get("border_width", 5))))
    border_bgr = parse_hex_color_bgr(params.get("border_color", "#5b8cff"))

    mask, border_sparse = _get_shape_masks(w, h, shape, radius, border_w)

    out = frame_bgra.copy()
    if border_sparse is not None:
        ys, xs, ba, inv_ba = border_sparse
        col = np.array(border_bgr, dtype=np.uint16)[None, :]
        src_px = out[ys, xs, :3].astype(np.uint16)
        out[ys, xs, :3] = _div255_u16(src_px * inv_ba + col * ba)

    out[:, :, 3] = cv2.multiply(out[:, :, 3], mask, scale=1.0 / 255.0)
    return out


def apply_bg_blur(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Portrait bokeh background blur (1/3-res bokeh + throttled face detection -> ~12x faster)."""
    h, w = frame_bgra.shape[:2]
    if h < 16 or w < 16:
        return frame_bgra

    blur_k = max(5, int(params.get("blur_strength", 25)))
    focus_r = max(0.25, min(0.95, float(params.get("focus_radius", 0.62))))

    state_key = (w, h)
    prev = _BG_BLUR_FACE_STATE.get(state_key)
    if prev is None:
        cx, cy = w * 0.5, h * 0.56
        rx, ry = w * 0.34 * (focus_r / 0.62), h * 0.52 * (focus_r / 0.62)
        tick = 0
    else:
        cx, cy, rx, ry, tick = prev

    cascade = _get_face_cascade()
    if cascade is not None and (tick % 5 == 0):
        small = cv2.resize(frame_bgra[:, :, :3], (max(64, w // 4), max(48, h // 4)), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.22, minNeighbors=4, minSize=(20, 20))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            sx = w / float(small.shape[1])
            sy = h / float(small.shape[0])
            t_cx = (fx + fw * 0.5) * sx
            t_cy = (fy + fh * 0.95) * sy
            t_rx = max(w * 0.22, fw * sx * 1.45 * (focus_r / 0.62))
            t_ry = max(h * 0.36, fh * sy * 2.15 * (focus_r / 0.62))
            cx = cx * 0.6 + t_cx * 0.4
            cy = cy * 0.6 + t_cy * 0.4
            rx = rx * 0.6 + t_rx * 0.4
            ry = ry * 0.6 + t_ry * 0.4
    _bounded_put(_BG_BLUR_FACE_STATE, state_key, (cx, cy, rx, ry, tick + 1), max_size=8)

    # Blur at 1/3 resolution then upscale smoothly (visually identical bokeh, ~12x faster)
    bw, bh = max(16, w // 3), max(12, h // 3)
    sk = max(3, int(round(blur_k / 3.0)))
    if sk % 2 == 0:
        sk += 1
    small_bgr = cv2.resize(frame_bgra[:, :, :3], (bw, bh), interpolation=cv2.INTER_LINEAR)
    blurred_bgr = cv2.resize(cv2.GaussianBlur(small_bgr, (sk, sk), 0), (w, h), interpolation=cv2.INTER_LINEAR)

    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
    fg_u16 = np.clip((1.0 - (d - 0.72) / 0.48) * 255.0, 0.0, 255.0).astype(np.uint16)[:, :, None]
    inv_u16 = 255 - fg_u16

    out = frame_bgra.copy()
    out[:, :, :3] = _div255_u16(frame_bgra[:, :, :3].astype(np.uint16) * fg_u16 + blurred_bgr.astype(np.uint16) * inv_u16)
    return out


def apply_face_track(frame_bgra: np.ndarray, params: dict, filter_id: str = "default") -> np.ndarray:
    """Auto-frame face tracking: smoothly zooms & pans with throttled Haar detection."""
    h, w = frame_bgra.shape[:2]
    if h < 32 or w < 32:
        return frame_bgra

    zoom = max(1.05, min(2.2, float(params.get("zoom", 1.35))))
    alpha = max(0.03, min(0.6, float(params.get("smoothing", 0.14))))

    prev_cx, prev_cy, prev_z, tick = _FACE_TRACK_STATE.get(filter_id, (w * 0.5, h * 0.5, zoom, 0))
    target_cx, target_cy = prev_cx, prev_cy

    cascade = _get_face_cascade()
    if cascade is not None and (tick % 4 == 0):
        small = cv2.resize(frame_bgra[:, :, :3], (max(80, w // 4), max(60, h // 4)), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(20, 20))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            sx = w / float(small.shape[1])
            sy = h / float(small.shape[0])
            target_cx = (fx + fw * 0.5) * sx
            target_cy = (fy + fh * 0.55) * sy

    cur_cx = prev_cx + (target_cx - prev_cx) * alpha
    cur_cy = prev_cy + (target_cy - prev_cy) * alpha
    cur_z = prev_z + (zoom - prev_z) * alpha
    _bounded_put(_FACE_TRACK_STATE, filter_id, (cur_cx, cur_cy, cur_z, tick + 1), max_size=32)

    cw = max(16, int(round(w / cur_z)))
    ch = max(16, int(round(h / cur_z)))
    x1 = int(round(max(0, min(w - cw, cur_cx - cw / 2.0))))
    y1 = int(round(max(0, min(h - ch, cur_cy - ch / 2.0))))
    cropped = frame_bgra[y1 : y1 + ch, x1 : x1 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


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

_ALPHA_REQUIRED_FILTERS = {FilterType.CHROMA_KEY.value, FilterType.SHAPE_MASK.value}


def apply_filters(frame_bgra: np.ndarray, filters: List[FilterConfig]) -> np.ndarray:
    """Apply all enabled filters in order; preserves 3-channel BGR fast path whenever no alpha filter runs."""
    active = [flt for flt in filters if flt.enabled]
    if not active:
        return frame_bgra
    result = frame_bgra
    for flt in active:
        needs_alpha = flt.filter_type in _ALPHA_REQUIRED_FILTERS or (
            flt.filter_type == FilterType.COLOR_CORRECTION.value
            and float(flt.params.get("opacity", 1.0)) < 0.999
        )
        if needs_alpha and result.ndim == 3 and result.shape[2] == 3:
            result = cv2.cvtColor(result, cv2.COLOR_BGR2BGRA)
        if flt.filter_type == FilterType.FACE_TRACK.value:
            result = apply_face_track(result, flt.params, filter_id=flt.id)
            continue
        fn = _FILTER_DISPATCH.get(flt.filter_type)
        if fn is not None:
            result = fn(result, flt.params)
    return result
