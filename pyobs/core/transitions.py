"""Scene transition blending engine (Cut, Fade, Slide, Wipe, Dip-to-Black, Zoom)."""

from __future__ import annotations

import cv2
import numpy as np

from pyobs.models import TransitionType


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def blend_transition(
    from_bgr: np.ndarray,
    to_bgr: np.ndarray,
    progress: float,
    transition_type: str,
) -> np.ndarray:
    """Blend two same-size BGR frames at progress in [0.0, 1.0]."""
    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.0:
        return from_bgr
    if p >= 1.0 or transition_type == TransitionType.CUT.value:
        return to_bgr

    h, w = to_bgr.shape[:2]
    if from_bgr.shape[:2] != (h, w):
        from_bgr = cv2.resize(from_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    e = ease_in_out_cubic(p)

    if transition_type == TransitionType.FADE.value:
        return cv2.addWeighted(from_bgr, 1.0 - e, to_bgr, e, 0.0)

    if transition_type == TransitionType.DIP_TO_BLACK.value:
        if p < 0.5:
            alpha = 1.0 - (p * 2.0)
            return np.clip(from_bgr.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        alpha = (p - 0.5) * 2.0
        return np.clip(to_bgr.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    if transition_type == TransitionType.WIPE_LEFT.value:
        split = int(round(w * e))
        out = from_bgr.copy()
        if split > 0:
            out[:, :split] = to_bgr[:, :split]
        return out

    if transition_type == TransitionType.WIPE_RIGHT.value:
        split = int(round(w * (1.0 - e)))
        out = from_bgr.copy()
        if split < w:
            out[:, split:] = to_bgr[:, split:]
        return out

    if transition_type == TransitionType.SLIDE_LEFT.value:
        dx = int(round(w * e))
        out = np.zeros_like(to_bgr)
        if w - dx > 0:
            out[:, : w - dx] = from_bgr[:, dx:]
        if dx > 0:
            out[:, w - dx :] = to_bgr[:, :dx]
        return out

    if transition_type == TransitionType.SLIDE_RIGHT.value:
        dx = int(round(w * e))
        out = np.zeros_like(to_bgr)
        if dx > 0:
            out[:, :dx] = to_bgr[:, w - dx :]
        if w - dx > 0:
            out[:, dx:] = from_bgr[:, : w - dx]
        return out

    if transition_type == TransitionType.SLIDE_UP.value:
        dy = int(round(h * e))
        out = np.zeros_like(to_bgr)
        if h - dy > 0:
            out[: h - dy, :] = from_bgr[dy:, :]
        if dy > 0:
            out[h - dy :, :] = to_bgr[:dy, :]
        return out

    if transition_type == TransitionType.SLIDE_DOWN.value:
        dy = int(round(h * e))
        out = np.zeros_like(to_bgr)
        if dy > 0:
            out[:dy, :] = to_bgr[h - dy :, :]
        if h - dy > 0:
            out[dy:, :] = from_bgr[: h - dy, :]
        return out

    if transition_type == TransitionType.ZOOM.value:
        scale = 0.65 + 0.35 * e
        nw = max(2, int(round(w * scale)))
        nh = max(2, int(round(h * scale)))
        scaled_to = cv2.resize(to_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros_like(to_bgr)
        ox = (w - nw) // 2
        oy = (h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = scaled_to
        return cv2.addWeighted(from_bgr, 1.0 - e, canvas, e, 0.0)

    # Default fallback: crossfade
    return cv2.addWeighted(from_bgr, 1.0 - e, to_bgr, e, 0.0)
