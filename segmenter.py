"""Strip edge tracking + width measurement. The measurement logic is the one from last-fix.py,
unchanged; only the settings now come from config.py and the drawing is a function."""
import math
import time
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import config

MM_PER_PIXEL = config.MM_PER_PIXEL
CAL_SCALE = config.CAL_SCALE
CAL_OFFSET_MM = config.CAL_OFFSET_MM
CENTER_HALF_PX = config.CENTER_HALF_PX
SEGMENT_IMGSZ = config.SEG_IMGSZ
RETINA_MASKS = config.SEG_RETINA_MASKS
CONF = config.SEG_CONF
END_TRIM = config.SEG_END_TRIM
SMOOTH_K = config.SEG_SMOOTH_K

TOP_COLOR = (0, 255, 255)       # yellow  = top edge
BOTTOM_COLOR = (255, 0, 255)    # magenta = bottom edge
WIDTH_COLOR = (255, 255, 255)   # white   = measurement line at the centre


# ================= EDGE + WIDTH LOGIC (from last-fix.py) =================
def median_smooth(a, k):
    if len(a) < k:
        return a
    p = np.pad(a, k // 2, mode='edge')
    return np.median(sliding_window_view(p, k), axis=1)


def get_edges(poly, w, h):
    """Top and bottom edge of one strip mask, per image column."""
    x_min, x_max = max(int(poly[:, 0].min()), 0), min(int(poly[:, 0].max()), w - 1)
    y_min, y_max = max(int(poly[:, 1].min()), 0), min(int(poly[:, 1].max()), h - 1)
    if x_max - x_min < 20 or y_max - y_min < 3:
        return None
    bw, bh = x_max - x_min + 1, y_max - y_min + 1
    mask = np.zeros((bh, bw), np.uint8)
    cv2.fillPoly(mask, [(poly - [x_min, y_min]).astype(np.int32)], 1)

    trim = int(bw * END_TRIM)
    mask = mask[:, trim:bw - trim] > 0
    if mask.shape[1] < 10:
        return None
    has = mask.any(axis=0)
    if has.sum() < 10:
        return None
    xs = (np.arange(mask.shape[1]) + x_min + trim)[has].astype(np.float64)
    top = mask.argmax(axis=0)[has].astype(np.float64) + y_min
    bot = (bh - 1 - mask[::-1].argmax(axis=0))[has].astype(np.float64) + y_min
    return xs, median_smooth(top, SMOOTH_K), median_smooth(bot, SMOOTH_K)


def pick_central(strips, w, h):
    """Central strip = the one that exists at the centre column and sits closest to the frame centre."""
    cx, best, best_d = w / 2.0, None, 1e9
    for i, (xs, top, bot) in enumerate(strips):
        if np.min(np.abs(xs - cx)) > 3:          # strip must actually be present at the centre
            continue
        mid = (np.interp(cx, xs, top) + np.interp(cx, xs, bot)) / 2.0
        d = abs(mid - h / 2.0)
        if d < best_d:
            best, best_d = i, d
    return best


def center_width(xs, top, bot, cx):
    """Bottom edge minus top edge around the centre column, corrected for strip tilt."""
    cols = np.arange(cx - CENTER_HALF_PX, cx + CENTER_HALF_PX + 1.0)
    thick = np.interp(cols, xs, bot) - np.interp(cols, xs, top) + 1.0
    slope = np.polyfit(xs, (top + bot) / 2.0, 1)[0]
    width_px = float(np.median(thick)) * math.cos(math.atan(slope))
    return width_px, np.interp(cx, xs, top), np.interp(cx, xs, bot)


class Segmenter:
    """Loads the segmentation model and measures one frame (same steps as infer_loop in last-fix.py)."""

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(config.SEGMENT_MODEL_PATH))

    def measure(self, frame, frame_t):
        h, w = frame.shape[:2]
        t0 = time.time()
        r = self.model(frame, conf=CONF, imgsz=SEGMENT_IMGSZ, retina_masks=RETINA_MASKS, verbose=False)[0]
        strips = []
        if r.masks is not None:
            for m in r.masks.xy:
                if len(m) < 3:
                    continue
                e = get_edges(np.array(m, dtype=np.float64), w, h)
                if e is not None:
                    strips.append(e)

        central, width_mm, center = pick_central(strips, w, h), None, None
        if central is not None:
            xs, top, bot = strips[central]
            width_px, t, b = center_width(xs, top, bot, w / 2.0)
            raw_mm = width_px * MM_PER_PIXEL
            width_mm = (raw_mm - CAL_OFFSET_MM) / CAL_SCALE      # bottom-level value
            center = (w / 2.0, t, b)
        return {"strips": strips, "central": central, "width_mm": width_mm, "center": center,
                "frame_t": frame_t, "infer_ms": (time.time() - t0) * 1000, "frame_w": w}


# ================= DRAWING (same look as last-fix.py) =================
def _poly(img, xs, ys, color, thick, scale):
    pts = np.stack([xs * scale, ys * scale], axis=1)
    cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], False, color, thick)


def draw_overlay(disp, res, scale, width_mm):
    """Edge lines of every strip (central one thicker) + the measurement line and W: label."""
    for i, (xs, top, bot) in enumerate(res["strips"]):
        thick = 2 if i == res["central"] else 1
        _poly(disp, xs, top, TOP_COLOR, thick, scale)
        _poly(disp, xs, bot, BOTTOM_COLOR, thick, scale)

    if res["center"] is not None and width_mm is not None:
        cx, t, b = res["center"]
        p1 = (int(cx * scale), int(t * scale))
        p2 = (int(cx * scale), int(b * scale))
        cv2.line(disp, p1, p2, WIDTH_COLOR, 2)
        cv2.line(disp, (p1[0] - 6, p1[1]), (p1[0] + 6, p1[1]), WIDTH_COLOR, 2)
        cv2.line(disp, (p2[0] - 6, p2[1]), (p2[0] + 6, p2[1]), WIDTH_COLOR, 2)
        cv2.putText(disp, f"W: {width_mm:.2f}mm", (p1[0] + 12, (p1[1] + p2[1]) // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
