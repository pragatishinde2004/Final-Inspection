import cv2
import time
import math
import threading
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from picamera2 import Picamera2
from ultralytics import YOLO

# ================= CONFIG =================
SEGMENT_MODEL_PATH = 'seg_best.pt'
FRAME_SIZE = (1456, 1088)
MM_PER_PIXEL = 0.03136          # at 1456x1088 -- verify at your working distance

# --- accuracy correction (fitted from your 3 caliper measurements) ---
# raw_mm = CAL_SCALE * true_mm + CAL_OFFSET_MM   ->   true_mm = (raw_mm - CAL_OFFSET_MM) / CAL_SCALE
# CAL_OFFSET_MM is the mask being slightly 'fat' (about 8 px per edge); CAL_SCALE is the mm/px error.
CAL_SCALE = 1.0285
CAL_OFFSET_MM = 0.526
CENTER_HALF_PX = 15             # measure over +-15 columns around the centre (same frame, median). 0 = single column
SEGMENT_IMGSZ = 640             # 1280 took 5.3 s/frame on your Pi. Try 800 / 960 if edges look rough
RETINA_MASKS = True             # masks at full camera resolution -> sharper edges
CONF = 0.25
DISPLAY_SCALE = 0.5
END_TRIM = 0.05                 # ignore 5% at each end of a strip
SMOOTH_K = 9                    # small median filter along the edge line (odd)
STALE_FACTOR = 1.5              # hide overlay once older than 1.5x the inference time...
STALE_MIN_SEC = 0.5             # ...but never less than this

TOP_COLOR = (0, 255, 255)       # yellow  = top edge
BOTTOM_COLOR = (255, 0, 255)    # magenta = bottom edge
WIDTH_COLOR = (255, 255, 255)   # white   = measurement line at the centre

# ================= CAMERA =================
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": FRAME_SIZE, "format": "RGB888"},
    buffer_count=2,
    controls={"FrameRate": 30},
)
picam2.configure(config)
picam2.start()
model = YOLO(SEGMENT_MODEL_PATH)

# ================= SHARED STATE =================
lock = threading.Lock()
latest = {"frame": None, "id": 0, "t": 0.0}
result = {"strips": [], "central": None, "width_mm": None, "center": None,
          "frame_t": 0.0, "infer_ms": 0.0}
running = True


# ================= EDGE + WIDTH LOGIC =================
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


# ================= THREADS =================
def capture_loop():
    """Keeps pulling frames so the camera queue never backs up; only the newest is kept."""
    while running:
        f = picam2.capture_array()
        with lock:
            latest["frame"], latest["id"], latest["t"] = f, latest["id"] + 1, time.time()


def infer_loop():
    last_id = -1
    while running:
        with lock:
            frame, fid, ft = latest["frame"], latest["id"], latest["t"]
        if frame is None or fid == last_id:
            time.sleep(0.003)
            continue
        last_id = fid
        h, w = frame.shape[:2]

        t0 = time.time()
        r = model(frame, conf=CONF, imgsz=SEGMENT_IMGSZ, retina_masks=RETINA_MASKS, verbose=False)[0]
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
            width_mm = (raw_mm - CAL_OFFSET_MM) / CAL_SCALE
            center = (w / 2.0, t, b)
            print(f"[{time.strftime('%H:%M:%S')}] raw: {raw_mm:.2f} mm | corrected: {width_mm:.2f} mm")

        with lock:
            result.update(strips=strips, central=central, width_mm=width_mm, center=center,
                          frame_t=ft, infer_ms=(time.time() - t0) * 1000)


def poly(img, xs, ys, color, thick):
    pts = np.stack([xs * DISPLAY_SCALE, ys * DISPLAY_SCALE], axis=1)
    cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], False, color, thick)


threading.Thread(target=capture_loop, daemon=True).start()
threading.Thread(target=infer_loop, daemon=True).start()

# ================= DISPLAY LOOP (always shows the newest camera frame) =================
print("--- LIVE | press 'q' to exit ---")
try:
    while True:
        with lock:
            frame = latest["frame"]
            res = dict(result)
        if frame is None:
            time.sleep(0.01)
            continue

        disp = cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        age = time.time() - res["frame_t"]
        fresh = age <= max(STALE_MIN_SEC, STALE_FACTOR * res["infer_ms"] / 1000.0)

        if fresh:
            for i, (xs, top, bot) in enumerate(res["strips"]):
                is_c = (i == res["central"])
                thick = 2 if is_c else 1
                poly(disp, xs, top, TOP_COLOR, thick)
                poly(disp, xs, bot, BOTTOM_COLOR, thick)

            if res["center"] is not None:
                cx, t, b = res["center"]
                p1 = (int(cx * DISPLAY_SCALE), int(t * DISPLAY_SCALE))
                p2 = (int(cx * DISPLAY_SCALE), int(b * DISPLAY_SCALE))
                cv2.line(disp, p1, p2, WIDTH_COLOR, 2)
                cv2.line(disp, (p1[0] - 6, p1[1]), (p1[0] + 6, p1[1]), WIDTH_COLOR, 2)
                cv2.line(disp, (p2[0] - 6, p2[1]), (p2[0] + 6, p2[1]), WIDTH_COLOR, 2)
                cv2.putText(disp, f"W: {res['width_mm']:.2f}mm", (p1[0] + 12, (p1[1] + p2[1]) // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        status = f"strips: {len(res['strips']) if fresh else 0} | infer: {res['infer_ms']:.0f} ms | age: {age*1000:.0f} ms"
        cv2.putText(disp, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Edge + Width", disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    running = False
    time.sleep(0.2)
    cv2.destroyAllWindows()
    picam2.stop()
