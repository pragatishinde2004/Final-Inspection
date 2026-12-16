import logging
import threading
import time
from datetime import datetime
import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage
import config, db, storage, segmenter

log = logging.getLogger("worker")
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Inspector:
    """Your extract.py logic (YOLO + buzzer), grouped into time windows.
    Every WINDOW_SEC produces ONE record: DEFECT if any frame had a defect, else GOOD."""

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(config.MODEL_PATH))
        self.buzzer = None
        if not config.LAPTOP:
            from gpiozero import Buzzer
            self.buzzer = Buzzer(config.BUZZER_PIN)
        self.overlay = []          # boxes of the last analysed frame, for the live view
        self._reset()

    def _reset(self):
        self.t0, self.d_conf, self.d_img, self.d_name = None, 0.0, None, None
        self.frames = self.empty_frames = 0

    def analyze(self, frame):
        res = self.model(frame, conf=config.CONF, imgsz=config.IMGSZ, verbose=False)[0]
        names = [self.model.names[int(b.cls[0])].strip().lower() for b in res.boxes]
        empty_here = bool(config.EMPTY_WORDS) and bool(names) and all(
            any(w in n for w in config.EMPTY_WORDS) for n in names)
        if empty_here:
            annotated = frame                    # nothing on the belt: show nothing at all
            self.empty_frames += 1
        else:
            annotated = res.plot()               # the model's own boxes and labels only
        self.overlay = []                        # same boxes, kept for the live view
        if not empty_here:
            for box, name in zip(res.boxes, names):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                self.overlay.append((x1, y1, x2, y2, name, float(box.conf[0])))
        self.frames += 1
        for box, name in zip(res.boxes, names):
            if any(w in name for w in config.DEFECT_WORDS):
                if self.buzzer:
                    self.buzzer.beep(on_time=0.05, off_time=0, n=1, background=True)
                if float(box.conf[0]) > self.d_conf:
                    self.d_conf, self.d_img, self.d_name = float(box.conf[0]), annotated, name
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        if now - self.t0 < config.WINDOW_SEC:
            return annotated, None
        if self.d_img is not None:
            result = {"status": "DEFECT", "defect_type": self.d_name,
                      "confidence": self.d_conf, "image": self.d_img}
        elif config.EMPTY_WORDS and self.empty_frames >= config.EMPTY_SKIP_FRAC * self.frames:
            result = None                       # nothing on the belt: not counted as good or bad
        else:
            result = {"status": "GOOD", "defect_type": None, "confidence": None, "image": annotated}
        self._reset()
        return annotated, result

    def close(self):
        if self.buzzer:
            self.buzzer.off()


def draw_defects(disp, boxes, scale):
    """Defect-model boxes on the live view (defect = red, anything else = green)."""
    for x1, y1, x2, y2, name, conf in boxes:
        color = (0, 0, 255) if any(w in name for w in config.DEFECT_WORDS) else (0, 200, 0)
        p1, p2 = (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(disp, p1, p2, color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        y = max(p1[1], th + 8)
        cv2.rectangle(disp, (p1[0], y - th - 8), (p1[0] + tw + 6, y), color, -1)
        cv2.putText(disp, label, (p1[0] + 3, y - 5), FONT, 0.6, (255, 255, 255), 2)


def _fresh(res, now):
    """Overlay results older than 1.5x their inference time are never drawn (no ghost lines)."""
    return res is not None and now - res["frame_t"] <= max(
        config.STALE_MIN_SEC, config.STALE_FACTOR * res["infer_ms"] / 1000.0)


class Worker(QThread):
    """Camera is always live. Defect detection, width measurement and saving only happen
    between begin() and end().

    Four activities run side by side so nothing waits for the slow models:
      capture thread - keeps only the newest camera frame (no backlog, no lag)
      defect thread  - Inspector.analyze + saving, on the newest frame
      width thread   - strip edges + width, on the newest frame
      this thread    - draws the newest frame with the latest results and sends it to the screen
    """
    frame = pyqtSignal(QImage)
    warning = pyqtSignal(str)
    measurement = pyqtSignal(object)       # width in mm for the selected height, or None

    def __init__(self):
        super().__init__()
        self.alive = True
        self.run_id = None
        self.insp = None          # set when the defect model has loaded
        self.seg = None           # set when the width model has loaded
        self.height_mode = config.DEFAULT_HEIGHT
        self._lock = threading.Lock()
        self._latest = (None, 0, 0.0)      # frame, frame number, capture time
        self._defect_res = None
        self._seg_res = None

    def begin(self, run_id):
        self.run_id = run_id

    def end(self):
        self.run_id = None

    def set_height(self, mode):
        if mode in config.HEIGHT_FACTORS:
            self.height_mode = mode
            log.info("Strip height set to %s (factor %.3f)", mode, config.HEIGHT_FACTORS[mode])

    def _load_model(self):
        self.warning.emit("Loading model...")
        try:
            self.insp = Inspector()
            log.info("Defect model ready")
        except Exception as e:
            log.exception("Model failed to load")
            self.warning.emit(f"Model failed: {e}")
            return
        try:
            self.seg = segmenter.Segmenter()
            log.info("Width model ready")
            self.warning.emit("STOPPED")
        except Exception as e:
            log.exception("Width model failed to load")
            self.warning.emit("STOPPED - width model not loaded (defect detection works)")

    # ---------------- helper threads ----------------
    def _peek(self):
        with self._lock:
            return self._latest

    def _capture_loop(self, grab):
        n = 0
        while self.alive:
            try:
                img = grab()
            except Exception:
                log.exception("Camera read failed")
                time.sleep(0.5)
                continue
            if img is None:
                time.sleep(0.05)
                continue
            n += 1
            with self._lock:
                self._latest = (img, n, time.time())

    def _defect_loop(self):
        last = -1
        while self.alive:
            rid, insp = self.run_id, self.insp
            img, fid, ft = self._peek()
            if rid is None or insp is None or img is None or fid == last:
                time.sleep(0.005)
                continue
            last = fid
            try:
                # the defect model was trained on 640x480 pictures: give it that size
                small = img if config.LAPTOP else cv2.resize(img, config.CAMERA_SIZE,
                                                             interpolation=cv2.INTER_AREA)
                t0 = time.time()
                _, result = insp.analyze(small)
                with self._lock:
                    self._defect_res = {"boxes": list(insp.overlay), "frame_t": ft,
                                        "infer_ms": (time.time() - t0) * 1000, "w": small.shape[1]}
                if result and rid is not None:
                    ts = datetime.now()
                    path = storage.save_image(result["image"], result["status"], ts)
                    db.add_inspection(rid, ts, result["status"],
                                      result["defect_type"], result["confidence"], path)
            except Exception:
                log.exception("Defect frame failed")
                time.sleep(1)

    def _width_loop(self):
        last = -1
        while self.alive:
            seg = self.seg
            img, fid, ft = self._peek()
            if self.run_id is None or seg is None or img is None or fid == last:
                time.sleep(0.005)
                continue
            last = fid
            try:
                res = seg.measure(img, ft)
                with self._lock:
                    self._seg_res = res
            except Exception:
                log.exception("Width frame failed")
                time.sleep(1)

    # ---------------- main worker thread: display ----------------
    def run(self):
        try:
            if config.LAPTOP:
                cap = cv2.VideoCapture(config.CAMERA_INDEX)
                if not cap.isOpened():
                    raise RuntimeError("webcam not found")
                grab, stop_cam = (lambda: cap.read()[1]), cap.release
            else:
                from picamera2 import Picamera2
                cam = Picamera2()
                cam.configure(cam.create_video_configuration(
                    main={"size": config.CAPTURE_SIZE, "format": "RGB888"},
                    buffer_count=2, controls={"FrameRate": 30}))
                cam.start()
                grab, stop_cam = cam.capture_array, cam.stop
        except Exception as e:
            log.error("Camera failed: %s", e)
            self.warning.emit(f"Camera failed: {e}")
            return
        log.info("Camera started")
        threading.Thread(target=self._load_model, daemon=True).start()   # camera stays live meanwhile
        helpers = [threading.Thread(target=f, daemon=True) for f in
                   (lambda: self._capture_loop(grab), self._defect_loop, self._width_loop)]
        for t in helpers:
            t.start()

        last_id, last_emit, last_meas = -1, 0.0, 0.0
        interval = 1.0 / config.DISPLAY_FPS
        while self.alive:
            img, fid, ft = self._peek()
            now = time.time()
            if img is None or fid == last_id or now - last_emit < interval:
                self.msleep(5)
                continue
            last_id, last_emit = fid, now
            try:
                h, w = img.shape[:2]
                scale = min(1.0, config.DISPLAY_WIDTH / w)
                disp = (cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        if scale < 1.0 else img.copy())
                final_mm = None
                if self.run_id is not None:
                    with self._lock:
                        d, s = self._defect_res, self._seg_res
                    if _fresh(d, now):
                        draw_defects(disp, d["boxes"], disp.shape[1] / d["w"])
                    if _fresh(s, now):
                        if s["width_mm"] is not None:
                            final_mm = s["width_mm"] / config.HEIGHT_FACTORS[self.height_mode]
                        segmenter.draw_overlay(disp, s, disp.shape[1] / s["frame_w"], final_mm)
                rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                dh, dw, _ = rgb.shape
                self.frame.emit(QImage(rgb.data, dw, dh, 3 * dw, QImage.Format_RGB888).copy())
                if now - last_meas >= 0.2:
                    last_meas = now
                    self.measurement.emit(final_mm)
            except Exception:
                log.exception("Frame processing failed")
                self.msleep(1000)

        for t in helpers:
            t.join(timeout=3)
        stop_cam()
        if self.insp:
            self.insp.close()
