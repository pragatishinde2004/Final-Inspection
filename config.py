from pathlib import Path

USB_ROOT = Path("/mnt/ml_work")      # CHANGE to your USB mount point
DATA_DIR = USB_ROOT / "inspection_data"
IMG_DIR = DATA_DIR / "images"
DB_URL = f"sqlite:///{DATA_DIR / 'inspection.db'}"

CAMERA_INDEX = 0
JPEG_QUALITY = 85                     # ~150-200 KB per image
MAX_GOOD_PER_DAY = 15                 # defect images are always saved
DISK_MIN_FREE_PCT = 10                # below this, good images stop saving

# --- Detection (from extract.py) ---
MODEL_PATH = Path(__file__).parent / "det_best.pt"   # new model? change the file name here (only place)
CONF = 0.25
IMGSZ = 640
BUZZER_PIN = 17
CAMERA_SIZE = (640, 480)
WINDOW_SEC = 1.0    # one GOOD/DEFECT record per window (a window is DEFECT if any defect frame in it)

# --- 24/7 safety ---
LOG_DIR = Path(__file__).parent / "logs"   # on the SD card, so logging works even if the USB is missing
TEMP_WARN_C = 75
TEMP_SHUTDOWN_C = 82
RAM_MIN_FREE_PCT = 5
DISK_CRITICAL_PCT = 2                      # USB below this free space -> graceful shutdown
CRITICAL_READINGS = 3                      # consecutive 10 s checks before shutting down

# --- Laptop test mode: python main.py --laptop (webcam, no buzzer, local folder, no power-off) ---
import sys
LAPTOP = "--laptop" in sys.argv
if LAPTOP:
    USB_ROOT = Path(__file__).parent / "laptop_data"
    USB_ROOT.mkdir(exist_ok=True)
    DATA_DIR = USB_ROOT / "inspection_data"
    IMG_DIR = DATA_DIR / "images"
    DB_URL = f"sqlite:///{DATA_DIR / 'inspection.db'}"

POPUP_IMAGES = 2      # defect images shown when a bar is clicked

# --- Class names of the model (run check_model.py to see them) ---
DEFECT_WORDS = ("defect",)     # a class whose name contains one of these counts as a defect
EMPTY_WORDS = ("empty", "background")   # class names meaning "nothing on the belt"; () = model has none
EMPTY_SKIP_FRAC = 0.8          # a window that is >= 80% empty frames is not counted at all


# ===================== Width measurement (from last-fix.py) =====================
SEGMENT_MODEL_PATH = Path(__file__).parent / "seg_best.pt"
CAPTURE_SIZE = (1456, 1088)     # the camera runs at this size (width calibration was done here).
                                # The defect model gets the same frame shrunk to CAMERA_SIZE (640x480).
MM_PER_PIXEL = 0.03136          # at 1456x1088 -- verify at your working distance
SEG_IMGSZ = 640
SEG_RETINA_MASKS = True
SEG_CONF = 0.25
SEG_END_TRIM = 0.05             # ignore 5% at each end of a strip
SEG_SMOOTH_K = 9                # small median filter along the edge line (odd)
CENTER_HALF_PX = 15             # measure over +-15 columns around the centre (median). 0 = single column

# accuracy correction fitted from caliper measurements (bottom position):
# raw_mm = CAL_SCALE * true_mm + CAL_OFFSET_MM  ->  true_mm = (raw_mm - CAL_OFFSET_MM) / CAL_SCALE
CAL_SCALE = 1.0285
CAL_OFFSET_MM = 0.526

# strip height drop-down: the strip looks bigger when it is closer to the camera.
# The displayed width is divided by the factor of the selected height.
HEIGHT_FACTORS = {"bottom": 1.000, "mid": 1.075, "top": 1.157}
DEFAULT_HEIGHT = "bottom"

# --- live display ---
DISPLAY_WIDTH = 728             # live view is drawn at this width (camera frame is 1456 wide)
DISPLAY_FPS = 20                # how often the live view is refreshed
STALE_FACTOR = 1.5              # hide overlays once older than 1.5x the inference time...
STALE_MIN_SEC = 0.5             # ...but never less than this
