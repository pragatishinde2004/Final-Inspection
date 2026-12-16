import cv2
import time
from picamera2 import Picamera2
from ultralytics import YOLO
from gpiozero import Buzzer

# --- CONFIGURATION: DETECTION (detect.py) ---
DETECTION_MODEL_PATH = "/mnt/ml_work/pro/strip_scripts/det_best.pt"
buzzer = Buzzer(17) 

# --- SETUP MODEL & CAMERA ---
print("--- Initializing Systems ---")
try:
    picam2 = Picamera2()
    # Using video configuration to support the high-speed loop
    config = picam2.create_video_configuration(main={"size": (640, 480)})
    picam2.configure(config)
    picam2.start()
except Exception as e:
    print(f"Camera Initialization Failed: {e}")
    exit()

model_detect = YOLO(DETECTION_MODEL_PATH)

print("--- System LIVE | Press 'q' to exit ---")
fps_start_time = time.time()
fps_counter = 0

try:
    while True:
        # 1. Capture and convert frame
        raw_frame = picam2.capture_array()
        frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGBA2BGR)
        
        # 2. Run YOLO Defect Detection (detect.py logic)
        res_detect = model_detect(frame, conf=0.25, imgsz=640, verbose=False)
        detected_boxes = res_detect[0].boxes
        annotated_frame = res_detect[0].plot() # This frame will be used for GUI display
        
        # Process Defects for Buzzer
        final_status = "PASS"
        if len(detected_boxes) > 0:
            for box in detected_boxes:
                label_name = model_detect.names[int(box.cls[0])].strip().lower()
                if "defect" in label_name:
                    final_status = "FAIL"
                    break

        # 3. Terminal Output & Buzzer
        timestamp = time.strftime('%H:%M:%S')
        if final_status == "FAIL":
            print(f"[{timestamp}] Status: FAIL >>> !! DEFECT !!")
            buzzer.on()
            time.sleep(0.05)
            buzzer.off()
        else:
            print(f"[{timestamp}] Status: PASS")

        # 4. Display GUI
        cv2.imshow("Industrial Inspection - Defect Detection Feed", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            

except KeyboardInterrupt:
    print("\n--- Termination Requested ---")
finally:
    cv2.destroyAllWindows()
    picam2.stop()
    buzzer.off()
