import cv2
import numpy as np
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

tracker = None
init_tracker = False
triggered = False

# Settings
VIRTUAL_WIDTH = 350
VIRTUAL_HEIGHT = 300
EDGE_MARGIN = 100
CONF_THRESHOLD = 0.7
center_detection_zone_ratio = 0.25
TEMPLATE_MATCH_THRESHOLD = 0.55
EDGE_TOLERANCE_FRAMES = 30
RETRY_RECOVERY_FRAMES = 7

object_template = None
near_edge_counter = 0
tracker_failure_counter = 0

# 🔒 Lock variables
locked_class = None

def click_event(event, x, y, flags, param):
    global triggered
    if event == cv2.EVENT_LBUTTONDOWN:
        triggered = True

# Create both windows
cv2.namedWindow("Centered View")
cv2.namedWindow("Camera View")
cv2.setMouseCallback("Centered View", click_event)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start_time = time.time()
    frame_disp = frame.copy()
    frame_height, frame_width = frame.shape[:2]
    key = cv2.waitKey(1) & 0xFF

    # Selection box coordinates
    cx1 = int((1 - center_detection_zone_ratio) / 2 * frame_width)
    cx2 = int((1 + center_detection_zone_ratio) / 2 * frame_width)
    cy1 = int((1 - center_detection_zone_ratio) / 2 * frame_height)
    cy2 = int((1 + center_detection_zone_ratio) / 2 * frame_height)

    # Start tracking with Enter or Space
    if key in [13, 32]:
        triggered = True

    if not init_tracker:
        near_edge_counter = 0
        tracker_failure_counter = 0
        frame_disp = frame.copy()
        cv2.rectangle(frame_disp, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
        cv2.putText(frame_disp, "Press 'Enter' or 'Space' to start tracking", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if triggered:
            results = model(frame, verbose=False)[0]
            found = False
            for det in results.boxes.data:
                x1, y1, x2, y2, conf, cls = det.tolist()
                if conf < CONF_THRESHOLD:
                    continue

                # Clip YOLO box to selection box
                sel_x1 = max(int(x1), cx1)
                sel_y1 = max(int(y1), cy1)
                sel_x2 = min(int(x2), cx2)
                sel_y2 = min(int(y2), cy2)

                if sel_x2 <= sel_x1 or sel_y2 <= sel_y1:
                    continue

                bbox = (sel_x1, sel_y1, sel_x2 - sel_x1, sel_y2 - sel_y1)
                tracker = cv2.legacy.TrackerCSRT_create()
                tracker.init(frame, bbox)
                object_template = frame[sel_y1:sel_y2, sel_x1:sel_x2].copy()
                init_tracker = True
                found = True

                # 🔒 Lock class at first detection
                locked_class = int(cls)

                break

            if not found:
                # fallback: center box
                fallback_w = cx2 - cx1
                fallback_h = cy2 - cy1
                bbox = (cx1, cy1, fallback_w, fallback_h)
                tracker = cv2.legacy.TrackerCSRT_create()
                tracker.init(frame, bbox)
                object_template = frame[cy1:cy2, cx1:cx2].copy()
                init_tracker = True
                locked_class = None  # fallback has no locked class

        cv2.imshow("Centered View", frame_disp)
        cv2.imshow("Camera View", frame)

    else:
        # Manual reselect
        if key == ord('r'):
            init_tracker = False
            tracker = None
            triggered = False
            near_edge_counter = 0
            tracker_failure_counter = 0
            locked_class = None  # reset lock
            continue

        success, bbox = tracker.update(frame)

        if not success:
            tracker_failure_counter += 1
        else:
            tracker_failure_counter = 0

        # Auto recovery
        if tracker_failure_counter >= RETRY_RECOVERY_FRAMES:
            recovered = False
            results = model(frame, verbose=False)[0]
            for det in results.boxes.data:
                x1, y1, x2, y2, conf, cls = det.tolist()
                if conf < CONF_THRESHOLD:
                    continue

                # 🔒 Skip if class doesn't match locked one
                if locked_class is not None and int(cls) != locked_class:
                    continue

                sel_x1 = max(int(x1), bbox[0])
                sel_y1 = max(int(y1), bbox[1])
                sel_x2 = min(int(x2), bbox[0] + bbox[2])
                sel_y2 = min(int(y2), bbox[1] + bbox[3])

                if sel_x2 <= sel_x1 or sel_y2 <= sel_y1:
                    continue

                new_crop = frame[sel_y1:sel_y2, sel_x1:sel_x2].copy()
                if object_template is not None and new_crop.size > 0:
                    try:
                        res = cv2.matchTemplate(new_crop, object_template, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val >= TEMPLATE_MATCH_THRESHOLD:
                            tracker = cv2.legacy.TrackerCSRT_create()
                            tracker.init(frame, (sel_x1, sel_y1, sel_x2 - sel_x1, sel_y2 - sel_y1))
                            tracker_failure_counter = 0
                            init_tracker = True
                            recovered = True
                            break
                    except:
                        pass

            if not recovered:
                frame_disp = frame.copy()
                init_tracker = False
                tracker = None
                triggered = False
                near_edge_counter = 0
                tracker_failure_counter = 0
                locked_class = None  # reset lock
                cv2.imshow("Centered View", frame_disp)
                cv2.imshow("Camera View", frame_disp)
                continue

        # Normal tracking flow
        x, y, w, h = map(int, bbox)
        obj_cx = x + w // 2
        obj_cy = y + h // 2

        out_of_bounds = (x < 0 or y < 0 or x + w > frame_width or y + h > frame_height)

        x1 = max(0, obj_cx - VIRTUAL_WIDTH // 2)
        y1 = max(0, obj_cy - VIRTUAL_HEIGHT // 2)
        x2 = min(frame.shape[1], obj_cx + VIRTUAL_WIDTH // 2)
        y2 = min(frame.shape[0], obj_cy + VIRTUAL_HEIGHT // 2)

        cropped = frame[y1:y2, x1:x2]
        zoomed = cv2.resize(cropped, (frame.shape[1], frame.shape[0]))

        # Draw Camera View
        camera_view = frame.copy()
        cv2.rectangle(camera_view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(camera_view, (obj_cx, obj_cy), 5, (0, 0, 255), -1)

        # Edge warning
        warning = ""
        if (obj_cx - x1 < EDGE_MARGIN or obj_cy - y1 < EDGE_MARGIN or
                x2 - obj_cx < EDGE_MARGIN or y2 - obj_cy < EDGE_MARGIN or out_of_bounds):
            near_edge_counter += 1
            warning = "Object near edge!"
        else:
            near_edge_counter = 0

        if near_edge_counter >= EDGE_TOLERANCE_FRAMES:
            frame_disp = frame.copy()
            init_tracker = False
            tracker = None
            triggered = False
            near_edge_counter = 0
            tracker_failure_counter = 0
            locked_class = None  # reset lock
            cv2.imshow("Centered View", frame_disp)
            cv2.imshow("Camera View", frame_disp)
            continue

        # Draw Centered View bounding box
        cv2.circle(zoomed, (frame.shape[1] // 2, frame.shape[0] // 2), 5, (255, 0, 0), -1)
        cv2.rectangle(zoomed,
                      (frame.shape[1] // 2 - w // 2, frame.shape[0] // 2 - h // 2),
                      (frame.shape[1] // 2 + w // 2, frame.shape[0] // 2 + h // 2),
                      (0, 255, 0), 2)

        fps = int(1.0 / (time.time() - start_time))
        cv2.putText(zoomed, f"Tracking: ({obj_cx}, {obj_cy})", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(zoomed, f"FPS: {fps}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        if warning:
            cv2.putText(zoomed, warning, (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Centered View", zoomed)
        cv2.imshow("Camera View", camera_view)

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
