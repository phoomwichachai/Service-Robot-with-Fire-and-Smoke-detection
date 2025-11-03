import os
import cv2
import numpy as np
import base64
import json
import time
import math
from datetime import datetime
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
from ultralytics import YOLO

# ── CONFIG ─────────────────────────────────────────────────────────────────────
BROKER       = "broker.emqx.io"
PORT         = 1883
# Topics for navigation and detection
TOPIC_NAV    = "KukKukKai/SendPointToRobot"
TOPIC_DET    = "KukKukKai/DetectionStatus1"
# Fire-detection parameters
# MODEL_NAV_PT = "best.pt"                          # Navigation detection model
MODEL_DET_PT = "/home/aiebu30/ai_module2/runs_2/detect/train_result_ubuntu_v11n_1/weights/best.pt"
CAM_ID       = 0
WIDTH        = 640
HEIGHT       = 480
# Thumbnail settings for MQTT
THUMB_W      = 128
THUMB_H      = 72
# Filtering thresholds
INTERVAL     = 1.0     # seconds per interval for rate filtering
COOLDOWN     = 5.0     # seconds between publishes
MIN_PERCENT  = 30.0    # percent threshold to consider fire present
FIRE_CLASSES = ['Red_Orange_Fire', 'White_Fire', 'Yellow_Fire']
# Homography points (pixel->map)
map_points = np.array([
    [2.2885019779205322, -0.10076481848955154],
    [4.3325676918029785, -0.2696259915828705],
    [6.246553421020508, -0.26963305473327637],
    [4.054168224334717, -0.5827203392982483],
    [2.3663816452026367, -0.28701251745224],
    [1.2527894973754883, -0.4087679088115692],
    [3.6365725994110107,-0.26962342858314514]
])
image_points = np.array([
    [268, 298], [250, 154], [234, 76], [286, 157],
    [295, 309], [363, 426], [251, 182]
])
H, _ = cv2.findHomography(image_points, map_points)

# Initialize models
if not os.path.exists(MODEL_DET_PT):
    print("❌ One or more models not found.")
    exit(1)
model_det = YOLO(MODEL_DET_PT)

# MQTT setup for navigation
nav_client = mqtt_client.Client()
def on_connect_nav(client, userdata, flags, rc):
    print("✅ NAV MQTT connected" if rc==0 else f"❌ NAV MQTT failed: {rc}")
nav_client.on_connect = on_connect_nav
nav_client.connect(BROKER, PORT)
nav_client.loop_start()

# MQTT setup for detection
det_client = mqtt_client.Client()
def on_connect_det(client, userdata, flags, rc):
    print("✅ DET MQTT connected" if rc==0 else f"❌ DET MQTT failed: {rc}")

def on_publish_det(client, userdata, mid):
    print(f"→ DET Published message id {mid}")

det_client.on_connect = on_connect_det
det_client.on_publish = on_publish_det
det_client.connect(BROKER, PORT)
det_client.loop_start()

# Helper: publish small thumbnail when fire detected
def publish_fire(frame):
    thumb = cv2.resize(frame, (THUMB_W, THUMB_H))
    success, buf = cv2.imencode('.png', thumb)
    if not success:
        print("❌ Encoding thumbnail failed")
        return
    jpg_b64 = base64.b64encode(buf).decode('utf-8')
    payload = {
        "TimeStamp": time.time(),
        "fire": True,
        "smoke": False,
        "picture": jpg_b64
    }
    info = det_client.publish(TOPIC_DET, json.dumps(payload, ensure_ascii=False), qos=1)
    info.wait_for_publish()
    if info.is_published():
        print(f"[DET MQTT] Fire published @ {payload['TimeStamp']}")
    else:
        print("❌ DET Publish did not complete")

# Navigation helpers (from original code)
def calculate_ready_position(robot_x, robot_y, fire_x, fire_y, distance=1.5):
    dx, dy = fire_x - robot_x, fire_y - robot_y
    mag = math.hypot(dx, dy)
    if mag == 0:
        return robot_x, robot_y
    return fire_x - dx/mag*distance, fire_y - dy/mag*distance

robot_position = [-0.043803244829177856, -0.02814970351755619]
THRESH_DIST = 1.5

def pixel2map_coord(px):
    u, v, rot = px
    pt = np.array([[[u, v]]], dtype='float32')
    mpt = cv2.perspectiveTransform(pt, H)[0][0]
    x_map, y_map = float(mpt[0]), float(mpt[1])
    # throttle nav publishes by distance
    dist = math.hypot(x_map - robot_position[0], y_map - robot_position[1])
    if dist <= THRESH_DIST:
        print(f"Nav ignored (dist={dist:.2f} <= {THRESH_DIST})")
        return
    rx, ry = calculate_ready_position(robot_position[0], robot_position[1], x_map, y_map)
    msg = {"TimeStamp": time.time(), "message": [rx, ry, rot]}
    res = nav_client.publish(TOPIC_NAV, json.dumps(msg, ensure_ascii=False))
    if res[0] == 0:
        print("Nav message sent")
    else:
        print("Nav send failed")

# Drawing fire icon
def draw_fire_icon(x, y, frame):
    icon = cv2.imread('/home/aiebu30/ai_module2/Fire_icon.png', cv2.IMREAD_UNCHANGED)
    icon = cv2.resize(icon, (60,60))
    h, w = icon.shape[:2]
    x_off, y_off = x - w//2, y - 10 - h//2
    roi = frame[y_off:y_off+h, x_off:x_off+w]
    alpha = icon[:,:,3]/255.0
    for c in range(3): roi[:,:,c] = (1-alpha)*roi[:,:,c] + alpha*icon[:,:,c]
    return frame

# Mouse callback for manual angle
start_pt = end_pt = None
rot_angle = 0
def draw_direction(event, x, y, flags, param):
    global start_pt, end_pt, rot_angle
    if event == cv2.EVENT_LBUTTONDOWN:
        start_pt = (x,y)
    elif event == cv2.EVENT_LBUTTONUP and start_pt:
        end_pt = (x,y)
        dx, dy = end_pt[0]-start_pt[0], end_pt[1]-start_pt[1]
        rot_angle = (math.degrees(math.atan2(dy,dx)) + 300) % 360
        pixel2map_coord([start_pt[0], start_pt[1], rot_angle])

# Video capture
cap = cv2.VideoCapture(CAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
if not cap.isOpened():
    print("❌ Cannot open camera.")
    exit(1)

# Filtering counters
last_sent = 0.0
detected = total = 0
start_t = time.time()

# Main loop
event_window = 'Fire Detection'
cv2.namedWindow(event_window)
cv2.setMouseCallback(event_window, draw_direction)

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.1)
        continue
    annotated = frame.copy()

    # Run fire detection
    res_det = model_det(frame, conf=0.3, iou=0.3)
    boxes = res_det[0].boxes.cpu().numpy()
    names = model_det.names
    found = any(names[int(b.cls[0])] in FIRE_CLASSES for b in boxes)
    total += 1
    if found: detected += 1

    now = time.time()
    show_boxes = False
    if now - start_t >= INTERVAL:
        pct = (detected/total*100) if total else 0
        print(f"[Filter] {pct:.2f}% frames had fire in {INTERVAL}s")
        if pct >= MIN_PERCENT:
            show_boxes = True
            if now - last_sent > COOLDOWN:
                publish_fire(annotated)
                last_sent = now
        detected = total = 0
        start_t = now

    # Draw boxes/icons if filter passed
    if show_boxes:
        for b in boxes:
            lbl = names[int(b.cls[0])]
            if lbl in FIRE_CLASSES:
                x0,y0,x1,y1 = map(int, b.xyxy[0])
                annotated = cv2.rectangle(annotated, (x0,y0), (x1,y1), (0,0,255), 2)
                annotated = cv2.putText(annotated, lbl, (x0,y0-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                # send nav command for center point
                cx, cy = (x0+x1)//2, (y0+y1)//2
                pixel2map_coord([cx, cy, rot_angle])
                annotated = draw_fire_icon(cx, cy, annotated)

    # Manual drawing icon remains
    if start_pt and end_pt:
        annotated = draw_fire_icon(start_pt[0], start_pt[1], annotated)
        cv2.line(annotated, start_pt, end_pt, (0,0,255), 3)

    # Timestamp overlay
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, ts, (10, HEIGHT-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    cv2.imshow(event_window, annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
nav_client.loop_stop()
det_client.loop_stop()
