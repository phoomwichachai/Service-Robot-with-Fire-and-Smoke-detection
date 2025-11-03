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
TOPIC_NAV    = "KukKukKai/SendPointToRobot"
TOPIC_DET    = "KukKukKai/DetectionStatus1"
MODEL_DET_PT = "/home/aiebu30/ai_module2/runs_2/detect/train_result_ubuntu_v11n_1/weights/best.pt"
CAM_ID       = 0
WIDTH        = 640
HEIGHT       = 480
THUMB_W      = 128
THUMB_H      = 72
COOLDOWN     = 1.0
FIRE_CLASSES = ['Red_Orange_Fire', 'White_Fire', 'Yellow_Fire']

map_points = np.array([
    [1.8908530473709106, -0.14944875240325928],
    [2.989811420440674, -0.052517637610435486],
    [5.420406341552734, -0.16074202954769135],
    [1.7219724655151367, -2.3795993328094482],
    [4.251852512359619, -0.3717983365058899],
    [5.465598106384277, -0.34325361251831055],
    [7.382927894592285, 0.06908863037824631]
])
image_points = np.array([
    [588, 513], [525, 346], [491, 166],
    [1201, 455], [559, 224],  [532, 151], [445, 72]
])
H, _ = cv2.findHomography(image_points, map_points)
if not os.path.exists(MODEL_DET_PT):
    print("❌ One or more models not found.")
    exit(1)
model_det = YOLO(MODEL_DET_PT)

nav_client = mqtt_client.Client()
def on_connect_nav(client, userdata, flags, rc):
    print("✅ NAV MQTT connected" if rc==0 else f"❌ NAV MQTT failed: {rc}")
nav_client.on_connect = on_connect_nav
nav_client.connect(BROKER, PORT)
nav_client.loop_start()

det_client = mqtt_client.Client()
def on_connect_det(client, userdata, flags, rc):
    print("✅ DET MQTT connected" if rc==0 else f"❌ DET MQTT failed: {rc}")
def on_publish_det(client, userdata, mid):
    print(f"→ DET Published message id {mid}")
det_client.on_connect = on_connect_det
det_client.on_publish = on_publish_det
det_client.connect(BROKER, PORT)
det_client.loop_start()

last_sent = time.time() - COOLDOWN


def publish_fire(frame, fire=True):
    thumb = cv2.resize(frame, (THUMB_W, THUMB_H))
    success, buf = cv2.imencode('.png', thumb)
    if not success:
        print("❌ Encoding thumbnail failed")
        return
    jpg_b64 = base64.b64encode(buf).decode('utf-8')
    payload = {
        "TimeStamp": time.time(),
        "fire": fire,
        "smoke": False,
        "picture": jpg_b64
    }
    det_client.publish(TOPIC_DET, json.dumps(payload, ensure_ascii=False), qos=1)


def calculate_ready_position(robot_x, robot_y, fire_x, fire_y, distance=1.5):
    dx, dy = fire_x - robot_x, fire_y - robot_y
    mag = math.hypot(dx, dy)
    if mag == 0:
        return robot_x, robot_y
    return fire_x - dx/mag*distance, fire_y - dy/mag*distance


robot_position = [-0.04392196238040924,-0.0031361314468085766]
THRESH_DIST = 1.5


def pixel2map_coord(px):
    u, v, rot = px
    pt = np.array([[[u, v]]], dtype='float32')
    mpt = cv2.perspectiveTransform(pt, H)[0][0]
    x_map, y_map = float(mpt[0]), float(mpt[1])
    dist = math.hypot(x_map - robot_position[0], y_map - robot_position[1])
    if dist <= THRESH_DIST:
        print(f"Nav ignored (dist={dist:.2f} <= {THRESH_DIST})")
        return
    rx, ry = calculate_ready_position(robot_position[0], robot_position[1], x_map, y_map)
    msg = {"TimeStamp": time.time(), "message": [rx, ry, rot]}
    nav_client.publish(TOPIC_NAV, json.dumps(msg, ensure_ascii=False))


def draw_fire_icon(x, y, frame):
    icon = cv2.imread('/home/aiebu30/ai_module2/Fire_icon.png', cv2.IMREAD_UNCHANGED)
    icon = cv2.resize(icon, (60,60))
    h, w = icon.shape[:2]
    x_off, y_off = x - w//2, y - 10 - h//2
    roi = frame[y_off:y_off+h, x_off:x_off+w]
    alpha = icon[:,:,3]/255.0
    for c in range(3): roi[:,:,c] = (1-alpha)*roi[:,:,c] + alpha*icon[:,:,c]
    return frame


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


cap = cv2.VideoCapture(CAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
if not cap.isOpened():
    print("❌ Cannot open camera.")
    exit(1)

cv2.namedWindow('Fire Detection')
cv2.setMouseCallback('Fire Detection', draw_direction)


while True:
    ret, frame = cap.read()
    if not ret:
        continue

    annotated = frame.copy()
    res_det = model_det(frame, conf=0.3, iou=0.3)
    boxes = res_det[0].boxes.cpu().numpy()
    names = model_det.names
    fire_found = False

    for b in boxes:
        lbl = names[int(b.cls[0])]
        if lbl in FIRE_CLASSES:
            x0,y0,x1,y1 = map(int, b.xyxy[0])
            annotated = cv2.rectangle(annotated, (x0,y0), (x1,y1), (0,0,255), 2)
            annotated = cv2.putText(annotated, lbl, (x0,y0-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cx, cy = (x0+x1)//2, (y0+y1)//2
            pixel2map_coord([cx, cy, rot_angle])
            annotated = draw_fire_icon(cx, cy, annotated)
            fire_found = True

    if time.time() - last_sent >= COOLDOWN:
        publish_fire(annotated, fire=fire_found)
        last_sent = time.time()

    if start_pt and end_pt:
        annotated = draw_fire_icon(start_pt[0], start_pt[1], annotated)
        cv2.line(annotated, start_pt, end_pt, (0,0,255), 3)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, ts, (10, HEIGHT-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.imshow('Fire Detection', annotated)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
nav_client.loop_stop()
det_client.loop_stop()
