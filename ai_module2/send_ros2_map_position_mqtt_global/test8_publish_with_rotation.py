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
BROKER          = "broker.emqx.io"
PORT            = 1883
TOPIC_NAV       = "KukKukKai/SendPointToRobot"
TOPIC_DET       = "KukKukKai/DetectionStatus1"
TOPIC_ROBOT_POS = "KukKukKai/RobotPosition"

MODEL_DET_PT    = "/home/aiebu30/ai_module2/yolo11n_3.pt"
CAM_ID          = 0
WIDTH, HEIGHT   = 640, 480
THUMB_W, THUMB_H = 128, 72
INTERVAL        = 1.0     # seconds for filtering
COOLDOWN        = 5.0     # seconds between publishes
MIN_PERCENT     = 10.0     # percent threshold to consider fire active
THRESH_DIST     = 1.5     # meters to ignore nav if too close to robot
ARRIVAL_THRESH  = 0.2     # meters to consider arrived
FIRE_CLASSES    = ['Red_Orange_Fire', 'White_Fire', 'Yellow_Fire']

# ── Homography setup (image → map) ─────────────────────────────────────────────
# map_points = np.array([
#     [2.2402191162109375, 0.0844416469335556],
#     [2.722810745239258, -0.1540692001581192],
#     [6.412637233734131, -0.11552058160305023],
#     [2.253086805343628, -0.558241069316864],
#     [3.6781198978424072, 0.03848522901535034],
#     [0.969924807548523, -0.6411973834037781],
#     [5.631653785705566, -0.25592195987701416]
# ])
# image_points = np.array([
#     [544, 461], [560, 384], [502, 101],
#     [646, 414], [483, 276], [821, 697], [508, 143]
# ])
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

# ── Load model ─────────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_DET_PT):
    print("❌ Model file not found.")
    exit(1)
model_det = YOLO(MODEL_DET_PT)

# ── MQTT setup ─────────────────────────────────────────────────────────────────
home_position   = [0.09181034564971924, -0.005736675579100847]
robot_position  = home_position.copy()
processing      = False
current_target  = None
returning_home  = False

def on_robot_pose(client, userdata, msg):
    global processing, current_target, robot_position, returning_home
    try:
        data = json.loads(msg.payload.decode('utf-8'))
        robot_position[0] = data.get('x', robot_position[0])
        robot_position[1] = data.get('y', robot_position[1])
        # Check arrival to target
        if processing and current_target:
            tx, ty, _ = current_target
            if math.hypot(tx - robot_position[0], ty - robot_position[1]) <= ARRIVAL_THRESH:
                print("✅ Arrived at target, ready for next")
                processing = False
                current_target = None
        # Check arrival to home
        if returning_home:
            if math.hypot(robot_position[0] - home_position[0], robot_position[1] - home_position[1]) <= ARRIVAL_THRESH:
                print("✅ Arrived at home")
                returning_home = False
    except Exception as e:
        print(f"❌ Error parsing robot pose: {e}")

# NAV client
nav_client = mqtt_client.Client()
nav_client.on_connect = lambda c,u,f,rc: print("✅ NAV MQTT connected" if rc==0 else f"❌ NAV MQTT failed: {rc}")
nav_client.connect(BROKER, PORT)
nav_client.subscribe(TOPIC_ROBOT_POS)
nav_client.message_callback_add(TOPIC_ROBOT_POS, on_robot_pose)
nav_client.loop_start()

# DET client
det_client = mqtt_client.Client()
det_client.on_connect  = lambda c,u,f,rc: print("✅ DET MQTT connected" if rc==0 else f"❌ DET MQTT failed: {rc}")
det_client.on_publish  = lambda c,u,mid: print(f"→ DET Published message id {mid}")
det_client.connect(BROKER, PORT)
det_client.loop_start()

# ── Helper functions ───────────────────────────────────────────────────────────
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
    det_client.publish(TOPIC_DET, json.dumps(payload, ensure_ascii=False), qos=1)

def pixel2map_coord(px):
    global current_target, processing
    u, v, rot = px
    pt = np.array([[[u, v]]], dtype='float32')
    mpt = cv2.perspectiveTransform(pt, H)[0][0]
    x_map, y_map = float(mpt[0]), float(mpt[1])
    dist = math.hypot(x_map - robot_position[0], y_map - robot_position[1])
    if dist <= THRESH_DIST:
        print(f"Nav ignored (dist={dist:.2f} <= {THRESH_DIST})")
        return False
    dx, dy = x_map - robot_position[0], y_map - robot_position[1]
    mag = math.hypot(dx, dy)
    rx = x_map - dx/mag * THRESH_DIST
    ry = y_map - dy/mag * THRESH_DIST
    msg = {"TimeStamp": time.time(), "message": [rx, ry, rot]}
    res = nav_client.publish(TOPIC_NAV, json.dumps(msg, ensure_ascii=False))
    if res[0] == 0:
        print(f"[NAV MQTT] Sent nav to ({rx:.2f}, {ry:.2f}), rot={rot:.1f}")
        return True
    print("❌ NAV send failed")
    return False

def draw_fire_icon(x, y, frame):
    icon = cv2.imread('/home/aiebu30/ai_module2/Fire_icon.png', cv2.IMREAD_UNCHANGED)
    icon = cv2.resize(icon, (60,60))
    h, w = icon.shape[:2]
    x_off, y_off = x - w//2, y - 10 - h//2
    roi = frame[y_off:y_off+h, x_off:x_off+w]
    alpha = icon[:,:,3]/255.0
    for c in range(3):
        roi[:,:,c] = (1-alpha)*roi[:,:,c] + alpha*icon[:,:,c]
    return frame

def draw_direction(event, x, y, flags, param):
    global start_pt, end_pt, rot_angle
    if event == cv2.EVENT_LBUTTONDOWN:
        start_pt = (x,y)
    elif event == cv2.EVENT_LBUTTONUP and start_pt:
        end_pt = (x,y)
        dx, dy = end_pt[0]-start_pt[0], end_pt[1]-start_pt[1]
        rot_angle = (math.degrees(math.atan2(dy,dx)) + 300) % 360
        detection_queue.append([start_pt[0], start_pt[1], rot_angle])

# ── Main loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
if not cap.isOpened():
    print("❌ Cannot open camera.")
    exit(1)

cv2.namedWindow('Fire Detection')
cv2.setMouseCallback('Fire Detection', draw_direction)

detection_queue = []
start_pt = end_pt = None
rot_angle = 0
last_sent = time.time()
detected = total = 0
start_t = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.1)
        continue

    # copy for annotations
    annotated = frame.copy()

    # ── Run detection & draw all boxes ────────────────────────────────
    res_det = model_det(frame, conf=0.2, iou=0.2)
    names = model_det.names

    for box in res_det[0].boxes:
        x0, y0, x1, y1 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        label  = names[cls_id]
        conf   = float(box.conf[0])
        color  = (0,0,255) if label in FIRE_CLASSES else (255,0,0)
        cv2.rectangle(annotated, (x0,y0), (x1,y1), color, 2)
        cv2.putText(annotated,
                    f"{label}:{conf:.2f}",
                    (x0, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1)

    # ── Filtering logic ────────────────────────────────────────────────
    boxes = res_det[0].boxes.cpu().numpy()
    found = any(names[int(b.cls[0])] in FIRE_CLASSES for b in boxes)
    total += 1
    if found:
        detected += 1

    now = time.time()
    show_boxes = False
    if now - start_t >= INTERVAL:
        pct = (detected/total*100) if total else 0
        print(f"[Filter] {pct:.2f}% frames had fire in {INTERVAL}s")
        if pct >= MIN_PERCENT and now - last_sent > COOLDOWN:
            show_boxes = True
            last_sent = now
        detected = total = 0
        start_t = now

    # enqueue detections for navigation
    if show_boxes:
        for b in boxes:
            lbl = names[int(b.cls[0])]
            if lbl in FIRE_CLASSES:
                x0, y0, x1, y1 = map(int, b.xyxy[0])
                cx, cy = (x0+x1)//2, (y0+y1)//2
                detection_queue.append([cx, cy, rot_angle])

    # process queue
    if not processing and detection_queue:
        current_target = detection_queue.pop(0)
        if pixel2map_coord(current_target):
            publish_fire(annotated)
            processing = True

    # return home logic
    if not processing and not detection_queue and not returning_home:
        dist_home = math.hypot(robot_position[0] - home_position[0],
                               robot_position[1] - home_position[1])
        if dist_home > ARRIVAL_THRESH:
            home_msg = {
                "TimeStamp": time.time(),
                "message": [home_position[0], home_position[1], 0.0]
            }
            nav_client.publish(TOPIC_NAV, json.dumps(home_msg, ensure_ascii=False))
            print(f"[NAV MQTT] Returning home → ({home_position[0]:.2f}, {home_position[1]:.2f})")
            returning_home = True

    # draw only the fire-icon on current target
    if current_target:
        cx, cy, _ = current_target
        annotated = draw_fire_icon(cx, cy, annotated)

    # draw manual direction line/icon
    if start_pt and end_pt:
        annotated = draw_fire_icon(start_pt[0], start_pt[1], annotated)
        cv2.line(annotated, start_pt, end_pt, (0,0,255), 3)

    # timestamp
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, ts, (10, HEIGHT-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    cv2.imshow('Fire Detection', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
nav_client.loop_stop()
det_client.loop_stop()
