import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO
import math

# Load YOLO model
model = YOLO("best.pt")

# MQTT setup
broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/SendPointToRobot"

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        print("Connected to MQTT Broker!" if rc == 0 else f"Failed to connect, return code {rc}")
    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(broker, port)
    return client

client = connect_mqtt()
client.loop_start()
time.sleep(2)

# Homography calibration
map_points = np.array([
    [1.2714, -0.0068],
    [1.9550, 0.0478],
    [1.7597, -2.5399],
    [2.9659, -2.7376],
    [4.6070, -2.7573],
    [0.5536, -1.5714]
])
image_points = np.array([
    [501, 712],
    [416, 568],
    [1181, 429],
    [1041, 275],
    [895, 158],
    [1190, 696]
])
h_matrix, _ = cv2.findHomography(image_points, map_points)

# Robot state
robot_position = [-0.19187089800834656, -0.08612944930791855]
THRESHOLD_DISTANCE = 1.5
REQUIRED_CONSECUTIVE_FRAMES = 2

# Utilities
bridge = CvBridge()

def calculate_ready_position(robot_x, robot_y, fire_x, fire_y, distance=1.5):
    dx, dy = fire_x - robot_x, fire_y - robot_y
    mag = math.hypot(dx, dy)
    if mag == 0:
        return robot_x, robot_y
    dx /= mag; dy /= mag
    return fire_x - dx * distance, fire_y - dy * distance


def pixel2map_coord(px_point):
    u, v, rotation = px_point
    pixel_pt = np.array([[[u, v]]], dtype='float32')
    map_pt = cv2.perspectiveTransform(pixel_pt, h_matrix)
    x_map, y_map = map_pt[0][0]

    robot_x, robot_y = robot_position
    dist = math.hypot(x_map - robot_x, y_map - robot_y)
    if dist <= THRESHOLD_DISTANCE:
        print(f"Ignored: proximity {dist:.2f}m <= {THRESHOLD_DISTANCE}m")
        return

    ready_x, ready_y = calculate_ready_position(robot_x, robot_y, x_map, y_map)
    payload = json.dumps({"TimeStamp": time.time(), "message": [ready_x, ready_y, rotation]}, ensure_ascii=False)
    status = client.publish(topic, payload)[0]
    print("Message sent successfully" if status == 0 else "Failed to send message")


def draw_fire_icon(x, y, img):
    icon = cv2.imread("/home/aiebu30/ai_module2/Fire_icon.png", cv2.IMREAD_UNCHANGED)
    icon = cv2.resize(icon, (60, 60))
    x -= 30; y -= 40
    alpha = icon[:, :, 3] / 255.0
    for c in range(3):
        img[y:y+60, x:x+60, c] = (1 - alpha) * img[y:y+60, x:x+60, c] + alpha * icon[:, :, c]
    return img

# Open camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Mouse callback setup
display_image = None

def draw_direction(event, x, y, flags, param):
    global display_image
    if display_image is None:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        param['start'] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and 'start' in param:
        sx, sy = param.pop('start')
        dx, dy = x - sx, y - sy
        angle = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        pixel2map_coord([sx, sy, angle])

cv2.namedWindow("result")
mouse_param = {}
cv2.setMouseCallback("result", draw_direction, mouse_param)

prev_detected = False
count_frame = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print('Could not read frame')
        break

    res = frame.copy()

    # Detect with YOLO
    results = model(frame, conf=0.6, iou=0.6)
    boxes = results[0].boxes
    xyxy = boxes.xyxy.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)

    current_detected = False
    for (x0, y0, x1, y1), cls_id in zip(xyxy, cls_ids):
        if model.names[cls_id] != 'Fire':
            continue
        # Draw bounding box
        res = cv2.rectangle(res, (int(x0), int(y0)), (int(x1), int(y1)), (0,0,255), 2)
        res = cv2.putText(res, 'Fire', (int(x0), int(y0)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        current_detected = True
        break

    # Count consecutive detections
    if prev_detected and current_detected:
        count_frame += 1
    else:
        count_frame = 1 if current_detected else 0

    if count_frame >= REQUIRED_CONSECUTIVE_FRAMES:
        mid_x = int((0 + 0) / 2)  # Use last bbox values
        mid_y = int((0 + 0) / 2)
        pixel2map_coord([mid_x, mid_y, 65])
        count_frame = 0

    prev_detected = current_detected

    # Show frame and handle mouse events
    display_image = res.copy()
    cv2.imshow('result', res)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
