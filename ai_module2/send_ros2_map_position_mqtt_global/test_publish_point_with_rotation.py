import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO
import math

model = YOLO("best.pt")

# Threshold distance (in meters)
THRESHOLD_DISTANCE = 1.5
robot_position = [-0.19187089800834656,-0.08612944930791855]  # Update this with your actual robot position

def draw_fire_icon(x, y, res):
    icon_path = "/home/aiebu30/ai_module2/Fire_icon.png"
    icon = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
    icon_size = (60, 60)
    icon = cv2.resize(icon, icon_size)
    icon_height, icon_width = icon.shape[:2]
    x = x - icon_width // 2
    y = y - 10 - icon_height // 2
    roi = res[y:y+icon_height, x:x+icon_width]

    icon_rgb = icon[:, :, :3]
    alpha_channel = icon[:, :, 3] / 255.0

    for c in range(3):
        roi[:, :, c] = (1.0 - alpha_channel) * roi[:, :, c] + alpha_channel * icon_rgb[:, :, c]

    return res

# MQTT broker configuration
broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/SendPointToRobot"

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT Broker!")
        else:
            print(f"Failed to connect, return code {rc}")

    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(broker, port)
    return client

client = connect_mqtt()
client.loop_start()
time.sleep(5)

# Open the default camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

map_points = np.array([
    [1.271, -0.0068],
    [1.955, 0.0478],
    [1.759, -2.539],
    [2.965, -2.737],
    [4.607, -2.757],
    [0.553, -1.571]
])

image_points = np.array([
    [501, 712],
    [416, 568],
    [1181, 429],
    [1041, 275],
    [895, 158],
    [1190, 696]
])

H, status = cv2.findHomography(image_points, map_points)
print(f"Homography matrix: {H}")
print(f"Status: {status}")

if not cap.isOpened():
    print('Could not open camera.')
    exit()

# Initialize variables for drawing
start_point = None
end_point = None
drawing = False

def pixel2map_coord(px_point):
    # global robot_position
    u = px_point[0]
    v = px_point[1]
    rotation = px_point[2]

    pixel_point = np.array([[u, v]], dtype='float32')
    pixel_point = np.array([pixel_point])

    u, v, rotation = px_point
    pixel_point = np.array([[[u, v]]], dtype='float32')
    map_point = cv2.perspectiveTransform(pixel_point, H)
    x_map, y_map = map_point[0][0][0], map_point[0][0][1]

    # Calculate distance between robot and detected fire
    distance = math.sqrt((x_map - robot_position[0])**2 + (y_map - robot_position[1])**2)
    print(f"Map coordinates: {x_map}, {y_map}, {rotation}, Distance: {distance}")

    # Send message only if the fire is further than 1.5 meters
    if distance > THRESHOLD_DISTANCE:
        message = [float(x_map), float(y_map), float(rotation)]
        times = time.time()
        x = {"TimeStamp": times, "message": message}
        y = json.dumps(x, ensure_ascii=False)
        result = client.publish(topic, y)
        status = result[0]

        if status == 0:
            print(f"Message sent successfully.")
        else:
            print(f"Failed to send message.")
    else:
        print(f"Fire is within {THRESHOLD_DISTANCE} meters. No action required.")

# Mouse callback function for drawing direction
def draw_direction(event, x, y, flags, param):
    global start_point, end_point, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        start_point = (x, y)
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_point = (x, y)
        img_copy = res.copy()
        cv2.line(img_copy, start_point, end_point, (0, 0, 255), 3)
        cv2.imshow('result', img_copy)

    elif event == cv2.EVENT_LBUTTONUP:
        end_point = (x, y)
        drawing = False

        if start_point and end_point:
            delta_x = end_point[0] - start_point[0]
            delta_y = end_point[1] - start_point[1]
            angle_rad = math.atan2(delta_y, delta_x)
            angle_deg = math.degrees(angle_rad)
            angle_deg = (angle_deg + 360) % 360
            
            px_point = [start_point[0], start_point[1], angle_deg]
            pixel2map_coord(px_point)
            print(f'Start: {start_point}, End: {end_point}, Angle: {angle_deg}')

while True:
    ret, frame = cap.read()
    if not ret:
        print('Could not read frame from camera.')
        break

    res = frame.copy()
    results = model(frame, conf=0.8, iou=0.8)
    boxes = results[0].boxes
    objs = boxes.cpu().numpy()
    obj_list = model.names

    if objs.shape[0] != 0:
        for obj in objs:
            x0, y0, x1, y1 = obj.xyxy[0].astype(int)
            res = cv2.rectangle(res, (x0, y0), (x1, y1), (0, 0, 255), 2)
            detected_obj = obj_list[int(obj.cls[0])]
            cv2.putText(res, f"{detected_obj}", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            point = [int((x0 + x1) / 2), int((y0 + y1) / 2), 65]
            pixel2map_coord(point)

    cv2.imshow("result", res)
    cv2.setMouseCallback('result', draw_direction)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
