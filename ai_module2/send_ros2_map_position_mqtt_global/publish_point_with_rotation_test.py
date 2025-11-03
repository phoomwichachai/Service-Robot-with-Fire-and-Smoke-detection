import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO
import math

# Load YOLO fire detection model
model = YOLO("best.pt")

# MQTT broker configuration
broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/SendPointToRobot"
confirmation_topic = "KukKukKai/RobotStatus"

# Global flags
waiting_for_robot = False  # Flag to prevent multiple fire detections

# Connect to MQTT
def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("✅ Connected to MQTT Broker!")
        else:
            print(f"⚠️ Failed to connect, return code {rc}")

    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(broker, port)
    return client

client = connect_mqtt()
client.loop_start()
time.sleep(5)  # Allow time for connection

# Open camera
cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

bridge = CvBridge()
prev_frame = False
current_frame = False
count_frame = 0

# Define transformation points (CCTV pixels <-> Map coordinates)
map_points = np.array([
    [-10.618, -2.663], 
    [-9.985, 0.215], 
    [-3.980, 1.581], 
    [-1.098, -0.637]
])
image_points = np.array([
    [494, 109], 
    [721, 137], 
    [950, 292], 
    [311, 466]
])

# Calculate homography matrix
H, status = cv2.findHomography(image_points, map_points)
print(f"Homography matrix: {H}")

if not cap.isOpened():
    print(' Could not open camera.')
    exit()

# Handle mouse events for direction input
def draw_direction(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        px_point = [x, y, 0]  # Default rotation
        pixel2map_coord(px_point)

# Convert pixel coordinates to map coordinates and send to robot
def pixel2map_coord(px_point):
    global waiting_for_robot

    if waiting_for_robot:
        print("Waiting for the robot to complete its task...")
        return

    # Convert pixel coordinates to map coordinates
    u, v, rotation = px_point
    pixel_point = np.array([[u, v]], dtype='float32')
    pixel_point = np.array([pixel_point])
    map_point = cv2.perspectiveTransform(pixel_point, H)
    x_map, y_map = map_point[0][0][0], map_point[0][0][1]

    print(f"Sending Map Coordinates: {x_map}, {y_map}, {rotation}")

    # Prepare and send MQTT message
    message = {"TimeStamp": time.time(), "message": [x_map, y_map, rotation]}
    result = client.publish(topic, json.dumps(message, ensure_ascii=False))
    
    if result[0] == 0:
        print("Fire detected! Sent coordinates.")
        waiting_for_robot = True  # Block new detections
    else:
        print("⚠️ Failed to send message")

# Listen for robot confirmation
def on_message(client, userdata, msg):
    global waiting_for_robot
    try:
        message = json.loads(msg.payload.decode())
        if message.get("status") == "completed":
            print("Robot completed task. Resuming fire detection...")
            waiting_for_robot = False  # Allow new detections
    except json.JSONDecodeError:
        print("⚠️ Received an invalid message")

# Subscribe to robot confirmation topic
client.subscribe(confirmation_topic)
client.on_message = on_message

# Main detection loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    res = frame.copy()

    # Apply YOLO fire detection
    results = model(frame, conf=0.8, iou=0.8)
    boxes = results[0].boxes
    objs = boxes.cpu().numpy()
    obj_list = model.names

    if objs.shape[0] != 0 and not waiting_for_robot:  # Fire detected & robot is available
        current_frame = True
        for obj in objs:
            detected_obj = obj_list[int(obj.cls[0])]
            x0, y0, x1, y1 = obj.xyxy[0].astype(int)
            res = cv2.rectangle(res, (x0, y0), (x1, y1), (0, 0, 255), 2)
            res = cv2.putText(res, f"{detected_obj}_{count_frame}", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    else:
        current_frame = False

    # Increase count if fire detected continuously
    count_frame = count_frame + 1 if prev_frame and current_frame else 0

    # Send fire location to robot after 20 frames
    if count_frame == 20 and not waiting_for_robot:
        fire_point = [int(x1 * 1.2), int(y0 * 0.8), 65]  # Approximate fire location
        pixel2map_coord(fire_point)
        count_frame = 0  # Reset counter

    prev_frame = current_frame

    # Display frame
    cv2.imshow("result", res)
    cv2.setMouseCallback("result", draw_direction)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break  # Exit loop on 'q' press

# Cleanup
cap.release()
cv2.destroyAllWindows()
