import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO
import math

model = YOLO("best.pt")

def draw_fire_icon(x, y, res):
    icon_path = "/home/aiebu30/ai_module2/Fire_icon.png"
    icon = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
    icon_size = (60, 60)  # Width, Height
    icon = cv2.resize(icon, icon_size)
    icon_height, icon_width = icon.shape[:2]
    # Create a region of interest in the base image where the icon will be placed
    x = x - icon_width // 2
    y = y - 10 - icon_height // 2
    roi = res[y:y+icon_height, x:x+icon_width]

    # Split the icon into its color and alpha channels
    icon_rgb = icon[:, :, :3]
    alpha_channel = icon[:, :, 3] / 255.0

    # Blend the icon with the region of interest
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
time.sleep(5)  # Wait for connection setup

# Open the default camera
cap = cv2.VideoCapture(0)

# Set resolution to 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

bridge = CvBridge()
point = None
count_frame = 0
prev_frame = None
current_frame = False

# map:=s_room.yaml
# Points in the CCTV image (pixel coordinates)
map_points = np.array([
    [1.2714333534240723,-0.006838204804807901],
    [1.9550000429153442, 0.0478268638253212],
    [1.7597506046295166, -2.5399534702301025],
    [2.965877056121826, -2.737618923187256],
    [4.607001304626465, -2.7573909759521484],
    [0.5536264777183533, -1.571408987045288]
])

# Corresponding points in the map (map coordinates in meters)
image_points = np.array([
    [501, 712],
    [416, 568],
    [1181, 429],
    [1041, 275],
    [895, 158],
    [1190, 696]
])

# Calculate homography matrix
H, status = cv2.findHomography(image_points, map_points)
print(f"Homography matrix: {H}")
print(f"Status: {status}")

if not cap.isOpened():
    print('Could not open camera.')
    exit()

# Initialize variables
start_point = None
end_point = None
drawing = False

# Mouse callback function
def draw_direction(event, x, y, flags, param):
    global start_point, end_point, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        # Start drawing
        start_point = (x, y)
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # Update end point while dragging
            end_point = (x, y)
            img_copy = res.copy()
            cv2.line(img_copy, start_point, end_point, (0, 0, 255), 3)
            cv2.imshow('result', img_copy)

    elif event == cv2.EVENT_LBUTTONUP:
        # Finish drawing
        end_point = (x, y)
        drawing = False

        # Calculate angle in degrees (0-360)
        if start_point and end_point:
            delta_x = end_point[0] - start_point[0]
            delta_y = end_point[1] - start_point[1]
            angle_rad = math.atan2(delta_y, delta_x)
            angle_deg = math.degrees(angle_rad)
            angle_deg = (angle_deg + 300) % 360  # Ensure angle is in range [0, 360)

            px_point = [start_point[0], start_point[1], angle_deg]
            pixel2map_coord(px_point)
            print(f'{px_point}')

def pixel2map_coord(px_point):
    # Pixel coordinates of the detected object in the CCTV image (e.g., a fire)
    u = px_point[0]
    v = px_point[1]
    rotation = px_point[2]

    pixel_point = np.array([[u, v]], dtype='float32')
    pixel_point = np.array([pixel_point])

    # Transform pixel coordinates to map coordinates
    map_point = cv2.perspectiveTransform(pixel_point, H)

    # Extract the map coordinates (x, y)
    x_map = map_point[0][0][0]
    y_map = map_point[0][0][1]

    print(f"Map coordinates: {x_map}, {y_map}, {rotation}")

    message = [float(x_map), float(y_map), float(rotation)]
    times = time.time()
    x = {"TimeStamp": times, "message": message}
    y = json.dumps(x, ensure_ascii=False)
    result = client.publish(topic, y)
    status = result[0]

    if status == 0:
        print(f"Message sent successfully")
    else:
        print(f"Failed to send message")

while True:
    ret, frame = cap.read()
    if ret:
        # Apply fire detection (currently just copying the frame)
        res = frame.copy()

        if start_point and end_point:
            res = draw_fire_icon(start_point[0], start_point[1], res)
            cv2.line(res, start_point, end_point, (0, 0, 255), 3)


        # Apply fire detection
        results = model(frame, conf=0.8, iou=0.8)  # return a list of Results objects
        boxes = results[0].boxes
        objs = boxes.cpu().numpy()  # Convert bounding box to numpy
        obj_list = model.names
        # print(obj_list)

        if objs.shape[0] != 0:  # Check number of detected objs > 0
            current_frame = True
            for obj in objs:
                detected_obj = obj_list[int(obj.cls[0])]
                x0, y0, x1, y1 = obj.xyxy[0].astype(int)
                res = cv2.rectangle(res, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
                res = cv2.putText(res, f"{detected_obj}_{count_frame}", (int(x0), int(y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            current_frame = False

        if prev_frame == True and current_frame == True:
            count_frame += 1
        else:
            count_frame = 0

        if count_frame == 20:
            point = [int(x1 * 1.2), int(y0 * 0.8), 65]
            pixel2map_coord(point)
            count_frame = 0

        prev_frame = current_frame

        # Show the frame (optional, for debugging)
        cv2.imshow("result", res)
        # cv2.setMouseCallback("result", click)
        cv2.setMouseCallback('result', draw_direction)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    else:
        print('Could not read frame from camera.')

# Release resources
cap.release()
cv2.destroyAllWindows()  # Close OpenCV windows