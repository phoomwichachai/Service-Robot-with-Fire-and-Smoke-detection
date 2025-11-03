import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO
import math

model = YOLO("/home/aiebu30/ai_module2/yolo11n_3.pt")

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
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

bridge = CvBridge()
point = None
count_frame = 0
prev_frame = None
current_frame = False

# map:=s_room.yaml
# Points in the CCTV image (pixel coordinates)
map_points = np.array([
    [2.2402191162109375, 0.0844416469335556],
    [2.722810745239258, -0.1540692001581192],
    [6.412637233734131, -0.11552058160305023],
    [2.253086805343628, -0.558241069316864],
    [3.6781198978424072, 0.03848522901535034],
    [0.969924807548523, -0.6411973834037781],
    [5.631653785705566, -0.25592195987701416]
])
image_points = np.array([
    [544, 461], [560, 384], [502, 101],
    [646, 414], [483, 276],  [821, 697], [508, 143]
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

def calculate_ready_position(robot_x, robot_y, fire_x, fire_y, distance=1.5):
    # Calculate direction vector from robot to fire
    dx = fire_x - robot_x
    dy = fire_y - robot_y

    # Calculate the magnitude of the vector
    magnitude = math.sqrt(dx**2 + dy**2)
    
    if magnitude == 0:
        print("Fire and robot are at the same position. Cannot calculate a valid ready position.")
        return robot_x, robot_y  # Return robot's current position

    # Normalize the vector
    dx /= magnitude
    dy /= magnitude

    # Calculate new position by moving back by the specified distance
    ready_x = fire_x - dx * distance
    ready_y = fire_y - dy * distance

    return ready_x, ready_y

THRESHOLD_DISTANCE = 1.5 
robot_position = [-0.043803244829177856, -0.02814970351755619
]
def pixel2map_coord(px_point):
    global robot_position  # Make sure robot_position is accessible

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

    # Calculate distance between robot and detected fire icon
    if robot_position is not None:
        robot_x, robot_y = robot_position
        distance = math.sqrt((x_map - robot_x) ** 2 + (y_map - robot_y) ** 2)

        if distance <= THRESHOLD_DISTANCE:
            print(f"Fire detected but ignored due to proximity ({distance:.2f} m <= {THRESHOLD_DISTANCE} m).")
            return  # Exit the function without publishing message

        # Calculate the ready position (1.5m away from fire)
        ready_x, ready_y = calculate_ready_position(robot_x, robot_y, x_map, y_map, distance=0)
        print(f"Ready position calculated: ({ready_x}, {ready_y})")

        message = [float(ready_x), float(ready_y), float(rotation)]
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
        results = model(frame, conf=0.3, iou=0.5)  # return a list of Results objects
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

        if count_frame == 1:
            point = [int(x1 * 1.2), int(y0 * 0.8), 65]

    
             # Calculate the map point before sending
            pixel_point = np.array([[point[0], point[1]]], dtype='float32')
            pixel_point = np.array([pixel_point])
            map_point = cv2.perspectiveTransform(pixel_point, H)

            x_map = map_point[0][0][0]
            y_map = map_point[0][0][1]

            # Calculate distance between robot and detected fire icon
            if robot_position is not None:
                robot_x, robot_y = robot_position
                distance = math.sqrt((x_map - robot_x) ** 2 + (y_map - robot_y) ** 2)
        
                if distance > THRESHOLD_DISTANCE:
                    print(f"Sending point because distance is {distance:.2f} m, which is greater than {THRESHOLD_DISTANCE} m.")
                    pixel2map_coord(point)
                else:
                    print(f"Fire detected but ignored due to proximity ({distance:.2f} m <= {THRESHOLD_DISTANCE} m).")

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