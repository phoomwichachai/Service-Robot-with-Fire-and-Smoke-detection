import cv2
import numpy as np
from cv_bridge import CvBridge
from paho.mqtt import client as mqtt_client
import json
import time
from ultralytics import YOLO

model = YOLO("best.pt")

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
cap = cv2.VideoCapture(2)

# Set resolution to 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

bridge = CvBridge()
point = None
count_frame = 0
prev_frame = None
current_frame = False

################## bigroom cctv ##################
# # Points in the CCTV image (pixel coordinates)
# map_points = np.array([
#     [-4.664813041687012, 7.6311774253845215],
#     [-7.08867883682251, 2.145643472671509],
#     [-9.18642520904541, -3.64131760597229],
#     [-11.204607963562012, -9.1669340133667],
#     [-13.885777473449707, -17.567947387695312],
#     [-18.838499069213867, -35.378684997558594],
#     [-7.879080295562744, -24.192821502685547],
#     [-5.115862846374512, -12.787788391113281],
#     [-6.047232627868652, -4.624055862426758],
#     [-3.366373062133789, -5.48848295211792]


# ])

# # Corresponding points in the map (map coordinates in meters)
# image_points = np.array([
#     [1005, 135],
#     [973, 142],
#     [959, 152],
#     [911, 163],
#     [813, 197],
#     [216, 449],
#     [1019, 281],
#     [1052, 195],
#     [995, 157],
#     [1058, 171]
# ])
################## bigroom cctv ##################

# # Points in the CCTV image (pixel coordinates)
# map_points = np.array([
#     [-6.168300628662109, 1.9101122617721558],
#     [-3.963923692703247, 10.273987770080566],
#     [5.512420177459717, 13.093050956726074],
#     [-0.6821502447128296, 0.2672637403011322],
#     [-1.7743562459945679, -4.503872871398926]
# ])

# # Corresponding points in the map (map coordinates in meters)
# image_points = np.array([
#     [346, 254],
#     [684, 234],
#     [1125, 291],
#     [963, 350],
#     [724, 542]
# ])

# Points in the CCTV image (pixel coordinates)
map_points = np.array([
    [-3.7081658840179443, 7.255605697631836],
    [1.1726469993591309, 5.271510601043701],
    [3.661799192428589, 10.663972854614258],
    [0.18552181124687195, 12.550764083862305],
    [6.188347816467285, 13.833731651306152],
    [-0.23257413506507874, 13.408686637878418]



])

# Corresponding points in the map (map coordinates in meters)
image_points = np.array([
    [1188, 474],
    [992, 258],
    [794, 242],
    [636, 390],
    [334, 226],
    [289, 355]

])

def draw_fire_icon(x, y, res):
    icon = cv2.imread('/home/suphawit/ai_module/fire_icon.png', cv2.IMREAD_UNCHANGED)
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

# Calculate homography matrix
H, status = cv2.findHomography(image_points, map_points)
print(f"Homography matrix: {H}")
print(f"Status: {status}")

if not cap.isOpened():
    print('Could not open camera.')
    exit()

def click(event, x, y, flags, param):
    global point
    if event == cv2.EVENT_LBUTTONDBLCLK:
        point = [x, y]
        print(point)
        pixel2map_coord(point)

def pixel2map_coord(px_point):
    # Pixel coordinates of the detected object in the CCTV image (e.g., a fire)
    u = px_point[0]
    v = px_point[1]

    pixel_point = np.array([[u, v]], dtype='float32')
    pixel_point = np.array([pixel_point])

    # Transform pixel coordinates to map coordinates
    map_point = cv2.perspectiveTransform(pixel_point, H)

    # Extract the map coordinates (x, y)
    x_map = map_point[0][0][0]
    y_map = map_point[0][0][1]

    print(f"Map coordinates: {x_map}, {y_map}")

    message = [float(x_map), float(y_map)]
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

        if point is not None:
            res = draw_fire_icon(point[0], point[1], res)

        # Apply fire detection
        results = model(frame, conf=0.35, iou=0.35)  # return a list of Results objects
        boxes = results[0].boxes
        objs = boxes.cpu().numpy()  # Convert bounding box to numpy
        obj_list = model.names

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
            save_distance = 1.2  # +20%
            point = [int((x0 + x1) / 2), int(y1 * save_distance)]
            pixel2map_coord(point)
            count_frame = 0

        prev_frame = current_frame

        # Show the frame (optional, for debugging)
        cv2.imshow("result", res)
        cv2.setMouseCallback("result", click)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    else:
        print('Could not read frame from camera.')

# Release resources
cap.release()
cv2.destroyAllWindows()  # Close OpenCV windows