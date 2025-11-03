# from std_srvs.srv import SetBool
from detection_interfaces.srv import FireSmoke

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

# MQTT
import base64
from paho.mqtt import client as mqtt_client
import json
import time

model = YOLO("fire_smoke_model_yolo11n.pt")

# MQTT broker configuration
broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/DetectionStatus"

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


class FireSmokeDetectionNode(Node):

    def __init__(self):
        super().__init__('fire_smoke_detection')
        self.srv = self.create_service(FireSmoke, 'enable_detection', self.enable_detection_callback)
        
        self.bridge = CvBridge()
        self.detected_publisher_ = self.create_publisher(Image, 'detection/image_result', 10)


    def enable_detection_callback(self, request, response):
        # response.sum = request.a + request.b
        # self.get_logger().info('Incoming request\na: %d b: %d' % (request.a, request.b))
        if request.enable_detection == True:
            #open camera
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.get_logger().info('Detection enabled')
            response.success = False

            prev_frame = None
            current_frame = False

            start_time = time.time()
            count_frame = 0
            while time.time() - start_time < 60:

                response.fire = False
                response.smoke = False

                _, frame = self.cap.read()
                res = frame.copy()

                results = model(frame, conf=0.1, iou=0.1)

                boxes = results[0].boxes
                objs = boxes.cpu().numpy() #Convert bounding box to numpy

                obj_list = model.names

                if objs.shape[0] != 0: # Check number of detected objs > 0
                    for obj in objs:
                        detected_obj = obj_list[int(obj.cls[0])]
                        x0, y0, x1, y1 = obj.xyxy[0].astype(int)
                        res = cv2.rectangle(res, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255),  3)
                        res = cv2.putText(res, f"{detected_obj}_{count_frame+1}", (int((x0+x1)/2), int((y0+y1)/2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
                        # cv2.imshow("result", res)
                        if detected_obj == 'Fire':
                            response.fire = True
                        elif detected_obj == 'Smoke':
                            response.smoke = True

                    current_frame = True
                else:
                    current_frame = False
                
                if prev_frame == True and current_frame == True:
                    count_frame += 1
                else:
                    count_frame = 0
                
                if count_frame == 3:
                    response.success = True

                    if client.is_connected():
                        times = time.time()
                        image_mq = cv2.resize(res, (128, 72), interpolation=cv2.INTER_LINEAR)
                        _, buffer = cv2.imencode('.png', image_mq)
                        jpg_as_text = base64.b64encode(buffer)
                        base64_string = jpg_as_text.decode('utf-8')
                        x = {"TimeStamp": times, "fire": response.fire, "smoke": response.smoke, "picture":base64_string}
                        y = json.dumps(x, ensure_ascii=False)
                        result = client.publish(topic, y)
                        status = result[0]
                        if status == 0:
                            print(f"Sent `{y}` to topic `{topic}`")
                        else:
                            print(f"Failed to send message to topic {topic}")
                    else:
                        print("MQTT is not connect")

                prev_frame = current_frame

                msg = self.bridge.cv2_to_imgmsg(res, encoding='bgr8')
                self.detected_publisher_.publish(msg)

                if response.success == True:
                    self.get_logger().info('Detection success')
                    break
        
            if response.success == False:
                times = time.time()
                image_mq = cv2.resize(res, (128, 72), interpolation=cv2.INTER_LINEAR)
                _, buffer = cv2.imencode('.png', image_mq)
                jpg_as_text = base64.b64encode(buffer)
                base64_string = jpg_as_text.decode('utf-8')
                x = {"TimeStamp": times, "fire": response.fire, "smoke": response.smoke, "picture":base64_string}
                y = json.dumps(x, ensure_ascii=False)
                result = client.publish(topic, y)
                status = result[0]
                if status == 0:
                    print(f"Sent `{y}` to topic `{topic}`")
                else:
                    print(f"Failed to send message to topic {topic}")
        
        self.cap.release()
        return response


def main():
    rclpy.init()

    detection_node = FireSmokeDetectionNode()

    rclpy.spin(detection_node)

    rclpy.shutdown()


if __name__ == '__main__':
    main()