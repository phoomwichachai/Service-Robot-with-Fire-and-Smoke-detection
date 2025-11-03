#!/usr/bin/env python3
import os
import cv2
import time
import base64
import json
import math

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from detection_interfaces.srv import FireSmoke
from paho.mqtt import client as mqtt_client
from ultralytics import YOLO

# MQTT broker configuration
BROKER = "broker.emqx.io"
PORT = 1883
TOPIC = "KukKukKai/DetectionStatus"

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("✅ Connected to MQTT Broker!")
        else:
            print(f"❌ Failed to connect to MQTT Broker (code {rc})")
    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(BROKER, PORT)
    client.loop_start()
    return client

class FireSmokeDetectionNode(Node):
    def __init__(self):
        super().__init__('fire_smoke_detection')

        self.bridge = CvBridge()
        self.detected_publisher_ = self.create_publisher(Image, 'detection/image_result', 10)
        self.srv = self.create_service(FireSmoke, 'enable_detection', self.enable_detection_callback)

        self.model_path = "fire_smoke_model_yolo11n.pt"
        if not os.path.exists(self.model_path):
            self.get_logger().error(f"❌ Model not found at: {self.model_path}")
            rclpy.shutdown()

        self.model = YOLO(self.model_path)
        self.mqtt_client = connect_mqtt()

    def enable_detection_callback(self, request, response):
        response.success = False
        response.fire = False
        response.smoke = False

        # Use V4L2 backend for better compatibility with Jetson
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not cap.isOpened():
            self.get_logger().error("❌ Could not open camera")
            return response

        self.get_logger().info("📷 Camera opened, starting detection...")

        start_time = time.time()
        prev_detected = False
        count_frame = 0
        res = None

        while time.time() - start_time < 60:
            ret, frame = cap.read()
            if not ret or frame is None:
                self.get_logger().warn("⚠️ Failed to grab frame, skipping...")
                rclpy.spin_once(self, timeout_sec=0.1)
                continue

            res = frame.copy()
            results = self.model(frame, conf=0.1, iou=0.1)
            boxes = results[0].boxes.cpu().numpy()
            names = self.model.names
            detected = False

            for box in boxes:
                cls_id = int(box.cls[0])
                label = names[cls_id]
                x0, y0, x1, y1 = box.xyxy[0].astype(int)
                color = (0, 0, 255) if label.lower().startswith('fire') else (255, 0, 0)
                cv2.rectangle(res, (x0, y0), (x1, y1), color, 2)
                cv2.putText(res, label, (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if label.lower() == 'fire':
                    response.fire = True
                elif label.lower() == 'smoke':
                    response.smoke = True
                detected = True

            # Count consecutive detection frames
            if prev_detected and detected:
                count_frame += 1
            else:
                count_frame = 1 if detected else 0
            prev_detected = detected

            # Publish annotated image to ROS
            img_msg = self.bridge.cv2_to_imgmsg(res, encoding='bgr8')
            self.detected_publisher_.publish(img_msg)

            # If detection is sustained for 3 frames, send MQTT alert
            if count_frame >= 3:
                response.success = True
                self._publish_mqtt_jpeg(res, response)
                self.get_logger().info("✅ Detection confirmed and published!")
                break

            rclpy.spin_once(self, timeout_sec=0)

        # If timeout reached without confirmation, still publish last frame
        if not response.success and res is not None:
            self._publish_mqtt_jpeg(res, response)
            self.get_logger().info("⌛ Detection timeout reached. Sending last frame.")

        cap.release()
        return response

    def _publish_mqtt_jpeg(self, frame, response):
        thumb = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_LINEAR)
        success, buffer = cv2.imencode('.jpg', thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not success:
            self.get_logger().warn("⚠️ Failed to encode JPEG for MQTT")
            return
        b64_jpg = base64.b64encode(buffer).decode('utf-8')
        payload = {
            "TimeStamp": time.time(),
            "fire": response.fire,
            "smoke": response.smoke,
            "picture": b64_jpg
        }
        result = self.mqtt_client.publish(TOPIC, json.dumps(payload, ensure_ascii=False), qos=1)
        if result[0] == 0:
            self.get_logger().info("📤 MQTT message sent successfully")
        else:
            self.get_logger().error("❌ Failed to send MQTT message")

def main(args=None):
    rclpy.init(args=args)
    node = FireSmokeDetectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
