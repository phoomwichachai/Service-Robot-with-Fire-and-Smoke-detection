import cv2
import base64
import json
import time
from paho.mqtt import client as mqtt_client

# ── CONFIG ─────────────────────────────────────────────────────────────────────
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "KukKukKai/DetectionStatus"
IMAGE_PATH = "C:\\Users\\admin\\Desktop\\ไม่มีชื่อโฟลเดอร์ 2\\frame_20250130_172619_00044.jpg"  # Change this to your image path
# ──────────────────────────────────────────────────────────────────────────────

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded

def publish_image():
    client = mqtt_client.Client()
    client.connect(BROKER, PORT)
    client.loop_start()

    time.sleep(1)  # Wait for connection

    image_b64 = encode_image(IMAGE_PATH)
    timestamp = int(time.time())

    payload = {
        "TimeStamp": timestamp,
        "fire": True,
        "smoke": False,
        "ImageBase64": image_b64
    }

    result = client.publish(TOPIC, json.dumps(payload))
    status = result[0]
    if status == 0:
        print("✅ Image published successfully.")
    else:
        print("❌ Failed to publish message.")

    client.loop_stop()

if __name__ == "__main__":
    publish_image()