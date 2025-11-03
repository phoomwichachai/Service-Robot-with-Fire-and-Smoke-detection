import os
import cv2
import base64
import json
from datetime import datetime
from paho.mqtt import client as mqtt_client
import numpy as np

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "KukKukKai/DetectionStatus"
IMAGE_FOLDER = "images"
os.makedirs(IMAGE_FOLDER, exist_ok=True)

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("✅ Connected to MQTT Broker!")
            client.subscribe(TOPIC)
        else:
            print(f"❌ Failed to connect, return code {rc}")
    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(BROKER, PORT)
    return client

def get_next_image_number():
    files = os.listdir(IMAGE_FOLDER)
    nums = [int(f.split('_')[-1].split('.')[0]) for f in files
            if f.startswith('received_image_') and f.split('_')[-1].split('.')[0].isdigit()]
    return max(nums) + 1 if nums else 1

def generate_sequential_filename():
    num = get_next_image_number()
    return f"received_image_{num}.jpeg"

def on_message(client, userdata, msg):
    try:
        message = json.loads(msg.payload.decode())
        timestamp = message.get("TimeStamp") or message.get("timestamp")
        date_time = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S') if timestamp else "N/A"

        fire = message.get("fire", False)
        smoke = message.get("smoke", False)
        print(f"\n📥 Received at {date_time}")
        print("🔥 Fire detected!" if fire else "No fire.")
        print("💨 Smoke detected!" if smoke else "No smoke.")

        if "ImageBase64" in message:
            image_b64 = message["ImageBase64"]
            image_data = base64.b64decode(image_b64)

            # Save image
            filename = generate_sequential_filename()
            image_path = os.path.join(IMAGE_FOLDER, filename)
            with open(image_path, 'wb') as f:
                f.write(image_data)
            print(f"✅ Image saved to {image_path}")

            # Display image from memory (faster)
            img_array = np.frombuffer(image_data, dtype=np.uint8)
            img_np = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img_np is not None:
                img_np = cv2.resize(img_np, (680, 480))
                cv2.imshow("Received Image", img_np)
                cv2.waitKey(1)
            else:
                print("⚠️ Unable to decode image.")
        else:
            print("⚠️ No image found in message.")

    except Exception as e:
        print(f"❌ Error handling message: {e}")

# --- MAIN ---
client = connect_mqtt()
client.on_message = on_message
client.loop_start()

try:
    print("📡 Waiting for messages...")
    while True:
        cv2.waitKey(100)
except KeyboardInterrupt:
    print("🛑 Exiting...")
finally:
    client.loop_stop()
    cv2.destroyAllWindows()
