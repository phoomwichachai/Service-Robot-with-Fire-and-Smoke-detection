import os
import cv2
import base64
import json
from datetime import datetime
from paho.mqtt import client as mqtt_client

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "KukKukKai/DetectionStatus"

# Directory to save received images
image_folder = "/home/aiebu30/ai_module2/images"
os.makedirs(image_folder, exist_ok=True)

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT Broker!")
            client.subscribe(TOPIC)
        else:
            print(f"Failed to connect, return code {rc}")

    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(BROKER, PORT)
    return client

def get_next_image_number():
    files = os.listdir(image_folder)
    nums = [int(f.split('_')[-1].split('.')[0]) for f in files if f.startswith('received_image_') and f.split('_')[-1].split('.')[0].isdigit()]
    return max(nums) + 1 if nums else 1

def generate_sequential_filename():
    num = get_next_image_number()
    return f"received_image_{num}.jpeg"

def display_image_from_path(image_path):
    img = cv2.imread(image_path)
    if img is not None:
        img = cv2.resize(img, (680, 480))
        cv2.imshow("Received Image", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"❌ Unable to load image from {image_path}")

def on_message(client, userdata, msg):
    try:
        message = json.loads(msg.payload.decode())

        timestamp = message.get("TimeStamp", None)
        date_time = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S') if timestamp else "N/A"
        fire = message.get("fire", False)
        smoke = message.get("smoke", False)

        print(f"📥 Received at {date_time}")
        print("🔥 Fire detected!" if fire else "No fire.")
        print("💨 Smoke detected!" if smoke else "No smoke.")

        if "ImageBase64" in message:
            image_b64 = message["ImageBase64"]
            image_data = base64.b64decode(image_b64)

            filename = generate_sequential_filename()
            image_path = os.path.join(image_folder, filename)

            with open(image_path, 'wb') as f:
                f.write(image_data)

            print(f"✅ Image saved to {image_path}")
            display_image_from_path(image_path)
        else:
            print("⚠️ No image in message.")

    except Exception as e:
        print(f"❌ Error handling message: {e}")

client = connect_mqtt()
client.on_message = on_message
client.loop_forever()
