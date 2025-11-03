import os
import json
import base64
import cv2
import time
import numpy as np
from datetime import datetime
from paho.mqtt import client as mqtt_client

BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "KukKukKai/DetectionStatus"
SAVE_PATH = "received_images"

os.makedirs(SAVE_PATH, exist_ok=True)

def pad_base64(b64_string):
    """เติม padding = เพื่อให้ base64 decode ได้"""
    return b64_string + '=' * (-len(b64_string) % 4)

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Connected to MQTT Broker!")
        client.subscribe(TOPIC)
    else:
        print(f"❌ Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    try:
        message = json.loads(msg.payload.decode('utf-8'))
        timestamp = message.get("TimeStamp", time.time())
        dt = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')

        fire = message.get("fire", False)
        smoke = message.get("smoke", False)
        b64img = message.get("ImageBase64", None)

        print(f"🕒 Received @ {dt}")
        if fire and smoke:
            print("🔥💨 Fire and Smoke Detected!")
        elif fire:
            print("🔥 Fire Detected!")
        elif smoke:
            print("💨 Smoke Detected!")
        else:
            print("✅ No fire or smoke.")

        if b64img:
            b64img = pad_base64(b64img)
            img_bytes = base64.b64decode(b64img)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is not None:
                filename = f"{SAVE_PATH}/fire_{int(timestamp)}.jpeg"
                cv2.imwrite(filename, img)
                cv2.imshow("🔥 Received Image", img)
                cv2.waitKey(1000)
                cv2.destroyAllWindows()
            else:
                print("⚠️ Unable to decode image.")
        else:
            print("⚠️ No image received.")

    except Exception as e:
        print(f"❌ Error in message handling: {e}")

def main():
    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT)
    client.loop_forever()

if __name__ == "__main__":
    main()
