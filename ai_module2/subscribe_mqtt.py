#!/usr/bin/env python3
import os
import cv2
import json
import base64
from datetime import datetime
from paho.mqtt import client as mqtt_client

# ── CONFIG ──────────────────────────────────────────────────────────────────────
BROKER       = "broker.emqx.io"
PORT         = 1883
TOPIC        = "KukKukKai/DetectionStatus"
IMAGE_FOLDER = "images"
# ────────────────────────────────────────────────────────────────────────────────

# ensure image folder exists
os.makedirs(IMAGE_FOLDER, exist_ok=True)

def get_next_image_number():
    files = os.listdir(IMAGE_FOLDER)
    nums = [
        int(f.split('_')[-1].split('.')[0])
        for f in files
        if f.startswith('received_image_') and f.split('_')[-1].split('.')[0].isdigit()
    ]
    return max(nums)+1 if nums else 1

def generate_filename():
    n = get_next_image_number()
    return os.path.join(IMAGE_FOLDER, f"received_image_{n}.jpeg")

def display_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"⚠️  Could not load image at {path}")
        return
    img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
    cv2.imshow("Received Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Connected to MQTT Broker!")
        client.subscribe(TOPIC)
    else:
        print(f"❌ Failed to connect, rc={rc}")

def on_message(client, userdata, msg):
    try:
        raw = msg.payload.decode()
        print("► Raw payload:", raw)
        msg_obj = json.loads(raw)

        # detect which schema we're using
        if "picture" in msg_obj:
            ts_key, fire_key, smoke_key, pic_key = "TimeStamp", "fire", "smoke", "picture"
        elif "picture1" in msg_obj:
            ts_key, fire_key, smoke_key, pic_key = "TimeStamp1", "fire1", "smoke1", "picture1"
        else:
            print("⚠️  Unknown payload format — skipping")
            return

        # timestamp
        ts = msg_obj.get(ts_key)
        dt_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "N/A"
        print(f"⏱  Received at: {dt_str}")

        # status
        fire  = msg_obj.get(fire_key, False)
        smoke = msg_obj.get(smoke_key, False)
        if fire and smoke:
            print("🔥💨  Fire & Smoke detected!")
        elif fire:
            print("🔥  Fire detected!")
        elif smoke:
            print("💨  Smoke detected!")
        else:
            print("✅  No fire or smoke.")

        # image payload
        data_b64 = msg_obj.get(pic_key)
        if data_b64:
            img_bytes = base64.b64decode(data_b64)
            filename = generate_filename()
            with open(filename, "wb") as f:
                f.write(img_bytes)
            print(f"📥 Saved image to {filename}")
            # optionally display
            display_image(filename)
        else:
            print("ℹ️  No image in this message.")

    except Exception as e:
        print("❗ Error processing message:", e)

def main():
    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT)
    client.loop_forever()

if __name__ == "__main__":
    main()
