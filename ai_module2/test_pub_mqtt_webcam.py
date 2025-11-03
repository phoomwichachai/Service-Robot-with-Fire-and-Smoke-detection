#!/usr/bin/env python3
import cv2
import time
import base64
import json
from ultralytics import YOLO
from paho.mqtt import client as mqtt_client

# ── CONFIG ─────────────────────────────────────────────────────
BROKER   = "broker.emqx.io"
PORT     = 1883
TOPIC    = "KukKukKai/DetectionStatus"
MODEL_PT = "/home/aiebu30/ai_module2/yolo11n_3.pt"
CAM_ID   = 0
WIDTH    = 640
HEIGHT   = 480
THUMB_W  = 128
THUMB_H  = 72
COOLDOWN = 5.0
# ──────────────────────────────────────────────────────────────

model = YOLO(MODEL_PT)

def connect_mqtt():
    client = mqtt_client.Client()
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("✅ MQTT connected!")
        else:
            print(f"❌ MQTT failed with code {rc}")
    client.on_connect = on_connect
    client.connect(BROKER, PORT)
    return client

client = connect_mqtt()
client.loop_start()

def publish_fire(annotated_frame):
    # Resize and encode image to base64
    thumb = cv2.resize(annotated_frame, (THUMB_W, THUMB_H), interpolation=cv2.INTER_LINEAR)
    _, buf = cv2.imencode('.jpeg', thumb)
    jpg_b64 = base64.b64encode(buf).decode('utf-8')

    # Create payload
    payload = {
        "TimeStamp": time.time(),
        "fire": True,
        "smoke": False,
        "ImageBase64": jpg_b64
    }

    # Publish with .rc instead of [0]
    info = client.publish(TOPIC, json.dumps(payload, ensure_ascii=False))
    if info.rc == 0:
        print(f"📤 Fire alert sent at {payload['TimeStamp']}")
    else:
        print("⚠️ Failed to publish MQTT message")

def main():
    cap = cv2.VideoCapture(CAM_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    last_sent = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to read from camera. Retrying...")
                time.sleep(0.5)
                continue

            results = model(frame, conf=0.3, iou=0.3)
            annotated = results[0].plot()

            names = model.names
            found_fire = any(
                'fire' in names[int(box.cls.item())].lower()
                for box in results[0].boxes
            )

            now = time.time()
            if found_fire and (now - last_sent) > COOLDOWN:
                publish_fire(annotated)
                last_sent = now

            # Show video with detection
            cv2.imshow("🔥 Fire Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        client.loop_stop()

if __name__ == "__main__":
    main()
