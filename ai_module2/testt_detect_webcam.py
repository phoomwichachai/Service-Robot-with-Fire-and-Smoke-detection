#!/usr/bin/env python3
import cv2
import time
import base64
import json
from ultralytics import YOLO
from paho.mqtt import client as mqtt_client

# ── CONFIG ──────────────────────────────────────────────────────────────────────
BROKER   = "broker.hivemq.com"
PORT     = 1883
TOPIC    = "KukKukKai/DetectionStatus"
MODEL_PT = "/home/aiebu30/ai_module2/yolo11n_3.pt"
CAM_ID   = 0
WIDTH    = 640
HEIGHT   = 480
THUMB_W  = 320
THUMB_H  = 128
COOLDOWN = 5.0  # seconds between publishes
# ────────────────────────────────────────────────────────────────────────────────

model = YOLO(MODEL_PT)

def connect_mqtt():
    client = mqtt_client.Client()
    client.on_connect = lambda c, u, f, rc: print("✅ MQTT connected!" if rc == 0 else f"❌ MQTT failed: {rc}")
    client.connect(BROKER, PORT)
    return client

client = connect_mqtt()
client.loop_start()

def publish_fire(annotated_frame):
    thumb = cv2.resize(annotated_frame, (THUMB_W, THUMB_H), interpolation=cv2.INTER_LINEAR)
    _, buf = cv2.imencode('.jpeg', thumb)
    jpg_b64 = base64.b64encode(buf).decode('utf-8')

    payload = {
        "TimeStamp": time.time(),
        "fire": True,
        "smoke": False,
        "ImageBase64": jpg_b64
    }

    result = client.publish(TOPIC, json.dumps(payload, ensure_ascii=False))
    status = result[0]
    if status == 0:
        print(f"📤 Published fire alert to `{TOPIC}` at {payload['TimeStamp']}")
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
                time.sleep(0.5)
                continue

            results = model(frame, conf=0.3, iou=0.3)
            annotated = results[0].plot()

            names = model.names
            found_fire = False

            for box in results[0].boxes:
                cls_id = int(box.cls.item())
                label = names[cls_id]
                if 'fire' in label.lower():
                    found_fire = True
                    break

            now = time.time()
            if found_fire and (now - last_sent) > COOLDOWN:
                publish_fire(annotated)
                last_sent = now

            # Show detection live
            cv2.imshow("Fire Watch", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        client.loop_stop()

if __name__ == "__main__":
    main()
