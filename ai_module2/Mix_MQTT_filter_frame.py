#!/usr/bin/env python3
import os
import cv2
import time
import base64
import json
from datetime import datetime
from ultralytics import YOLO
from paho.mqtt import client as mqtt_client

# ── CONFIG ──────────────────────────────────────────────────────────────────────
BROKER       = "broker.emqx.io"
PORT         = 1883
TOPIC        = "KukKukKai/DetectionStatus"
MODEL_PT     = r"/home/aiebu30/ai_module2/runs_2/detect/train_result_ubuntu_v11n_1/weights/best.pt"
CAM_ID       = 0
WIDTH        = 640
HEIGHT       = 480
THUMB_W      = 128
THUMB_H      = 72
COOLDOWN     = 5.0     # seconds between publishes
INTERVAL     = 1.0     # seconds per interval
MIN_PERCENT  = 30.0    # percent threshold
FIRE_CLASSES = ['Red_Orange_Fire', 'White_Fire', 'Yellow_Fire']

# ─── Load Model ───────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PT):
    print(f"❌ Model not found at {MODEL_PT}")
    exit(1)
model = YOLO(MODEL_PT)

# ─── MQTT Setup ───────────────────────────────────────────────────────────────
client = mqtt_client.Client()

def on_connect(c, userdata, flags, rc):
    print("✅ MQTT connected!" if rc == 0 else f"❌ MQTT failed with code {rc}")

def on_publish(c, userdata, mid):
    print(f"→ Published message id {mid}")

client.on_connect = on_connect
client.on_publish = on_publish

# Use QoS=1 to get PUBACK
client.connect(BROKER, PORT)
client.loop_start()

# ─── Helper ────────────────────────────────────────────────────────────────────
def publish_fire(frame):
    """Send annotated-frame thumbnail as base64 via MQTT (QoS=1)."""
    thumb = cv2.resize(frame, (THUMB_W, THUMB_H))
    success, buf = cv2.imencode('.png', thumb)
    if not success:
        print("❌ Encoding thumbnail failed")
        return

    jpg_b64 = base64.b64encode(buf).decode('utf-8')
    payload = {
        "TimeStamp": time.time(),
        "fire": True,
        "smoke": False,
        "picture": jpg_b64
    }

    # publish with qos=1 and wait for ack
    info = client.publish(TOPIC, json.dumps(payload, ensure_ascii=False), qos=1)
    info.wait_for_publish()
    if info.is_published():
        print(f"[MQTT] Fire published @ {payload['TimeStamp']}")
    else:
        print("❌ Publish did not complete")

# ─── Main Loop ─────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(CAM_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print("❌ Cannot open camera.")
        return

    last_sent = 0.0
    detected = total = 0
    start_t = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            results = model(frame, conf=0.2, iou=0.3)
            boxes = results[0].boxes.cpu().numpy()
            names = model.names

            # draw boxes and count fire frames
            annotated = frame.copy()
            found = False
            for b in boxes:
                lbl = names[int(b.cls[0])]
                if lbl in FIRE_CLASSES:
                    x0, y0, x1, y1 = map(int, b.xyxy[0])
                    cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 0, 255), 2)
                    found = True
            total += 1
            if found:
                detected += 1

            # every INTERVAL seconds, decide whether to publish
            now = time.time()
            if now - start_t >= INTERVAL:
                pct = (detected / total * 100) if total else 0
                print(f"[Interval] {pct:.2f}% frames had fire")
                if pct >= MIN_PERCENT and (now - last_sent) > COOLDOWN:
                    publish_fire(annotated)
                    last_sent = now
                # reset
                detected = total = 0
                start_t = now

            # overlay timestamp and show
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(annotated, ts, (10, HEIGHT - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow("Fire Watch", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        client.loop_stop()

if __name__ == "__main__":
    main()
