import os
import cv2
import time
from ultralytics import YOLO

# ─── CONFIG ────────────────────────────────────────────────────────────────
video_path = r'D:\Project_Fire_Smoke\video_for_false_detect\prism_refraction.mp4'
model_path = r'D:\Project_Fire_Smoke\runs\detect\train_result_ubuntu_v11l_24\weights\best.pt'

conf_threshold = 0.4
iou_threshold = 0.5
fire_classes = ('Red_Orange_Fire', 'White_Fire', 'Yellow_Fire')

# ระยะเวลาช่วงที่ต้องการ (วินาที)
interval = 2.0
# เกณฑ์เปอร์เซ็นต์ขั้นต่ำในการยอมรับว่า "มีการตรวจจับ"
min_percent = 50.0

# ─── ตรวจสอบไฟล์ ──────────────────────────────────────────────────────────
if not os.path.exists(video_path):
    print(f"Error: Video file not found at {video_path}")
    exit()
if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
    exit()

cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

model = YOLO(model_path)

# ─── ตัวแปรสถิติ ────────────────────────────────────────────────────────────
detected_fire_frames = 0
total_frames_in_interval = 0
interval_counter = 1
start_time = time.time()
fire_detection_log = []

# ─── ตัวแปรกรองก่อนโชว์ ────────────────────────────────────────────────────
# เมื่อเป็น True จึงจะแสดงกรอบแดงบนภาพ res
# ถ้า False จะเลือกแสดงภาพดิบ (frame) หรือไม่แสดงเลยก็ได้
display_detection = False

# ─── วนอ่านเฟรม ───────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ปรับขนาดให้ตรงกับ input ของโมเดล
    frame_resized = cv2.resize(frame, (640, 640))
    results = model(frame_resized, conf=conf_threshold, iou=iou_threshold)

    # สำเนาเพื่อวาดกรอบ
    res = frame_resized.copy()
    objs = results[0].boxes.cpu().numpy()
    names = model.names

    # ตรว­จจับไฟในเฟรมนี้
    fire_detected = False
    for obj in objs:
        label = names[int(obj.cls[0])]
        if label in fire_classes:
            x0, y0, x1, y1 = obj.xyxy[0].astype(int)
            cv2.rectangle(res, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(res, f"{label}: {obj.conf[0]:.2f}",
                        (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
            fire_detected = True

    # เก็บสถิติในช่วง interval
    if fire_detected:
        detected_fire_frames += 1
    total_frames_in_interval += 1

    # ครบ interval → คำนวณเปอร์เซ็นต์และอัปเดตตัวแปรกรอง
    if time.time() - start_time >= interval:
        if total_frames_in_interval > 0:
            percent = (detected_fire_frames / total_frames_in_interval) * 100
            start_sec = (interval_counter - 1) * interval
            end_sec   = interval_counter * interval

            if percent >= min_percent:
                display_detection = True
                log = (f"[INFO] วินาทีที่ {start_sec:.0f} ถึง {end_sec:.0f}: "
                       f"ตรวจจับไฟได้ {percent:.2f}% (แสดงผล)")
                fire_detection_log.append(log)
                print(log)
            else:
                display_detection = False
                print(
                    f"[INFO] วินาทีที่ {start_sec:.0f} ถึง {end_sec:.0f}: "
                    f"ข้ามการตรวจจับ (ไฟ {percent:.2f}% < {min_percent:.0f}%)"
                )

        # รีเซ็ตตัวนับสำหรับช่วงถัดไป
        detected_fire_frames = 0
        total_frames_in_interval = 0
        start_time = time.time()
        interval_counter += 1

    # ─── กรองก่อนโชว์ตามตัวแปร display_detection ────────────────────────
    if display_detection:
        cv2.imshow('Fire Detection Only', res)
    else:
        # ถ้าอยากให้เคลียร์หน้าจอแทนการโชว์ภาพดิบ ให้ใช้ cv2.destroyWindow()
        cv2.imshow('Fire Detection Only', frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# สรุปผลลัพธ์ที่บันทึกไว้
if fire_detection_log:
    print("\n🔚 สรุปช่วงเวลาที่ตรวจจับไฟได้ตามเกณฑ์:")
    for line in fire_detection_log:
        print(line)
else:
    print("\n🔚 วิดีโอจบแล้ว ไม่มีช่วงใดตรวจจับไฟได้เกิน 50%")
