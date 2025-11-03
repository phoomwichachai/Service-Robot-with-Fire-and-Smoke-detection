# -*- coding: utf-8 -*-
import os
import sys
import re
import json
import time
import base64
import threading
from flask import Flask, Response, render_template, stream_with_context, request, redirect, url_for
from flask_cors import CORS
from paho.mqtt import client as mqtt_client

# ปรับ stdout ให้ใช้ UTF-8
sys.stdout.reconfigure(encoding='utf-8')

app = Flask(__name__, template_folder='templates')
CORS(app)

# ============ CONFIG ============
BROKER        = "broker.hivemq.com"
PORT          = 1883
TOPIC_ROBOT   = "KukKukKai/DetectionStatus"
TOPIC_WEBCAM  = "KukKukKai/DetectionStatus1"
LOG_FILE      = "mqtt_history.log"

latest_data = {
    "robot":  {"fire": False, "smoke": False, "timestamp": None, "image_base64": ""},
    "webcam": {"fire": False, "smoke": False, "timestamp": None, "image_base64": ""}
}

# ============ MQTT Functions ============
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("[✓] Connected to MQTT broker")
        client.subscribe([(TOPIC_ROBOT, 1), (TOPIC_WEBCAM, 1)])
    else:
        print(f"[!] MQTT connection failed with code {rc}")

def on_disconnect(client, userdata, rc):
    print("[!] MQTT disconnected. Reconnecting...")
    client.reconnect_delay_set(min_delay=1, max_delay=120)

def on_message(client, userdata, msg):
    try:
        raw = msg.payload.decode(errors='ignore')
        data = json.loads(raw)

        # ตรวจสอบแหล่งข้อมูล
        source = None
        if msg.topic == TOPIC_ROBOT:
            source = 'robot'
        elif msg.topic == TOPIC_WEBCAM:
            source = 'webcam'
        else:
            print("[⚠] Unknown topic:", msg.topic)
            return

        # อ่านสถานะ
        fire      = data.get("fire", False)
        smoke     = data.get("smoke", False)
        timestamp = data.get("timestamp", time.time())

        # ค้นหาคีย์ภาพขนาดใหญ่ใน payload
        raw_img = ''
        for k, v in data.items():
            if isinstance(v, str) and len(v) > 100:
                raw_img = v
                print(f"[✓] Image detected under key: {k}")
                break
        else:
            print("[⚠] ไม่พบข้อมูลภาพใน payload")

        # ทำความสะอาด Base64
        img_b64 = raw_img.replace("\n", "").replace(" ", "")
        print("[DEBUG] Image base64 length:", len(img_b64))

        # เก็บสถานะล่าสุด
        latest_data[source].update({
            "fire": fire,
            "smoke": smoke,
            "timestamp": timestamp,
            "image_base64": img_b64
        })

        # บันทึกลง log (บรรทัดละ JSON)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            json.dump({
                "source": source,
                "fire": fire,
                "smoke": smoke,
                "timestamp": timestamp,
                "image_base64": img_b64
            }, f, ensure_ascii=False)
            f.write("\n")

    except Exception as e:
        print("[X] Error parsing MQTT message:", e)


def start_mqtt():
    client = mqtt_client.Client()
    client.on_connect    = on_connect
    client.on_disconnect = on_disconnect
    client.on_message    = on_message
    client.connect(BROKER, PORT)
    client.loop_start()

# เริ่ม MQTT ใน background thread
threading.Thread(target=start_mqtt, daemon=True).start()

# ============ Flask Routes ============
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stream')
def stream():
    def event_stream():
        last = {"robot": None, "webcam": None}
        first_event = True
        while True:
            out = {}
            changed = first_event
            for src, val in latest_data.items():
                if val["timestamp"] != last[src]:
                    last[src] = val["timestamp"]
                    out[src] = val
                    changed = True
            if changed:
                yield f"data: {json.dumps(out)}\n\n"
                first_event = False
            time.sleep(0.2)
    return Response(stream_with_context(event_stream()), mimetype='text/event-stream')

@app.route('/history')
def history():
    if not os.path.exists(LOG_FILE):
        return "<h2 style='color:white;'>ไม่มีประวัติการแจ้งเตือน</h2>"

    logs = []
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()

    # แค่ 50 บรรทัดล่าสุด
    for line in lines[-50:]:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
            logs.append(entry)
        except json.JSONDecodeError:
            # แยกกรณี Extra data แล้ว parse ใหม่
            parts = re.split(r'}\s*{', line)
            for part in parts:
                if not part.startswith('{'):
                    part = '{' + part
                if not part.endswith('}'):
                    part = part + '}'
                try:
                    entry = json.loads(part)
                    logs.append(entry)
                except:
                    continue

    # สร้าง HTML ด้วย CSS เดิม
    html = '''<!DOCTYPE html>
<html lang="th">
<head><meta charset="UTF-8"><title>📜 ประวัติการแจ้งเตือน</title><style>
body{font-family:'Kanit',sans-serif;background:#0d1117;color:#fff;padding:2rem;}
.container{display:flex;flex-wrap:wrap;gap:1rem;justify-content:center;}
.card{background:#161b22;border-left:6px solid #16c60c;border-radius:1rem;padding:1rem;width:280px;box-shadow:0 0 10px rgba(0,0,0,0.5);}
.card.fire{border-left-color:#cf2626;}
.timestamp{color:#ccc;font-size:.9rem;margin-bottom:.5rem;}
.status{font-size:1rem;margin-bottom:.5rem;}
img{width:100%;border-radius:.5rem;margin-top:.5rem;}
.back,.clear{display:inline-block;margin:2rem 1rem 0 0;padding:.6rem 1.2rem;border-radius:2rem;color:#fff;text-decoration:none;}
.back{background:orange;}
.clear{background:#cf2626;}
.clear:hover{background:#ff4444;}
</style></head>
<body><h2>📜 ประวัติการแจ้งเตือน</h2><div class="container">'''

    for e in reversed(logs):
        t = time.strftime("%d/%m/%Y %H:%M:%S", time.localtime(e.get("timestamp", 0)))
        fire_flag = e.get("fire", False)
        smoke_flag = e.get("smoke", False)
        if e.get("image_base64"):
            img_html = f'<img src="data:image/jpeg;base64,{e["image_base64"]}"/>'
        else:
            img_html = '<div style="color:gray;">ไม่มีภาพ</div>'

        html += (
            f"<div class='card {'fire' if fire_flag else ''}'>"
            f"<div class='timestamp'>🕒 {t}</div>"
            f"<div class='status'>"
            f"{'🔥 ไฟไหม้' if fire_flag else '✅ ปกติ'}"
            f"{' 💨 ควัน' if smoke_flag else ''}"
            f"</div>"
            f"{img_html}"
            f"</div>"
        )

    html += '''</div>
<div style="text-align:center;">
  <a href="/" class="back">⬅ กลับหน้าแรก</a>
  <a href="/clear_history" class="clear" onclick="return confirm('คุณแน่ใจว่าต้องการล้างประวัติ?')">🧹 ล้างประวัติ</a>
</div></body></html>'''
    return html

@app.route('/clear_history')
def clear_history():
    open(LOG_FILE, 'w', encoding='utf-8').close()
    return redirect(url_for('history'))

@app.route('/test', methods=['POST'])
def test():
    # รับไฟล์สองอันจากฟอร์ม
    robot_file  = request.files.get('robotImage')
    webcam_file = request.files.get('webcamImage')

    if not robot_file or not webcam_file:
        return "กรุณาอัปโหลดภาพทั้งจากหุ่นยนต์และกล้อง CCTV", 400

    # อ่านข้อมูลภาพและแปลงเป็น base64
    ts = time.time()
    robot_b64  = base64.b64encode(robot_file.read()).decode('utf-8')
    webcam_b64 = base64.b64encode(webcam_file.read()).decode('utf-8')

    # อัปเดต latest_data ทั้งสอง
    latest_data['robot'].update({
        'fire': False, 'smoke': False, 'timestamp': ts, 'image_base64': robot_b64
    })
    latest_data['webcam'].update({
        'fire': False, 'smoke': False, 'timestamp': ts, 'image_base64': webcam_b64
    })

    # เขียนลง log ทั้งสองรายการ
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        json.dump({'source':'robot','fire':False,'smoke':False,'timestamp':ts,'image_base64':robot_b64}, f, ensure_ascii=False)
        f.write("\n")
        json.dump({'source':'webcam','fire':False,'smoke':False,'timestamp':ts,'image_base64':webcam_b64}, f, ensure_ascii=False)
        f.write("\n")

    return "ทดสอบอัปโหลดภาพสำเร็จทั้งสองแหล่ง", 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5004)
