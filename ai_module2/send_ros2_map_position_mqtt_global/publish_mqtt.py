from paho.mqtt import client as mqtt_client
import json
import time
import base64
import cv2

# connect to MQTT
broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/DetectionStatus"

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT Broker!")
        else:
            print(f"Failed to connect, return code {rc}")

    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(broker, port)
    return client

client = connect_mqtt()
client.loop_start()
time.sleep(5)  # Wait for connection setup

fire = True
smoke = True

# Path to your image file
image_path = '/home/aiebu30/ai_module2/images/received_image_1.jpeg'

# Read and encode image to base64
with open(image_path, "rb") as image_file:
    encoded_image = base64.b64encode(image_file.read()).decode('utf-8')

for i in range(10):
    print("Sending message to MQTT...")
    times = time.time() 
    message = f"Hello, MQTT via EMQX broker!_{i}"
    x = {
        "TimeStamp": times,
        "message": message,
        "fire": fire,
        "smoke": smoke,
        "picture": encoded_image  # Correctly sending base64 string here
    }
    y = json.dumps(x, ensure_ascii=False)
    
    result = client.publish(topic, y)
    status = result[0]
    
    if status == 0:
        print(f"Message {i} sent successfully")
    else:
        print(f"Failed to send message {i}")

    time.sleep(15)

client.loop_stop()  # Stop the loop after the messages are sent
client.disconnect()  # Disconnect from the broker
print("Done")
