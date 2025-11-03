from paho.mqtt import client as mqtt_client
import json

broker = "broker.emqx.io"
port = 1883
topic = "KukKukKai/SendPointToRobot"

def connect_mqtt():
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT Broker!")
            client.subscribe(topic)  # Subscribe to the topic on successful connection
        else:
            print(f"Failed to connect, return code {rc}")

    client = mqtt_client.Client()
    client.on_connect = on_connect
    client.connect(broker, port)
    return client

def on_message(client, userdata, msg):
    # print(f"Received `{msg.payload.decode()}` from `{msg.topic}` topic")
    
    # Optionally, if the payload is in JSON format, you can decode it like this:
    try:
        message = json.loads(msg.payload.decode())
        print(f"Timestamp: {message['TimeStamp']}, Message: {message['message']}")
    except json.JSONDecodeError:
        print("Received non-JSON message")

client = connect_mqtt()
client.on_message = on_message

client.loop_forever()  # Keep the client running to listen for messages
