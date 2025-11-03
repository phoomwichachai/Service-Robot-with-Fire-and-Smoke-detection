import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator
import json
import time
import math
from paho.mqtt import client as mqtt_client

# MQTT configuration
broker = "broker.emqx.io"
port = 1883
sub_topic = "KukKukKai/SendPointToRobot"
pub_topic = "KukKukKai/RobotStatus"

class RobotNavigatorNode(Node):
    def __init__(self):
        super().__init__('robotstatus_mqtt')
        self.navigator = BasicNavigator()
        self.navigator.waitUntilNav2Active()

        self.client = mqtt_client.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.connect(broker, port)
        self.client.loop_start()

        self.goal_queue = []
        self.is_busy = False
        self.current_goal = None
        self.start_position = [1.0, 0.0, 0.0]  # ปรับตำแหน่งเริ่มต้นตามจริง

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("✅ Connected to MQTT broker.")
            client.subscribe(sub_topic)
        else:
            print(f"❌ MQTT connection failed. Code: {rc}")

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
            goal = payload["message"]
            print(f"📥 Received goal: {goal}")
            self.goal_queue.append(goal)
        except Exception as e:
            print("❌ Error parsing message:", e)

    def publish_status(self, status):
        message = {"status": status}
        self.client.publish(pub_topic, json.dumps(message))
        print(f"📤 Published status: {status}")

    def send_goal(self, goal_xyz):
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = 'map'
        goal_pose.header.stamp = self.get_clock().now().to_msg()
        goal_pose.pose.position.x = goal_xyz[0]
        goal_pose.pose.position.y = goal_xyz[1]

        yaw = math.radians(goal_xyz[2])
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        goal_pose.pose.orientation.z = qz
        goal_pose.pose.orientation.w = qw

        self.navigator.goToPose(goal_pose)
        self.current_goal = goal_xyz
        self.is_busy = True

    def loop(self):
        if not self.is_busy and self.goal_queue:
            goal = self.goal_queue.pop(0)
            print(f"🚀 Navigating to goal: {goal}")
            self.send_goal(goal)

        if self.is_busy and self.navigator.isTaskComplete():
            result = self.navigator.getResult()
            if result == 0:  # 0 = SUCCEEDED
                if self.current_goal == self.start_position:
                    self.publish_status("returned")
                    self.is_busy = False
                else:
                    self.publish_status("arrived")
                    time.sleep(1)
                    print("🏠 Returning to start...")
                    self.send_goal(self.start_position)
            else:
                print("⚠️ Navigation failed.")
                self.is_busy = False

def main(args=None):
    rclpy.init(args=args)
    node = RobotNavigatorNode()
    try:
        while rclpy.ok():
            node.loop()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("🛑 Shutting down...")
    finally:
        node.client.loop_stop()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
