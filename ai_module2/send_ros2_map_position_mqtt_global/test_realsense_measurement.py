import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from image_geometry import PinholeCameraModel
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model
try:
    model = YOLO("/home/jetson/project_service_robot/service_robot_ws2/fire_smoke_model_yolo11n.pt")
    print("YOLO Model loaded successfully")
except Exception as e:
    print(f"Error loading YOLO model: {e}")


class FireSmokeDistanceNode(Node):

    def __init__(self):
        super().__init__('fire_smoke_distance_node')
        self.get_logger().info("Node Initialized.")

        self.bridge = CvBridge()
        self.camera_model = PinholeCameraModel()

        # Subscribe to camera topics
        self.create_subscription(Image, '/camera/color/image_raw', self.image_callback, 10)
        self.create_subscription(Image, '/camera/aligned_depth_to_color/image_raw', self.depth_callback, 10)
        self.create_subscription(CameraInfo, '/camera/color/camera_info', self.cam_info_callback, 10)

        self.current_frame = None
        self.depth_frame = None

        self.get_logger().info("Subscribed to ROS2 topics.")

    def image_callback(self, msg):
        try:
            self.current_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.get_logger().info("Received Color Image")
        except Exception as e:
            self.get_logger().error(f"Image callback error: {e}")

    def depth_callback(self, msg):
        try:
            self.depth_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.get_logger().info("Received Depth Image")
        except Exception as e:
            self.get_logger().error(f"Depth callback error: {e}")

    def cam_info_callback(self, msg):
        self.camera_model.fromCameraInfo(msg)
        self.get_logger().info("Camera Info Received")

    def detect_and_measure(self):
        if self.current_frame is None or self.depth_frame is None:
            return

        frame = self.current_frame.copy()
        results = model(frame, conf=0.5, iou=0.5)
        
        boxes = results[0].boxes
        objs = boxes.cpu().numpy()
        obj_list = model.names

        for obj in objs:
            detected_obj = obj_list[int(obj.cls[0])]
            x0, y0, x1, y1 = obj.xyxy[0].astype(int)
            cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)

            # Display detection box
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(frame, detected_obj, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Measure depth (distance)
            if self.depth_frame is not None and self.camera_model.initialized():
                if 0 <= cx < self.depth_frame.shape[1] and 0 <= cy < self.depth_frame.shape[0]:
                    depth_value = self.depth_frame[cy, cx] / 1000.0  # Convert mm to meters

                    # Calculate the actual distance using the depth image
                    ray = self.camera_model.projectPixelTo3dRay((cx, cy))
                    distance = np.sqrt(sum([d**2 for d in ray])) * depth_value

                    # Display distance on frame
                    cv2.putText(frame, f"{detected_obj} - {distance:.2f}m", (x0, y0 - 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    
                    self.get_logger().info(f"{detected_obj} detected at distance: {distance:.2f} meters")

        # Show the processed frame
        cv2.imshow("Detection with Distance Measurement", frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = FireSmokeDistanceNode()
    
    try:
        while rclpy.ok():
            rclpy.spin_once(node)
            node.detect_and_measure()
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
