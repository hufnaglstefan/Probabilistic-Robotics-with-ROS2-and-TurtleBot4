#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np

from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry

class ExtendedKalmanFilterNode(Node):
    def __init__(self):
        super().__init__('ekf_node')
        
        # 1. SUBSCRIBER & PUBLISHER
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/estimated_pose/ekf',
            10
        )
        
        # 2. EKF ZUSTAND UND KOVARIANZEN
        self.x = np.zeros((3, 1))  # [x, y, theta]
        self.P = np.eye(3) * 0.1
        
        # Prozessrauschen Q und Messrauschen R (wieder anpassbar für die Experimente)
        self.Q = np.eye(3) * 0.05
        self.R = np.eye(3) * 0.02

        self.last_time = None
        self.get_logger().info('Extended Kalman Filter (EKF) Node erfolgreich gestartet!')

    def odom_callback(self, msg):
        now = self.get_clock().now()
        
        if self.last_time is None:
            self.last_time = msg.header.stamp
            return

        t_current = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t_last = self.last_time.sec + self.last_time.nanosec * 1e-9
        dt = t_current - t_last
        
        if dt <= 0.0:
            return

        self.last_time = msg.header.stamp

        # --- SCHRITT 1: EKF PREDICTION (Nichtlineares Bewegungsmodell) ---
        self.predict(msg, dt)
        
        # --- SCHRITT 2: EKF UPDATE ---
        self.update(msg)
        
        # --- SCHRITT 3: PUBLISH ---
        self.publish_estimated_pose(msg.header.stamp)

    def predict(self, odom_msg, dt):
        v = odom_msg.twist.twist.linear.x
        w = odom_msg.twist.twist.angular.z
        
        x = self.x[0, 0]
        y = self.x[1, 0]
        theta = self.x[2, 0]

        # Nichtlineare Zustandsaktualisierung für mobile Roboter (Differentialantrieb)
        # Wenn w gegen 0 geht, Sonderfall beachten, hier für allgemeine kleine dt:
        if abs(w) > 1e-6:
            dx = - (v / w) * np.sin(theta) + (v / w) * np.sin(theta + w * dt)
            dy = (v / w) * np.cos(theta) - (v / w) * np.cos(theta + w * dt)
            dtheta = w * dt
        else:
            dx = v * np.cos(theta) * dt
            dy = v * np.sin(theta) * dt
            dtheta = 0.0

        self.x[0, 0] += dx
        self.x[1, 0] += dy
        self.x[2, 0] += dtheta

        # Winkel normalisieren
        self.x[2, 0] = np.arctan2(np.sin(self.x[2, 0]), np.cos(self.x[2, 0]))

        # Jacobi-Matrix des Prozessmodells bezüglich des Zustands (F_x bzw. G)
        if abs(w) > 1e-6:
            G = np.array([
                [1.0, 0.0, - (v / w) * np.cos(theta) + (v / w) * np.cos(theta + w * dt)],
                [0.0, 1.0, - (v / w) * np.sin(theta) + (v / w) * np.sin(theta + w * dt)],
                [0.0, 0.0, 1.0]
            ])
        else:
            G = np.array([
                [1.0, 0.0, -v * np.sin(theta) * dt],
                [0.0, 1.0,  v * np.cos(theta) * dt],
                [0.0, 0.0,  1.0]
            ])

        # Kovarianzvorhersage: P = G * P * G^T + Q
        self.P = G @ self.P @ G.T + self.Q

    def update(self, measurement_msg):
        # Lineares Messmodell für die Position
        z = np.array([
            [measurement_msg.pose.pose.position.x],
            [measurement_msg.pose.pose.position.y],
            [self.x[2, 0]]
        ])

        H = np.eye(3)
        y = z - H @ self.x
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P

    def publish_estimated_pose(self, timestamp):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = timestamp
        msg.header.frame_id = 'odom'
        
        msg.pose.pose.position.x = float(self.x[0, 0])
        msg.pose.pose.position.y = float(self.x[1, 0])
        msg.pose.pose.position.z = 0.0
        
        theta = float(self.x[2, 0])
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = float(np.sin(theta / 2.0))
        msg.pose.pose.orientation.w = float(np.cos(theta / 2.0))
        
        cov_flat = [0.0] * 36
        cov_flat[0] = float(self.P[0, 0])
        cov_flat[1] = float(self.P[0, 1])
        cov_flat[6] = float(self.P[1, 0])
        cov_flat[7] = float(self.P[1, 1])
        cov_flat[35] = float(self.P[2, 2])
        msg.pose.covariance = cov_flat
        
        self.pose_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = ExtendedKalmanFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()