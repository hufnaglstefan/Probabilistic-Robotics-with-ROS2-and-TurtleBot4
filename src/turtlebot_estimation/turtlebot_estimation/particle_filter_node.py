#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np

from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry

class ParticleFilterNode(Node):
    def __init__(self):
        super().__init__('particle_filter_node')
        
        # 1. SUBSCRIBER & PUBLISHER
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/estimated_pose/pf',
            10
        )
        
        # 2. PARTIKELFILTER PARAMETER
        self.num_particles = 100
        # Partikel-Zustand: array der Form (num_particles, 3) -> [x, y, theta]
        self.particles = np.zeros((self.num_particles, 3))
        
        # Initialisierung um den Ursprung mit etwas Rauschen
        self.particles[:, 0] = np.random.normal(0.0, 0.1, self.num_particles)
        self.particles[:, 1] = np.random.normal(0.0, 0.1, self.num_particles)
        self.particles[:, 2] = np.random.normal(0.0, 0.05, self.num_particles)
        
        # Gewichte der Partikel (zu Beginn alle gleich)
        self.weights = np.ones(self.num_particles) / self.num_particles

        self.last_time = None
        self.get_logger().info('Particle Filter Node erfolgreich gestartet!')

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

        # --- SCHRITT 1: PREDICTION (Motion Model mit Rauschen) ---
        self.predict(msg, dt)
        
        # --- SCHRITT 2: UPDATE (Weighting & Resampling) ---
        self.update(msg)
        
        # --- SCHRITT 3: PUBLISH (Schwerpunkt der Partikel als geschätzte Pose) ---
        self.publish_estimated_pose(msg.header.stamp)

    def predict(self, odom_msg, dt):
        v = odom_msg.twist.twist.linear.x
        w = odom_msg.twist.twist.angular.z
        
        # Bewegung für jedes Partikel anwenden + Rauschen hinzufügen
        for i in range(self.num_particles):
            # Prozessrauschen für die Partikel (wichtig für die Experimente)
            v_noisy = v + np.random.normal(0, 0.05)
            w_noisy = w + np.random.normal(0, 0.05)
            
            theta = self.particles[i, 2]
            
            self.particles[i, 0] += v_noisy * np.cos(theta) * dt
            self.particles[i, 1] += v_noisy * np.sin(theta) * dt
            self.particles[i, 2] += w_noisy * dt
            
            # Winkel normalisieren
            self.particles[i, 2] = np.arctan2(np.sin(self.particles[i, 2]), np.cos(self.particles[i, 2]))

    def update(self, measurement_msg):
        # Messung (Odometrie-Position als Pseudomessung für den Vergleich)
        meas_x = measurement_msg.pose.pose.position.x
        meas_y = measurement_msg.pose.pose.position.y
        
        # Gewichte basierend auf dem Abstand zur Messung aktualisieren
        for i in range(self.num_particles):
            dist = np.sqrt((self.particles[i, 0] - meas_x)**2 + (self.particles[i, 1] - meas_y)**2)
            # Einfache Gaußsche Gewichtsfunktion
            self.weights[i] = np.exp(-(dist**2) / (2 * 0.1**2)) + 1e-300

        # Gewichte normalisieren
        self.weights /= np.sum(self.weights)

        # Resampling (Low-Variance Resampling)
        self.resample()

    def resample(self):
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0  # Rundungsfehler abfangen
        step = 1.0 / self.num_particles
        start = np.random.uniform(0, step)
        
        positions = start + np.arange(self.num_particles) * step
        indices = np.searchsorted(cumulative_sum, positions)
        
        self.particles = self.particles[indices]
        self.weights = np.ones(self.num_particles) / self.num_particles

    def publish_estimated_pose(self, timestamp):
        # Schätzung ist der Mittelwert (Schwerpunkt) aller Partikel
        mean_x = np.mean(self.particles[:, 0])
        mean_y = np.mean(self.particles[:, 1])
        mean_theta = np.arctan2(np.mean(np.sin(self.particles[:, 2])), np.mean(np.cos(self.particles[:, 2])))

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = timestamp
        msg.header.frame_id = 'odom'
        
        msg.pose.pose.position.x = float(mean_x)
        msg.pose.pose.position.y = float(mean_y)
        msg.pose.pose.position.z = 0.0
        
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = float(np.sin(mean_theta / 2.0))
        msg.pose.pose.orientation.w = float(np.cos(mean_theta / 2.0))
        
        self.pose_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = ParticleFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()