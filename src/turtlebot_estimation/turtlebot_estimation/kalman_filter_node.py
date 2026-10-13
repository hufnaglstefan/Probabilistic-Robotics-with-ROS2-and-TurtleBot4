# Dieses File nutzt den Frame "odom" als gemeinsames Koordinatensystem.
# Es wird auf dem Standard-Odometrie-Topic des Roboters gelauscht und wirft eine gefilterte Pose (/estimated_pose/kf) ab.
# Die Matrizen self.Q (Prozessrauschen) und self.R (Messrauschen) sind so angelegt, dass sie später für die 
# Pflicht-Experimente (Q- und R-Variation) extrem leicht im Code angepasst und getestet werden können.
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np

# ROS2 Message Typen importieren
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry

class KalmanFilterNode(Node):
    def __init__(self):
        super().__init__('kalman_filter_node')
        
        # 1. SUBSCRIBER (Sensordaten abonnieren)
        # Wir abonnieren die Odometrie des Roboters für das Bewegungsmodell
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )
        
        # 2. PUBLISHER (Geschätzte Pose veröffentlichen)
        # Laut Aufgabe muss die geschätzte Pose auf einem eigenen Topic rausgehen
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/estimated_pose/kf',
            10
        )
        
        # 3. KALMAN FILTER INITIALISIERUNG (Zustandsvektor & Matrizen)
        # Zustand x = [x, y, theta] (Position und Ausrichtung)
        self.x = np.zeros((3, 1)) 
        
        # Zustandscovarianz P (Unsicherheit des Anfangszustands)
        self.P = np.eye(3) * 0.1
        
        # Prozessrauschen Q (Wie unsicher ist unser Bewegungsmodell?)
        # TIPP: Laut PDF musst du dieses Q in den Experimenten systematisch variieren!
        self.Q = np.eye(3) * 0.05
        
        # Messrauschen R (Wie sehr vertrauen wir den Sensoren?)
        # TIPP: Auch das R musst du laut PDF in den Experimenten variieren!
        self.R = np.eye(3) * 0.02

        # Variable für den Zeitstempel
        self.last_time = None

        self.get_logger().info('Kalman Filter Node erfolgreich gestartet!')

    def odom_callback(self, msg):
        """ Diese Funktion wird bei jeder neuen Odometrie-Nachricht getriggert """
        now = self.get_clock().now()
        
        # Beim ersten Aufruf können wir noch kein Delta_t berechnen
        if self.last_time is None:
            self.last_time = msg.header.stamp
            return

        # --- 0. DELTA T BERECHNEN ---
        # Zeitunterschied zwischen der letzten und aktuellen Nachricht bestimmen
        t_current = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t_last = self.last_time.sec + self.last_time.nanosec * 1e-9
        dt = t_current - t_last
        
        if dt <= 0.0:
            return

        self.last_time = msg.header.stamp

        # --- SCHRITT 1: PREDICTION (Vorhersage) ---
        self.predict(msg, dt)
        
        # --- SCHRITT 2: UPDATE (Korrektur) ---
        self.update(msg)
        
        # --- SCHRITT 3: PUBLISH (Ergebnis senden) ---
        self.publish_estimated_pose(msg.header.stamp)

    def predict(self, odom_msg, dt):
        """ Das Bewegungsmodell des Roboters """
        # Lineare Geschwindigkeit (v) und Winkelgeschwindigkeit (w) extrahieren
        v = odom_msg.twist.twist.linear.x
        w = odom_msg.twist.twist.angular.z
        
        # Aktuellen Orientierungswinkel auslesen
        theta = self.x[2, 0]

        # Systemmatrix A (Da linear, verändert sich der Zustand ohne Input nicht -> Einheitsmatrix)
        A = np.eye(3)

        # Kontrollmatrix B steuert, wie v und w den Zustand verändern
        B = np.array([
            [float(np.cos(theta) * dt), 0.0],
            [float(np.sin(theta) * dt), 0.0],
            [0.0, float(dt)]
        ])

        # Kontrollvektor u (Eingangsgrößen)
        u = np.array([[v], [w]])

        # 1. Zustandsschätzung berechnen: x = A*x + B*u
        self.x = A @ self.x + B @ u
        
        # Winkel normalisieren (damit theta immer zwischen -pi und +pi bleibt)
        self.x[2, 0] = np.arctan2(np.sin(self.x[2, 0]), np.cos(self.x[2, 0]))

        # 2. Unsicherheit vorhersagen: P = A*P*A^T + Q
        self.P = A @ self.P @ A.T + self.Q

    def update(self, measurement_msg):
        """ Das Messmodell (Korrekturschritt) """
        # Für den Anfang nehmen wir an, wir messen direkt die Position x und y aus der Odometrie
        z = np.array([
            [measurement_msg.pose.pose.position.x],
            [measurement_msg.pose.pose.position.y],
            [self.x[2, 0]] # Zur Vereinfachung nehmen wir den aktuellen Winkel
        ])

        # Messmatrix H (Wir messen den Zustand 1:1 ab)
        H = np.eye(3)

        # Innovation (Differenz zwischen echter Messung und Vorhersage)
        y = z - H @ self.x

        # Innovations-Kovarianz S = H*P*H^T + R
        S = H @ self.P @ H.T + self.R

        # Kalman-Gain berechnen: K = P * H^T * S^-1
        K = self.P @ H.T @ np.linalg.inv(S)

        # 1. Zustand korrigieren: x = x + K * y
        self.x = self.x + K @ y

        # 2. Unsicherheit korrigieren: P = (I - K*H) * P
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P

    def publish_estimated_pose(self, timestamp):
        """ Verpackt den Zustand self.x in eine ROS2 Message und sendet sie """
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = timestamp
        msg.header.frame_id = 'odom' # Common Coordinate Frame laut Aufgabenstellung
        
        # Position setzen
        msg.pose.pose.position.x = float(self.x[0, 0])
        msg.pose.pose.position.y = float(self.x[1, 0])
        msg.pose.pose.position.z = 0.0
        
        # Orientierung (theta) von Euler in Quaternion umrechnen (nur Rotation um z-Achse)
        theta = float(self.x[2, 0])
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = float(np.sin(theta / 2.0))
        msg.pose.pose.orientation.w = float(np.cos(theta / 2.0))
        
        # Optional: Kovarianz-Matrix P in das ROS-Format (6x6 Covariance Array) mappen
        # (Das hilft später in RViz, die Unsicherheitsellipse zu sehen)
        cov_flat = [0.0] * 36
        cov_flat[0] = float(self.P[0, 0])  # Var x
        cov_flat[1] = float(self.P[0, 1])  # Cov x,y
        cov_flat[6] = float(self.P[1, 0])  # Cov y,x
        cov_flat[7] = float(self.P[1, 1])  # Var y
        cov_flat[35] = float(self.P[2, 2]) # Var yaw (theta)
        msg.pose.covariance = cov_flat
        
        self.pose_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = KalmanFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()