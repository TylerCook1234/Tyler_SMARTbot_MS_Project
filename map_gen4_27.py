import rclpy
from rclpy.node import Node

from ros2_aruco_interfaces.msg import ArucoMarkers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from sensor_msgs.msg import LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA
from geometry_msgs.msg import Pose, Vector3, Point

import math
import numpy as np
from tf_transformations import quaternion_matrix

# #############################################################################################################
# #############################################################################################################
# #############################################################################################################

class SeenArucoDriver(Node):
    def __init__(self):
        super().__init__('seen_aruco_driver')

        self.aruco_sub = self.create_subscription(ArucoMarkers,'/smartbot9/seen_hexes',self.aruco_callback,10)
        self.odom_sub = self.create_subscription(Odometry,'/smartbot9/odom',self.odom_callback,10)
        # self.arm_pos_sub = self.create_subscription(JointState,'/smartbot9/joint_states',self.joint_callback,10)
        # self.create_time(1.0, self.time_keeper)

        # qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,depth=10)
        # self.scan_sub = self.create_subscription(LaserScan,'/smartbot9/scan',self.scan_callback,qos)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(JointState, "/smartbot9/manipulator_goal_joints", 10)
        self.idea_marker_pub = self.create_publisher(MarkerArray, '/idea_heatmap', 10)

        self.blocks = np.zeros((0,3))
        self.beacons = np.zeros((0,3))

        self.beacons_found = False

        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0


    def aruco_callback(self, msg):
        if not msg.marker_ids:
            return
        
        n = len(msg.marker_ids)
        markers_seen = np.zeros((n,3))
        beacons_seen = np.zeros((n,3))
        mark_count = 0
        beac_count = 0
        idx_block = []
        idx_beac = []

        for i in range(n):
            q = msg.poses[i].orientation
            matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
            mark_yaw = math.atan2(matrix[1, 0], matrix[0, 0])

            raw_x = msg.poses[i].position.x  + 0.0762*math.cos(mark_yaw)
            raw_y = msg.poses[i].position.y  + 0.0762*math.sin(mark_yaw)

            dist = math.sqrt(raw_x**2 + raw_y**2)
            phi = math.atan2(raw_y, raw_x) + self.corr_yaw

            corrected_x = self.x_pos + math.cos(phi)*dist
            corrected_y = self.y_pos + math.sin(phi)*dist

            if msg.marker_ids[i] == 24:
                markers_seen[mark_count,0] = corrected_x
                markers_seen[mark_count,1] = corrected_y
                markers_seen[mark_count,2] = 5.0
                mark_count = mark_count + 1

            if msg.marker_ids[i] == 42 or msg.marker_ids[i] == 47:
                beacons_seen[beac_count,0] = corrected_x
                beacons_seen[beac_count,1] = corrected_y
                beacons_seen[beac_count,2] = msg.marker_ids[i]
                beac_count = beac_count + 1
        
        markers_seen = markers_seen[:mark_count]
        beacons_seen = beacons_seen[:beac_count]
    
        for j in range(len(markers_seen)):
            if len(self.blocks) == 0:
                idx_block.append(j)
            else:
                distances = np.sqrt((markers_seen[j, 0] - self.blocks[:, 0])**2 + (markers_seen[j, 1] - self.blocks[:, 1])**2)
                close_mask = distances < 0.2
                if not np.any(close_mask):
                    idx_block.append(j)
                else:
                    self.blocks[close_mask] = markers_seen[j]

        if idx_block:
            new_blocks = markers_seen[idx_block].reshape(-1,3)
            self.blocks = np.vstack([self.blocks, new_blocks])

        for j in range(len(beacons_seen)):
            if len(self.beacons) == 0:
                idx_beac.append(j)
            else:
                distances = np.sqrt((beacons_seen[j, 0] - self.beacons[:, 0])**2 + (beacons_seen[j, 1] - self.beacons[:, 1])**2)
                close_mask = distances < 0.2
                if not np.any(close_mask):
                    idx_beac.append(j)
                else:
                    self.beacons[close_mask] = beacons_seen[j]

        if idx_beac:
            new_beacs = beacons_seen[idx_beac].reshape(-1,3)
            self.beacons = np.vstack([self.beacons, new_beacs])
                
        self.get_logger().info(str(self.beacons)) 

        if len(self.beacons) >= 2:
            self.beacons_found = True

    def odom_callback(self, msg):
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        # Convert quaternion to a rotation matrix and extract yaw
        matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0]) 
        # self.get_logger().info(str(self.yaw))

        self.corr_yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi

        if self.beacons_found == True:
            self.publish_idea_heatmap()
    
    def compute_idea_matrix(self, alpha=0.8):
        """
        Compute the 'idea' matrix from potential flow between two beacons.
        Grid resolution is fixed at 0.17m (physical block size).
        The grid domain spans the beacons with 0.17m padding on each side,
        and may be offset/misaligned from beacon positions so that an integer
        number of 0.17m cells fit exactly between them.

        Returns:
            idea  : 2D numpy array (the combined field)
            X, Y  : meshgrid arrays (for reference/plotting)
        """
        if len(self.beacons) < 2:
            self.get_logger().warn("Need at least 2 beacons to compute IDEA matrix.")
            return None, None, None

        # --- Extract beacon positions ---
        A = np.array([self.beacons[0,0], self.beacons[0,1]])
        B = np.array([self.beacons[1,0], self.beacons[1,1]])

        Q_source = 1.0
        Q_sink   = 1.0
        dx = 0.17  # physical block size in meters

        # --- Compute how many whole cells fit between the beacons ---
        # Then build the domain so exactly that many cells span A to B,
        # with one cell of padding on each side.
        x_min = min(A[0], B[0])
        x_max = max(A[0], B[0])
        y_min = min(A[1], B[1])
        y_max = max(A[1], B[1])

        # Number of whole blocks that fit in each axis span
        n_x = int(np.round((x_max - x_min) / dx))
        n_y = int(np.round((y_max - y_min) / dx))

        # Recompute the span so it's exactly n*dx (grid snaps to beacon distance)
        x_span = n_x * dx
        y_span = n_y * dx

        # Center the grid on the beacon midpoint, then pad by one cell each side
        cx = (A[0] + B[0]) / 2.0
        cy = (A[1] + B[1]) / 2.0

        x_dom = np.arange(cx - x_span / 2 - dx, cx + x_span / 2 + dx + dx, dx)
        y_dom = np.arange(cy - y_span / 2 - dx, cy + y_span / 2 + dx + dx, dx)

        X, Y = np.meshgrid(x_dom, y_dom)

        # --- Squared distances from each beacon ---
        dist_A = (X - A[0])**2 + (Y - A[1])**2
        dist_B = (X - B[0])**2 + (Y - B[1])**2

        dist_A[dist_A == 0] = np.finfo(float).eps
        dist_B[dist_B == 0] = np.finfo(float).eps

        # --- Velocity components ---
        u = (Q_source / (2 * np.pi)) * (X - A[0]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (X - B[0]) / dist_B

        v = (Q_source / (2 * np.pi)) * (Y - A[1]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (Y - B[1]) / dist_B

        # --- Velocity potential φ = (Q/2π) ln(r) ---
        V_pot = (Q_source / (2 * np.pi)) * np.log(dist_A) \
            - (Q_sink   / (2 * np.pi)) * np.log(dist_B)

        # --- Stream angle field ---
        Stream_grid = np.abs(np.arctan2(v, u))

        # --- |∇φ| with correct physical spacing ---
        grad_y, grad_x = np.gradient(V_pot, dx)
        grad_pot_plot  = np.abs(np.sqrt(grad_x**2 + grad_y**2))

        # --- IDEA matrix ---
        idea = alpha * grad_pot_plot - (1 - alpha) * Stream_grid

        return idea, X, Y

    def publish_idea_heatmap(self):
        idea, X, Y = self.compute_idea_matrix()
        if idea is None:
            return

        self.get_logger().info('Entered!!!!!')
        """
        Publishes the IDEA matrix as:
        - MarkerArray of colored cubes (full float heatmap, visible in RViz2)
        - OccupancyGrid (lightweight fallback)

        idea : 2D numpy array from compute_idea_matrix()
        X, Y : meshgrid arrays from compute_idea_matrix()
        """
        dx = 0.17
        now = self.get_clock().now().to_msg()
        frame = 'smartbot9/odom'  # change to your fixed frame if different

        # --- Normalize idea to [0, 1] for color mapping ---
        idea_min = np.nanmin(idea)
        idea_max = np.nanmax(idea)
        idea_norm = (idea - idea_min) / (idea_max - idea_min + np.finfo(float).eps)

        # ------------------------------------------------------------------ #
        #  MarkerArray — one CUBE marker per grid cell                        #
        # ------------------------------------------------------------------ #
        marker_array = MarkerArray()
        rows, cols = idea.shape

        for i in range(rows):
            for j in range(cols):
                val  = idea_norm[i, j]
                if np.isnan(val):
                    continue

                m = Marker()
                m.header = Header(frame_id=frame, stamp=now)
                m.ns     = 'idea_heatmap'
                m.id     = i * cols + j
                m.type   = Marker.CUBE
                m.action = Marker.ADD

                # Position: center of each cell
                m.pose = Pose()
                m.pose.position.x = float(X[i, j])
                m.pose.position.y = float(Y[i, j])
                m.pose.position.z = 0.0
                m.pose.orientation.w = 1.0

                # Size: exactly one block
                m.scale = Vector3(x=dx, y=dx, z=0.01)  # flat slab, z=0.01 keeps it visible

                # Color: jet-like colormap (blue→cyan→green→yellow→red)
                self._val_to_color(val, m)

                m.frame_locked = False
                marker_array.markers.append(m)

        self.idea_marker_pub.publish(marker_array)

    def _val_to_color(self, val: float, marker: Marker):

        if val < 0.25:
            t = val/0.25
            marker.color.r = 0.0
            marker.color.g = float(t)
            marker.color.b = 1.0
        elif val < 0.5:
            t = (val-0.25)/0.25
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = float(1.0 - t)
        elif val < 0.75:
            t = (val-0.5)/0.25
            marker.color.r = float(t)
            marker.color.g = 1.0 
            marker.color.b = 0.0
        else:
            t = (val-0.75)/0.25
            marker.color.r = 1.0
            marker.color.g = float(1.0 - t)
            marker.color.b = 0.0
        
        marker.color.a = 1.0

def main(args=None):
    rclpy.init(args=args)
    node = SeenArucoDriver()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
