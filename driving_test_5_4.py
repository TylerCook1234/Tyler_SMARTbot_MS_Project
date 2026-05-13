import rclpy
from rclpy.node import Node

from ros2_aruco_interfaces.msg import ArucoMarkers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from sensor_msgs.msg import LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy

import math
import numpy as np
from tf_transformations import quaternion_matrix


class SeenArucoDriver(Node):
    def __init__(self):
        super().__init__('seen_aruco_driver')

        self.aruco_sub = self.create_subscription(ArucoMarkers,'/smartbot9/seen_hexes',self.aruco_callback,10)
        self.odom_sub = self.create_subscription(Odometry,'/smartbot9/odom',self.odom_callback,10)
        self.arm_pos_sub = self.create_subscription(JointState,'/smartbot9/joint_states',self.joint_callback,10)
        self.create_timer(1.0, self.time_keeper)

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,depth=10)
        self.scan_sub = self.create_subscription(LaserScan,'/smartbot9/scan',self.scan_callback,qos)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(JointState, "/smartbot9/manipulator_goal_joints", 10)

        self.block_memory = 30.0
        self.rand_time_reset = 5.0

        self.max_linear = 0.08
        self.max_angular = 0.5

        self.rand_time = 0.0

        self.blocks = np.empty((0,4))
        self.beacons = np.zeros((2,3))
        self.scan_raw = np.empty((0, 2))

        self.curr_arm_pos = np.zeros(4)
        self.curr_arm_vel = np.zeros(4)

        self.k_obs = 0.0032
        self.angular_kp = 1.5

        self.rand_search_triggered = False
        self.select_block_switch = False
        self.pick_up_switch = False
        self.found_everything = False
        self.pick_up_entry = False
        self.arm_move = False
        self.block_hold = False

        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0
        self.corr_yaw = 0.0

        self.goal_x = 0.0
        self.goal_y = 0.0
        self.goal_yaw = 0.0

        self.arm_pos_count = 0

        self.heading_goal = 0.0

        self.map_expantion = 2.0

        self.arm_pos = np.array([[0, -0.78539, 0.78539, 0.0],         # Stow with no block
                                 [0.0, 0.0, 0.0, 0.0],                # Step 1
                                 [0.0, 0.78539, 1.39626, 0.0],        # Step 2
                                 [-0.31415, 1.11701, 1.25664, 0.0],   # Step 3
                                 [-0.31415, 1.11701, 1.25664, -1.0],  # Grabbing block
                                 [0.0, 0.78539, 1.39626, -1.0],       # Step 4
                                 [0.78539, -0.78539, 0.87266, -1.0]]) # Stow with block

        self.placement_target = None
        self.placement_recompute_timer = 0.0
        self.placement_recompute_interval = 2.0 

        self.place_phase = 1  # 1 = driving to standoff, 2 = spinning, 3 = creeping
        self.place_facing = 0.0
        self.place_x = 0.0
        self.place_y = 0.0
        self.placement_computed = False

        self._pid_last_time = self.get_clock().now()
        self.drive_i_build = 0.0
        self.prev_heading_error = 0.0

        self.drive_kp = 1.0
        self.drive_ki = 0.05
        self.drive_kd = 0.05

        # Obstacle avoidance
        self.max_bubble = 0.5
        self.robot_width = 0.4

        self.rand_search_on = True
        self.ob_av_on = True


    def state_machine(self):
        if self.rand_search_on:
            self.rand_search()

        self.drive_approach()

    def rand_search(self):

        # Trigger ONLY once when rand_time resets
        if self.rand_time <= 1.0 and not self.rand_search_triggered:

            self.rand_search_triggered = True

            self.get_logger().info('RANDOM SEARCHING')

            chosen_angle = None

            if self.scan_raw is not None and len(self.scan_raw) > 0:

                candidates = np.random.uniform(-np.pi/2, np.pi/2, size=20)

                for angle in candidates:

                    angle_diffs = np.abs(self.scan_raw[:, 0] - angle)
                    closest_range = self.scan_raw[np.argmin(angle_diffs), 1]

                    if closest_range >= 1.0:
                        chosen_angle = angle
                        break

                if chosen_angle is None:
                    self.get_logger().info('No clear angle, using largest range')

                    best_idx = np.argmax(self.scan_raw[:, 1])
                    chosen_angle = self.scan_raw[best_idx, 0]

            else:
                chosen_angle = np.random.uniform(-np.pi/2, np.pi/2)

            self.goal_x = self.x_pos + 2.0 * np.cos(chosen_angle + self.yaw)
            self.goal_y = self.y_pos + 2.0 * np.sin(chosen_angle + self.yaw)

            self.drive_i_build = 0.0

        # Reset trigger after timer moves away from zero
        elif self.rand_time > 1.0:
            self.rand_search_triggered = False

        return

    def drive_approach(self):
        if self.ob_av_on:
            best_v, best_w = self.ob_av()
        else:
            best_v, best_w = None, None
        
        twist = Twist()

        dist = np.sqrt((self.goal_x - self.x_pos)**2 + (self.goal_y - self.y_pos)**2)

        if best_v is not None and best_w is not None:
            twist.linear.x = best_v
            twist.angular.z = best_w
            # self.get_logger().info('OB AV ON')
        else:
            # fallback (no scan)
            dx = self.goal_x - self.x_pos
            dy = self.goal_y - self.y_pos
            heading = math.atan2(dy, dx)

            heading_error = (heading - self.yaw + math.pi) % (2 * math.pi) - math.pi

            twist.angular.z = np.clip(self.angular_kp * heading_error, -self.max_angular, self.max_angular)
            twist.linear.x = 0.1

            self.get_logger().info('OB AV OFF')

        # stop at goal
        if dist < 0.5:
            self.get_logger().info('ESTOPING')
            twist.linear.x = 0.0
            twist.angular.z = 0.0

        self.cmd_pub.publish(twist)

    def ob_av(self):
        if self.scan_raw is None or len(self.scan_raw) == 0:
            return None, None

        # ── Parameters ────────────────────────────────────────────────────
        dt           = 0.1
        predict_time = 2.0
        robot_radius = 0.18
        best_v, best_w = 0.0, 0.0

        min_valid_range = 0.1
        max_valid_range = 5.0

        angles = self.scan_raw[:, 0].copy()
        ranges = self.scan_raw[:, 1].copy()

        valid = (
            np.isfinite(ranges) &
            (ranges > min_valid_range) &
            (ranges <= max_valid_range)
        )

        angles = angles[valid]
        ranges = ranges[valid]

        if len(ranges) == 0:
            self.get_logger().warn("[DWA] No valid scan points after filtering")
            return None, None

        # If nothing is close enough to care about, do not run DWA.
        # Just drive straight.
        avoidance_trigger_range = 0.4   # tune this value

        nearest = np.min(ranges)

        if nearest > avoidance_trigger_range:
            self.get_logger().info(
                f"[DWA] clear path: nearest={nearest:.3f}, driving straight"
            )
            return None, None 

        self.get_logger().info(
            f"[DWA] scan min after filter: {np.min(ranges):.3f}, points: {len(ranges)}"
        )

        v = np.linspace(0.03, self.max_linear, 8)
        w = np.linspace(-self.max_angular, self.max_angular, 20)

        x = 0.0
        y = 0.0
        theta = 0.0

        steps = int(predict_time/dt)

        best_score = -float('inf')

        scan_x = 0.15 + ranges * np.cos(angles)
        scan_y = ranges * np.sin(angles)

        for v_i in v:
            for w_i in w:
                traj = self.simulate_trajectory(x, y, theta, v_i, w_i, dt, steps)

                min_dist = float('inf')
                g_min_dist = float('inf')
                collision = False

                for (x_t, y_t, _) in traj:
                    # distance from this trajectory point to all obstacles
                    dx = scan_x - x_t
                    dy = scan_y - y_t
                    dists = np.sqrt(dx**2 + dy**2)

                    d_min_point = np.min(dists)
                    # self.get_logger().info(f"sample d_min_point: {d_min_point:.3f}")  

                    # --- Hard collision check ---
                    if d_min_point < robot_radius:
                        collision = True
                        break

                    # Track global minimum distance to obstacle
                    if d_min_point < min_dist:
                        min_dist = d_min_point

                # Reject if collision
                if collision:
                    continue

                final_x_t, final_y_t, _ = traj[-1]

                final_world_x = self.x_pos + final_x_t * np.cos(self.yaw) - final_y_t * np.sin(self.yaw)
                final_world_y = self.y_pos + final_x_t * np.sin(self.yaw) + final_y_t * np.cos(self.yaw)

                goal_dist = np.sqrt((final_world_x - self.goal_x)**2 + 
                                    (final_world_y - self.goal_y)**2)

                direction = -goal_dist
                clearance = min_dist
                velocity = v_i
                turn_penalty = abs(w_i)

                score = (
                    0.82 * clearance +
                    0.5 * velocity +
                    0.1 * direction -
                    0.03 * turn_penalty
                )

                if score > best_score:
                    best_score = score
                    best_v = v_i
                    best_w = w_i

        self.get_logger().info(
            f"[DWA] best_v: {best_v:.3f}, best_w: {best_w:.3f}, score: {best_score:.3f}"
        )
        
        if best_score == -float('inf'):
            self.get_logger().warn("[DWA] No collision-free trajectory found")
            return 0.0, self.max_angular*0.5

        return best_v, best_w
        
    def simulate_trajectory(self, x, y, theta, v_i, w_i, dt, steps):
        traj = []

        for i in range(steps):
            if abs(w_i) > 1e-5:
                x += (v_i / w_i) * (np.sin(theta + w_i*dt) - np.sin(theta))
                y += -(v_i / w_i) * (np.cos(theta + w_i*dt) - np.cos(theta))
            else:
                x += v_i * np.cos(theta) * dt
                y += v_i * np.sin(theta) * dt

            theta += w_i * dt
            theta = (theta + math.pi) % (2 * math.pi) - math.pi

            traj.append((x, y, theta))

        return traj

# #####################################################################################
# ##################################### CALLBACKS ##################################### 
# #####################################################################################

    def aruco_callback(self, msg):
        if not msg.marker_ids:
            return
        
        n = len(msg.marker_ids)
        markers_seen = np.zeros((n,4))
        mark_count = 0
        idx_block = []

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
                markers_seen[mark_count,2] = self.block_memory
                markers_seen[mark_count,3] = 0.0
                mark_count = mark_count + 1

            if msg.marker_ids[i] == 42:
                self.beacons[0,0] = corrected_x
                self.beacons[0,1] = corrected_y
                self.beacons[0,2] = msg.marker_ids[i]

            if msg.marker_ids[i] == 47:
                self.beacons[1,0] = corrected_x
                self.beacons[1,1] = corrected_y
                self.beacons[1,2] = msg.marker_ids[i]
        
        markers_seen = markers_seen[:mark_count]
    
        for j in range(len(markers_seen)):
            if len(self.blocks) == 0:
                idx_block.append(j)
            else:
                distances = np.sqrt((markers_seen[j, 0] - self.blocks[:, 0])**2 + (markers_seen[j, 1] - self.blocks[:, 1])**2)
                close_mask = distances < 0.25
                if not np.any(close_mask):
                    idx_block.append(j)
                else:
                    self.blocks[close_mask] = markers_seen[j]

        if idx_block:
            new_blocks = markers_seen[idx_block].reshape(-1,4)
            self.blocks = np.vstack([self.blocks, new_blocks])
                
        # self.get_logger().info(str(self.blocks))

    def odom_callback(self, msg):
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        # Convert quaternion to a rotation matrix and extract yaw
        matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0]) 
        # self.get_logger().info(str(self.yaw))

        self.corr_yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi

        # self.state_machine()
        self.state_machine()

    def scan_callback(self, msg):
        # self.get_logger().info('SCAN HAS BEEN ENTERED')
        num_readings = len(msg.ranges)
        angles = msg.angle_min + np.arange(num_readings) * msg.angle_increment

        ranges = np.array(msg.ranges)

        # Per the message definition, discard values outside [range_min, range_max]
        # and filter to the front-facing FOV: -pi/2 to pi/2
        mask = (
            (angles >= -np.pi/2) & (angles <= np.pi/2) &
            (ranges >= msg.range_min) & (ranges <= msg.range_max)
        )

        filtered_angles = angles[mask]
        filtered_ranges = ranges[mask]

        # Nx2 array of [angle, range] pairs
        self.scan_raw = np.column_stack((filtered_angles, filtered_ranges))
        # self.get_logger().info(str(self.scan_raw))

    def joint_callback(self, msg):
        self.curr_arm_pos[0] = msg.position[2]
        self.curr_arm_pos[1] = msg.position[3]
        self.curr_arm_pos[2] = msg.position[4]
        self.curr_arm_pos[3] = msg.position[5]

        self.curr_arm_vel[0] = msg.velocity[2]
        self.curr_arm_vel[1] = msg.velocity[3]
        self.curr_arm_vel[2] = msg.velocity[4]
        self.curr_arm_vel[3] = msg.velocity[5]

    def time_keeper(self):
        if self.rand_time >= self.rand_time_reset:
            self.rand_time = 0.0
        self.rand_time += 1.0

        if self.blocks is None:
            return
        for i in range(len(self.blocks) - 1, -1, -1):
            self.blocks[i,2] -= 1.0
            if self.blocks[i,2] <= 0.0:
                self.blocks = np.delete(self.blocks, i, axis=0)
        
        self.placement_recompute_timer += 1.0
        # self.get_logger().info(str(self.blocks))

# #####################################################################################
# ##################################### Node Spin ##################################### 
# #####################################################################################

def destroy_node(self):
    twist = Twist()
    twist.linear.x = 0.0
    twist.angular.z = 0.0
    self.cmd_pub.publish(twist)
    self.stow = \
        JointState(
            name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
            position = [0.78539, -0.78539, 0.87266, 0.0],
            velocity = [0.0,0.0,0.0,0.0],
            effort   = [0.0,0.0,0.0,0.0]
        )
    self.arm_pub.publish(self.stow)
    self.get_logger().info('Stopping robot...')
    super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = SeenArucoDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()