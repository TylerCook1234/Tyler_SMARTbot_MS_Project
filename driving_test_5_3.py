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
        self.ob_av_on = True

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

        self.goal_x = 3.0
        self.goal_y = -1.0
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
        self.scan_raw          = None
        self.has_temp_goal = False
        self.temp_goal_x       = 0.0
        self.temp_goal_y       = 0.0
        self.ob_av_trigger_range = 0.5     # meters Distance at which obstacle avoidance activate
        self.ob_av_min_range = 0.1         # meters # Anything closer than this is considered blocked (safety bubble)
        self.ob_av_min_gap_angle = 0.2     # radians (~11 degrees) # Minimum angular width for a valid gap
        self.prev_target_angle = 0.0
        self.angle_filter_alpha = 0.8   # higher = smoother (0.7–0.9 good)



    def rand_search(self):
        # if self.rand_time <= 1.0:
        #     self.get_logger().info('RANDOM SEARCHING')
        #     chosen_angle = None
        #     if self.scan_raw is not None:
        #         candidates = np.random.uniform(-np.pi/2, np.pi/2, size=20)
                
        #         for angle in candidates:
        #             angle_diffs = np.abs(self.scan_raw[:, 0] - angle)
        #             closest_range = self.scan_raw[np.argmin(angle_diffs), 1]
                    
        #             if closest_range >= 1.0:
        #                 chosen_angle = angle
        #                 break
                
        #         if chosen_angle is None:
        #             self.get_logger().info('No clear angle, using largest range')
        #             best_idx = np.argmax(self.scan_raw[:, 1])
        #             chosen_angle = self.scan_raw[best_idx, 0]
        #     else:
        #         chosen_angle = np.random.uniform(-np.pi/2, np.pi/2)
            
        #     self.goal_x = self.x_pos + 2.0*np.cos(chosen_angle + self.yaw)
        #     self.goal_y = self.y_pos + 2.0*np.sin(chosen_angle + self.yaw)

        #     self.drive_i_build = 0.0

        self.drive_approach()

    def drive_approach(self):
        twist = Twist()
        w = 0.0
        if self.ob_av_on:
            w = self.ob_av()

        # -----------------------------
        # ATTRACTIVE FORCE (goal)
        # -----------------------------
        g_dx = self.goal_x - self.x_pos
        g_dy = self.goal_y - self.y_pos
        g_dist = np.hypot(g_dx, g_dy) + 1e-6

        g_fx = g_dx / g_dist
        g_fy = g_dy / g_dist

        # -----------------------------
        # REPULSIVE FORCE (obstacle)
        # -----------------------------
        o_fx = 0.0
        o_fy = 0.0

        if self.has_temp_goal:
            o_dx = self.temp_goal_x - self.x_pos
            o_dy = self.temp_goal_y - self.y_pos
            o_dist = np.hypot(o_dx, o_dy) + 1e-6

            # direction away from obstacle
            o_fx = -o_dx / (o_dist**2)
            o_fy = -o_dy / (o_dist**2)

        # -----------------------------
        # FORCE SCALING (THIS IS THE KEY)
        # -----------------------------
        goal_gain = 1.0
        obs_gain = 6.0 * w   # <<< CRITICAL: strong scaling

        fx = goal_gain * g_fx + obs_gain * o_fx
        fy = goal_gain * g_fy + obs_gain * o_fy

        # -----------------------------
        # normalize final direction
        # -----------------------------
        norm = np.hypot(fx, fy) + 1e-6
        dx = fx / norm
        dy = fy / norm

        dist = np.sqrt(dx**2 + dy**2)
        self.get_logger().info(str(dist))

        heading_error = math.atan2(dy, dx) - self.yaw
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        now = self.get_clock().now()
        dt = (now - self._pid_last_time).nanoseconds * 1e-9
        self._pid_last_time = now

        self.drive_i_build += heading_error * dt
        self.drive_i_build = np.clip(self.drive_i_build, -1.0, 1.0)

        ang_P = self.drive_kp * heading_error
        ang_I = self.drive_ki * self.drive_i_build
        if dt <= 1e-4:
            ang_D = 0.0
        else:
            ang_D = self.drive_kd * ((heading_error - self.prev_heading_error) / dt)

        PID = ang_P + ang_I + ang_D
        self.prev_heading_error = heading_error

        output = np.clip(PID, -self.max_angular, self.max_angular)
        
        linear_vel = self.max_linear * (1.0 - abs(output) / self.max_angular)
        linear_vel = max(0.01, linear_vel)   # <-- prevents dead stop spin


        if dist >= 0.3:
            twist.angular.z = output
            twist.linear.x = linear_vel
        else:
            twist.angular.z = 0.0
            twist.linear.x = 0.0

        self.cmd_pub.publish(twist)

    def ob_av(self):
        w = 0.0
        if self.scan_raw is None or len(self.scan_raw) == 0:
            self.has_temp_goal = False
            return w

        angles = self.scan_raw[:, 0]
        ranges = self.scan_raw[:, 1]

        # --- 1. Clean ---
        ranges = np.copy(ranges)
        ranges[~np.isfinite(ranges)] = 0.0

        # --- 2. HARD TRIGGER (only care about CLOSE obstacles) ---
        forward_mask = np.abs(angles) < np.pi / 2
        forward_ranges = ranges[forward_mask]

        forward_ranges = forward_ranges[forward_ranges > 0.05]

        if len(forward_ranges) == 0:
            self.has_temp_goal = False
            return w

        min_forward = np.min(forward_ranges)

        if min_forward > self.ob_av_trigger_range:
            # Nothing close → completely disable avoidance
            self.has_temp_goal = False
            return w

        # --- 3. MAX-OUT RANGES (your idea, but done cleanly) ---
        max_range = 1.0  # anything beyond this is "fully open"

        capped = np.copy(ranges)
        capped[capped > max_range] = max_range

        # Binary mask: open vs blocked
        open_mask = capped >= max_range

        # --- 4. Find largest contiguous OPEN region ---
        gaps = []
        in_gap = False
        start = 0

        for i in range(len(open_mask)):
            if open_mask[i] and not in_gap:
                start = i
                in_gap = True
            elif not open_mask[i] and in_gap:
                gaps.append((start, i - 1))
                in_gap = False

        if in_gap:
            gaps.append((start, len(open_mask) - 1))

        if not gaps:
            # No clear path → just stop turning decision
            self.has_temp_goal = False
            return w

        # --- 5. Pick largest gap ---
        gs, ge = max(gaps, key=lambda g: g[1] - g[0])

        # --- 6. Target = CENTER (stable) ---
        gap_angles = angles[gs:ge+1]

        # goal direction in robot frame
        goal_angle = math.atan2(self.goal_y - self.y_pos,
                                self.goal_x - self.x_pos) - self.yaw
        goal_angle = (goal_angle + np.pi) % (2*np.pi) - np.pi

        # pick angle in gap closest to goal
        idx = np.argmin(np.abs(gap_angles - goal_angle))
        raw_angle = gap_angles[idx]

        # prevent sudden large jumps in chosen steering direction
        if abs(raw_angle - self.prev_target_angle) > 1.2:  # ~70 degrees
            raw_angle = self.prev_target_angle

        # --- Low-pass filter (smooths jitter) ---
        target_angle = (
            self.angle_filter_alpha * self.prev_target_angle +
            (1.0 - self.angle_filter_alpha) * raw_angle
        )

        self.prev_target_angle = target_angle

        # --- 7. Strong forward projection (forces commitment) ---
        goal_dist = 1.0

        self.temp_goal_x = self.x_pos + goal_dist * math.cos(self.yaw + target_angle)
        self.temp_goal_y = self.y_pos + goal_dist * math.sin(self.yaw + target_angle)
        self.has_temp_goal = True

        max_forward = np.max(forward_ranges)

        w = np.clip((self.ob_av_trigger_range - min_forward) /
            (self.ob_av_trigger_range + 1e-6), 0.0, 1.0)
        w = w ** 1.5   # makes it more decisive

        return w
        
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
        self.rand_search()

    def scan_callback(self, msg):
        # self.get_logger().info('SCAN HAS BEEN ENTERED')
        num_readings = len(msg.ranges)
        angles = msg.angle_min + np.arange(num_readings) * msg.angle_increment

        ranges = np.array(msg.ranges)

        # Per the message definition, discard values outside [range_min, range_max]
        # and filter to the front-facing FOV: -pi/2 to pi/2
        mask = (
            (angles >= -1.75) & (angles <= 1.75) &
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