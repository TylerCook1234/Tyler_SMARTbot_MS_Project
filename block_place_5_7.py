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

        self.block_memory = 15.0
        self.rand_time_reset = 5.0

        self.max_linear = 0.08
        self.max_angular = 0.4

        self.rand_time = 0.0

        self.blocks = np.empty((0,4))
        self.beacons = np.zeros((2,3))
        self.scan_raw = np.empty((0, 2))

        self.curr_arm_pos = np.zeros(4)
        self.curr_arm_vel = np.zeros(4)

        self.k_obs = 0.0032
        self.angular_kp = 0.5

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

        self.rand_search_on = False
        self.ob_av_on = True

        self.align_rear_to_goal_switch = False
        self.rear_align_done = False
        self.angle_tolerance = 0.04

        self.block_approach_phase = 0
        self.backup_speed = -0.04
        self.stop_dist = 0.2
        self.turn_start_dist = 0.6

        self.active_block_idx = None
        self.goal_locked = False
        self.goal_lock_dist = 0.5
        self.search_mode = False

        self.arm_sequence_active = False
        self.arm_sequence_done = False
        self.arm_error_tolerance = 0.15
        self.pickup_committed = False

        self.pending_blocks = []   # list of [x, y, memory, yaw_or_flag, hits, missed]
        self.confirm_hits = 10      # callbacks needed before accepting block
        self.pending_radius = 0.20 # same-ish position threshold
        self.block_radius = 0.25   # existing confirmed-block merge radius
        self.max_missed = 4        # delete pending candidate if not seen for a while

        self.nudge_active = False
        self.nudge_done = False
        self.nudge_phase = 0
        self.nudge_start_yaw = 0.0
        self.nudge_target_yaw = 0.0
        self.nudge_angle = math.radians(20.0)
        self.nudge_tolerance = math.radians(2.0)
        self.nudge_speed = 1.5

        self.place_lock = False
        self.ob_av_on = True
        self.drive_approach()

        self.place_state_grid = None
        self.place_grid_shape = None

        self.FREE = 0
        self.BLOCKED = 1
        self.UNKNOWN = 2

        self.rear_turn_time = 0.0
        self.rear_turn_timeout = 10.0

# #####################################################################################
# ################################### STATEMACHINES ################################### 
# #####################################################################################

    def pickup_state_machine(self):
        twist = Twist()
        
        d = float('inf')

        ####### RANDOM SEARCH UNTIL BLOCK AND BEACONS ARE FOUND################
        in_pickup = (
            self.block_approach_phase == 3 or
            self.arm_sequence_active or
            self.pickup_committed
        )

        if (not self.block_hold and not in_pickup and
            ((self.beacons[0,2] + self.beacons[1,2]) < 48 or len(self.blocks) < 1)
        ):

            if not self.search_mode:
                self.reset_block_approach()
                self.search_mode = True
                self.get_logger().info("ENTERING RANDOM SEARCH")

            self.publish_arm_goal(self.arm_pos[0])

            self.ob_av_on = True
            self.rand_search()
            self.drive_approach()
            return

        ##### With Blocks and Beacons Found We can move on ####################
        elif not self.found_everything:
            self.search_mode = False
            self.get_logger().info("FOUND EVERYTHING")
            self.select_block_switch = True
            self.pick_up_entry = True
            self.found_everything = True
        
        if self.select_block_switch:

            if len(self.blocks) < 1:
                return

            # Pick a block if we do not have one yet
            if self.active_block_idx is None or self.active_block_idx >= len(self.blocks):
                self.active_block_idx, self.goal_x, self.goal_y = self.select_block()

            # Update goal from camera/memory until it is locked
            if not self.goal_locked:
                self.goal_x = self.blocks[self.active_block_idx, 0]
                self.goal_y = self.blocks[self.active_block_idx, 1]

            d = np.sqrt((self.x_pos - self.goal_x)**2 + (self.y_pos - self.goal_y)**2)

            # Once close enough, freeze the last known target position
            if d <= self.goal_lock_dist and not self.goal_locked:
                self.goal_locked = True
                self.get_logger().info("GOAL POSITION LOCKED")

            # Phase 0: normal forward driving with obstacle avoidance
            if self.block_approach_phase == 0:
                self.ob_av_on = True

                if d <= self.turn_start_dist:
                    self.ob_av_on = False
                    self.block_approach_phase = 1
                    self.get_logger().info("STARTING REAR ALIGNMENT")
                    return

                self.drive_approach()
                return

            # Phase 1: rotate in place so rear faces block
            if self.block_approach_phase == 1:
                self.ob_av_on = False

                aligned = self.turn_rear_to_goal()

                if aligned:
                    self.rear_turn_time = 0.0
                    self.block_approach_phase = 2
                    self.get_logger().info("REAR ALIGNED: BACKING UP")
                
                return

            # Phase 2: reverse toward block while holding rear alignment
            if self.block_approach_phase == 2:
                self.ob_av_on = False

                if d <= self.stop_dist:
                    self.block_approach_phase = 3
                    self.get_logger().info("ARRIVED AT BLOCK")
                    self.stop_robot()
                    return

                self.reverse_to_goal()
                return

            # Phase 3: stopped, run arm pickup sequence
            if self.block_approach_phase == 3:
                self.stop_robot()
                self.run_arm_sequence()
                return

    def place_state_machine(self):
        result = self.update_placement_map()

        if result is None:
            self.stop_robot()
            self.get_logger().warn("Placement map failed")
            return

        score_grid, X, Y = result

        state = self.placement_obstacle_mask(X, Y)
        FREE = self.FREE
        BLOCKED = self.BLOCKED
        UNKNOWN = self.UNKNOWN

        free_valid = state == FREE
        unknown_valid = state == UNKNOWN


        # Prefer FREE cells first
        masked_score = np.where(free_valid, score_grid, -np.inf)

        # If no FREE cells exist, allow UNKNOWN cells
        if not np.any(np.isfinite(masked_score)):
            masked_score = np.where(
                unknown_valid,
                score_grid - 0.2,
                -np.inf
            )

        best_idx = np.unravel_index(
            np.argmax(masked_score),
            masked_score.shape
        )

        self.goal_x = X[best_idx]
        self.goal_y = Y[best_idx]

        d = np.sqrt((self.x_pos - self.goal_x)**2 + 
                    (self.y_pos - self.goal_y)**2)

        # Far away: use obstacle avoidance
        if d > 0.5:
            self.ob_av_on = True
            self.drive_approach()
            return

        # Close: turn obstacle avoidance off and do direct approach
        if d > 0.1:
            self.ob_av_on = False
            self.drive_approach()
            return

        # Arrived
        self.stop_robot()
        self.get_logger().info("AT CURRENT BEST PLACEMENT TARGET")

# #####################################################################################
# ################################# SEARCH FUNCTIONS ################################## 
# #####################################################################################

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

    def select_block(self):

        score = np.zeros((len(self.blocks), 1))
        for i in range(len(self.blocks)):
            value = self.per_block_value(i)
            score[i] = value
        
        min_idx = int(np.argmin(score))
        x_block = self.blocks[min_idx,0]
        y_block = self.blocks[min_idx,1]

        return min_idx, x_block, y_block

    def drive_approach(self):
        if self.ob_av_on:
            best_v, best_w = self.ob_av()
        else:
            best_v, best_w = None, None
        
        twist = Twist()
        if best_v is not None and best_w is not None:
            twist.linear.x = best_v
            twist.angular.z = best_w
            # self.get_logger().info('OB AV ON')
        else:
            # fallback (no scan)
            dx = self.goal_x - self.x_pos
            dy = self.goal_y - self.y_pos
            heading = math.atan2(dy, dx)

            heading_error = self.angle_wrap((heading-self.yaw))

            twist.angular.z = np.clip(self.angular_kp * heading_error, -self.max_angular, self.max_angular)
            twist.linear.x = 0.1
            self.get_logger().info('OB AV OFF')

        self.cmd_pub.publish(twist)

# #####################################################################################
# ################################# PICKUP FUNCTIONS ################################## 
# #####################################################################################

    def turn_rear_to_goal(self):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos
        angle_to_goal = math.atan2(dy, dx)

        desired_yaw = self.angle_wrap(angle_to_goal + math.pi)
        yaw_error = self.angle_wrap(desired_yaw - self.yaw)

        if abs(yaw_error) <= self.angle_tolerance:
            self.stop_robot()
            return True

        twist.linear.x = 0.0
        twist.angular.z = np.clip(
            self.angular_kp * yaw_error,
            -self.max_angular,
            self.max_angular
        )

        self.cmd_pub.publish(twist)
        return False

    def reverse_to_goal(self):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos

        angle_to_goal = math.atan2(dy, dx)

        # Rear should keep pointing at the block
        desired_yaw = self.angle_wrap(angle_to_goal + math.pi)
        yaw_error = self.angle_wrap(desired_yaw - self.yaw)

        twist.linear.x = self.backup_speed
        twist.angular.z = np.clip(
            self.angular_kp * yaw_error,
            -self.max_angular,
            self.max_angular
        )

        self.cmd_pub.publish(twist)

    def run_arm_sequence(self):
        if self.arm_sequence_done:
            return

        if not self.arm_sequence_active:
            self.arm_sequence_active = True
            self.arm_pos_count = 0
            self.nudge_done = False
            self.nudge_active = False
            self.nudge_phase = 0
            self.publish_arm_goal(self.arm_pos[self.arm_pos_count])
            self.get_logger().info("STARTING ARM SEQUENCE")
            return

        target = self.arm_pos[self.arm_pos_count]
        total_error = np.sum(np.abs(self.curr_arm_pos - target))

        # Before moving into index 4, do the robot nudge first.
        # Index 4 is "Grabbing block".
        if self.arm_pos_count == 2 and total_error <= self.arm_error_tolerance:
            if not self.nudge_done:
                self.run_pickup_nudge()
                return

        if self.arm_pos_count >= 4:
            self.pickup_committed = True

        if total_error <= self.arm_error_tolerance:
            self.arm_pos_count += 1

            if self.arm_pos_count >= len(self.arm_pos):
                self.arm_sequence_done = True
                self.arm_sequence_active = False
                self.pickup_committed = False
                self.block_hold = True
                self.get_logger().info("ARM SEQUENCE COMPLETE")
                return

            self.publish_arm_goal(self.arm_pos[self.arm_pos_count])
            self.get_logger().info(
                f"ARM MOVING TO STEP {self.arm_pos_count}, error={total_error:.3f}"
            )

    def publish_arm_goal(self, position):
        arm_cmd = JointState()
        arm_cmd.name = ['Larm', 'Rarm', 'pitch', 'gripper']
        arm_cmd.position = position.tolist()
        arm_cmd.velocity = [0.0, 0.0, 0.0, 0.0]
        arm_cmd.effort = [0.0, 0.0, 0.0, 0.0]

        self.arm_pub.publish(arm_cmd)

    def run_pickup_nudge(self):
        twist = Twist()

        # Start nudge
        if not self.nudge_active:
            self.nudge_active = True
            self.nudge_phase = 1
            self.nudge_start_yaw = self.yaw
            self.nudge_target_yaw = self.angle_wrap(self.yaw + self.nudge_angle)
            self.get_logger().info("STARTING PICKUP NUDGE")
            return False

        # Phase 1: turn 10 degrees
        if self.nudge_phase == 1:
            yaw_error = self.angle_wrap(self.nudge_target_yaw - self.yaw)

            if abs(yaw_error) <= self.nudge_tolerance:
                self.stop_robot()
                self.nudge_phase = 2
                self.nudge_target_yaw = self.nudge_start_yaw
                self.get_logger().info("NUDGE RETURNING TO ORIGINAL YAW")
                return False

            twist.angular.z = np.clip(
                self.angular_kp * yaw_error,
                -self.nudge_speed,
                self.nudge_speed
            )
            self.cmd_pub.publish(twist)
            return False

        # Phase 2: return to original yaw
        if self.nudge_phase == 2:
            yaw_error = self.angle_wrap(self.nudge_target_yaw - self.yaw)

            if abs(yaw_error) <= self.nudge_tolerance:
                self.stop_robot()
                self.nudge_done = True
                self.nudge_active = False
                self.get_logger().info("PICKUP NUDGE COMPLETE")
                return True

            twist.angular.z = np.clip(
                self.angular_kp * yaw_error,
                -self.nudge_speed,
                self.nudge_speed
            )
            self.cmd_pub.publish(twist)
            return False

        return False

# #####################################################################################
# ################################ PLACEMENT FUNCTIONS ################################ 
# #####################################################################################

    def update_placement_map(self, alpha=0.8):
        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            return None

        dx = 0.17
        Q_source = 1.0
        Q_sink = 1.0

        x_min = min(A[0], B[0]) - self.map_expantion
        x_max = max(A[0], B[0]) + self.map_expantion
        y_min = min(A[1], B[1]) - self.map_expantion
        y_max = max(A[1], B[1]) + self.map_expantion

        x_cells = np.arange(x_min, x_max + dx, dx)
        y_cells = np.arange(y_min, y_max + dx, dx)

        X, Y = np.meshgrid(x_cells, y_cells)

        dist_A = (X - A[0])**2 + (Y - A[1])**2
        dist_B = (X - B[0])**2 + (Y - B[1])**2

        eps = np.finfo(float).eps
        dist_A = np.maximum(dist_A, eps)
        dist_B = np.maximum(dist_B, eps)

        u = (Q_source / (2 * np.pi)) * (X - A[0]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (X - B[0]) / dist_B

        v = (Q_source / (2 * np.pi)) * (Y - A[1]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (Y - B[1]) / dist_B

        grad_pot = np.sqrt(u**2 + v**2)
        stream_angle = np.abs(np.arctan2(v, u))

        score_grid = alpha * grad_pot - (1.0 - alpha) * stream_angle

        self.place_score_grid = score_grid
        self.place_X = X
        self.place_Y = Y
        self.place_dx = dx

        return score_grid, X, Y

    def placement_obstacle_mask(self, X, Y):
        FREE = self.FREE
        BLOCKED = self.BLOCKED
        UNKNOWN = self.UNKNOWN

        state = np.full(X.shape, UNKNOWN, dtype=np.int8)

        if self.scan_raw is None or len(self.scan_raw) == 0:
            return state

        angles = self.scan_raw[:, 0]
        ranges = self.scan_raw[:, 1]

        # lidar points in robot frame
        lx = 0.15 + ranges * np.cos(angles)
        ly = ranges * np.sin(angles)

        # lidar points in world/odom frame
        wx = self.x_pos + lx * np.cos(self.yaw) - ly * np.sin(self.yaw)
        wy = self.y_pos + lx * np.sin(self.yaw) + ly * np.cos(self.yaw)

        cell_radius = 0.08

        for hit_x, hit_y in zip(wx, wy):
            # mark lidar hit as blocked
            hit_dist = np.sqrt((X - hit_x)**2 + (Y - hit_y)**2)
            state[hit_dist < cell_radius] = BLOCKED

            # mark cells between robot and lidar hit as free
            vx = hit_x - self.x_pos
            vy = hit_y - self.y_pos
            hit_range = np.sqrt(vx**2 + vy**2)

            if hit_range < 1e-6:
                continue

            ux = vx / hit_range
            uy = vy / hit_range

            rel_x = X - self.x_pos
            rel_y = Y - self.y_pos

            along = rel_x * ux + rel_y * uy
            side = np.abs(rel_x * uy - rel_y * ux)

            free_mask = (
                (along > 0.0) &
                (along < hit_range - cell_radius) &
                (side < cell_radius)
            )

            state[free_mask & (state != BLOCKED)] = FREE

        # Initialize persistent memory if needed
        if self.place_state_grid is None or self.place_grid_shape != state.shape:
            self.place_state_grid = state.copy()
            self.place_grid_shape = state.shape
        else:
            # BLOCKED is sticky: once blocked, always blocked
            blocked_memory = self.place_state_grid == self.BLOCKED

            # Update non-blocked cells normally
            self.place_state_grid[~blocked_memory] = state[~blocked_memory]

            # Restore old blocked cells
            self.place_state_grid[blocked_memory] = self.BLOCKED

        return self.place_state_grid

        return state

    def per_block_value(self, i, alpha = 0.8):
        px = self.blocks[i,0]
        py = self.blocks[i,1]

        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        Q_source = 1.0
        Q_sink   = 1.0

        dist_A = max((px - A[0])**2 + (py - A[1])**2, np.finfo(float).eps)
        dist_B = max((px - B[0])**2 + (py - B[1])**2, np.finfo(float).eps)

        u = (Q_source / (2 * np.pi)) * (px - A[0]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (px - B[0]) / dist_B

        v = (Q_source / (2 * np.pi)) * (py - A[1]) / dist_A \
        - (Q_sink   / (2 * np.pi)) * (py - B[1]) / dist_B

        grad_pot = np.sqrt(u**2 + v**2)
        stream   = abs(np.arctan2(v, u))

        value = alpha * grad_pot - (1 - alpha) * stream

        return value

# #####################################################################################
# ################################ GENERAL FUNCTIONS ################################## 
# #####################################################################################

    def reset_block_approach(self):
        self.stop_robot()
        self.block_approach_phase = 0
        self.active_block_idx = None
        self.goal_locked = False
        self.rear_align_done = False
        self.align_rear_to_goal_switch = False
        self.select_block_switch = False
        self.found_everything = False
        self.ob_av_on = True
        self.pick_up_switch = False
        self.pick_up_entry = False
        self.arm_move = False
        self.block_hold = False
        self.arm_pos_count = 0
        self.rand_search_triggered = False
        self.arm_sequence_active = False
        self.arm_sequence_done = False  
        self.pickup_committed = False
        self.nudge_active = False
        self.nudge_done = False
        self.nudge_phase = 0
        self.place_lock = False
        self.rear_turn_time = 0.0

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

# #####################################################################################
# ############################### OBSTACLE AVOIDANCE ################################## 
# #####################################################################################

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

        # self.get_logger().info(
        #     f"[DWA] scan min after filter: {np.min(ranges):.3f}, points: {len(ranges)}"
        # )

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

        # self.get_logger().info(
        #     f"[DWA] best_v: {best_v:.3f}, best_w: {best_w:.3f}, score: {best_score:.3f}"
        # )
        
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
# ############################### Basic Calculations ################################## 
# #####################################################################################

    def angle_wrap(self, angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

# #####################################################################################
# ##################################### CALLBACKS ##################################### 
# #####################################################################################

    def aruco_callback(self, msg):
        if not msg.marker_ids:
            return

        markers_seen = []

        for i in range(len(msg.marker_ids)):
            q = msg.poses[i].orientation
            matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
            mark_yaw = math.atan2(matrix[1, 0], matrix[0, 0])

            raw_x = msg.poses[i].position.x + 0.0762 * math.cos(mark_yaw)
            raw_y = msg.poses[i].position.y + 0.0762 * math.sin(mark_yaw)

            dist = math.sqrt(raw_x**2 + raw_y**2)
            phi = math.atan2(raw_y, raw_x) + self.corr_yaw

            corrected_x = self.x_pos + math.cos(phi) * dist
            corrected_y = self.y_pos + math.sin(phi) * dist

            marker_id = msg.marker_ids[i]

            # Block marker
            if marker_id == 24:
                markers_seen.append([
                    corrected_x,
                    corrected_y,
                    self.block_memory,
                    0.0
                ])

            # Beacon A
            elif marker_id == 42:
                self.beacons[0, 0] = corrected_x
                self.beacons[0, 1] = corrected_y
                self.beacons[0, 2] = marker_id

            # Beacon B
            elif marker_id == 47:
                self.beacons[1, 0] = corrected_x
                self.beacons[1, 1] = corrected_y
                self.beacons[1, 2] = marker_id

        if len(markers_seen) == 0:
            # Age pending candidates if no block markers were seen this callback
            new_pending = []
            for p in self.pending_blocks:
                p[5] += 1
                if p[5] <= self.max_missed:
                    new_pending.append(p)
            self.pending_blocks = new_pending
            return

        markers_seen = np.array(markers_seen).reshape(-1, 4)

        # First, update confirmed blocks directly
        unconfirmed_seen = []

        for m in markers_seen:
            if len(self.blocks) > 0:
                distances = np.sqrt((m[0] - self.blocks[:, 0])**2 + 
                                    (m[1] - self.blocks[:, 1])**2)

                close_mask = distances < self.block_radius

                if np.any(close_mask):
                    # Smooth/update existing confirmed block
                    self.blocks[close_mask, 0] = 0.7 * self.blocks[close_mask, 0] + 0.3 * m[0]
                    self.blocks[close_mask, 1] = 0.7 * self.blocks[close_mask, 1] + 0.3 * m[1]
                    self.blocks[close_mask, 2] = m[2]
                    self.blocks[close_mask, 3] = m[3]
                    continue

            # Not close to a confirmed block, so treat as pending
            unconfirmed_seen.append(m)

        # Age all pending candidates
        for p in self.pending_blocks:
            p[5] += 1

        # Match new sightings to pending candidates
        for m in unconfirmed_seen:
            matched = False

            for p in self.pending_blocks:
                d = math.sqrt((m[0] - p[0])**2 + (m[1] - p[1])**2)

                if d < self.pending_radius:
                    # Smooth candidate position
                    p[0] = 0.7 * p[0] + 0.3 * m[0]
                    p[1] = 0.7 * p[1] + 0.3 * m[1]
                    p[2] = m[2]
                    p[3] = m[3]
                    p[4] += 1      # hit count
                    p[5] = 0       # missed count reset
                    matched = True
                    break

            if not matched:
                # [x, y, memory, flag, hits, missed]
                self.pending_blocks.append([
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    1,
                    0
                ])

        # Promote stable pending blocks to confirmed blocks
        still_pending = []

        for p in self.pending_blocks:
            x, y, mem, flag, hits, missed = p

            if hits >= self.confirm_hits:
                new_block = np.array([[x, y, mem, flag]])

                if len(self.blocks) == 0:
                    self.blocks = new_block
                else:
                    self.blocks = np.vstack([self.blocks, new_block])

                self.get_logger().info(
                    f"Confirmed new block at x={x:.2f}, y={y:.2f}, hits={hits}"
                )

            elif missed <= self.max_missed:
                still_pending.append(p)

        self.pending_blocks = still_pending

    def odom_callback(self, msg):
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        # Convert quaternion to a rotation matrix and extract yaw
        matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0]) 
        # self.get_logger().info(str(self.yaw))

        self.corr_yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi

        if not self.block_hold:
            self.pickup_state_machine()
        if self.block_hold:
            self.place_state_machine()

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

        in_pickup = (
            self.block_approach_phase == 3 or
            self.arm_sequence_active or
            self.pickup_committed or
            self.nudge_active
        )

        # Freeze block memory during pickup/nudge so the target cannot disappear
        if not in_pickup:
            for i in range(len(self.blocks) - 1, -1, -1):
                self.blocks[i, 2] -= 1.0
                if self.blocks[i, 2] <= 0.0:
                    self.blocks = np.delete(self.blocks, i, axis=0)
        
        # Rear alignment watchdog
        if self.block_approach_phase == 1 and not self.block_hold:
            self.rear_turn_time += 1.0

            if self.rear_turn_time >= self.rear_turn_timeout:
                self.get_logger().warn("Rear alignment timeout, restarting block search")
                self.rear_turn_time = 0.0
                self.reset_block_approach()
                return
        else:
            self.rear_turn_time = 0.0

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



################################################################
# Maybe add a check that whenever the robot is angle matches with 0 or +/- pi with the angle made by self xy and block xy 
# This should also check for distance. It should not kill it if the robot is more than 2meters away from block xy
# If the robot can see/confirm the block existance keep the block in memory
# If the robot does not see the block imediatly delete it from memory. 