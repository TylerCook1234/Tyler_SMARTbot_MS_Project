import rclpy
from rclpy.node import Node

from ros2_aruco_interfaces.msg import ArucoMarkers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy

import math
import numpy as np
from tf_transformations import quaternion_matrix


class SeenArucoDriver(Node):
    def __init__(self):
        super().__init__('seen_aruco_driver_simple')

        self.aruco_sub = self.create_subscription(
            ArucoMarkers,
            '/smartbot9/seen_hexes',
            self.aruco_callback,
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            '/smartbot9/odom',
            self.odom_callback,
            10
        )

        self.arm_pos_sub = self.create_subscription(
            JointState,
            '/smartbot9/joint_states',
            self.joint_callback,
            10
        )

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            depth=10
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            '/smartbot9/scan',
            self.scan_callback,
            qos
        )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(
            JointState,
            '/smartbot9/manipulator_goal_joints',
            10
        )

        self.create_timer(1.0, self.time_keeper)

        # ----------------------------
        # Motion settings
        # ----------------------------
        self.max_linear = 0.08
        self.max_angular = 0.4
        self.angular_kp = 0.8
        self.drive_kp = 0.6

        self.angle_tolerance = 0.04
        self.position_tolerance = 0.10

        self.turn_start_dist = 0.60
        self.stop_dist = 0.20
        self.backup_speed = -0.04

        # ----------------------------
        # Robot pose
        # ----------------------------
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0
        self.corr_yaw = 0.0

        # ----------------------------
        # World objects
        # ----------------------------
        self.block_memory = 15.0
        self.blocks = np.empty((0, 4))
        self.beacons = np.zeros((2, 3))
        self.scan_raw = np.empty((0, 2))

        self.pending_blocks = []
        self.confirm_hits = 5
        self.pending_radius = 0.20
        self.block_radius = 0.25
        self.max_missed = 4

        # ----------------------------
        # Arm
        # ----------------------------
        self.curr_arm_pos = np.zeros(4)
        self.curr_arm_vel = np.zeros(4)
        self.arm_error_tolerance = 0.15
        self.arm_pos_count = 0
        self.arm_sequence_active = False
        self.arm_sequence_done = False

        self.arm_pos = np.array([
            [0, -0.78539, 0.78539, 0.0],          # stow without block
            [0.0, 0.0, 0.0, 0.0],                 # step 1
            [0.0, 0.78539, 1.39626, 0.0],         # step 2
            [-0.31415, 1.11701, 1.25664, 0.0],    # step 3
            [-0.31415, 1.11701, 1.25664, -1.0],   # grab
            [0.0, 0.78539, 1.39626, -1.0],        # lift
            [0.78539, -0.78539, 0.87266, -1.0]    # stow with block
        ])

        # ----------------------------
        # Placement grid
        # ----------------------------

        self.goal_x = 0.0
        self.goal_y = 0.0

        self.active_block_idx = None
        self.block_hold = False     

        self.occ_X = None
        self.occ_Y = None
        self.occ_state = None
        self.occ_shape = None

        self.occ_dx = 0.18
        self.occ_hit_radius = 0.09
        self.occ_ray_radius = 0.1

        self.FREE = 0
        self.BLOCKED = 1
        self.UNKNOWN = 2

        self.placement_mapping_active = False

        self.map_expansion = 1.0

        self.scan_turn_active = False
        self.scan_turn_start_yaw = 0.0
        self.scan_turn_last_yaw = 0.0
        self.scan_turn_accum = 0.0

        self.scan_turn_target = math.radians(360.0)
        self.scan_turn_speed = 0.20

        self.occ_conf = None
        self.occ_conf_max = 5
        self.occ_blocked_thresh = 2

        self.placement_map_dirty = True

        self.selected_place_x = None
        self.selected_place_y = None
        self.selected_place_S = None
        self.selected_place_T = None
        self.selected_place_score = None

        self.selected_approach_x = None
        self.selected_approach_y = None
        self.selected_approach_theta = None
        self.selected_approach_label = None

        self.placement_approach_dist = 0.7
        self.robot_clearance_radius = 0.25

        self.place_neighbor_type = None
        self.place_neighbor_id = None
        self.place_neighbor_x = None
        self.place_neighbor_y = None
        self.place_neighbor_S = None
        self.place_neighbor_T = None
        self.place_neighbor_dist = None

        self.place_neighbor_snap_tol = 0.13

        self.latest_visible_markers = []

        self.visible_marker_touch_min = 0.12
        self.visible_marker_touch_max = 0.42
        self.visible_marker_facing_tol = math.radians(35.0)

        self.final_track_dist = 0.50
        self.final_track_dist_tol = 0.03
        self.final_track_angle_tol = math.radians(4.0)

        self.final_track_linear_kp = 0.35
        self.final_track_angular_kp = 0.8

        self.final_track_done = False

        self.place_backup_dist = 0.12
        self.place_backup_speed = -0.025
        self.place_backup_start_x = None
        self.place_backup_start_y = None

        self.arm_reverse_active = False
        self.arm_reverse_index = 4   # grab position

        self.visible_marker_memory = []
        self.visible_marker_max_missed = 8
        self.visible_marker_match_radius = 0.20


        # ----------------------------
        # Main state machine
        # ----------------------------
        self.state = "WAIT_FOR_OBJECTS"

        self.publish_arm_goal(self.arm_pos[0])
        self.get_logger().info("Simple driver started. Waiting for both beacons and one block.")


# #####################################################################################
# ################################### MAIN STATE MACHINE ###############################
# #####################################################################################

    def main_state_machine(self):
        if self.state == "WAIT_FOR_OBJECTS":
            self.stop_robot()
            self.publish_arm_goal(self.arm_pos[0])

            if self.have_beacons_and_block():
                self.active_block_idx, self.goal_x, self.goal_y = self.select_block()
                self.state = "DRIVE_TO_BLOCK"
                self.get_logger().info("Found beacons and block. Driving to selected block.")

            return

        if self.state == "DRIVE_TO_BLOCK":
            d = self.distance_to_goal()

            if d <= self.turn_start_dist:
                self.state = "TURN_REAR_TO_BLOCK"
                self.get_logger().info("Close to block. Turning rear toward block.")
                return

            self.drive_to_goal_with_ob_av()
            return

        if self.state == "TURN_REAR_TO_BLOCK":
            if self.turn_rear_to_goal():
                self.state = "BACK_TO_BLOCK"
                self.get_logger().info("Rear aligned. Backing into block.")
            return

        if self.state == "BACK_TO_BLOCK":
            d = self.distance_to_goal()

            if d <= self.stop_dist:
                self.stop_robot()
                self.state = "PICKUP_BLOCK"
                self.get_logger().info("At block. Starting pickup.")
                return

            self.reverse_to_goal()
            return

        if self.state == "PICKUP_BLOCK":
            self.stop_robot()
            self.run_arm_sequence()

            if self.arm_sequence_done:
                self.block_hold = True
                self.remove_picked_up_block_from_memory()
                self.placement_mapping_active = True
                self.reset_placement_occupancy_grid()

                self.set_goal_to_beacon_midpoint()

                self.state = "DRIVE_TO_MAPPING_TEST_POINT"
                self.get_logger().info(
                    "Block picked up. Driving to beacon midpoint for placement mapping test."
                )

            return

        if self.state == "DRIVE_TO_MAPPING_TEST_POINT":
            d = self.distance_to_goal()

            if d <= self.position_tolerance:
                self.stop_robot()
                self.state = "SCAN_TURN_FOR_MAPPING_TEST"
                self.scan_turn_active = False
                self.get_logger().info("Reached beacon midpoint. Starting scan turn.")
                return

            self.drive_to_goal_with_ob_av()
            return

        if self.state == "SCAN_TURN_FOR_MAPPING_TEST":
            if self.mapping_scan_turn_step():
                self.state = "PRINT_PLACEMENT_MAPPING_TEST"
                self.get_logger().info("Scan turn finished. Printing placement map test.")
            return


        if self.state == "PRINT_PLACEMENT_MAPPING_TEST":
            self.stop_robot()
            self.log_world_as_ST("Robot mapping test stop", self.x_pos, self.y_pos)
            self.print_placement_mapping_test()
            self.print_valid_placement_candidates()
            self.choose_best_valid_placement_cell()
            self.choose_safe_placement_approach()
            self.placement_mapping_active = True

            if self.selected_approach_x is not None:
                self.goal_x = self.selected_approach_x
                self.goal_y = self.selected_approach_y
                self.state = "DRIVE_TO_SELECTED_APPROACH"
            else:
                self.state = "BLOCK_PICKED_UP"

            return


        if self.state == "BLOCK_PICKED_UP":
            self.stop_robot()
            return

        if self.state == "DRIVE_TO_SELECTED_APPROACH":
            d = self.distance_to_goal()

            if d <= self.position_tolerance:
                self.stop_robot()
                self.log_world_as_ST("Robot stopped at selected approach", self.x_pos, self.y_pos)
                self.log_world_as_ST("Selected placement", self.selected_place_x, self.selected_place_y)
                self.log_world_as_ST("Selected approach", self.selected_approach_x, self.selected_approach_y)
                self.placement_mapping_active = False

                self.state = "TURN_REAR_TO_SELECTED_PLACEMENT"
                self.get_logger().info("Reached selected placement approach. Turning rear toward placement.")
                return

            self.drive_to_goal_with_ob_av()
            return

        if self.state == "TURN_REAR_TO_SELECTED_PLACEMENT":
            if self.turn_rear_to_selected_placement():
                self.log_selected_placement_alignment_error()

                self.find_visible_placement_neighbor()
                self.log_rear_aruco_alignment_target()

                self.state = "HOLD_FOR_REAR_ARUCO_ALIGNMENT"
                self.get_logger().info(
                    "Rear aligned toward placement. Holding for rear ArUco alignment."
                )
            return

        if self.state == "HOLD_FOR_REAR_ARUCO_ALIGNMENT":
            self.state = "DRIVE_TO_TRACKED_BLOCK_STANDOFF"
            self.get_logger().info(
                "Starting final standoff approach to visible placement neighbor."
            )
            return

        if self.state == "DRIVE_TO_TRACKED_BLOCK_STANDOFF":
            if self.drive_to_tracked_block_standoff():
                self.stop_robot()
                self.publish_arm_goal(self.arm_pos[5])  # lift position
                self.state = "FINAL_LIFT_HOLD"
                self.get_logger().info(
                    "Reached 0.50 m standoff from placed block center. Moving arm to lift position."
                )
            return

        if self.state == "FINAL_LIFT_HOLD":
            self.stop_robot()
            self.publish_arm_goal(self.arm_pos[5])

            target = self.arm_pos[5]
            total_error = np.sum(np.abs(self.curr_arm_pos - target))

            if total_error <= self.arm_error_tolerance:
                self.publish_arm_goal(self.arm_pos[2])  # grab position
                self.state = "MOVE_ARM_TO_PLACE_GRAB"
                self.get_logger().info("Arm reached lift. Moving arm to grab position.")

            return

        if self.state == "MOVE_ARM_TO_PLACE_GRAB":
            self.stop_robot()
            self.publish_arm_goal(self.arm_pos[2])

            target = self.arm_pos[2]
            total_error = np.sum(np.abs(self.curr_arm_pos - target))

            if total_error <= self.arm_error_tolerance:
                self.place_backup_start_x = self.x_pos
                self.place_backup_start_y = self.y_pos
                self.state = "PLACE_BACKUP_014M"
                self.get_logger().info("Arm reached grab. Backing up 0.14 m.")

            return

        if self.state == "PLACE_BACKUP_014M":
            if self.backup_after_place_step():
                self.stop_robot()
                self.arm_reverse_active = False
                self.arm_reverse_index = 2
                self.state = "REVERSE_ARM_TO_ZERO"
                self.get_logger().info("Backup complete. Reversing arm sequence to zero.")
            return

        if self.state == "REVERSE_ARM_TO_ZERO":
            self.stop_robot()

            if self.run_arm_reverse_to_zero():
                self.state = "PLACEMENT_DONE"
                self.get_logger().info("Placement sequence complete. Arm returned to zero.")

            return

        if self.state == "PLACEMENT_DONE":
            self.stop_robot()
            return

# #####################################################################################
# ################################### PICKUP FUNCTIONS ################################
# #####################################################################################

    def select_block(self):
        best_idx = 0
        best_score = float("inf")

        for i in range(len(self.blocks)):
            score = self.per_block_value(i)

            if score < best_score:
                best_score = score
                best_idx = i

        return best_idx, self.blocks[best_idx, 0], self.blocks[best_idx, 1]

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
            self.publish_arm_goal(self.arm_pos[self.arm_pos_count])
            self.get_logger().info("Starting arm sequence.")
            return

        target = self.arm_pos[self.arm_pos_count]
        total_error = np.sum(np.abs(self.curr_arm_pos - target))

        if total_error <= self.arm_error_tolerance:
            self.arm_pos_count += 1

            if self.arm_pos_count >= len(self.arm_pos):
                self.arm_sequence_done = True
                self.arm_sequence_active = False
                self.get_logger().info("Arm sequence complete.")
                return

            self.publish_arm_goal(self.arm_pos[self.arm_pos_count])
            self.get_logger().info(f"Arm moving to step {self.arm_pos_count}")

    def publish_arm_goal(self, position):
        arm_cmd = JointState()
        arm_cmd.name = ['Larm', 'Rarm', 'pitch', 'gripper']
        arm_cmd.position = position.tolist()
        arm_cmd.velocity = [0.0, 0.0, 0.0, 0.0]
        arm_cmd.effort = [0.0, 0.0, 0.0, 0.0]

        self.arm_pub.publish(arm_cmd)

# #####################################################################################
# ################################ PLACEMENT FUNCTIONS ################################
# #####################################################################################

    def per_block_value(self, i, alpha=0.8):
        px = self.blocks[i, 0]
        py = self.blocks[i, 1]

        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        Q_source = 1.0
        Q_sink = 1.0

        dist_A = max((px - A[0]) ** 2 + (py - A[1]) ** 2, np.finfo(float).eps)
        dist_B = max((px - B[0]) ** 2 + (py - B[1]) ** 2, np.finfo(float).eps)

        u = (Q_source / (2 * np.pi)) * (px - A[0]) / dist_A \
            - (Q_sink / (2 * np.pi)) * (px - B[0]) / dist_B

        v = (Q_source / (2 * np.pi)) * (py - A[1]) / dist_A \
            - (Q_sink / (2 * np.pi)) * (py - B[1]) / dist_B

        grad_pot = np.sqrt(u ** 2 + v ** 2)
        stream = abs(np.arctan2(v, u))

        return alpha * grad_pot - (1.0 - alpha) * stream

    def update_placement_value_map(self, alpha=0.8):
        """
        Generate the placement value map between beacon 42 and beacon 47.

        Calculations stay in world/odom X/Y.
        S/T are generated only to make the grid aligned to the beacon line
        and easier to log/debug.
        """

        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            return None

        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        dx = 0.17
        Q_source = 1.0
        Q_sink = 1.0

        AB = B - A
        AB_len = np.linalg.norm(AB)

        if AB_len < 1e-6:
            return None

        ab_hat = AB / AB_len
        perp_hat = np.array([-ab_hat[1], ab_hat[0]])

        # Only generate cells between the beacons in S.
        # Expand sideways in T.
        beacon_exclusion = 0.35  # tune, should be at least beacon/block radius

        if AB_len <= 2.0 * beacon_exclusion:
            return None

        s_cells = np.arange(beacon_exclusion, AB_len - beacon_exclusion + dx, dx)

        t_cells = np.arange(-self.map_expansion, self.map_expansion + dx, dx)

        S, T = np.meshgrid(s_cells, t_cells)

        # Convert S/T grid to world/odom coordinates.
        X = A[0] + S * ab_hat[0] + T * perp_hat[0]
        Y = A[1] + S * ab_hat[1] + T * perp_hat[1]

        dist_A = (X - A[0]) ** 2 + (Y - A[1]) ** 2
        dist_B = (X - B[0]) ** 2 + (Y - B[1]) ** 2

        eps = np.finfo(float).eps
        dist_A = np.maximum(dist_A, eps)
        dist_B = np.maximum(dist_B, eps)

        u = (Q_source / (2 * np.pi)) * (X - A[0]) / dist_A \
            - (Q_sink / (2 * np.pi)) * (X - B[0]) / dist_B

        v = (Q_source / (2 * np.pi)) * (Y - A[1]) / dist_A \
            - (Q_sink / (2 * np.pi)) * (Y - B[1]) / dist_B

        grad_pot = np.sqrt(u ** 2 + v ** 2)

        beacon_angle = math.atan2(ab_hat[1], ab_hat[0])
        stream_world_angle = np.arctan2(v, u)
        stream_angle_error = np.abs(
            np.vectorize(self.angle_wrap)(stream_world_angle - beacon_angle)
        )

        score_grid = alpha * grad_pot - (1.0 - alpha) * stream_angle_error

        self.place_score_grid = score_grid
        self.place_X = X
        self.place_Y = Y

        # Stored only for debugging/logging.
        self.place_S = S
        self.place_T = T
        self.place_dx = dx
        self.place_AB_len = AB_len
        self.place_theta = beacon_angle

        self.get_logger().info(
            f"Placement value map updated: "
            f"AB_len={AB_len:.2f}, "
            f"theta={math.degrees(beacon_angle):.1f} deg, "
            f"shape={score_grid.shape}"
        )

        return score_grid, X, Y
    
    def update_lidar_occupancy_grid(self):
        if (
            self.placement_map_dirty or
            not hasattr(self, "place_X") or
            not hasattr(self, "place_Y") or
            not hasattr(self, "place_score_grid")
        ):
            result = self.update_placement_value_map()

            if result is None:
                return False

            self.placement_map_dirty = False

        X = self.place_X
        Y = self.place_Y

        current = np.full(X.shape, self.UNKNOWN, dtype=np.int8)

        if self.scan_raw is None or len(self.scan_raw) == 0:
            return False

        angles = self.scan_raw[:, 0]
        ranges = self.scan_raw[:, 1]

        lidar_x_offset = 0.15

        lx = lidar_x_offset + ranges * np.cos(angles)
        ly = ranges * np.sin(angles)

        wx = self.x_pos + lx * math.cos(self.yaw) - ly * math.sin(self.yaw)
        wy = self.y_pos + lx * math.sin(self.yaw) + ly * math.cos(self.yaw)

        for hit_x, hit_y in zip(wx, wy):
            hit_dist = np.sqrt((X - hit_x) ** 2 + (Y - hit_y) ** 2)
            hit_mask = hit_dist <= self.occ_hit_radius
            current[hit_mask] = self.BLOCKED

            vx = hit_x - self.x_pos
            vy = hit_y - self.y_pos
            hit_range = math.sqrt(vx ** 2 + vy ** 2)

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
                (along < hit_range - self.occ_hit_radius) &
                (side <= self.occ_ray_radius)
            )

            # Do not let free ray cells overwrite hit cells in this single scan.
            current[free_mask & (current != self.BLOCKED)] = self.FREE

        # --------------------------------------------------
        # Confidence-based occupancy memory
        # --------------------------------------------------
        if self.occ_conf is None or self.occ_shape != current.shape:
            self.occ_conf = np.zeros(current.shape, dtype=np.int8)

        hit_mask = current == self.BLOCKED
        free_mask = current == self.FREE

        # Hits increase blocked confidence.
        self.occ_conf[hit_mask] += 2

        # Free rays decrease blocked confidence.
        self.occ_conf[free_mask] -= 1

        self.occ_conf = np.clip(
            self.occ_conf,
            0,
            self.occ_conf_max
        )

        self.occ_state = np.full(current.shape, self.UNKNOWN, dtype=np.int8)

        self.occ_state[self.occ_conf == 0] = self.FREE
        self.occ_state[self.occ_conf >= self.occ_blocked_thresh] = self.BLOCKED

        self.occ_X = X
        self.occ_Y = Y
        self.occ_shape = current.shape

        return True

    def reset_placement_occupancy_grid(self):
        self.occ_state = None
        self.occ_X = None
        self.occ_Y = None
        self.occ_shape = None
        self.occ_conf = None
        self.placement_map_dirty = True
        self.get_logger().info("Placement occupancy grid reset.")

    def set_goal_to_beacon_midpoint(self):
        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            self.get_logger().warn("Cannot set midpoint goal: beacons not visible.")
            return False

        self.goal_x = 0.5 * (self.beacons[0, 0] + self.beacons[1, 0])
        self.goal_y = 0.5 * (self.beacons[0, 1] + self.beacons[1, 1])

        self.get_logger().info(
            f"Mapping test midpoint goal: x={self.goal_x:.2f}, y={self.goal_y:.2f}"
        )

        self.log_world_as_ST("Mapping test midpoint goal", self.goal_x, self.goal_y)
        return True

    def structural_adjacency_mask(self):
        """
        Returns a boolean mask the same shape as place_S/place_T.

        True means this placement cell is touching either:
        - beacon 42
        - beacon 47
        - a remembered block

        This is NOT a score. It is only valid / invalid.
        """

        if not hasattr(self, "place_S") or not hasattr(self, "place_T"):
            return None

        mask = np.zeros(self.place_S.shape, dtype=bool)

        dx = self.occ_dx
        tol = dx * 0.45

        adjacency_points = []

        # Beacon-side legal rows based on the actual generated map.
        # Since we exclude cells too close to the beacons, S=0 and S=AB_len
        # may not exist in the placement grid anymore.
        first_S = float(np.min(self.place_S))
        last_S = float(np.max(self.place_S))

        # Beacon A-side valid cells
        adjacency_points.extend([
            (first_S, 0.0),
            (first_S, dx),
            (first_S, -dx),
        ])

        # Beacon B-side valid cells
        adjacency_points.extend([
            (last_S, 0.0),
            (last_S, dx),
            (last_S, -dx),
        ])

        # Existing remembered blocks.
        # For now, treat every remembered block as physical structure.
        # Later we can split this into "grid block" vs "non-grid obstacle" again.
        for i in range(len(self.blocks)):
            st = self.world_to_ST_for_log(self.blocks[i, 0], self.blocks[i, 1])

            if st is None:
                continue

            block_S, block_T = st

            S_snap = round(block_S / dx) * dx
            T_snap = round(block_T / dx) * dx

            adjacency_points.extend([
                (S_snap + dx, T_snap),
                (S_snap - dx, T_snap),
                (S_snap, T_snap + dx),
                (S_snap, T_snap - dx),
            ])

        for adj_S, adj_T in adjacency_points:
            dS = self.place_S - adj_S
            dT = self.place_T - adj_T

            near = np.sqrt(dS ** 2 + dT ** 2) <= dx * 0.75

            mask |= near

        return mask

    def choose_best_valid_placement_cell(self):
        adjacent = self.structural_adjacency_mask()

        if adjacent is None or self.occ_state is None:
            return None

        valid = (
            (self.occ_state == self.FREE) &
            adjacent
        )

        if not np.any(valid):
            self.get_logger().warn("No valid placement cell available.")
            return None

        masked_score = np.where(valid, self.place_score_grid, -np.inf)
        idx = np.unravel_index(np.argmax(masked_score), masked_score.shape)

        self.selected_place_x = float(self.place_X[idx])
        self.selected_place_y = float(self.place_Y[idx])
        self.selected_place_S = float(self.place_S[idx])
        self.selected_place_T = float(self.place_T[idx])
        self.selected_place_score = float(self.place_score_grid[idx])

        self.get_logger().info(
            f"SELECTED PLACEMENT STORED: "
            f"world=({self.selected_place_x:.2f}, {self.selected_place_y:.2f}), "
            f"ST=({self.selected_place_S:.2f}, {self.selected_place_T:.2f}), "
            f"score={self.selected_place_score:.3f}"
        )

        return (
            self.selected_place_x,
            self.selected_place_y,
            self.selected_place_S,
            self.selected_place_T,
            self.selected_place_score
        )

    def choose_safe_placement_approach(self):
        if self.selected_place_x is None or self.selected_place_y is None:
            self.get_logger().warn("No selected placement available for approach.")
            return None

        if self.occ_state is None:
            self.get_logger().warn("No occupancy grid available for approach check.")
            return None

        # Rebuild beacon direction from current map.
        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        AB = B - A
        AB_len = np.linalg.norm(AB)

        if AB_len < 1e-6:
            return None

        ab_hat = AB / AB_len
        perp_hat = np.array([-ab_hat[1], ab_hat[0]])

        approach_options = [
            ("+S",  ab_hat),
            ("-S", -ab_hat),
            ("+T",  perp_hat),
            ("-T", -perp_hat),
        ]

        best = None

        for label, vec in approach_options:
            approach_x = self.selected_place_x + self.placement_approach_dist * vec[0]
            approach_y = self.selected_place_y + self.placement_approach_dist * vec[1]

            # Robot should face from approach pose toward placement cell.
            approach_theta = math.atan2(
                self.selected_place_y - approach_y,
                self.selected_place_x - approach_x
            )

            dist_to_cells = np.sqrt(
                (self.place_X - approach_x) ** 2 +
                (self.place_Y - approach_y) ** 2
            )

            robot_body_mask = dist_to_cells <= self.robot_clearance_radius

            blocked_overlap = np.any(
                robot_body_mask & (self.occ_state == self.BLOCKED)
            )

            unknown_overlap = np.any(
                robot_body_mask & (self.occ_state == self.UNKNOWN)
            )

            if blocked_overlap:
                self.get_logger().info(
                    f"Approach {label} rejected: robot body overlaps BLOCKED cell."
                )
                continue

            # For now reject unknown too. Later we can relax this if needed.
            if unknown_overlap:
                self.get_logger().info(
                    f"Approach {label} rejected: robot body overlaps UNKNOWN cell."
                )
                continue

            # Convert approach point to S/T so we can score cross-axis alignment.
            approach_st = self.world_to_ST_for_log(approach_x, approach_y)

            if approach_st is None:
                continue

            approach_S, approach_T = approach_st

            travel_dist = math.sqrt(
                (approach_x - self.x_pos) ** 2 +
                (approach_y - self.y_pos) ** 2
            )

            # For +/-S approaches, the robot should be very well lined up in T.
            # For +/-T approaches, the robot should be very well lined up in S.
            if label in ["+S", "-S"]:
                cross_axis_error = abs(approach_T - self.selected_place_T)
            else:
                cross_axis_error = abs(approach_S - self.selected_place_S)

            # Strongly prefer cross-axis precision over shorter travel distance.
            approach_score = (
                5.0 * cross_axis_error +
                0.5 * travel_dist
            )

            self.get_logger().info(
                f"Approach {label} accepted: "
                f"approach_ST=({approach_S:.2f}, {approach_T:.2f}), "
                f"cross_axis_error={cross_axis_error:.3f}, "
                f"travel_dist={travel_dist:.2f}, "
                f"score={approach_score:.3f}"
            )

            if best is None or approach_score < best["score"]:
                best = {
                    "label": label,
                    "x": approach_x,
                    "y": approach_y,
                    "theta": approach_theta,
                    "travel_dist": travel_dist,
                    "cross_axis_error": cross_axis_error,
                    "score": approach_score
                }

        if best is None:
            self.get_logger().warn("No safe placement approach found.")
            return None

        self.selected_approach_x = best["x"]
        self.selected_approach_y = best["y"]
        self.selected_approach_theta = best["theta"]
        self.selected_approach_label = best["label"]

        self.get_logger().info(
            f"SELECTED APPROACH: {best['label']} side, "
            f"world=({best['x']:.2f}, {best['y']:.2f}), "
            f"theta={math.degrees(best['theta']):.1f} deg, "
            f"travel_dist={best['travel_dist']:.2f}, "
            f"cross_axis_error={best['cross_axis_error']:.3f}, "
            f"score={best['score']:.3f}"
        )

        self.log_world_as_ST(
            "Selected approach",
            self.selected_approach_x,
            self.selected_approach_y
        )

        return best

    def remove_picked_up_block_from_memory(self, radius=0.25):
        if self.active_block_idx is None:
            self.get_logger().warn("No active block index available for memory removal.")
            return

        if len(self.blocks) == 0:
            return

        pickup_x = float(self.blocks[self.active_block_idx, 0])
        pickup_y = float(self.blocks[self.active_block_idx, 1])

        keep = []
        removed = 0

        for block in self.blocks:
            d = math.sqrt(
                (block[0] - pickup_x) ** 2 +
                (block[1] - pickup_y) ** 2
            )

            if d <= radius:
                removed += 1
            else:
                keep.append(block)

        if len(keep) == 0:
            self.blocks = np.empty((0, 4))
        else:
            self.blocks = np.array(keep)

        self.active_block_idx = None

        self.get_logger().info(
            f"Removed {removed} picked-up block memories near "
            f"({pickup_x:.2f}, {pickup_y:.2f})"
        )

    def find_visible_placement_neighbor(self):
        if self.selected_place_x is None or self.selected_place_y is None:
            self.get_logger().warn("No selected placement available for visible marker search.")
            return None

        if len(self.latest_visible_markers) == 0:
            self.get_logger().warn("No currently visible markers available for placement alignment.")
            return None

        best = None
        best_dist = float("inf")

        for marker in self.latest_visible_markers:
            dx = marker["x"] - self.selected_place_x
            dy = marker["y"] - self.selected_place_y
            dist_to_place = math.sqrt(dx ** 2 + dy ** 2)

            self.get_logger().info(
                f"Nearest marker check: "
                f"type={marker['type']}, id={marker['id']}, "
                f"world=({marker['x']:.2f}, {marker['y']:.2f}), "
                f"dist_to_selected_place={dist_to_place:.2f}"
            )

            if dist_to_place < best_dist:
                best_dist = dist_to_place
                best = marker

        if best is None:
            self.get_logger().warn("No visible marker found for placement alignment.")
            return None

        # Loose sanity check: marker should be near the selected placement.
        # Increase this if the marker is on the far face/center offset.
        max_neighbor_dist = 0.45

        if best_dist > max_neighbor_dist:
            self.get_logger().warn(
                f"Nearest marker is too far from selected placement: "
                f"type={best['type']}, id={best['id']}, dist={best_dist:.2f}"
            )
            return None

        st = self.world_to_ST_for_log(best["x"], best["y"])

        if st is not None:
            marker_S, marker_T = st
        else:
            marker_S, marker_T = None, None

        self.place_neighbor_type = best["type"]
        self.place_neighbor_id = best["id"]
        self.place_neighbor_x = best["x"]
        self.place_neighbor_y = best["y"]
        self.place_neighbor_S = marker_S
        self.place_neighbor_T = marker_T
        self.place_neighbor_dist = best_dist

        self.get_logger().info(
            f"NEAREST PLACEMENT MARKER SELECTED: "
            f"type={self.place_neighbor_type}, "
            f"id={self.place_neighbor_id}, "
            f"world=({self.place_neighbor_x:.2f}, {self.place_neighbor_y:.2f}), "
            f"ST=({self.place_neighbor_S}, {self.place_neighbor_T}), "
            f"dist_to_selected_place={self.place_neighbor_dist:.2f}"
        )

        return best

    def drive_to_tracked_block_standoff(self):
        if self.place_neighbor_x is None or self.place_neighbor_y is None:
            self.get_logger().warn("No tracked placement neighbor available for final standoff.")
            return True

        twist = Twist()

        dx = self.place_neighbor_x - self.x_pos
        dy = self.place_neighbor_y - self.y_pos

        dist = math.sqrt(dx ** 2 + dy ** 2)
        angle_to_block = math.atan2(dy, dx)

        # Keep rear of robot facing the placed block.
        desired_yaw = self.angle_wrap(angle_to_block + math.pi)
        yaw_error = self.angle_wrap(desired_yaw - self.yaw)

        dist_error = dist - self.final_track_dist

        if (
            abs(dist_error) <= self.final_track_dist_tol and
            abs(yaw_error) <= self.final_track_angle_tol
        ):
            self.get_logger().info(
                f"Final standoff reached: "
                f"dist={dist:.2f}, "
                f"target={self.final_track_dist:.2f}, "
                f"yaw_error={math.degrees(yaw_error):.1f} deg"
            )
            return True

        twist.angular.z = np.clip(
            self.final_track_angular_kp * yaw_error,
            -self.max_angular,
            self.max_angular
        )

        # Since rear is facing the block, reverse moves toward the block.
        # If too close, drive forward away from it.
        if abs(yaw_error) < math.radians(20.0):
            twist.linear.x = np.clip(
                -self.final_track_linear_kp * dist_error,
                -self.max_linear,
                self.max_linear
            )
        else:
            twist.linear.x = 0.0

        self.cmd_pub.publish(twist)

        return False

    def backup_after_place_step(self):
        if self.place_backup_start_x is None or self.place_backup_start_y is None:
            self.place_backup_start_x = self.x_pos
            self.place_backup_start_y = self.y_pos

        moved = math.sqrt(
            (self.x_pos - self.place_backup_start_x) ** 2 +
            (self.y_pos - self.place_backup_start_y) ** 2
        )

        if moved >= self.place_backup_dist:
            return True

        twist = Twist()
        twist.linear.x = self.place_backup_speed
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

        return False

    def run_arm_reverse_to_zero(self):
        if not self.arm_reverse_active:
            self.arm_reverse_active = True
            self.arm_reverse_index = 2
            self.publish_arm_goal(self.arm_pos[self.arm_reverse_index])
            return False

        target = self.arm_pos[self.arm_reverse_index]
        total_error = np.sum(np.abs(self.curr_arm_pos - target))

        if total_error <= self.arm_error_tolerance:
            self.arm_reverse_index -= 1

            if self.arm_reverse_index < 1:
                self.publish_arm_goal(self.arm_pos[0])  # zero position
                return True

            self.publish_arm_goal(self.arm_pos[self.arm_reverse_index])
            self.get_logger().info(f"Arm reversing to step {self.arm_reverse_index}")

        return False

    def update_visible_marker_memory(self, obs):
        matched = False

        for m in self.visible_marker_memory:
            if m["type"] != obs["type"]:
                continue

            d = math.sqrt((m["x"] - obs["x"]) ** 2 + (m["y"] - obs["y"]) ** 2)

            if d <= self.visible_marker_match_radius:
                m["x"] = 0.7 * m["x"] + 0.3 * obs["x"]
                m["y"] = 0.7 * m["y"] + 0.3 * obs["y"]
                m["yaw"] = obs["yaw"]
                m["range"] = obs["range"]
                m["bearing"] = obs["bearing"]
                m["id"] = obs["id"]
                m["missed"] = 0
                matched = True
                break

        if not matched:
            obs["missed"] = 0
            self.visible_marker_memory.append(obs)



# #####################################################################################
# ################################ GENERAL MOTION #####################################
# #####################################################################################

    def drive_direct_to_goal(self):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos

        distance = math.sqrt(dx ** 2 + dy ** 2)
        heading = math.atan2(dy, dx)
        heading_error = self.angle_wrap(heading - self.yaw)

        twist.angular.z = np.clip(
            self.angular_kp * heading_error,
            -self.max_angular,
            self.max_angular
        )

        # Slow down if badly pointed away from target
        heading_scale = max(0.0, math.cos(heading_error))

        twist.linear.x = np.clip(
            self.drive_kp * distance * heading_scale,
            0.0,
            self.max_linear
        )

        self.cmd_pub.publish(twist)

    def distance_to_goal(self):
        return math.sqrt(
            (self.goal_x - self.x_pos) ** 2 +
            (self.goal_y - self.y_pos) ** 2
        )

    def have_beacons_and_block(self):
        return (
            self.beacons[0, 2] == 42 and
            self.beacons[1, 2] == 47 and
            len(self.blocks) > 0
        )

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

    def angle_wrap(self, angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def drive_to_goal_with_ob_av(self):
        best_v, best_w = self.ob_av()

        if best_v is not None and best_w is not None:
            twist = Twist()
            twist.linear.x = best_v
            twist.angular.z = best_w
            self.cmd_pub.publish(twist)
            return

        self.drive_direct_to_goal()

    def ob_av(self):
        if self.scan_raw is None or len(self.scan_raw) == 0:
            return None, None

        dt = 0.1
        predict_time = 2.0
        robot_radius = 0.18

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
            return None, None

        avoidance_trigger_range = 0.45
        nearest = np.min(ranges)

        if nearest > avoidance_trigger_range:
            return None, None

        v_options = np.linspace(0.02, self.max_linear, 6)
        w_options = np.linspace(-self.max_angular, self.max_angular, 15)

        steps = int(predict_time / dt)

        scan_x = 0.15 + ranges * np.cos(angles)
        scan_y = ranges * np.sin(angles)

        best_score = -float("inf")
        best_v = 0.0
        best_w = 0.0

        for v_i in v_options:
            for w_i in w_options:
                traj = self.simulate_trajectory(0.0, 0.0, 0.0, v_i, w_i, dt, steps)

                min_dist = float("inf")
                collision = False

                for x_t, y_t, _ in traj:
                    dx = scan_x - x_t
                    dy = scan_y - y_t
                    dists = np.sqrt(dx ** 2 + dy ** 2)

                    d_min = np.min(dists)

                    if d_min < robot_radius:
                        collision = True
                        break

                    min_dist = min(min_dist, d_min)

                if collision:
                    continue

                final_x, final_y, _ = traj[-1]

                final_world_x = self.x_pos + final_x * math.cos(self.yaw) - final_y * math.sin(self.yaw)
                final_world_y = self.y_pos + final_x * math.sin(self.yaw) + final_y * math.cos(self.yaw)

                goal_dist = math.sqrt(
                    (final_world_x - self.goal_x) ** 2 +
                    (final_world_y - self.goal_y) ** 2
                )

                score = (
                    0.9 * min_dist
                    - 0.4 * goal_dist
                    + 0.2 * v_i
                    - 0.03 * abs(w_i)
                )

                if score > best_score:
                    best_score = score
                    best_v = v_i
                    best_w = w_i

        if best_score == -float("inf"):
            self.get_logger().warn("[OB_AV] No collision-free trajectory found. Turning in place.")
            return 0.0, self.max_angular * 0.5

        return best_v, best_w

    def simulate_trajectory(self, x, y, theta, v_i, w_i, dt, steps):
        traj = []

        for _ in range(steps):
            if abs(w_i) > 1e-5:
                x += (v_i / w_i) * (math.sin(theta + w_i * dt) - math.sin(theta))
                y += -(v_i / w_i) * (math.cos(theta + w_i * dt) - math.cos(theta))
            else:
                x += v_i * math.cos(theta) * dt
                y += v_i * math.sin(theta) * dt

            theta += w_i * dt
            theta = self.angle_wrap(theta)

            traj.append((x, y, theta))

        return traj

    def start_mapping_scan_turn(self):
        self.scan_turn_active = True
        self.scan_turn_start_yaw = self.yaw
        self.scan_turn_last_yaw = self.yaw
        self.scan_turn_accum = 0.0

        self.get_logger().info(
            f"Starting mapping scan turn: target={math.degrees(self.scan_turn_target):.1f} deg"
        )

    def mapping_scan_turn_step(self):
        """
        Rotate in place until the robot has accumulated scan_turn_target radians.

        Returns True when complete.
        """

        if not self.scan_turn_active:
            self.start_mapping_scan_turn()

        yaw_delta = self.angle_wrap(self.yaw - self.scan_turn_last_yaw)
        self.scan_turn_accum += abs(yaw_delta)
        self.scan_turn_last_yaw = self.yaw

        if self.scan_turn_accum >= self.scan_turn_target:
            self.stop_robot()
            self.scan_turn_active = False

            self.get_logger().info(
                f"Mapping scan turn complete: accum={math.degrees(self.scan_turn_accum):.1f} deg"
            )

            return True

        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = self.scan_turn_speed
        self.cmd_pub.publish(twist)

        return False

    def turn_rear_to_selected_placement(self):
        if self.selected_place_x is None or self.selected_place_y is None:
            self.get_logger().warn("No selected placement available for rear turn.")
            return True

        twist = Twist()

        dx = self.selected_place_x - self.x_pos
        dy = self.selected_place_y - self.y_pos

        angle_to_place = math.atan2(dy, dx)

        # Rear of robot points toward placement point.
        desired_yaw = self.angle_wrap(angle_to_place + math.pi)
        yaw_error = self.angle_wrap(desired_yaw - self.yaw)

        if abs(yaw_error) <= self.angle_tolerance:
            self.stop_robot()
            return True

        twist.angular.z = np.clip(
            self.angular_kp * yaw_error,
            -self.max_angular,
            self.max_angular
        )

        self.cmd_pub.publish(twist)
        return False



# #####################################################################################
# ################################# LOGGING FUNCTIONS #################################
# #####################################################################################

    def world_to_ST_for_log(self, x, y):
        """
        Convert an odom/world point into beacon-relative S/T coordinates.

        S = distance along beacon 42 -> beacon 47
        T = sideways distance from the beacon line

        This is for logging/debugging only.
        It should not drive placement behavior.
        """

        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            return None

        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        AB = B - A
        AB_len = np.linalg.norm(AB)

        if AB_len < 1e-6:
            return None

        ab_hat = AB / AB_len
        perp_hat = np.array([-ab_hat[1], ab_hat[0]])

        P = np.array([x, y])
        rel = P - A

        S = np.dot(rel, ab_hat)
        T = np.dot(rel, perp_hat)

        return float(S), float(T)

    def log_world_as_ST(self, label, x, y):
        st = self.world_to_ST_for_log(x, y)

        if st is None:
            self.get_logger().info(
                f"{label}: world=({x:.2f}, {y:.2f}), ST unavailable"
            )
            return

        S, T = st

        self.get_logger().info(
            f"{label}: world=({x:.2f}, {y:.2f}), ST=({S:.2f}, {T:.2f})"
        )

    def print_placement_mapping_test(self):
        if self.occ_state is None:
            self.get_logger().warn("No occupancy grid available for mapping test.")
            return

        free_count = int(np.sum(self.occ_state == self.FREE))
        blocked_count = int(np.sum(self.occ_state == self.BLOCKED))
        unknown_count = int(np.sum(self.occ_state == self.UNKNOWN))

        self.get_logger().info(
            f"Placement occupancy counts: "
            f"FREE={free_count}, BLOCKED={blocked_count}, UNKNOWN={unknown_count}"
        )

        if not hasattr(self, "place_score_grid"):
            self.get_logger().warn("No placement score grid available.")
            return

        valid = self.occ_state == self.FREE

        if not np.any(valid):
            self.get_logger().warn("No FREE placement cells found.")
            return

        masked_score = np.where(valid, self.place_score_grid, -np.inf)

        flat_indices = np.argsort(masked_score.ravel())[::-1]
        printed = 0

        for flat_idx in flat_indices:
            if printed >= 10:
                break

            idx = np.unravel_index(flat_idx, masked_score.shape)

            if not np.isfinite(masked_score[idx]):
                break

            self.get_logger().info(
                f"Candidate {printed}: "
                f"ST=({self.place_S[idx]:.2f}, {self.place_T[idx]:.2f}), "
                f"world=({self.place_X[idx]:.2f}, {self.place_Y[idx]:.2f}), "
                f"score={self.place_score_grid[idx]:.3f}, "
                f"state=FREE"
            )

            printed += 1

        best = self.choose_best_valid_placement_cell()

    def print_valid_placement_candidates(self):
        if self.occ_state is None:
            self.get_logger().warn("No occupancy grid available.")
            return

        if not hasattr(self, "place_score_grid"):
            self.get_logger().warn("No placement score grid available.")
            return

        adjacent = self.structural_adjacency_mask()

        if adjacent is None:
            self.get_logger().warn("Could not compute structural adjacency mask.")
            return

        lidar_free = self.occ_state == self.FREE
        valid = lidar_free & adjacent

        free_count = int(np.sum(lidar_free))
        adjacent_count = int(np.sum(adjacent))
        valid_count = int(np.sum(valid))

        adjacent_free = adjacent & (self.occ_state == self.FREE)
        adjacent_blocked = adjacent & (self.occ_state == self.BLOCKED)
        adjacent_unknown = adjacent & (self.occ_state == self.UNKNOWN)

        self.get_logger().info(
            f"Valid placement filter: "
            f"FREE={free_count}, "
            f"ADJACENT={adjacent_count}, "
            f"VALID={valid_count}"
        )

        self.get_logger().info(
            f"Adjacent occupancy: "
            f"FREE={int(np.sum(adjacent_free))}, "
            f"BLOCKED={int(np.sum(adjacent_blocked))}, "
            f"UNKNOWN={int(np.sum(adjacent_unknown))}"
        )

        if valid_count == 0:
            self.get_logger().warn("No valid placement cells found.")
            return

        masked_score = np.where(valid, self.place_score_grid, -np.inf)
        flat_indices = np.argsort(masked_score.ravel())[::-1]

        printed = 0

        for flat_idx in flat_indices:
            if printed >= 10:
                break

            idx = np.unravel_index(flat_idx, masked_score.shape)

            if not np.isfinite(masked_score[idx]):
                break

            self.get_logger().info(
                f"Valid candidate {printed}: "
                f"ST=({self.place_S[idx]:.2f}, {self.place_T[idx]:.2f}), "
                f"world=({self.place_X[idx]:.2f}, {self.place_Y[idx]:.2f}), "
                f"score={self.place_score_grid[idx]:.3f}"
            )

            printed += 1

    def log_selected_placement_alignment_error(self):
        if self.selected_place_x is None or self.selected_place_y is None:
            return

        dx = self.selected_place_x - self.x_pos
        dy = self.selected_place_y - self.y_pos

        angle_to_place = math.atan2(dy, dx)
        desired_yaw = self.angle_wrap(angle_to_place + math.pi)
        yaw_error = self.angle_wrap(desired_yaw - self.yaw)

        dist_to_place = math.sqrt(dx ** 2 + dy ** 2)

        self.get_logger().info(
            f"Placement rear alignment: "
            f"dist_to_place={dist_to_place:.2f}, "
            f"desired_yaw={math.degrees(desired_yaw):.1f} deg, "
            f"current_yaw={math.degrees(self.yaw):.1f} deg, "
            f"yaw_error={math.degrees(yaw_error):.1f} deg"
        )

    def log_rear_aruco_alignment_target(self):
        if self.place_neighbor_type is None:
            self.get_logger().warn("Rear ArUco alignment target is not set.")
            return

        self.get_logger().info(
            f"Rear camera should align to marker: "
            f"type={self.place_neighbor_type}, "
            f"id={self.place_neighbor_id}, "
            f"neighbor_world=({self.place_neighbor_x:.2f}, {self.place_neighbor_y:.2f}), "
            f"neighbor_ST=({self.place_neighbor_S:.2f}, {self.place_neighbor_T:.2f})"
        )


# #####################################################################################
# ##################################### CALLBACKS #####################################
# #####################################################################################

    def aruco_callback(self, msg):

        markers_seen = []

        for m in self.visible_marker_memory:
            m["missed"] += 1

        if not msg.marker_ids:
            return

        for i in range(len(msg.marker_ids)):
            q = msg.poses[i].orientation
            matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
            mark_yaw = math.atan2(matrix[1, 0], matrix[0, 0])

            marker_id = msg.marker_ids[i]

            if marker_id == 42 or marker_id == 47:
                raw_x = msg.poses[i].position.x + 0.06675 * math.cos(mark_yaw)
                raw_y = msg.poses[i].position.y + 0.06675 * math.sin(mark_yaw)
            else:
                raw_x = msg.poses[i].position.x + 0.08255 * math.cos(mark_yaw)
                raw_y = msg.poses[i].position.y + 0.08255 * math.sin(mark_yaw)

            dist = math.sqrt(raw_x ** 2 + raw_y ** 2)
            phi = math.atan2(raw_y, raw_x) + self.corr_yaw

            corrected_x = self.x_pos + math.cos(phi) * dist
            corrected_y = self.y_pos + math.sin(phi) * dist

            marker_yaw_odom = self.angle_wrap(self.yaw + mark_yaw)

            self.update_visible_marker_memory({
                "id": int(marker_id),
                "type": "block" if marker_id == 24 else "beacon",
                "x": float(corrected_x),
                "y": float(corrected_y),
                "yaw": float(marker_yaw_odom),
                "range": float(dist),
                "bearing": float(self.angle_wrap(math.atan2(raw_y, raw_x)))
            })

            if marker_id == 24:
                block_yaw_odom = self.angle_wrap(self.yaw + mark_yaw)

                markers_seen.append([
                    corrected_x,
                    corrected_y,
                    self.block_memory,
                    block_yaw_odom
                ])

            elif marker_id == 42:
                self.beacons[0, 0] = corrected_x
                self.beacons[0, 1] = corrected_y
                self.beacons[0, 2] = marker_id
                self.placement_map_dirty = True

            elif marker_id == 47:
                self.beacons[1, 0] = corrected_x
                self.beacons[1, 1] = corrected_y
                self.beacons[1, 2] = marker_id
                self.placement_map_dirty = True

        self.visible_marker_memory = [
            m for m in self.visible_marker_memory
            if m["missed"] <= self.visible_marker_max_missed
        ]

        self.latest_visible_markers = list(self.visible_marker_memory)

        self.update_block_memory(markers_seen)

    def update_block_memory(self, markers_seen):
        if len(markers_seen) == 0:
            new_pending = []

            for p in self.pending_blocks:
                p[5] += 1

                if p[5] <= self.max_missed:
                    new_pending.append(p)

            self.pending_blocks = new_pending
            return

        markers_seen = np.array(markers_seen).reshape(-1, 4)
        unconfirmed_seen = []

        for m in markers_seen:
            if len(self.blocks) > 0:
                distances = np.sqrt(
                    (m[0] - self.blocks[:, 0]) ** 2 +
                    (m[1] - self.blocks[:, 1]) ** 2
                )

                close_mask = distances < self.block_radius

                if np.any(close_mask):
                    self.blocks[close_mask, 0] = 0.7 * self.blocks[close_mask, 0] + 0.3 * m[0]
                    self.blocks[close_mask, 1] = 0.7 * self.blocks[close_mask, 1] + 0.3 * m[1]
                    self.blocks[close_mask, 2] = m[2]
                    self.blocks[close_mask, 3] = m[3]
                    continue

            unconfirmed_seen.append(m)

        for p in self.pending_blocks:
            p[5] += 1

        for m in unconfirmed_seen:
            matched = False

            for p in self.pending_blocks:
                d = math.sqrt((m[0] - p[0]) ** 2 + (m[1] - p[1]) ** 2)

                if d < self.pending_radius:
                    p[0] = 0.7 * p[0] + 0.3 * m[0]
                    p[1] = 0.7 * p[1] + 0.3 * m[1]
                    p[2] = m[2]
                    p[3] = m[3]
                    p[4] += 1
                    p[5] = 0
                    matched = True
                    break

            if not matched:
                self.pending_blocks.append([
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    1,
                    0
                ])

        still_pending = []

        for p in self.pending_blocks:
            x, y, mem, block_yaw, hits, missed = p

            if hits >= self.confirm_hits:
                new_block = np.array([[x, y, mem, block_yaw]])

                if len(self.blocks) == 0:
                    self.blocks = new_block
                else:
                    self.blocks = np.vstack([self.blocks, new_block])

                self.get_logger().info(
                    f"Confirmed block at x={x:.2f}, y={y:.2f}, "
                    f"yaw={math.degrees(block_yaw):.1f} deg"
                )

            elif missed <= self.max_missed:
                still_pending.append(p)

        self.pending_blocks = still_pending

    def odom_callback(self, msg):
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0])

        self.corr_yaw = self.angle_wrap(self.yaw)

        self.main_state_machine()

    def scan_callback(self, msg):
        num_readings = len(msg.ranges)
        angles = msg.angle_min + np.arange(num_readings) * msg.angle_increment
        ranges = np.array(msg.ranges)

        mask = (
            (angles >= -np.pi / 2) &
            (angles <= np.pi / 2) &
            (ranges >= msg.range_min) &
            (ranges <= msg.range_max)
        )

        filtered_angles = angles[mask]
        filtered_ranges = ranges[mask]

        self.scan_raw = np.column_stack((filtered_angles, filtered_ranges))

        if self.placement_mapping_active:
            self.update_lidar_occupancy_grid()

    def joint_callback(self, msg):
        if len(msg.position) < 6:
            return

        self.curr_arm_pos[0] = msg.position[2]
        self.curr_arm_pos[1] = msg.position[3]
        self.curr_arm_pos[2] = msg.position[4]
        self.curr_arm_pos[3] = msg.position[5]

        if len(msg.velocity) >= 6:
            self.curr_arm_vel[0] = msg.velocity[2]
            self.curr_arm_vel[1] = msg.velocity[3]
            self.curr_arm_vel[2] = msg.velocity[4]
            self.curr_arm_vel[3] = msg.velocity[5]

    def time_keeper(self):
        if self.blocks is None:
            return

        if self.state in [
            "PICKUP_BLOCK",
            "DRIVE_TO_MAPPING_TEST_POINT",
            "SCAN_TURN_FOR_MAPPING_TEST",
            "PRINT_PLACEMENT_MAPPING_TEST",
            "BLOCK_PICKED_UP",
            "DRIVE_TO_SELECTED_APPROACH",
            "HOLD_AT_SELECTED_APPROACH",
            "TURN_REAR_TO_SELECTED_PLACEMENT",
            "HOLD_FOR_REAR_ARUCO_ALIGNMENT"
        ]:
            return

        for i in range(len(self.blocks) - 1, -1, -1):
            self.blocks[i, 2] -= 1.0

            if self.blocks[i, 2] <= 0.0:
                self.blocks = np.delete(self.blocks, i, axis=0)

# #####################################################################################
# ##################################### NODE SPIN ######################################
# #####################################################################################

    def destroy_node(self):
        self.stop_robot()

        stow = JointState()
        stow.name = ['Larm', 'Rarm', 'pitch', 'gripper']
        stow.position = [0.78539, -0.78539, 0.87266, 0.0]
        stow.velocity = [0.0, 0.0, 0.0, 0.0]
        stow.effort = [0.0, 0.0, 0.0, 0.0]

        self.arm_pub.publish(stow)
        self.get_logger().info("Stopping robot.")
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