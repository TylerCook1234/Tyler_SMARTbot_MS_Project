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

        self.aruco_sub = self.create_subscription(ArucoMarkers, '/smartbot9/seen_hexes', self.aruco_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/smartbot9/odom', self.odom_callback, 10)
        self.arm_pos_sub = self.create_subscription(JointState, '/smartbot9/joint_states', self.joint_callback, 10)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=10)

        self.scan_sub = self.create_subscription(LaserScan, '/smartbot9/scan', self.scan_callback, qos)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(JointState, '/smartbot9/manipulator_goal_joints', 10)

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
        self.place_position_tolerance = 0.05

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

        self.occ_dx = 0.17
        self.occ_hit_radius = 0.08
        self.occ_ray_radius = 0.08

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
        self.occ_blocked_thresh = 3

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

        self.placement_approach_dist = 0.65
        self.robot_clearance_radius = 0.25

        self.place_neighbor_type = None
        self.place_neighbor_id = None
        self.place_neighbor_x = None
        self.place_neighbor_y = None
        self.place_neighbor_S = None
        self.place_neighbor_T = None
        self.place_neighbor_dist = None

        self.place_neighbor_snap_tol = 0.13

        self.placement_candidates = []
        self.invalid_placements = set()
        self.invalid_approaches = set()

        self.approach_ob_av_reject_radius = 0.45
        self.approach_rank_order = ["+S", "-S", "+T", "-T"]

        self.rear_align_active = False
        self.rear_align_markers = []
        self.locked_rear_marker = None
        self.locked_rear_marker_id = None

        self.rear_align_reverse_dist = 0.5
        self.rear_align_start_x = None
        self.rear_align_start_y = None

        self.rear_align_speed = -0.025
        self.rear_center_kp = 2.5
        self.rear_yaw_kp = 0.15
        self.rear_align_max_w = 0.35

        self.rear_marker_memory_ticks = 0
        self.rear_marker_memory_max_ticks = 180
        self.rear_marker_stale_speed_scale = 0.5

        self.rear_marker_locked = False
        self.rear_marker_lock_world_x = None
        self.rear_marker_lock_world_y = None
        self.rear_marker_lock_id = None
        self.rear_marker_lock_gate = 0.20

        self.rear_align_goal_x = None
        self.rear_align_goal_y = None
        self.rear_align_goal_set = False

        self.rear_align_goal_dist = 0.50
        self.rear_align_goal_tol = 0.04
        self.rear_align_final_yaw_tol = math.radians(4.0)

        self.rear_align_stage = "WAIT_FOR_MARKER"

        self.rear_center_tol = 0.025          # meters of allowed raw_y error
        self.rear_side_step_scale = 0.85      # slightly under-correct to avoid oscillation
        self.rear_side_step_min = 0.015
        self.rear_side_step_max = 0.12

        self.rear_side_turn_dir = 1.0
        self.rear_side_step_dist = 0.0
        self.rear_side_step_start_x = None
        self.rear_side_step_start_y = None
        self.rear_side_start_yaw = None
        self.rear_marker_check_yaw = None

        self.rear_side_turn_tol = math.radians(3.0)
        self.rear_side_drive_speed = 0.025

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

            self.build_ranked_placement_candidates()
            found = self.select_next_valid_placement_and_approach()

            self.placement_mapping_active = False

            if found:
                self.goal_x = self.selected_approach_x
                self.goal_y = self.selected_approach_y
                self.state = "DRIVE_TO_SELECTED_APPROACH"
            else:
                self.get_logger().warn("No valid placement or approach remains. Stopping.")
                self.state = "BLOCK_PICKED_UP"

            return


        if self.state == "BLOCK_PICKED_UP":
            self.stop_robot()
            return

        if self.state == "DRIVE_TO_SELECTED_APPROACH":
            d = self.distance_to_goal()

            if d <= self.place_position_tolerance:
                self.stop_robot()
                self.log_world_as_ST("Robot stopped at selected approach", self.x_pos, self.y_pos)
                self.log_world_as_ST("Selected placement", self.selected_place_x, self.selected_place_y)
                self.log_world_as_ST("Selected approach", self.selected_approach_x, self.selected_approach_y)

                self.state = "TURN_REAR_TO_SELECTED_PLACEMENT"
                self.get_logger().info("Reached selected placement approach. Turning rear toward placement.")
                return

            best_v, best_w = self.ob_av()

            if best_v is not None and best_w is not None:
                if d <= self.approach_ob_av_reject_radius:
                    self.get_logger().warn(
                        f"Rejecting approach {self.selected_approach_label}: "
                        f"ob_av triggered within {self.approach_ob_av_reject_radius:.2f} m of approach point."
                    )

                    self.invalidate_current_approach()

                    found = self.select_next_valid_placement_and_approach()

                    if found:
                        self.goal_x = self.selected_approach_x
                        self.goal_y = self.selected_approach_y
                        self.state = "DRIVE_TO_SELECTED_APPROACH"
                    else:
                        self.get_logger().warn("All placements/approaches invalid. Stopping.")
                        self.state = "BLOCK_PICKED_UP"

                    return

                twist = Twist()
                twist.linear.x = best_v
                twist.angular.z = best_w
                self.cmd_pub.publish(twist)
                return

            self.drive_direct_to_goal()
            return

        if self.state == "TURN_REAR_TO_SELECTED_PLACEMENT":
            if self.turn_rear_to_selected_placement():
                self.log_selected_placement_alignment_error()

                self.find_expected_placement_neighbor()
                self.log_rear_aruco_alignment_target()

                self.start_rear_marker_alignment()
                self.state = "REAR_MARKER_ALIGN_AND_PLACE"
                self.get_logger().info(
                    "Rear aligned toward placement. Holding for rear ArUco alignment."
                )
            return

        if self.state == "REAR_MARKER_ALIGN_AND_PLACE":
            if self.rear_marker_alignment_step():
                self.stop_robot()
                self.rear_align_active = False
                self.state = "HOLD"
                self.get_logger().info("Rear marker placement alignment complete.")
            return

        if self.state == "HOLD":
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

            # Prefer closer approach from current robot position.
            travel_dist = math.sqrt(
                (approach_x - self.x_pos) ** 2 +
                (approach_y - self.y_pos) ** 2
            )

            if best is None or travel_dist < best["travel_dist"]:
                best = {
                    "label": label,
                    "x": approach_x,
                    "y": approach_y,
                    "theta": approach_theta,
                    "travel_dist": travel_dist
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
            f"travel_dist={best['travel_dist']:.2f}"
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

    def find_expected_placement_neighbor(self):
        if self.selected_place_S is None or self.selected_place_T is None:
            self.get_logger().warn("No selected placement cell available for neighbor search.")
            return None

        candidates = []

        # Physical touching radius in S/T.
        # Tune this based on block + beacon geometry.
        touch_min = 0.12
        touch_max = 0.42

        marker_candidates = [
            {
                "type": "beacon",
                "id": 42,
                "x": float(self.beacons[0, 0]),
                "y": float(self.beacons[0, 1]),
            },
            {
                "type": "beacon",
                "id": 47,
                "x": float(self.beacons[1, 0]),
                "y": float(self.beacons[1, 1]),
            },
        ]

        for i in range(len(self.blocks)):
            marker_candidates.append({
                "type": "block",
                "id": 24,
                "block_index": i,
                "x": float(self.blocks[i, 0]),
                "y": float(self.blocks[i, 1]),
            })

        for marker in marker_candidates:
            st = self.world_to_ST_for_log(marker["x"], marker["y"])

            if st is None:
                continue

            marker_S, marker_T = st

            dS = marker_S - self.selected_place_S
            dT = marker_T - self.selected_place_T
            dist = math.sqrt(dS ** 2 + dT ** 2)

            if touch_min <= dist <= touch_max:
                marker["S"] = marker_S
                marker["T"] = marker_T
                marker["dist"] = dist
                marker["dS"] = dS
                marker["dT"] = dT
                candidates.append(marker)

        if len(candidates) == 0:
            self.get_logger().warn(
                "No adjacent marker found for selected placement."
            )
            return None

        best = min(candidates, key=lambda c: c["dist"])

        self.place_neighbor_type = best["type"]
        self.place_neighbor_id = best["id"]
        self.place_neighbor_x = best["x"]
        self.place_neighbor_y = best["y"]
        self.place_neighbor_S = best["S"]
        self.place_neighbor_T = best["T"]
        self.place_neighbor_dist = best["dist"]

        self.get_logger().info(
            f"EXPECTED PLACEMENT NEIGHBOR: "
            f"type={self.place_neighbor_type}, "
            f"id={self.place_neighbor_id}, "
            f"world=({self.place_neighbor_x:.2f}, {self.place_neighbor_y:.2f}), "
            f"ST=({self.place_neighbor_S:.2f}, {self.place_neighbor_T:.2f}), "
            f"dS={best['dS']:.2f}, dT={best['dT']:.2f}, "
            f"dist={self.place_neighbor_dist:.2f}"
        )

        return best

    def build_ranked_placement_candidates(self):
        self.placement_candidates = []
        self.invalid_placements = set()
        self.invalid_approaches = set()

        adjacent = self.structural_adjacency_mask()

        if adjacent is None or self.occ_state is None:
            self.get_logger().warn("Cannot build placement candidates.")
            return []

        valid = (
            (self.occ_state == self.FREE) &
            adjacent
        )

        if not np.any(valid):
            self.get_logger().warn("No adjacent FREE placement candidates.")
            return []

        masked_score = np.where(valid, self.place_score_grid, -np.inf)
        flat_indices = np.argsort(masked_score.ravel())[::-1]

        rank = 1

        for flat_idx in flat_indices:
            idx = np.unravel_index(flat_idx, masked_score.shape)

            if not np.isfinite(masked_score[idx]):
                break

            candidate = {
                "rank": rank,
                "idx": idx,
                "x": float(self.place_X[idx]),
                "y": float(self.place_Y[idx]),
                "S": float(self.place_S[idx]),
                "T": float(self.place_T[idx]),
                "score": float(self.place_score_grid[idx]),
            }

            self.placement_candidates.append(candidate)

            self.get_logger().info(
                f"Placement rank {rank}: "
                f"ST=({candidate['S']:.2f}, {candidate['T']:.2f}), "
                f"world=({candidate['x']:.2f}, {candidate['y']:.2f}), "
                f"score={candidate['score']:.3f}"
            )

            rank += 1

        return self.placement_candidates

    def select_next_valid_placement_and_approach(self):
        if len(self.placement_candidates) == 0:
            self.build_ranked_placement_candidates()

        for placement in self.placement_candidates:
            pkey = self.placement_key(placement)

            if pkey in self.invalid_placements:
                continue

            self.selected_place_x = placement["x"]
            self.selected_place_y = placement["y"]
            self.selected_place_S = placement["S"]
            self.selected_place_T = placement["T"]
            self.selected_place_score = placement["score"]

            approach = self.choose_ranked_safe_placement_approach(placement)

            if approach is not None:
                self.selected_approach_x = approach["x"]
                self.selected_approach_y = approach["y"]
                self.selected_approach_theta = approach["theta"]
                self.selected_approach_label = approach["label"]

                self.get_logger().info(
                    f"Selected placement rank {placement['rank']} "
                    f"with approach {approach['rank']}:{approach['label']}"
                )

                return True

            self.invalid_placements.add(pkey)
            self.get_logger().warn(
                f"Placement rank {placement['rank']} rejected: all 4 approaches invalid."
            )

        self.clear_selected_placement_and_approach()
        return False

    def choose_ranked_safe_placement_approach(self, placement):
        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        AB = B - A
        AB_len = np.linalg.norm(AB)

        if AB_len < 1e-6:
            return None

        ab_hat = AB / AB_len
        perp_hat = np.array([-ab_hat[1], ab_hat[0]])

        vectors = {
            "+S": ab_hat,
            "-S": -ab_hat,
            "+T": perp_hat,
            "-T": -perp_hat,
        }

        ranked = []

        for label in self.approach_rank_order:
            vec = vectors[label]

            approach_x = placement["x"] + self.placement_approach_dist * vec[0]
            approach_y = placement["y"] + self.placement_approach_dist * vec[1]

            travel_dist = math.sqrt(
                (approach_x - self.x_pos) ** 2 +
                (approach_y - self.y_pos) ** 2
            )

            ranked.append({
                "label": label,
                "vec": vec,
                "x": approach_x,
                "y": approach_y,
                "travel_dist": travel_dist,
            })

        # Rank 1-4 by closest approach point from current robot position.
        ranked.sort(key=lambda a: a["travel_dist"])

        for i, approach in enumerate(ranked):
            approach["rank"] = i + 1

            akey = self.approach_key(placement, approach["label"])

            if akey in self.invalid_approaches:
                continue

            if not self.robot_fits_at_approach(approach["x"], approach["y"]):
                self.invalid_approaches.add(akey)
                self.get_logger().info(
                    f"Approach {approach['rank']}:{approach['label']} rejected: robot does not fit."
                )
                continue

            approach["theta"] = math.atan2(
                placement["y"] - approach["y"],
                placement["x"] - approach["x"]
            )

            self.get_logger().info(
                f"Approach {approach['rank']}:{approach['label']} accepted, "
                f"world=({approach['x']:.2f}, {approach['y']:.2f}), "
                f"travel_dist={approach['travel_dist']:.2f}"
            )

            return approach

        return None

    def robot_fits_at_approach(self, approach_x, approach_y):
        if self.occ_state is None:
            return False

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
            return False

        if unknown_overlap:
            return False

        return True

    def invalidate_current_approach(self):
        if (
            self.selected_place_S is None or
            self.selected_place_T is None or
            self.selected_approach_label is None
        ):
            return

        placement = {
            "S": self.selected_place_S,
            "T": self.selected_place_T,
        }

        akey = self.approach_key(placement, self.selected_approach_label)
        self.invalid_approaches.add(akey)

    def placement_key(self, placement):
        return (
            round(placement["S"], 3),
            round(placement["T"], 3)
        )

    def approach_key(self, placement, label):
        return (
            round(placement["S"], 3),
            round(placement["T"], 3),
            label
        )

    def clear_selected_placement_and_approach(self):
        self.selected_place_x = None
        self.selected_place_y = None
        self.selected_place_S = None
        self.selected_place_T = None
        self.selected_place_score = None

        self.selected_approach_x = None
        self.selected_approach_y = None
        self.selected_approach_theta = None
        self.selected_approach_label = None

    def choose_rear_alignment_marker(self):
        if len(self.rear_align_markers) == 0:
            return None

        # If already locked, only accept detections that match the locked marker.
        if self.rear_marker_locked:
            matching = []

            for m in self.rear_align_markers:
                if m["id"] != self.rear_marker_lock_id:
                    continue

                d_world = math.sqrt(
                    (m["world_x"] - self.rear_marker_lock_world_x) ** 2 +
                    (m["world_y"] - self.rear_marker_lock_world_y) ** 2
                )

                if d_world <= self.rear_marker_lock_gate:
                    matching.append(m)

            if len(matching) == 0:
                return None

            # Of the matching detections, use the one closest to centerline.
            return min(matching, key=lambda m: abs(m["raw_y"]))

        # First lock: choose the closest marker visible right after turn-around.
        best = min(self.rear_align_markers, key=lambda m: m["dist"])

        self.rear_marker_locked = True
        self.rear_marker_lock_id = best["id"]
        self.rear_marker_lock_world_x = best["world_x"]
        self.rear_marker_lock_world_y = best["world_y"]

        self.get_logger().info(
            f"LOCKED REAR MARKER: id={best['id']}, "
            f"world=({best['world_x']:.2f}, {best['world_y']:.2f}), "
            f"dist={best['dist']:.2f}, raw_y={best['raw_y']:.3f}"
        )

        return best

    def start_rear_marker_alignment(self):
        self.rear_align_active = True
        self.rear_align_markers = []

        self.locked_rear_marker = None
        self.locked_rear_marker_id = None

        self.rear_marker_memory_ticks = 0
        self.rear_marker_locked = False
        self.rear_marker_lock_world_x = None
        self.rear_marker_lock_world_y = None
        self.rear_marker_lock_id = None

        self.rear_align_goal_x = None
        self.rear_align_goal_y = None
        self.rear_align_goal_set = False

        self.rear_align_stage = "CHECK_CENTER"

        self.rear_side_turn_dir = 1.0
        self.rear_side_step_dist = 0.0
        self.rear_side_step_start_x = None
        self.rear_side_step_start_y = None
        self.rear_side_start_yaw = None
        self.rear_marker_check_yaw = None

        self.get_logger().info(
            f"Starting rear marker side-step alignment. "
            f"center_tol={self.rear_center_tol:.3f} m, "
            f"target_offset={self.rear_align_goal_dist:.2f} m"
        )

    def set_rear_alignment_goal_from_marker(self, marker):
        marker_x = marker["world_x"]
        marker_y = marker["world_y"]

        marker_yaw_world = self.angle_wrap(self.yaw + marker["yaw"])

        # Goal point normal to the marker face.
        # If this picks the wrong side of the marker, remove "+ math.pi".
        normal_a = marker_yaw_world
        normal_b = self.angle_wrap(marker_yaw_world)

        goal_a_x = marker_x + self.rear_align_goal_dist * math.cos(normal_a)
        goal_a_y = marker_y + self.rear_align_goal_dist * math.sin(normal_a)

        goal_b_x = marker_x + self.rear_align_goal_dist * math.cos(normal_b)
        goal_b_y = marker_y + self.rear_align_goal_dist * math.sin(normal_b)

        dist_a = math.sqrt((goal_a_x - self.x_pos) ** 2 + (goal_a_y - self.y_pos) ** 2)
        dist_b = math.sqrt((goal_b_x - self.x_pos) ** 2 + (goal_b_y - self.y_pos) ** 2)

        if dist_a <= dist_b:
            normal_yaw = normal_a
            self.rear_align_goal_x = goal_a_x
            self.rear_align_goal_y = goal_a_y
        else:
            normal_yaw = normal_b
            self.rear_align_goal_x = goal_b_x
            self.rear_align_goal_y = goal_b_y
        self.rear_align_goal_set = True

        self.get_logger().info(
            f"Rear alignment goal set: "
            f"goal=({self.rear_align_goal_x:.2f}, {self.rear_align_goal_y:.2f}), "
            f"marker=({marker_x:.2f}, {marker_y:.2f}), "
            f"marker_yaw_world={math.degrees(marker_yaw_world):.1f}, "
            f"normal_yaw={math.degrees(normal_yaw):.1f}"
        )

    def rear_marker_alignment_step(self):
        marker = self.get_locked_rear_marker_with_memory()

        if marker is None:
            self.rear_align_markers = []
            return False

        # --------------------------------------------------
        # Stage 1: Check marker lateral centering
        # --------------------------------------------------
        if self.rear_align_stage == "CHECK_CENTER":
            raw_y = marker["raw_y"]

            self.get_logger().info(
                f"Rear center check: raw_y={raw_y:.3f}, "
                f"tol={self.rear_center_tol:.3f}, "
                f"marker_dist={marker['dist']:.2f}"
            )

            if abs(raw_y) <= self.rear_center_tol:
                self.stop_robot()

                if not self.rear_align_goal_set:
                    self.set_rear_alignment_goal_from_marker(marker)

                self.rear_align_stage = "APPROACH_MARKER"
                self.get_logger().info("Rear marker centered. Starting final approach.")
                self.rear_align_markers = []
                return False

            self.begin_rear_side_step_from_marker(marker)
            self.rear_align_markers = []
            return False

        # --------------------------------------------------
        # Stage 2: Turn +/- 90 degrees
        # --------------------------------------------------
        if self.rear_align_stage == "TURN_SIDEWAYS":
            target_yaw = self.angle_wrap(
                self.rear_marker_check_yaw +
                self.rear_side_turn_dir * math.pi / 2.0
            )

            if self.turn_to_yaw(target_yaw):
                self.rear_side_step_start_x = self.x_pos
                self.rear_side_step_start_y = self.y_pos
                self.rear_align_stage = "SIDE_STEP_DRIVE"

                self.get_logger().info("Sideways turn complete. Driving side-step correction.")

            self.rear_align_markers = []
            return False

        # --------------------------------------------------
        # Stage 3: Drive straight to correct lateral offset
        # --------------------------------------------------
        if self.rear_align_stage == "SIDE_STEP_DRIVE":
            traveled = self.side_step_distance_traveled()

            if traveled >= self.rear_side_step_dist:
                self.stop_robot()
                self.rear_align_stage = "TURN_BACK_TO_MARKER"

                self.get_logger().info(
                    f"Side-step drive complete: "
                    f"traveled={traveled:.3f}/{self.rear_side_step_dist:.3f}"
                )

                self.rear_align_markers = []
                return False

            twist = Twist()
            twist.linear.x = self.rear_side_drive_speed
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)

            self.rear_align_markers = []
            return False

        # --------------------------------------------------
        # Stage 4: Turn back to marker-facing yaw
        # --------------------------------------------------
        if self.rear_align_stage == "TURN_BACK_TO_MARKER":
            if self.turn_to_yaw(self.rear_marker_check_yaw):
                self.rear_align_stage = "CHECK_CENTER"
                self.get_logger().info("Turned back to marker. Rechecking center error.")

            self.rear_align_markers = []
            return False

        # --------------------------------------------------
        # Stage 5: Existing final approach behavior
        # --------------------------------------------------
        if self.rear_align_stage == "APPROACH_MARKER":
            if not self.rear_align_goal_set:
                self.set_rear_alignment_goal_from_marker(marker)

            dx = self.rear_align_goal_x - self.x_pos
            dy = self.rear_align_goal_y - self.y_pos
            goal_dist = math.sqrt(dx ** 2 + dy ** 2)

            marker_yaw_world = self.angle_wrap(self.yaw + marker["yaw"])
            desired_final_yaw = marker_yaw_world
            final_yaw_error = self.angle_wrap(desired_final_yaw - self.yaw)

            if goal_dist > self.rear_align_goal_tol:
                heading_to_goal = math.atan2(dy, dx)

                # Robot is backing toward the marker-side goal.
                desired_drive_yaw = self.angle_wrap(heading_to_goal + math.pi)
                yaw_error = self.angle_wrap(desired_drive_yaw - self.yaw)

                twist = Twist()
                twist.linear.x = self.rear_align_speed
                twist.angular.z = np.clip(
                    self.angular_kp * yaw_error,
                    -self.rear_align_max_w,
                    self.rear_align_max_w
                )

                self.cmd_pub.publish(twist)

                self.get_logger().info(
                    f"Rear final approach: "
                    f"goal_dist={goal_dist:.2f}/{self.rear_align_goal_tol:.2f}, "
                    f"yaw_error={math.degrees(yaw_error):.1f}, "
                    f"marker_dist={marker['dist']:.2f}"
                )

                self.rear_align_markers = []
                return False

            if abs(final_yaw_error) > self.rear_align_final_yaw_tol:
                twist = Twist()
                twist.linear.x = 0.0
                twist.angular.z = np.clip(
                    self.angular_kp * final_yaw_error,
                    -self.rear_align_max_w,
                    self.rear_align_max_w
                )

                self.cmd_pub.publish(twist)

                self.get_logger().info(
                    f"Rear final yaw align: "
                    f"yaw_error={math.degrees(final_yaw_error):.1f}/"
                    f"{math.degrees(self.rear_align_final_yaw_tol):.1f} deg"
                )

                self.rear_align_markers = []
                return False

            self.stop_robot()
            self.rear_align_markers = []
            return True

        self.get_logger().warn(f"Unknown rear alignment stage: {self.rear_align_stage}")
        self.stop_robot()
        self.rear_align_markers = []
        return False

    def get_locked_rear_marker_with_memory(self):
        marker = self.choose_rear_alignment_marker()

        if marker is not None:
            self.locked_rear_marker = marker
            self.locked_rear_marker_id = marker["id"]
            self.rear_marker_memory_ticks = 0

            if self.rear_marker_lock_world_x is not None:
                self.rear_marker_lock_world_x = (
                    0.8 * self.rear_marker_lock_world_x +
                    0.2 * marker["world_x"]
                )

            if self.rear_marker_lock_world_y is not None:
                self.rear_marker_lock_world_y = (
                    0.8 * self.rear_marker_lock_world_y +
                    0.2 * marker["world_y"]
                )

            return marker

        if self.locked_rear_marker is None:
            self.stop_robot()
            self.get_logger().warn("Rear alignment active, but no marker has ever been seen.")
            return None

        self.rear_marker_memory_ticks += 1

        if self.rear_marker_memory_ticks > self.rear_marker_memory_max_ticks:
            self.stop_robot()
            self.get_logger().warn("Rear alignment lost marker memory. Stopping.")
            return None

        return self.locked_rear_marker

    def turn_to_yaw(self, target_yaw, max_w=None):
        if max_w is None:
            max_w = self.rear_align_max_w

        yaw_error = self.angle_wrap(target_yaw - self.yaw)

        if abs(yaw_error) <= self.rear_side_turn_tol:
            self.stop_robot()
            return True

        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = np.clip(
            self.angular_kp * yaw_error,
            -max_w,
            max_w
        )

        self.cmd_pub.publish(twist)
        return False

    def side_step_distance_traveled(self):
        if self.rear_side_step_start_x is None or self.rear_side_step_start_y is None:
            return 0.0

        return math.sqrt(
            (self.x_pos - self.rear_side_step_start_x) ** 2 +
            (self.y_pos - self.rear_side_step_start_y) ** 2
        )

    def begin_rear_side_step_from_marker(self, marker):
        raw_y = marker["raw_y"]

        self.rear_marker_check_yaw = self.yaw

        # IMPORTANT:
        # If the robot corrects in the wrong direction, flip this sign.
        self.rear_side_turn_dir = 1.0 if raw_y > 0.0 else -1.0

        self.rear_side_step_dist = np.clip(
            abs(raw_y) * self.rear_side_step_scale,
            self.rear_side_step_min,
            self.rear_side_step_max
        )

        self.rear_side_start_yaw = self.yaw
        self.rear_side_step_start_x = None
        self.rear_side_step_start_y = None

        self.rear_align_stage = "TURN_SIDEWAYS"

        self.get_logger().info(
            f"Rear side-step correction: "
            f"raw_y={raw_y:.3f}, "
            f"turn_dir={self.rear_side_turn_dir:+.0f}, "
            f"step_dist={self.rear_side_step_dist:.3f}"
        )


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

        if self.block_hold:
            robot_radius *= 1.8
            predict_time *= 2.0

        min_valid_range = 0.1
        max_valid_range = 10.0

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
                    - 0.1 * goal_dist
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
        desired_yaw = self.angle_wrap(angle_to_place)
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
        if not msg.marker_ids:
            return

        markers_seen = []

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

            if self.rear_align_active:
                self.rear_align_markers.append({
                    "id": marker_id,
                    "raw_x": raw_x,
                    "raw_y": raw_y,
                    "dist": dist,
                    "yaw": mark_yaw,
                    "world_x": corrected_x,
                    "world_y": corrected_y,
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
            "HOLD_FOR_REAR_ARUCO_ALIGNMENT",
            "REAR_MARKER_ALIGN_AND_PLACE"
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