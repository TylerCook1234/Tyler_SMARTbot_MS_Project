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
        self.map_expansion = 2.0
        self.place_state_grid = None
        self.place_grid_shape = None

        self.FREE = 0
        self.BLOCKED = 1
        self.UNKNOWN = 2

        self.goal_x = 0.0
        self.goal_y = 0.0

        self.active_block_idx = None
        self.block_hold = False

        self.goal_theta = 0.0

        self.place_x = 0.0
        self.place_y = 0.0
        self.place_theta = 0.0

        self.approach_x = 0.0
        self.approach_y = 0.0
        self.approach_dist = 0.35

        self.place_S_target = 0.0
        self.place_T_target = 0.0   

        self.grid_blocks = np.empty((0, 6))
        self.non_grid_blocks = np.empty((0, 6))    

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
                self.state = "CHOOSE_PLACEMENT"
                self.get_logger().info("Block picked up. Choosing placement target.")

            return

        if self.state == "CHOOSE_PLACEMENT":
            target = self.choose_placement_target()

            if target is None:
                self.stop_robot()
                self.get_logger().warn("No placement target available yet.")
                return

            self.place_x, self.place_y, self.place_theta = target

            approach_vec = self.choose_placement_approach_direction()

            self.approach_x = self.place_x + self.approach_dist * approach_vec[0]
            self.approach_y = self.place_y + self.approach_dist * approach_vec[1]

            self.goal_x = self.approach_x
            self.goal_y = self.approach_y
            self.goal_theta = self.place_theta

            # Robot should face from the approach pose toward the placement cell.
            self.goal_theta = math.atan2(-approach_vec[1], -approach_vec[0])

            self.get_logger().info(
                f"Placement cell: "
                f"x={self.place_x:.2f}, "
                f"y={self.place_y:.2f}, "
                f"theta={math.degrees(self.place_theta):.1f} deg"
            )

            self.get_logger().info(
                f"Approach pose: "
                f"x={self.approach_x:.2f}, "
                f"y={self.approach_y:.2f}, "
                f"theta={math.degrees(self.goal_theta):.1f} deg"
            )

            self.state = "DRIVE_TO_PLACEMENT_APPROACH"

            self.get_logger().info(
                f"Driving to placement target x={self.goal_x:.2f}, y={self.goal_y:.2f}"
            )
            return

        if self.state == "DRIVE_TO_PLACEMENT_APPROACH":
            d = self.distance_to_goal()

            if d < 1.5:
                self.refine_place_from_current_beacons()

            d = self.distance_to_goal()

            if d <= self.position_tolerance:
                self.stop_robot()
                self.state = "ALIGN_TO_PLACEMENT_APPROACH"
                self.get_logger().info("Arrived at placement approach position. Aligning to placement angle.")
                return

            self.drive_to_goal_with_ob_av()
            return

        if self.state == "ALIGN_TO_PLACEMENT_APPROACH":
            if self.turn_to_goal_theta():
                self.state = "REFINE_PLACEMENT_WITH_CAMERA"
                self.get_logger().info("Aligned to placement angle. Refining with camera.")
            return
        
            return

        if self.state == "REFINE_PLACEMENT_WITH_CAMERA":
            self.stop_robot()

            st = self.world_to_place_ST(self.place_x, self.place_y)

            if st is not None:
                S, T = st

                self.get_logger().info(
                    f"Refine check - selected placement ST: "
                    f"S={S:.2f}, T={T:.2f}"
                )

                self.get_logger().info(
                    f"Refine check - selected placement world: "
                    f"x={self.place_x:.2f}, y={self.place_y:.2f}, "
                    f"theta={math.degrees(self.place_theta):.1f} deg"
                )

            self.log_camera_refinement_check()

            self.update_grid_block_sets()

            self.get_logger().info(
                f"Grid blocks: {len(self.grid_blocks)}, "
                f"Non-grid blocks: {len(self.non_grid_blocks)}"
            )

            refined_ok = self.refine_place_from_current_beacons()

            self.log_block_grid_membership()

            if refined_ok:
                self.get_logger().info(
                    "Camera refinement updated placement target. Holding at placement approach pose."
                )
            else:
                self.get_logger().warn(
                    "Camera refinement failed. Holding at original placement approach pose."
                )

            self.state = "AT_PLACEMENT"
            return

        if self.state == "FINAL_PLACE_BLOCK":
            d = self.distance_to_goal()

            if d <= self.position_tolerance:
                self.stop_robot()
                self.state = "AT_PLACEMENT"
                self.get_logger().info("Arrived at final placement position.")
                return

            self.drive_direct_to_goal()
            return

# #####################################################################################
# ################################### PICKUP FUNCTIONS #################################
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
# ################################ PLACEMENT FUNCTIONS #################################
# #####################################################################################

    def choose_placement_target(self):
        result = self.update_placement_map()

        if result is None:
            return None

        score_grid, X, Y = result
        state = self.placement_obstacle_mask(X, Y)

        self.update_grid_block_sets()

        free_valid = state == self.FREE
        unknown_valid = state == self.UNKNOWN

        # Only allow placement between beacon A and beacon B.
        # S = distance along the beacon line from A toward B.
        between_beacons = (
            (self.place_S >= 0.0) &
            (self.place_S <= self.place_AB_len)
        )

        approach_clear = self.approach_pose_clearance_mask(X, Y)
        known_object_clear = self.known_object_clearance_mask(X, Y)
        structural_adjacent = self.structural_adjacency_mask(self.place_S, self.place_T)

        masked_score = np.where(
            free_valid
            & between_beacons
            & approach_clear
            & known_object_clear
            & structural_adjacent,
            score_grid,
            -np.inf
        )

        if not np.any(np.isfinite(masked_score)):
            masked_score = np.where(
                unknown_valid
                & between_beacons
                & approach_clear
                & known_object_clear
                & structural_adjacent,
                score_grid - 0.2,
                -np.inf
            )

        if not np.any(np.isfinite(masked_score)):
            return None

        best_idx = np.unravel_index(
            np.argmax(masked_score),
            masked_score.shape
        )

        # Raw selected target
        raw_S = float(self.place_S[best_idx])
        raw_T = float(self.place_T[best_idx])

        # Snap selected target to the placement grid
        snap_S = round(raw_S / self.place_dx) * self.place_dx
        snap_T = round(raw_T / self.place_dx) * self.place_dx

        self.place_S_target = snap_S
        self.place_T_target = snap_T

        target_world = self.place_ST_to_world(
            self.place_S_target,
            self.place_T_target
        )

        if target_world is None:
            return None

        target_x, target_y = target_world

        self.get_logger().info(
            f"Grid target ST raw=({raw_S:.2f}, {raw_T:.2f}), "
            f"snapped=({snap_S:.2f}, {snap_T:.2f})"
        )

        return target_x, target_y, self.place_theta

    def update_placement_map(self, alpha=0.8):
        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            return None

        A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        dx = 0.17
        Q_source = 1.0
        Q_sink = 1.0

        AB = B - A
        AB_len = np.linalg.norm(AB)
        self.place_AB_len = AB_len

        if AB_len < 1e-6:
            return None

        ab_hat = AB / AB_len
        perp_hat = np.array([-ab_hat[1], ab_hat[0]])

        # s = distance along beacon A -> beacon B
        # t = distance perpendicular to beacon line
        s_min = -self.map_expansion
        s_max = AB_len + self.map_expansion

        t_min = -self.map_expansion
        t_max = self.map_expansion

        s_cells = np.arange(s_min, s_max + dx, dx)
        t_cells = np.arange(t_min, t_max + dx, dx)

        S, T = np.meshgrid(s_cells, t_cells)

        # Convert beacon-relative grid back into world odom coordinates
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

        # Stream direction relative to the beacon line instead of world x-axis
        stream_world_angle = np.arctan2(v, u)
        beacon_angle = math.atan2(ab_hat[1], ab_hat[0])
        stream_angle = np.abs(self.angle_wrap(stream_world_angle - beacon_angle))

        score_grid = alpha * grad_pot - (1.0 - alpha) * stream_angle

        self.place_score_grid = score_grid
        self.place_X = X
        self.place_Y = Y
        self.place_S = S
        self.place_T = T
        self.place_dx = dx
        self.place_theta = beacon_angle


        self.place_A = A
        self.place_B = B
        self.place_ab_hat = ab_hat
        self.place_perp_hat = perp_hat

        return score_grid, X, Y

    def placement_obstacle_mask(self, X, Y):
        state = np.full(X.shape, self.UNKNOWN, dtype=np.int8)

        if self.scan_raw is None or len(self.scan_raw) == 0:
            return state

        angles = self.scan_raw[:, 0]
        ranges = self.scan_raw[:, 1]

        lidar_x_offset = 0.15

        lx = lidar_x_offset + ranges * np.cos(angles)
        ly = ranges * np.sin(angles)

        wx = self.x_pos + lx * np.cos(self.yaw) - ly * np.sin(self.yaw)
        wy = self.y_pos + lx * np.sin(self.yaw) + ly * np.cos(self.yaw)

        cell_radius = 0.08

        for hit_x, hit_y in zip(wx, wy):
            hit_dist = np.sqrt((X - hit_x) ** 2 + (Y - hit_y) ** 2)
            state[hit_dist < cell_radius] = self.BLOCKED

            vx = hit_x - self.x_pos
            vy = hit_y - self.y_pos
            hit_range = np.sqrt(vx ** 2 + vy ** 2)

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

            state[free_mask & (state != self.BLOCKED)] = self.FREE

        if self.place_state_grid is None or self.place_grid_shape != state.shape:
            self.place_state_grid = state.copy()
            self.place_grid_shape = state.shape
        else:
            blocked_memory = self.place_state_grid == self.BLOCKED
            self.place_state_grid[~blocked_memory] = state[~blocked_memory]
            self.place_state_grid[blocked_memory] = self.BLOCKED

        return self.place_state_grid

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

    def turn_to_goal_theta(self):
        twist = Twist()

        yaw_error = self.angle_wrap(self.goal_theta - self.yaw)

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

    def world_to_place_ST(self, x, y):
        """
        Convert an odom-frame/world point into beacon-frame placement coordinates.

        S = distance along beacon A -> beacon B
        T = distance perpendicular to beacon line
        """

        if not hasattr(self, "place_A"):
            return None

        P = np.array([x, y])
        rel = P - self.place_A

        S = np.dot(rel, self.place_ab_hat)
        T = np.dot(rel, self.place_perp_hat)

        return float(S), float(T)

    def place_ST_to_world(self, S, T):
        """
        Convert beacon-frame placement coordinates back into odom-frame/world x, y.
        """

        if not hasattr(self, "place_A"):
            return None

        P = self.place_A + S * self.place_ab_hat + T * self.place_perp_hat

        return float(P[0]), float(P[1])

    def log_camera_refinement_check(self):
        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            self.get_logger().warn("Camera refine check skipped: beacons not visible.")
            return

        A_now = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B_now = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        AB_now = B_now - A_now
        AB_len_now = np.linalg.norm(AB_now)

        if AB_len_now < 1e-6:
            self.get_logger().warn("Camera refine check skipped: invalid beacon distance.")
            return

        ab_hat_now = AB_now / AB_len_now
        theta_now = math.atan2(ab_hat_now[1], ab_hat_now[0])

        theta_error = self.angle_wrap(theta_now - self.place_theta)

        self.get_logger().info(
            f"Camera refine beacons: "
            f"A=({A_now[0]:.2f}, {A_now[1]:.2f}), "
            f"B=({B_now[0]:.2f}, {B_now[1]:.2f}), "
            f"AB_len={AB_len_now:.2f}, "
            f"theta_now={math.degrees(theta_now):.1f} deg"
        )

        self.get_logger().info(
            f"Camera refine delta: "
            f"dAB_len={AB_len_now - self.place_AB_len:.2f}, "
            f"dtheta={math.degrees(theta_error):.1f} deg"
        )

    def refine_place_from_current_beacons(self):
        if self.beacons[0, 2] != 42 or self.beacons[1, 2] != 47:
            self.get_logger().warn("Camera refine skipped: beacons not visible.")
            return False

        A_now = np.array([self.beacons[0, 0], self.beacons[0, 1]])
        B_now = np.array([self.beacons[1, 0], self.beacons[1, 1]])

        AB_now = B_now - A_now
        AB_len_now = np.linalg.norm(AB_now)

        if AB_len_now < 1e-6:
            self.get_logger().warn("Camera refine skipped: invalid beacon distance.")
            return False

        ab_hat_now = AB_now / AB_len_now
        perp_hat_now = np.array([-ab_hat_now[1], ab_hat_now[0]])

        old_x = self.place_x
        old_y = self.place_y
        old_theta = self.place_theta

        refined = A_now + self.place_S_target * ab_hat_now + self.place_T_target * perp_hat_now

        self.place_x = float(refined[0])
        self.place_y = float(refined[1])
        self.place_theta = math.atan2(ab_hat_now[1], ab_hat_now[0])

        dx = self.place_x - old_x
        dy = self.place_y - old_y
        dtheta = self.angle_wrap(self.place_theta - old_theta)

        self.get_logger().info(
            f"Camera refined placement: "
            f"x={self.place_x:.2f}, y={self.place_y:.2f}, "
            f"theta={math.degrees(self.place_theta):.1f} deg"
        )

        self.get_logger().info(
            f"Camera refine shift: "
            f"dx={dx:.2f}, dy={dy:.2f}, "
            f"dtheta={math.degrees(dtheta):.1f} deg"
        )

        self.update_grid_block_sets()
        approach_vec = self.choose_placement_approach_direction()

        self.approach_x = self.place_x + self.approach_dist * approach_vec[0]
        self.approach_y = self.place_y + self.approach_dist * approach_vec[1]

        self.goal_x = self.approach_x
        self.goal_y = self.approach_y

        # Face from approach pose toward placement cell
        self.goal_theta = math.atan2(-approach_vec[1], -approach_vec[0])

        self.get_logger().info( 
            f"Refined approach pose: "
            f"x={self.approach_x:.2f}, y={self.approach_y:.2f}, "
            f"theta={math.degrees(self.goal_theta):.1f} deg"
        )

        return True

    def log_block_grid_membership(self):
        if self.blocks is None or len(self.blocks) == 0:
            self.get_logger().info("No blocks available for grid membership check.")
            return

        for i in range(len(self.blocks)):
            x = self.blocks[i, 0]
            y = self.blocks[i, 1]
            block_yaw = self.blocks[i, 3]

            label, S, T, snapped, yaw_error = self.classify_block_grid_membership(x, y, block_yaw)

            if snapped is None:
                self.get_logger().info(
                    f"Block {i}: {label}, "
                    f"world=({x:.2f}, {y:.2f}), "
                    f"ST=({S}, {T}), "
                    f"yaw={math.degrees(block_yaw):.1f} deg, "
                    f"yaw_error={yaw_error}"
                )
                continue

            S_snap, T_snap = snapped

            self.get_logger().info(
                f"Block {i}: {label}, "
                f"world=({x:.2f}, {y:.2f}), "
                f"ST=({S:.2f}, {T:.2f}), "
                f"snap=({S_snap:.2f}, {T_snap:.2f}), "
                f"yaw={math.degrees(block_yaw):.1f} deg, "
                f"yaw_error={math.degrees(yaw_error):.1f} deg"
            )

    def square_yaw_error_to_grid(self, block_yaw):
        """
        Compare block yaw to the beacon/grid direction.
        Because the block is square, 0, 90, 180, and 270 degrees are equivalent.
        """

        raw_error = self.angle_wrap(block_yaw - self.place_theta)

        # Fold into [-45 deg, +45 deg]
        folded_error = (raw_error + math.pi / 4) % (math.pi / 2) - math.pi / 4

        return folded_error

    def classify_block_grid_membership(self, block_x, block_y, block_yaw):
        st = self.world_to_place_ST(block_x, block_y)

        if st is None:
            return "UNKNOWN_BLOCK", None, None, None, None

        S, T = st

        if S < 0.0 or S > self.place_AB_len:
            return "NON_GRID_BLOCK", S, T, None, None

        dx = self.place_dx

        S_snap = round(S / dx) * dx
        T_snap = round(T / dx) * dx

        S_error = abs(S - S_snap)
        T_error = abs(T - T_snap)

        yaw_error = self.square_yaw_error_to_grid(block_yaw)
        yaw_tol = math.radians(12.0)

        S_snap_tol = 0.10
        T_snap_tol = 0.10

        if ( S_error <= S_snap_tol and T_error <= T_snap_tol and abs(yaw_error) <= yaw_tol):
            return "GRID_BLOCK", S, T, (S_snap, T_snap), yaw_error

        return "NON_GRID_BLOCK", S, T, (S_snap, T_snap), yaw_error

    def update_grid_block_sets(self):
        self.grid_blocks = np.empty((0, 6))
        self.non_grid_blocks = np.empty((0, 6))

        if self.blocks is None or len(self.blocks) == 0:
            return

        for i in range(len(self.blocks)):
            x = self.blocks[i, 0]
            y = self.blocks[i, 1]
            block_yaw = self.blocks[i, 3]

            label, S, T, snapped, yaw_error = self.classify_block_grid_membership(x, y, block_yaw)

            if yaw_error is None:
                yaw_error = 999.0

            row = np.array([[x, y, block_yaw, S, T, yaw_error]])

            if label == "GRID_BLOCK":
                self.grid_blocks = np.vstack([self.grid_blocks, row])

            elif label == "NON_GRID_BLOCK":
                self.non_grid_blocks = np.vstack([self.non_grid_blocks, row])

    def grid_block_adjacency_bonus(self, S, T):
        bonus = np.zeros(S.shape)

        if self.grid_blocks is None or len(self.grid_blocks) == 0:
            return bonus

        dx = self.place_dx

        along_bonus = 0.6
        side_bonus = 0.25
        neighbor_tol = dx * 0.45

        for b in self.grid_blocks:
            block_S = b[3]
            block_T = b[4]

            S_snap = round(block_S / dx) * dx
            T_snap = round(block_T / dx) * dx

            neighbors = [
                (S_snap + dx, T_snap, along_bonus),
                (S_snap - dx, T_snap, along_bonus),
                (S_snap, T_snap + dx, side_bonus),
                (S_snap, T_snap - dx, side_bonus),
            ]

            for nS, nT, weight in neighbors:
                near_neighbor = (
                    (np.abs(S - nS) <= neighbor_tol) &
                    (np.abs(T - nT) <= neighbor_tol)
                )

                bonus[near_neighbor] += weight

        return bonus

    def approach_pose_clearance_mask(self, X, Y):
        mask = np.ones(X.shape, dtype=bool)

        if self.grid_blocks is None or len(self.grid_blocks) == 0:
            return mask

        approach_X = X - self.approach_dist * math.cos(self.place_theta)
        approach_Y = Y - self.approach_dist * math.sin(self.place_theta)

        min_clearance = 0.35  # tune based on robot radius + margin

        for b in self.grid_blocks:
            bx = b[0]
            by = b[1]

            dist = np.sqrt((approach_X - bx) ** 2 + (approach_Y - by) ** 2)
            mask &= dist >= min_clearance

        return mask

    def choose_placement_approach_direction(self):
        """
        Choose which side the robot should approach the placement cell from.

        Goal:
        If the selected cell is adjacent to an existing grid block, approach from
        the outside so the carried block is pushed toward the existing block.

        Returns:
            approach_vec: np.array([x, y]) unit vector in world frame.
                        This points from the placement cell toward the robot's
                        desired approach position.
        """

        # Default: approach from +S side, same as old behavior.
        default_vec = -self.place_ab_hat

        if self.grid_blocks is None or len(self.grid_blocks) == 0:
            return default_vec

        target_S = self.place_S_target
        target_T = self.place_T_target

        best_block = None
        best_dist = float("inf")

        for b in self.grid_blocks:
            block_S = b[3]
            block_T = b[4]

            block_S_snap = round(block_S / self.place_dx) * self.place_dx
            block_T_snap = round(block_T / self.place_dx) * self.place_dx

            dS = target_S - block_S_snap
            dT = target_T - block_T_snap

            target_on_A_side = target_S < 0.5 * self.place_AB_len
            target_on_B_side = target_S >= 0.5 * self.place_AB_len

            dist = math.sqrt(dS ** 2 + dT ** 2)

            # Only consider nearby grid-neighbor blocks
            if dist < best_dist and dist <= self.place_dx * 1.75:
                best_dist = dist
                best_block = (block_S_snap, block_T_snap, dS, dT)

        if best_block is None:
            return default_vec

        block_S_snap, block_T_snap, dS, dT = best_block

        # If target is mostly beside the existing block, approach along T.
        if abs(dT) > abs(dS):
            if dT > 0.0:
                # Target is on +T side of block.
                # Robot approaches from +T side, pushing toward -T.
                approach_vec = self.place_perp_hat
                approach_label = "+T side"
            else:
                # Target is on -T side of block.
                # Robot approaches from -T side, pushing toward +T.
                approach_vec = -self.place_perp_hat
                approach_label = "-T side"

        else:
            if dS > 0.0:
                # Target is on +S side of block.
                # Normally approach from +S side, pushing toward -S.
                if target_on_B_side:
                    # This would approach from behind beacon B, so reject S approach.
                    if dT >= 0.0:
                        approach_vec = self.place_perp_hat
                        approach_label = "+T side fallback"
                    else:
                        approach_vec = -self.place_perp_hat
                        approach_label = "-T side fallback"
                else:
                    approach_vec = self.place_ab_hat
                    approach_label = "+S side"

            else:
                # Target is on -S side of block.
                # Normally approach from -S side, pushing toward +S.
                if target_on_A_side:
                    # This would approach from behind beacon A, so reject S approach.
                    if dT >= 0.0:
                        approach_vec = self.place_perp_hat
                        approach_label = "+T side fallback"
                    else:
                        approach_vec = -self.place_perp_hat
                        approach_label = "-T side fallback"
                else:
                    approach_vec = -self.place_ab_hat
                    approach_label = "-S side"

        self.get_logger().info(
            f"Placement approach selected: {approach_label}, "
            f"target_ST=({target_S:.2f}, {target_T:.2f}), "
            f"block_snap=({block_S_snap:.2f}, {block_T_snap:.2f}), "
            f"dS={dS:.2f}, dT={dT:.2f}"
        )

        return approach_vec

    def known_object_clearance_mask(self, X, Y):
        mask = np.ones(X.shape, dtype=bool)

        # Tune these
        beacon_clearance = 0.15
        block_clearance = 0.15

        # Block around beacons
        if self.beacons[0, 2] == 42:
            ax, ay = self.beacons[0, 0], self.beacons[0, 1]
            dist_A = np.sqrt((X - ax) ** 2 + (Y - ay) ** 2)
            mask &= dist_A >= beacon_clearance

        if self.beacons[1, 2] == 47:
            bx, by = self.beacons[1, 0], self.beacons[1, 1]
            dist_B = np.sqrt((X - bx) ** 2 + (Y - by) ** 2)
            mask &= dist_B >= beacon_clearance

        # Block around all remembered blocks
        if self.blocks is not None and len(self.blocks) > 0:
            for i in range(len(self.blocks)):
                block_x = self.blocks[i, 0]
                block_y = self.blocks[i, 1]

                dist_block = np.sqrt((X - block_x) ** 2 + (Y - block_y) ** 2)
                mask &= dist_block >= block_clearance

        return mask

    def structural_adjacency_mask(self, S, T):
        """
        A placement cell is valid only if it is adjacent to a beacon
        or adjacent to an already confirmed GRID_BLOCK.

        This does not score cells. It only marks cells as possible/impossible.
        """

        mask = np.zeros(S.shape, dtype=bool)

        dx = self.place_dx
        neighbor_tol = dx * 0.45

        adjacency_points = []

        # Beacon A at S=0, T=0
        adjacency_points.extend([
            (0.0 + dx, 0.0),
            (0.0, 0.0 + dx),
            (0.0, 0.0 - dx),
        ])

        # Beacon B at S=AB_len, T=0
        adjacency_points.extend([
            (self.place_AB_len - dx, 0.0),
            (self.place_AB_len, 0.0 + dx),
            (self.place_AB_len, 0.0 - dx),
        ])

        # Existing grid blocks
        if self.grid_blocks is not None and len(self.grid_blocks) > 0:
            for b in self.grid_blocks:
                block_S = b[3]
                block_T = b[4]

                S_snap = round(block_S / dx) * dx
                T_snap = round(block_T / dx) * dx

                adjacency_points.extend([
                    (S_snap + dx, T_snap),
                    (S_snap - dx, T_snap),
                    (S_snap, T_snap + dx),
                    (S_snap, T_snap - dx),
                ])

        for nS, nT in adjacency_points:
            near = (
                (np.abs(S - nS) <= neighbor_tol) &
                (np.abs(T - nT) <= neighbor_tol)
            )
            mask |= near

        return mask



# #####################################################################################
# ################################ GENERAL MOTION ######################################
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


# #####################################################################################
# ##################################### CALLBACKS ######################################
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

            elif marker_id == 47:
                self.beacons[1, 0] = corrected_x
                self.beacons[1, 1] = corrected_y
                self.beacons[1, 2] = marker_id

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
            "DRIVE_TO_PLACEMENT_APPROACH",
            "ALIGN_TO_PLACEMENT_APPROACH",
            "REFINE_PLACEMENT_WITH_CAMERA",
            "AT_PLACEMENT"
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