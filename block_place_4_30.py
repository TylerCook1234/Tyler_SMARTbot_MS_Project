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
        self.ob_av_on = False

        self.max_linear = 0.1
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

# #####################################################################################
# ################################### STATE MACHINE ################################### 
# #####################################################################################

    def state_machine(self):

        ####### RANDOM SEARCH UNTIL BLOCK AND BEACONS ARE FOUND################
        self.max_linear = 0.1
        if self.block_hold == False and ((self.beacons[0,2]+self.beacons[1,2]) < 48 or len(self.blocks) < 1):
            self.found_everything = False
            self.select_block_switch = False
            self.pick_up_switch = False
            self.pick_up_entry = False
            self.arm_move = False
            self.block_hold = False
            self.arm_pos_count = 0
            self.stow = \
                JointState(
                    name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                    position = self.arm_pos[0],
                    velocity = [0.0,0.0,0.0,0.0],
                    effort   = [0.0,0.0,0.0,0.0]
                )
            self.arm_pub.publish(self.stow)
            self.ob_av_on = True
            self.rand_search()

        ##### With Blocks and Beacons Found We can move on ####################
        elif not self.found_everything:
            self.get_logger().info("FOUND EVERYTHING")
            self.select_block_switch = True
            self.pick_up_entry = True
            self.found_everything = True

        if self.select_block_switch:
            x_block, y_block = self.select_block()
            self.goal_x = x_block
            self.goal_y = y_block
            d = np.sqrt((self.x_pos - x_block)**2 + (self.y_pos - y_block)**2)
            self.get_logger().info(str(d))

            if d >= 0.5:
                self.ob_av_on = True
                self.drive_approach()
            else:
                self.ob_av_on = False
                self.max_linear = 0.05
                self.drive_approach()
            
            if d <= 0.18:
                self.ob_av_on = False
                twist = Twist()
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.cmd_pub.publish(twist)
                self.select_block_switch = False
                self.pick_up_switch = True

        if self.pick_up_switch:
            self.ob_av_on = False
            self.pick_up()
        
        if self.block_hold:
            target_x, target_y = self.pick_placement()
            ready = self.place_lineup(target_x, target_y)
            if ready:
                self.stow = \
                    JointState(
                        name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                        position = self.arm_pos[5],
                        velocity = [0.0,0.0,0.0,0.0],
                        effort   = [0.0,0.0,0.0,0.0]
                    )
                self.arm_pub.publish(self.stow)
                twist = Twist()
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.cmd_pub.publish(twist)
                self.arm_pos_count = 5
                while True:
                    arm_err = self.arm_pos[self.arm_pos_count,:] - self.curr_arm_pos.flatten()
                    total_err = np.linalg.norm(arm_err)
                    if abs(total_err) <= 0.1:
                        self.arm_pos_count = self.arm_pos_count -1
                        if self.arm_pos_count == 0:
                            self.arm_pos_count = 0
                        move = \
                            JointState(
                                name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                                position = self.arm_pos[self.arm_pos_count],
                                velocity = [0.0,0.0,0.0,0.0],
                                effort   = [0.0,0.0,0.0,0.0]
                            )
                        self.arm_pub.publish(move)
                # trigger arm drop
                # self.placement_computed = False
                # self.placement_target = None
                # self.place_phase = 1
                # self.block_hold = False

# #####################################################################################
# ################################## ROBOT FUNCTIONS ################################## 
# #####################################################################################

    def rand_search(self):
        if self.rand_time <= 1.0:
            self.get_logger().info('RANDOM SEARCHING')
            chosen_angle = None
            if len(self.scan_raw) > 0:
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
            
            self.goal_x = self.x_pos + 2*np.cos(chosen_angle + self.yaw)
            self.goal_y = self.y_pos + 2*np.sin(chosen_angle + self.yaw)

        self.drive_approach()

    def ob_av(self):
        if len(self.scan_raw) == 0:
            return 0.0

        repulsion = 0.0
        influence_range = 1.0  # only care about obstacles within 0.8m

        for i in range(len(self.scan_raw)):
            angle = self.scan_raw[i, 0]
            dist  = self.scan_raw[i, 1] - 0.15

            if dist <= influence_range:

                forward_weight = math.cos(angle)**2
                strength = forward_weight * (-math.sin(angle)) / (dist ** 2)

                if not math.isfinite(strength):  # catches +inf, -inf, and nan
                    continue 

                repulsion += strength

        w_obs = repulsion * self.k_obs
        # w_obs = repulsion

        # Dead band - ignore tiny corrections
        if abs(w_obs) < 0.05:
            w_obs = 0.0

        # Hard clamp so it can never overpower your heading controller entirely
        w_obs = max(-self.max_angular, min(self.max_angular, w_obs))

        self.get_logger().info('REPULSION STRENGTH')
        self.get_logger().info(str(w_obs))

        return w_obs

    def drive_approach(self):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos
    
        heading_error = math.atan2(dy, dx) - self.yaw
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        if self.ob_av_on:
            w_obs = self.ob_av()
            angular_vel = self.angular_kp * heading_error + w_obs
            # angular_vel = self.angular_kp * heading_error
        else:
            angular_vel = self.angular_kp * heading_error
        
        angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))

        linear_vel = self.max_linear * (1-(abs(angular_vel)/self.max_angular))
        linear_vel = max(0.0, min(self.max_linear, linear_vel))
        if abs(heading_error) >= np.pi/2:
            linear_vel = 0.0

        twist.linear.x = linear_vel
        twist.angular.z = angular_vel
        # twist.linear.x = 0.0
        # twist.angular.z = 0.0        
        self.cmd_pub.publish(twist)

    def select_block(self):

        score = np.zeros((len(self.blocks), 1))
        for i in range(len(self.blocks)):
            value = self.per_block_value(i)
            score[i] = value
        
        min_idx = int(np.argmin(score))
        x_block = self.blocks[min_idx,0]
        y_block = self.blocks[min_idx,1]

        return x_block, y_block
    
    def pick_up(self):
        twist = Twist()
        if self.pick_up_entry:
            self.heading_goal = self.yaw + np.pi
            self.pick_up_entry = False
        heading_error = self.heading_goal - self.yaw
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        if abs(heading_error) >= 0.02:
            angular_vel = self.angular_kp * heading_error
            angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))
            twist.linear.x = 0.0
            twist.angular.z = angular_vel
            self.cmd_pub.publish(twist)
        elif not self.arm_move:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.arm_move = True

        if self.arm_move:
            arm_err = self.arm_pos[self.arm_pos_count,:] - self.curr_arm_pos.flatten()
            total_err = np.linalg.norm(arm_err)
            if abs(total_err) <= 0.1:
                self.arm_pos_count = self.arm_pos_count + 1
                move = \
                    JointState(
                        name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                        position = self.arm_pos[self.arm_pos_count],
                        velocity = [0.0,0.0,0.0,0.0],
                        effort   = [0.0,0.0,0.0,0.0]
                    )
                self.arm_pub.publish(move)
                if self.arm_pos_count == 6:
                    self.arm_pos_count = 6
                    self.arm_move = False
                    self.pick_up_switch = False
                    self.block_hold = True

    def pick_placement(self):
        map_grid, x_dom, y_dom, dx, cell_centers_X, cell_centers_Y = self.map_gen()

        if not self.placement_computed:
            occupancy = self.placement_check(cell_centers_X, cell_centers_Y, dx)
            map_grid[occupancy == 0.0] = 0.0
            max_idx = np.unravel_index(np.argmax(map_grid), map_grid.shape)
            self.placement_target = (cell_centers_X[max_idx], cell_centers_Y[max_idx])
            self.placement_computed = True

        return self.placement_target

    def place_lineup(self, target_x, target_y):
        twist = Twist()

        nav_threshold   = 0.2
        place_threshold = 0.15

        # --- Only compute geometry on entry to phase 1 ---
        if self.place_phase == 1:

            A = np.array([self.beacons[0, 0], self.beacons[0, 1]])
            B = np.array([self.beacons[1, 0], self.beacons[1, 1]])

            ab_vec = B - A
            ab_angle = np.arctan2(ab_vec[1], ab_vec[0])
            normal_angle = ab_angle + np.pi / 2

            candidates = [ab_angle, ab_angle + np.pi,
                        normal_angle, normal_angle + np.pi]

            dx = target_x - self.x_pos
            dy = target_y - self.y_pos
            bearing = np.arctan2(dy, dx)

            best_approach = min(candidates,
                                key=lambda a: abs((bearing - a + np.pi) % (2 * np.pi) - np.pi))

            # Robot faces AWAY from target — arm hangs over target from behind
            self.place_facing = (best_approach + np.pi + np.pi) % (2 * np.pi) - np.pi

            # Robot centre must be 0.26m IN FRONT of the target along approach axis
            # so that the rear (drop point) lands on the target
            # We approach from BEHIND the target, stopping short by 0.26m
            self.place_x = target_x - 0.26 * np.cos(best_approach)
            self.place_y = target_y - 0.26 * np.sin(best_approach)

            self.get_logger().info(f'Place facing: {math.degrees(self.place_facing):.1f} deg')
            self.get_logger().info(f'Nav target: ({self.place_x:.2f}, {self.place_y:.2f})')

        # --- Phase 1: Drive to nav point (robot centre 0.26m before target) ---
        if self.place_phase == 1:
            pdx = self.place_x - self.x_pos
            pdy = self.place_y - self.y_pos
            dist_to_place = np.sqrt(pdx**2 + pdy**2)

            heading_error = math.atan2(pdy, pdx) - self.yaw
            heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

            angular_vel = self.angular_kp * heading_error
            angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))

            linear_vel = self.max_linear * (1 - abs(angular_vel) / self.max_angular)
            linear_vel = max(0.0, min(self.max_linear, linear_vel))

            if abs(heading_error) >= math.pi / 2:
                linear_vel = 0.0

            twist.linear.x = linear_vel
            twist.angular.z = angular_vel
            self.cmd_pub.publish(twist)

            if dist_to_place < nav_threshold:
                self.get_logger().info('PLACE PHASE 2: SPINNING')
                self.place_phase = 2

            return False

        # --- Phase 2: Spin in place to face AWAY from target ---
        if self.place_phase == 2:
            heading_error = self.place_facing - self.yaw
            heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

            angular_vel = self.angular_kp * heading_error
            angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))

            twist.linear.x = 0.0
            twist.angular.z = angular_vel
            self.cmd_pub.publish(twist)

            if abs(heading_error) < 0.05:
                self.get_logger().info('PLACE PHASE 3: REVERSING')
                self.place_phase = 3

            return False

        # --- Phase 3: Reverse until drop point (0.26m behind centre) is over target ---
        if self.place_phase == 3:
            # Actual drop point is 0.26m behind robot along its current facing
            drop_x = self.x_pos - 0.26 * np.cos(self.yaw)
            drop_y = self.y_pos - 0.26 * np.sin(self.yaw)

            drop_dist = np.sqrt((target_x - drop_x)**2 + (target_y - drop_y)**2)
            self.get_logger().info(f'Drop dist to target: {drop_dist:.3f}')

            # Correct heading while reversing
            heading_error = self.place_facing - self.yaw
            heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi
            angular_vel = self.angular_kp * heading_error
            angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))

            if drop_dist > place_threshold:
                # Negative linear to reverse
                twist.linear.x = -0.03
                twist.angular.z = angular_vel
                self.cmd_pub.publish(twist)
                return False
            else:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.cmd_pub.publish(twist)
                self.get_logger().info('PLACE: ARRIVED - DROPPING BLOCK')
                self.place_phase = 1
                return True

# #####################################################################################
# ################################ PLACEMENT MAP GEN. ################################# 
# #####################################################################################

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

    def map_gen(self, alpha=0.8):

        # --- Extract beacon positions ---
        A = np.array([self.beacons[0,0], self.beacons[0,1]]) #Beacon Number 42
        B = np.array([self.beacons[1,0], self.beacons[1,1]]) #Beacon Number 47

        Q_source = 1.0
        Q_sink   = 1.0
        dx = 0.17  # physical block size in meters

        # --- Compute how many whole cells fit between the beacons ---
        # Then build the domain so exactly that many cells span A to B,
        # with one cell of padding on each side.
        x_min = min(A[0], B[0]) - self.map_expantion
        x_max = max(A[0], B[0]) + self.map_expantion
        y_min = min(A[1], B[1]) - self.map_expantion
        y_max = max(A[1], B[1]) + self.map_expantion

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
        map_grid = alpha * grad_pot_plot - (1 - alpha) * Stream_grid

        cell_centers_x = x_dom + (dx/2.0)
        cell_centers_y = y_dom + (dx/2.0)

        cell_centers_X, cell_centers_Y = np.meshgrid(cell_centers_x, cell_centers_y)

        return map_grid, x_dom, y_dom, dx, cell_centers_X, cell_centers_Y

    def placement_check(self, cell_centers_X, cell_centers_Y, dx):
        # --- LiDAR center position in odom frame ---
        lidar_x = self.x_pos + 0.13 * np.cos(self.yaw)
        lidar_y = self.y_pos + 0.13 * np.sin(self.yaw)

        OCCUPIED = 0.0
        FREE     = 1.0
        angle_threshold = 0.05  # radians, ~3 degrees

        rows, cols = cell_centers_X.shape
        occupancy = np.full((rows, cols), FREE, dtype=float)

        for row in range(rows):
            for col in range(cols):
                cx = cell_centers_X[row, col]
                cy = cell_centers_Y[row, col]

                # --- Vector from LiDAR to cell center ---
                dx_to_cell = cx - lidar_x
                dy_to_cell = cy - lidar_y
                dist_to_cell = np.sqrt(dx_to_cell**2 + dy_to_cell**2)

                # --- Angle to cell in world frame ---
                world_angle = np.arctan2(dy_to_cell, dx_to_cell)

                # --- Convert to LiDAR frame ---
                relative_angle = world_angle - self.yaw
                relative_angle = np.arctan2(np.sin(relative_angle), np.cos(relative_angle))

                # --- Find closest LiDAR ray to this angle ---
                angle_diffs = np.abs(self.scan_raw[:, 0] - relative_angle)
                closest_idx = np.argmin(angle_diffs)

                # --- If no ray is close enough, assume free ---
                if angle_diffs[closest_idx] > angle_threshold:
                    occupancy[row, col] = FREE
                    continue

                lidar_range = self.scan_raw[closest_idx, 1]

                # --- Compare LiDAR range to distance from LiDAR to cell ---
                if lidar_range < dist_to_cell - dx * 0.5:
                    occupancy[row, col] = OCCUPIED
                else:
                    occupancy[row, col] = FREE

        return occupancy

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

        self.state_machine()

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
