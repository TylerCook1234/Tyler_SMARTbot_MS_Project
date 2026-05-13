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

# #############################################################################################################
# #############################################################################################################
# #############################################################################################################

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

        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0

        self.max_linear = 0.1
        self.max_angular = 0.5

        self.angular_kp = 1.5

        self.k_obs = 0.004

        self.goal_x = 0.0
        self.goal_y = 0.0


        self.restart = True
        self.goal_set = False
        self.pick_up_entry = False
        self.pick_up_block = False
        self.arm_stop = False
        self.arm_pickup = False
        self.arm_move = False
        self.put_down = False
        self.heading_goal = 0.0
        self.arm_pos_count = 0

        self.place = False

        self.trigger = 0.0

        self.blocks = np.zeros((0,3))
        self.beacons = np.zeros((0,3))
        self.scan_raw = np.empty((0, 2))
        self.arm_pos = np.array([[0, -0.78539, 0.78539, 0.0],         # Stow with no block
                                 [0.0, 0.0, 0.0, 0.0],                # Step 1
                                 [0.0, 0.78539, 1.39626, 0.0],        # Step 2
                                 [-0.31415, 1.11701, 1.25664, 0.0],   # Step 3
                                 [-0.31415, 1.11701, 1.25664, -1.0],  # Grabbing block
                                 [0.0, 0.78539, 1.39626, -1.0],       # Step 4
                                 [0.78539, -0.78539, 0.87266, -1.0]]) # Stow with block
        
        self.curr_arm_pos = np.zeros(4)
        self.curr_arm_vel = np.zeros(4)

        # STATE MACHINE VARIABLES TO DECIDE WHAT TO DO
        self.rand_search_state = False
        self.update_map_state = False
        self.pick_goal_state = False
        self.drive_approach_state = False
        self.pick_up_state = False
        self.place_block_state = False


    def statemachine(self):
        twist = Twist()

        if self.restart == True:
            if len(self.blocks) == 0:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.cmd_pub.publish(twist)

                self.stow = \
                    JointState(
                        name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                        position = self.arm_pos[self.arm_pos_count],
                        velocity = [0.0,0.0,0.0,0.0],
                        effort   = [0.0,0.0,0.0,0.0]
                    )
                self.arm_pub.publish(self.stow)
            else:
                self.goal_set = True
                self.restart = False
                self.stow = \
                    JointState(
                        name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                        position = self.arm_pos[self.arm_pos_count],
                        velocity = [0.0,0.0,0.0,0.0],
                        effort   = [0.0,0.0,0.0,0.0]
                    )
                self.arm_pub.publish(self.stow)

        if self.goal_set == True:
            self.pick_goal()

            if self.goal_x != 0.0:
                dist = np.sqrt((self.x_pos - self.goal_x)**2 + (self.y_pos - self.goal_y)**2)
                if dist >= 0.2:
                    self.drive_approach()
                else:
                    self.goal_set = False
                    self.pick_up_block = True
                    self.pick_up_entry = True
                    twist.linear.x = 0.0
                    twist.angular.z = 0.0
                    self.cmd_pub.publish(twist)
            else:
                self.drive_approach()
                
        if self.pick_up_block == True:
            self.pick_up()
        #     #pick up block
        #     #if pickup check was successful self.pick_up=False and self.place=True
        # if self.place == True:
        #     #place block
        #     #if block is place self.place=False and self.goal_set=True

# #############################################################################################################

    def pick_goal(self):
            d = np.sqrt(self.blocks[:,0]**2 + self.blocks[:, 1]**2)
            min_idx = int(np.argmin(d))

            self.goal_x = self.blocks[min_idx,0]
            self.goal_y = self.blocks[min_idx,1]

# #############################################################################################################

    def pick_up(self):
        twist = Twist()
        if self.pick_up_entry == True:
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
        elif self.arm_move == False and self.put_down == False:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.arm_move = True

        if self.arm_move == True:
            arm_err = self.arm_pos[self.arm_pos_count,:] - self.curr_arm_pos.flatten()
            total_err = np.linalg.norm(arm_err)
            if abs(total_err) <= 0.2:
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
                    self.put_down = True
                

        if self.put_down == True:
            arm_err = self.arm_pos[self.arm_pos_count,:] - self.curr_arm_pos.flatten()
            total_err = np.linalg.norm(arm_err)
            if abs(total_err) <= 0.2:
                self.arm_pos_count = self.arm_pos_count - 1
                move = \
                    JointState(
                        name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                        position = self.arm_pos[self.arm_pos_count],
                        velocity = [0.0,0.0,0.0,0.0],
                        effort   = [0.0,0.0,0.0,0.0]
                    )
                self.arm_pub.publish(move)
                if self.arm_pos_count == 0:
                    self.arm_pos_count = 0
                    self.arm_move = False
                    self.put_down = False

# #############################################################################################################

    def drive_approach(self):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos
        dist = np.sqrt(dx**2 + dy**2)
    
        heading_error = math.atan2(dy, dx) - self.yaw
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        repulsion = 0.0
        for i in range(len(self.scan_raw)):
            r = (-math.sin(self.scan_raw[i,0]))/(self.scan_raw[i,1] ** 2)
            if abs(r) == float('inf'):
                r = 0.0
            repulsion += r
        # self.get_logger().info(f'Repulsion: {repulsion:.4f}')

        w_obs = self.k_obs * repulsion
        if abs(w_obs) <= 0.1 or dist <= 1.0:
            w_obs = 0.0

        self.get_logger().info(f'Repulsion W: {w_obs:.4f}')

        angular_vel = self.angular_kp * heading_error + w_obs
        angular_vel = max(-self.max_angular, min(self.max_angular, angular_vel))

        linear_vel = (self.max_angular - angular_vel)
        linear_vel = max(0.0, min(self.max_linear, linear_vel))
        if dist <= 0.5:
            linear_vel = 0.05

        twist.linear.x = linear_vel
        twist.angular.z = angular_vel
        # twist.linear.x = 0.0
        # twist.angular.z = 0.0
        self.cmd_pub.publish(twist)

# #############################################################################################################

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
                
        self.get_logger().info(str(self.blocks))

# #############################################################################################################

    def odom_callback(self, msg):
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        # Convert quaternion to a rotation matrix and extract yaw
        matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0]) 
        # self.get_logger().info(str(self.yaw))

        self.corr_yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi

        self.statemachine()

# #############################################################################################################

    def scan_callback(self, msg):
        # self.get_logger().info('SCAN HAS BEEN ENTERED')
        num_readings = len(msg.ranges)
        angles = msg.angle_min + np.arange(num_readings) * msg.angle_increment

        ranges = np.array(msg.ranges)

        # Per the message definition, discard values outside [range_min, range_max]
        # and filter to the front-facing FOV: -pi/2 to pi/2
        mask = (
            (angles >= -2.0) & (angles <= 2.0) &
            (ranges >= msg.range_min) & (ranges <= msg.range_max)
        )

        filtered_angles = angles[mask]
        filtered_ranges = ranges[mask]

        # Nx2 array of [angle, range] pairs
        self.scan_raw = np.column_stack((filtered_angles, filtered_ranges))
        # self.get_logger().info(str(self.scan_raw))

# #############################################################################################################

    def joint_callback(self, msg):
        self.curr_arm_pos[0] = msg.position[2]
        self.curr_arm_pos[1] = msg.position[3]
        self.curr_arm_pos[2] = msg.position[4]
        self.curr_arm_pos[3] = msg.position[5]

        self.curr_arm_vel[0] = msg.velocity[2]
        self.curr_arm_vel[1] = msg.velocity[3]
        self.curr_arm_vel[2] = msg.velocity[4]
        self.curr_arm_vel[3] = msg.velocity[5]

# #############################################################################################################

    def time_keeper(self):
        if self.blocks is None:
            return
        for i in range(len(self.blocks) - 1, -1, -1):
            self.blocks[i,2] -= 1.0
            if self.blocks[i,2] <= 0.0:
                self.blocks = np.delete(self.blocks, i, axis=0)
        
        self.get_logger().info(str(self.blocks))

# #############################################################################################################
# #############################################################################################################
# #############################################################################################################




def main(args=None):
    rclpy.init(args=args)
    node = SeenArucoDriver()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

        