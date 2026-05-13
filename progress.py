import rclpy
from rclpy.node import Node

from ros2_aruco_interfaces.msg import ArucoMarkers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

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

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_pub = self.create_publisher(JointState, "/smartbot9/manipulator_goal_joints", 10)

        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0

        self.goal_x = 0.0
        self.goal_y = 0.0
        self.goal_set = False
        # self.goal_set = True

        self.pick_up = False

        self.trigger = 0.0

        self.markers = np.empty((0,3))

    def aruco_callback(self, msg):
        if not msg.marker_ids:
            return
        
        n = len(msg.marker_ids)
        markers_seen = np.zeros((n,3))
        idx = []

        for i in range(n):
            q = msg.poses[i].orientation
            matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
            mark_yaw = math.atan2(matrix[1, 0], matrix[0, 0])

            self.get_logger().info(str(mark_yaw))

            raw_x = msg.poses[i].position.x  + 0.0762*math.cos(mark_yaw)
            raw_y = msg.poses[i].position.y  + 0.0762*math.sin(mark_yaw)

            dist = math.sqrt(raw_x**2 + raw_y**2)
            phi = math.atan2(raw_y, raw_x) + self.corr_yaw

            markers_seen[i,0] = self.x_pos + math.cos(phi)*dist
            markers_seen[i,1] = self.y_pos + math.sin(phi)*dist
            markers_seen[i,2] = 5.0     

        for j in range(n):
            distances = np.sqrt(
                (markers_seen[j, 0] - self.markers[:, 0])**2 +                    
                (markers_seen[j, 1] - self.markers[:, 1])**2
                )
            close_mask = distances < 0.1
            if not np.any(close_mask):
                idx.append(j)
            else:
                self.markers[close_mask] = markers_seen[j]

        if idx:
            self.markers = np.vstack([self.markers, markers_seen[idx]])

        self.get_logger().info(
            f'PMark{self.markers}' 
        )
        self.get_logger().info('###########')

        if self.pick_up == False:
            # d = np.zeros(len(self.markers))
            d = np.sqrt(self.markers[:,0]**2 + self.markers[:, 1]**2)
            min_idx = int(np.argmin(d))

            self.goal_x = self.markers[min_idx,0]
            self.goal_y = self.markers[min_idx,1]

            if self.pick_up == False:
                self.goal_set = True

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

        if self.goal_set == True:
            self.drive_approach(stop_distance=0.25)  # drive to last known goal

        elif self.pick_up == True:
            self.pickup()

        else:
            twist = Twist()
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)  # no goal ever set, stay still

        if self.pick_up == False:
            self.stow = \
                JointState(
                    name     = ['Larm', 'Rarm', 'pitch', 'gripper'],
                    position = [0.0,0.0,0.0,0.0],
                    velocity = [0.0,0.0,0.0,0.0],
                    effort   = [0.0,0.0,0.0,0.0]
                )
            self.arm_pub.publish(self.stow)

# #############################################################################################################

    def drive_approach(self, stop_distance):
        twist = Twist()

        dx = self.goal_x - self.x_pos
        dy = self.goal_y - self.y_pos
        distance = math.sqrt(dx**2 + dy**2)

        if distance <= stop_distance and self.pick_up == False:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_pub.publish(twist)
            self.pick_up = True
            self.goal_set = False
            return
        
        heading_error = math.atan2(dy, dx) - self.yaw
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        # Angular velocity — proportional to heading error
        angular_kp = 1.5
        max_angular = 0.2
        angular_vel = angular_kp * heading_error
        angular_vel = max(-max_angular, min(max_angular, angular_vel))

        # Linear velocity — scaled down as heading error grows
        max_linear = 0.1
        linear_vel = max_linear * max(0.0, math.cos(heading_error))

        twist.linear.x = linear_vel
        twist.angular.z = angular_vel
        # twist.linear.x = 0.0
        # twist.angular.z = 0.1
        self.cmd_pub.publish(twist)

        # self.get_logger().info(
        #     f'distance: {distance:.2f}m | '
        #     f'heading_error: {math.degrees(heading_error):.1f}deg | '
        #     f'linear: {linear_vel:.2f} | angular: {angular_vel:.2f}'
        # )

# #############################################################################################################

    def pickup(self):

# #############################################################################################################
# #############################################################################################################
# #############################################################################################################

import traceback
import sys
import os

def main(args=None):
    try:
        rclpy.init(args=args)
        node = SeenArucoDriver()
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except Exception as e:
        with open('/dev/tty','w') as tty:
            tty.write(traceback.format_exc())
            tty.flush()
        raise


if __name__ == '__main__':
    main()