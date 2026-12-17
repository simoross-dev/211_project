import numpy as np
import math
import rclpy
from rclpy.node import Node
from .dwa_modified import DWA
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from landmark_msgs.msg import LandmarkArray
from tf_transformations import euler_from_quaternion

class Controller(Node):
    def __init__(self):
        super().__init__('controller')

        self.freq = 15.0
        self.dt = 1.0 / self.freq
        self.max_num_steps = 600
        self.feedback_rate = 50
        self.num_ranges = 28
        self.max_lidar_range = 3.5


        self.robot_pose = None
        self.robot_vel = np.array([0.0, 0.0])
        self.goal_pose = None
        self.goal_pose_active = None
        self.scan_data = None
        self.steps = 0
        self.goal_active = False
        self.landmark = False
        self.range = None
        self.bearing = None
        self.goal_search=None
        self.spin=False
        self.init_yaw = None
        self.goal_pose_unk = None
        self.tollerance = 0.1
        self.spin_angle = 0.0
        self.init_pose = np.array([0.0,0.0,0.0])

        self.declare_parameter('weight_angle', 0.5)  
        self.declare_parameter('weight_vel', 0.7)    
        self.declare_parameter('weight_obs', 0.10)  
        alpha = self.get_parameter('weight_angle').value
        beta = self.get_parameter('weight_vel').value
        gamma = self.get_parameter('weight_obs').value  

    
        self.controller = DWA(
            dt = self.dt, 
            sim_time = 2.0, 
            time_granularity = 0.1, 
            v_samples = 10,  
            w_samples = 20, 
            goal_dist_tol = 0.3, 
            collision_tol = 0.05, 
            weight_angle = alpha, 
            weight_vel = beta, 
            weight_obs = gamma, 
            init_pose = self.init_pose, 
            max_linear_acc = 0.5,  
            max_ang_acc = math.pi, 
            max_lin_vel = 0.26, 
            min_lin_vel = 0.0,  
            max_ang_vel = 1.82,  
            min_ang_vel = -1.82,  
            radius = 0.2, 
        )
    # Subscribers, Publishers, and 15 Hz Timer
        self.odom_sub = self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, 'scan', self.scan_callback, 10)
        self.goal_sub = self.create_subscription(PoseStamped, 'goal_pose', self.goal_callback, 10)
        self.landmark_sub = self.create_subscription(LandmarkArray,'camera/landmarks',self.landmark_callback,10)
        

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.feedback_pub = self.create_publisher(String, 'dwa_feedback', 10)
        self.timer = self.create_timer(self.dt, self.timer_callback)
        self.goal_pub = self.create_publisher(PoseStamped, 'goal_pose', 10)
        
        self.get_logger().info(f'Controller weights: (alpha={alpha}, beta={beta}, gamma={gamma})')

    def odom_callback(self, msg):
        # variation here in order to have the robot pose available for the goal callback function
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.q = msg.pose.pose.orientation
       #yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        _,_,self.yaw=euler_from_quaternion([self.q.x, self.q.y, self.q.z, self.q.w])
        self.robot_pose = np.array([self.x, self.y, self.yaw])
        self.robot_vel = np.array([msg.twist.twist.linear.x, msg.twist.twist.angular.z])

    def scan_callback(self, msg):
        self.scan_data = msg

    def goal_callback(self, msg):
        if self.landmark is True:
           
            self.goal_pose = np.array([msg.pose.position.x, msg.pose.position.y])
            self.goal_active = True
            self.steps = 0
            self.get_logger().info(f'New goal location: {self.goal_pose}') 

    def goal_unknown(self,robot_pose):
        if self.landmark is False: 
            self.x_goal=robot_pose[0]+0.50*math.cos(robot_pose[2])#the goal is setted to be 50 cm in front of the robot if the landmark is not seen
            self.y_goal=robot_pose[1]+0.50*math.sin(robot_pose[2])
            self.goal_pose_unk= np.array([self.x_goal,self.y_goal])
            return self.goal_pose_unk
           

    


    def filter_scan(self, scan_msg):
        ranges = np.array(scan_msg.ranges, dtype=np.float64)
        angles = scan_msg.angle_min + np.arange(len(ranges)) * scan_msg.angle_increment

        # FILTERING NAN and INF 
        for i in range(len(ranges)):
            if math.isnan(ranges[i]) or ranges[i] < scan_msg.range_min:
                ranges[i] = scan_msg.range_min
            elif math.isinf(ranges[i]) or ranges[i] > self.max_lidar_range:
                ranges[i] = self.max_lidar_range

        # Split into num_ranges sectors and keep minimum distance per sector
        step = len(ranges) // self.num_ranges
        min_ranges = []
        min_angles = []

        for i in range(0, len(ranges), step):
            sector_ranges = ranges[i:i + step]
            sector_angles = angles[i:i + step]
            best = np.argmin(sector_ranges)
            min_ranges.append(sector_ranges[best])
            min_angles.append(sector_angles[best])
            
        min_ranges = np.array(min_ranges)
        min_angles = np.array(min_angles)

        # Convert valid ranges (< 3.5 m) to global [x, y] coordinates
        valid = min_ranges < self.max_lidar_range
        rx, ry, rth = self.robot_pose
        obs_x = rx + min_ranges[valid] * np.cos(rth + min_angles[valid])
        obs_y = ry + min_ranges[valid] * np.sin(rth + min_angles[valid])

        obstacles_list = []
        for i in range(len(obs_x)):
            obstacles_list.append([obs_x[i], obs_y[i]])

        if len(obstacles_list) > 0:
            obstacles_xy = np.array(obstacles_list)
        else:
            obstacles_xy = np.empty((0, 2))


        return obstacles_xy, min_ranges

    def send_vel(self, v, w,robot_pose=None):
        if  self.spin is False :
            cmd = Twist()
            cmd.linear.x = float(v)
            cmd.angular.z = float(w)
            self.cmd_pub.publish(cmd)
            self.get_logger().info(f'min_range is: {np.min(self.filtered_ranges)}')

        elif self.spin is True and self.landmark is False:
            curr_yaw = self.robot_pose[2]

            if self.init_yaw is None:
                self.init_yaw = curr_yaw
                self.spin_angle = 0.0
            else:
                delta = abs(math.atan2(math.sin(curr_yaw - self.init_yaw), math.cos(curr_yaw - self.init_yaw)))
                self.spin_angle += delta
                self.init_yaw = curr_yaw

            cmd = Twist()
            cmd.linear.x = 0.0

            if self.spin_angle >= 2.0 * math.pi:
                cmd.angular.z = 0.0
                self.cmd_pub.publish(cmd)
                self.spin = False
                self.init_yaw = None
                self.spin_angle = 0.0
                self.goal_search = None
            else:
                cmd.angular.z = 0.5
                self.cmd_pub.publish(cmd)
                self.get_logger().info(f'min_range is: {np.min(self.filtered_ranges)}')




            



    def send_feedback(self, text):
        msg = String()
        msg.data = text
        self.feedback_pub.publish(msg)
        self.get_logger().info(text)

    def landmark_callback(self,msg:LandmarkArray):
        if self.robot_pose is None or len(msg.landmarks) == 0:
            return
       #reading of the range and bearing from the landmark message(check if this is correct)
        self.range = msg.range
        self.bearing = msg.bearing # check if this is correct  

        self.x_goal=self.robot_pose[0]+self.range*np.cos(self.bearing+self.robot_pose[2])#not sure if the bearing is with respcte to the robot rf or wrt to the global one , if global remove the second term
        self.y_goal=self.robot_pose[1]+self.range*np.sin(self.bearing+self.robot_pose[2])#same thing here 

        self.goal_pose_active = np.array([self.x_goal,self.y_goal])
        goal_msg = PoseStamped()
        goal_msg.header.frame_id = 'odom'
        goal_msg.pose.position.x = float(self.x_goal)
        goal_msg.pose.position.y = float(self.y_goal)
        goal_msg.pose.position.z = 0.0
        goal_msg.pose.orientation.w = 1.0


        self.goal_pub.publish(goal_msg)
        
        self.landmark=True
        self.spin = False
        self.spin_angle = 0.0
        self.init_yaw = None
        self.steps = 0
        

        

    def timer_callback(self):
        if  self.robot_pose is None or self.scan_data is None :
            return

        self.steps += 1

        # 1. Check Goal reached
        #dist_to_goal = np.linalg.norm(self.robot_pose[0:2] - self.goal_pose)
        if self.landmark is True and self.goal_pose is not None:
            dist_to_goal=self.range #change here as the range is itself the distance from the goal
        

            
            if dist_to_goal < self.controller.goal_dist_tol:
                self.send_vel(0.0, 0.0)
                self.get_logger().info(f'step 1')
                self.goal_active = False
                self.send_feedback('Goal Reached')
                return

            # 2. Check Timeout
            if self.steps > self.max_num_steps:
                self.send_vel(0.0, 0.0)
                self.get_logger().info(f'step 2')
                self.goal_active = False
                self.send_feedback('Timeout')
                return

            # 3. Filter LiDAR & Safety Collision Check
            obstacles_xy, self.filtered_ranges = self.filter_scan(self.scan_data)
            if np.min(self.filtered_ranges) < self.controller.robot.radius + self.controller.collision_tol:
                self.send_vel(0.0, 0.0)
                self.get_logger().info(f'step 3')
                self.goal_active = False
                self.send_feedback('Collision')
                return

            # 4. Compute & publish DWA command
            u = self.controller.compute_cmd(self.goal_pose, self.robot_pose, self.robot_vel, obstacles_xy)
            self.send_vel(u[0], u[1])

            # 5. Intermediate feedback every N=50 steps
            if self.steps % self.feedback_rate == 0:
                self.send_feedback(f'Distance to goal: {dist_to_goal:.2f} m at step {self.steps}')

        elif self.landmark is False:
            if self.goal_search is None:
            
                self.goal_search=self.goal_unknown(self.robot_pose)
                
                dist_to_goal = np.linalg.norm(self.robot_pose[0:2] - self.goal_search)
            else:
                dist_to_goal = np.linalg.norm(self.robot_pose[0:2] - self.goal_search)
                if dist_to_goal < self.controller.goal_dist_tol:
                    self.spin=True





            
             # 2. Check Timeout
                if self.steps > self.max_num_steps:
                    self.send_vel(0.0, 0.0)
                    self.get_logger().info(f'step 2')
                    self.goal_active = False
                    self.send_feedback('Timeout')
                    return
                
                # 3. Filter LiDAR & Safety Collision Check
                obstacles_xy, self.filtered_ranges = self.filter_scan(self.scan_data)
                if np.min(self.filtered_ranges) < self.controller.robot.radius + self.controller.collision_tol:
                    self.send_vel(0.0, 0.0)
                    self.get_logger().info(f'step 3')
                    self.goal_active = False
                    self.send_feedback('Collision')
                    return
                # 4. Compute & publish DWA command
                if not self.spin:
                    u = self.controller.compute_cmd(self.goal_search, self.robot_pose, self.robot_vel, obstacles_xy)
                    self.send_vel(u[0], u[1])
                else:
                    self.send_vel(0.0, 0.0)
                
                # 5. Intermediate feedback every N=50 steps
                if self.steps % self.feedback_rate == 0:
                    self.send_feedback(f'No goal from landmark at step {self.steps},proceding to move forward')
                


def main(args=None):
    rclpy.init(args=args)
    node = Controller()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()