import numpy as np
from numpy.linalg import inv
import math 
import rclpy
from rclpy.node import Node
from tf_transformations import euler_from_quaternion, quaternion_from_euler
from landmark_msgs.msg import LandmarkArray


from . import localization_utils



from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class RobotEKF(Node):

    def __init__(self,dim_x=3,dim_u=2,eval_mu=None,eval_Gt=None,eval_Vt=None):

        super().__init__('EKF_prediction')

        self.coordinates_x=self.declare_parameter('x',[1.207,2.975,4.074,3.744,0.922,2.563,3.951,2.209,4.556,4.314]).value
        self.coordinates_y=self.declare_parameter('y',[0.769,1.358,0.579,0.309,-0.746,0.421,-0.515,0.710,1.251,-0.452]).value
        
        self.id=self.declare_parameter('id', [0,1,2,4,5,6,7,9,10,14]).value
        
        

        self.alpha=self.declare_parameter('alpha',[0.1, 0.1, 0.1, 0.1]).value
        self.measurement_noise=self.declare_parameter('measurement_noise',[0.1,0.1]).value

        self.period=self.declare_parameter('period',0.05).value
        self.odom_sub=self.create_subscription(Odometry,'odom',self.odom_callback,10)
        self.laser_sub=self.create_subscription(LandmarkArray,'landmarks',self.landmarks_callback,10)
        self.timer=self.create_timer(self.period,self.prediction_callback)
        self.ekf_pub = self.create_publisher(Odometry, '/ekf', 10)

        self.landmark_coordinates = {}
        for id, x, y in zip(self.id, self.coordinates_x, self.coordinates_y, strict=True):
            self.landmark_coordinates[int(id)] = (float(x), float(y))
          
          

        #initializes the filter variables using matrices
        self.mu=np.zeros((dim_x,1)) #mean state value estimation
        self.sigma = np.eye(dim_x) #covariance of the estimation
        self.Mt=np.eye(dim_u) #noise of the command process
        self.initialized=False
        self.have_odom=False
        self.v = self.w = 0.0
        self.landmark_meas = {}

        self._I = np.eye(dim_x)  # identity matrix used for computations
        self.distances={}
           







    def odom_callback(self,msg):

            [self.x_act,self.y_act,self.z_act]=[msg.pose.pose.position.x,
                                 msg.pose.pose.position.y,
                                 msg.pose.pose.position.z ] # take the actual position of the robot in the map 

            self.quat=[msg.pose.pose.orientation.x,
                  msg.pose.pose.orientation.y,
                  msg.pose.pose.orientation.z,
                  msg.pose.pose.orientation.w ] # take the actual orientation of the robot in the map 
            _,_,self.yaw=euler_from_quaternion(self.quat)
            [self.v,self.w]=[msg.twist.twist.linear.x,
                             msg.twist.twist.angular.z]
            self.have_odom=True
    def landmarks_callback(self,msg):
            if not self.initialized:
                return
            mu,sigma=self.mu,self.sigma
            Qt=localization_utils.Qt(self.measurement_noise)
    
            for lm in self.msg.landmarks:
                if lm.id not in self.landmark_coordinates:
                     continue
                 
                phi=localization_utils.wrap_angle(lm.bearing)
                r=float(lm.range)
                z=np.array([[r],[phi]])
                coordinates={lm.id:self.landmark_coordinates[lm.id]} #coordinates of the seen lanmarks
                Ht=localization_utils.eval_Ht(mu,coordinates)
                if lm.id not in Ht: # continue because we could have a landmark with a range too small to be considered, maybe a bigger value needs to be considered? look in the function  
                    self.get_logger().warn(f"Landmark {lm.id} too close to the estimated pose, skipping the update")
                    continue 
                z_hat=localization_utils.z_pred_func(mu,coordinates)
                St=localization_utils.St_func(Ht,sigma,Qt)
                Kt=localization_utils.Kt_func(sigma,Ht,St)
                 
                innov=z-z_hat[lm.id] #innovtion for the id landmark  
                innov[1,0]=localization_utils.wrap_angle(innov[1,0])
                mu=mu+Kt[lm.id] @ innov
                mu[2,0]=localization_utils.wrap_angle(mu[2,0]) #correction of the angle 
                sigma=(self._I-Kt[lm.id] @ Ht[lm.id]) @ sigma
                 
            self.mu, self.sigma = mu, sigma

            self.publish_estimated_pose() # function needed beacause we need to publish and also we are working with np array, so we need to move to the odometry structure
     
    def publish_estimated_pose(self):
        output_msg = Odometry()
        output_msg.header.stamp = self.get_clock().now().to_msg()
        output_msg.header.frame_id = 'odom'

        output_msg.pose.pose.position.x = float(self.mu[0, 0])
        output_msg.pose.pose.position.y = float(self.mu[1, 0])

        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, float(self.mu[2, 0]))
        output_msg.pose.pose.orientation.x = qx
        output_msg.pose.pose.orientation.y = qy
        output_msg.pose.pose.orientation.z = qz
        output_msg.pose.pose.orientation.w = qw

        # ask if we need to publish the covariance matrix also because it' s 6x6 matrix and ours is a 3x3 

        self.ekf_pub.publish(output_msg)

    def prediction_callback(self):
         if not self.have_odom:
             return
         if not self.initialized:
              self.mu = np.array([[self.x_act], [self.y_act], [self.yaw]])
              self.sigma = np.eye(3)
              self.initialized = True
         
         u=np.array([[self.v],[self.w]])
         dt = self.period
         
         
        #prediction step of the EKF
         mu=localization_utils.eval_mu(u,self.mu,dt)

         Gt=localization_utils.eval_Gt(u,self.mu,dt)
         Vt=localization_utils.eval_Vt(u,self.mu,dt)
         Mt=localization_utils.eval_Mt(u,self.alpha)
         pred_sigma=localization_utils.sigma_pred_func(self.sigma, Gt, Vt, Mt)



def main(args=None):
    rclpy.init(args=args)
    node = RobotEKF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
        
        
         

         
         
         
         
         
        











         


        

         












         


         





    





          










         



         
         