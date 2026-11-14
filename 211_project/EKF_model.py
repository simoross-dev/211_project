import numpy as np
from numpy.linalg import inv
import math 
import rclpy
from rclpy.node import Node
from tf_transformations import euler_from_quaternion
import turtlebebot3_perception 
from landmark_msgs.msg import LandmarkArray

import localization_utils



from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class RobotEKF(Node):

     def __init__(self,dim_x=3,dim_u=2,eval_mu=None,eval_Gt=None,eval_Vt=None):

        super().__init__('EKF_prediction')

        self.coordinates_x=self.declare_parameter('x',[1.207,2.975,4.074,3.744,0.922,2.563,3.951,2.209,4.556,4.314]).value
        self.coordinates_y=self.declare_parameter('y',[0.769,1.358,0.579,0.309,-0.746,0.421,-0.515,0.710,1.251,-0.452]).value
        
        self.id=self.declare_parameter('id', [1,2,3,4,5,6,7,8,9,10,11,12,13,14]).value
        
        

        self.alpha=self.declare_parameter('alpha',[0.1, 0.1, 0.1, 0.1]).value
        self.measurement_noise=self.declare_parameter('measurement_noise',[0.1,0.1]).value

        self.period=self.declare_parameter('period',0.05).value
        self.odom_sub=self.create_subscription(Odometry,'odom',self.odom_callback,10)
        self.laser_sub=self.create_subscription(LandmarkArray,'landmarks',self.landmarks_callback,10)
        self.timer=self.create_timer(self.period,self.prediction_callback,)

        self.landmark_coordinates = {}
        for id, x, y in zip(self.id, self.coordinates_x, self.coordinates_y, strict=True):
            self.landmark_coordinates[int(id)] = (float(x), float(y))
          
          

        #initializes the filter variables using matrices
        self.mu=np.zeros((dim_x,1)) #mean state value estimation
        self.sigma = np.eye(dim_x) #covariance of the estimation
        self.Mt=np.eye(dim_u) #noise of the command process
        
        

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
     def landmarks_callback(self,msg):
            self.landmark_meas={}
            self.xythe_meas={}
            self.landmarks=msg
            for id in self.landmarks.id:
                 if id not in self.landmark_coordinates:
                     continue
                 else:
                      phi=localization_utils.wrap_angle(self.landmarks.bearing)
                      self.landmark_meas[id]=np.array([[self.landmarks.range],[phi]])
            for id,z in self.landmark_meas.items():
                 for id,(x_obs, y_obs) in self.landmark_coordinates.items():
                
                  self.xythe_meas[id]=np.array([[x_obs+z[0,0]*math.cos(z[1,0])],[y_obs+z[0,0]*math.sin(z[1,0])],[self.yaw-z[1,0]]])
            
            

     

     

    

         

            
     """ def eval_Gt(self,u,prev_state,dt): #jacobian with respect to the state (x,y,theta_z or yaw)

         theta=prev_state[2,0] #state stands for (x,y,theta) from the odometry message

         v,w= u[0,0], u[1,0] #velocity command from the odometry message 

         Gt= np.array([[1, 0, (v/w)*(-math.cos(theta)+math.cos(theta+w*dt))],
                       [0,1,(v/w)*(-math.sin(theta)+math.sin(theta+w*dt))],
                       [0,0,1]])

         return Gt


     def eval_Vt(self,u,prev_state,dt): #jacobian with respect to the command

         theta=prev_state[2,0]
         
         v,w= u[0,0], u[1,0]

         Vt=np.array([[(-math.sin(theta)+math.sin(theta+w*dt))/w, (v/(w**2))*(math.sin(theta)-math.sin(theta+w*dt))+(v/w)*(math.cos(theta+w*dt)*dt)],
                      [(1/w)*(math.cos(theta)-math.cos(w*dt)), (-v/(w**2))*(math.cos(theta)-math.cos(theta+w*dt))+(v/w)*(math.sin(theta+w*dt)*dt)],
                      [0,dt]])

         return Vt

     def eval_Mt(self,u,alpha_1,alpha_2,alpha_3,alpha_4):

         v,w= u[0,0], u[1,0]

         Mt=np.array([[alpha_1*(v**2)+alpha_2*(w**2),0],
                      [0,alpha_3*(v**2)+alpha_4*(w**2)]]) #define the alpha 
         return Mt

     def eval_mu(self,u,prev_mu,dt): # evaluate the new predicted mean value

         theta=prev_mu[2,0]
         v,w_act= u[0,0], u[1,0]
         
         w= max(w_act,1e-9) 
              
         eval_mu= prev_mu + np.array([[(-v/w)*math.sin(theta)+(v/w)*math.sin(theta+w*dt)],
                                    [(v/w)*math.cos(theta)+(-v/w)*math.cos(theta+w*dt)],
                                    [w*dt]])
         return eval_mu """
         
    #  def distance(self,coordinates,mu):

    #       x,y,theta= mu[0],mu[1],mu[2]

    #       for id in coordinates:

    #           x_obs,y_obs,_= coordinates[id]

    #           lin_distance=math.hypot(x_obs-x,y_obs-y)

    #           angular_pos= math.atan2(y_obs-y,x_obs-x)-theta

    #           self.distances[id]=np.array([lin_distance],[angular_pos])

    #       return self.distances



     def prediction_callback(self):
         dim_x=[3,1]
         u=[self.v,self.w]
         
         x=[self.x_act,self.y_act,self.yaw]
         dt= self.period
         alpha=self.alpha

         if self.mu==np.zeros(dim_x):
              prev_state=np.array([x[0],x[1],x[2]])
              prev_sigma=np.eye(dim_x)
         else:
              prev_state=self.corrected_state
              prev_sigma=self.corrected_sigma

        #prediction step of the EKF
         pred_mu=localization_utils.eval_mu(u,prev_state,dt)

         Gt=localization_utils.eval_Gt(u,prev_state,dt)
         Vt=localization_utils.eval_Vt(u,prev_state,dt)
         Mt=localization_utils.eval_Mt(u,alpha)
         pred_sigma=localization_utils.sigma_pred_func(prev_sigma, Gt, Vt, Mt)
         Ht=localization_utils.eval_Ht(pred_mu,self.landmark_meas)
        
        #correction step of the EKF

         Qt=localization_utils.Qt(self.measurement_noise) 
         St=localization_utils.St_func(Ht,pred_sigma,Qt)
         Kt=localization_utils.Kt_func(pred_sigma,Ht,St)

         z_pred=localization_utils.z_pred_func(pred_mu,self.landmark_meas)
         xythe_pred={}
         for id,z in z_pred.items():
             for id_2,(x_obs, y_obs) in self.landmark_coordinates.items():
                 if id==id_2:
                    
                  xythe_pred[id]=np.array([[x_obs+z[0,0]*math.cos(z[1,0])],[y_obs+z[0,0]*math.sin(z[1,0])],[self.yaw-z[1,0]]])

         error={}
         for id,z in self.xythe_meas.items():
             error[id]=z-xythe_pred[id]

         correction={}
         for id,z in Kt.items():
             correction[id]=Kt[id]@error[id]
         corrected_state={}
         for id,k in correction.items():
             corrected_state[id]=pred_mu+k

            
         
         
         
         
        











         


        

         












         


         





    





          










         



         
         