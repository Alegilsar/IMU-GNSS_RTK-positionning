import numpy as np
from scipy.spatial.transform import Rotation as R

class INS:

    def __init__(self, init_pos, init_vel, init_quat, g_ned = np.array([0, 0, 9.81])):

        """
        init_pos - position in coords [N, E, D], (s)
        init_vel - initial velocity  [N, E, D] (m/s)
        init_quat - init quaternions  [w, x, y, z]
        g_ned - gravity in NED  
        """
        self.pos = init_pos.copy()
        self.vel = init_vel.copy()
        self.quat = init_quat.copy()
        self.g_ned = g_ned
        
        self.pos_his = [self.pos.copy()]
        self.vel_his = [self.vel.copy()]
        self.quat_his = [self.quat.copy()]

    def integrate(self, acc_body, gyro_body, dt):

        self.quat = self._integrate_quat(self.quat, gyro_body, dt)
        
        rot = R.from_quat(self.quat)
        acc_world = rot.apply(acc_body)

        acc_true = acc_world - self.g_ned

        self.vel = self.vel + acc_true * dt
        self.pos = self.pos + self.vel * dt

        # append pos,vel, quats in histoiry

        self.pos_his.append(self.pos.copy())
        self.vel_his.append(self.vel.copy())
        self.quat_his.append(self.quat.copy())
        
    def get_state(self):
        return self.pos.copy(), self.vel.copy(), self.quat.copy() 

    @staticmethod
    def _integrate_quat(q, omega, dt):
        
        omega_norm  = np.linalg.norm(omega)

        if omega > 1e-10:
            theta = omega_norm * dt
            axis = omega / omega_norm

            delta_q = np.array([
                np.cos(theta/2),
                np.sin(theta/2)*axis[0],
                np.sin(theta/2)*axis[1],
                np.sin(theta/2)*axis[2]

            ]) 
        else:
            delta_q = np.array([1.0, 0.0, 0.0, 0.0])

        q_new = INS._quat_multi(q, delta_q)

        return q_new / np.linalg.norm(q_new)
    
    @staticmethod

    def _quat_multi(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 -z1*z2, 
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

