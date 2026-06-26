import numpy as np
import matplotlib.pyplot as plt 
from scipy.spatial.transform import Rotation as R



class TraceGenerator:
    def __init__(self, sampling : float , duration : float):
        self.SampRate = sampling
        self.TotalTime = duration

        self.dt = 1/self.SampRate
        self.time = np.arange(0.0, self.TotalTime, self.dt)
        self.n_samples = len(self.time)

        self.g_ned = np.array([0, 0, 9.81])

        self.pos_ned = np.zeros((self.n_samples, 3))  # Position [N, E, D]
        self.vel_ned = np.zeros((self.n_samples, 3))  # Velocity [N, E, D]
        self.quat = np.zeros((self.n_samples, 4))     # quart [w, x, y, z]
        self.acc_body = np.zeros((self.n_samples, 3)) # try_acc (body frame)
        self.gyro_body = np.zeros((self.n_samples, 3)) # gyro_body

        # simple postion and state tracking
        self.current_idx = 0
        self.current_pos = np.array([0.0, 0.0, 0.0])
        self.current_vel = np.array([0.0, 0.0, 0.0])
        self.current_yaw = 0.0

        self.total_duration = 0.0
        self.metadata = {
            'dt': self.dt,
            'duration': duration,
            'maneuvers': []
        }

    def _yaw_to_quat(self, yaw):
        
        return np.array([np.cos(yaw/2), 0.0, 0.0, np.sin(yaw/2)])
    
    def _record_state(self, gyro, acc):
       
        if self.current_idx >= self.n_samples:
            return False
        
        i = self.current_idx
        self.time[i] = i * self.dt
        self.pos_ned[i] = self.current_pos
        self.vel_ned[i] = self.current_vel
        self.quat[i] = self._yaw_to_quat(self.current_yaw)
        self.gyro_body[i, :] = gyro
        self.acc_body[i] = acc
        
        self.current_idx += 1
        return True
    
    def _body_from_ned(self, vec_ned):
        """Переводит вектор из NED в body frame (только yaw)"""
        c, s = np.cos(self.current_yaw), np.sin(self.current_yaw)
        
        return np.array([
            c * vec_ned[0] + s * vec_ned[1],
            -s * vec_ned[0] + c * vec_ned[1],
            vec_ned[2]
        ])
    
    
    def StraightLine(self, Vel : float, headangl_deg: int, duration: float) -> np.array :
        '''
        Generate straight tragectory with 
        Vel - velocity 
        headangl - angle of head to east in degree
        
        '''
        self.total_duration += duration
        line_samp= int(round(duration/self.dt)) 

        headangl = np.deg2rad(headangl_deg)
        self.current_yaw = headangl
        
        vel_n = Vel*np.cos(headangl)
        vel_e = Vel*np.sin(headangl)
        self.current_vel = [vel_n, vel_e, 0.0]

        # quaternion calculation
 

        g_body = self._body_from_ned(self.g_ned)
        acc = -g_body
        gyro = np.zeros(3)

        for _ in range(line_samp):
            if not self._record_state(gyro, acc):
                break



            self.current_pos = self.current_pos + np.dot(self.current_vel, self.dt)

        self.metadata['maneuvers'].append({
            'type': 'straight_line',
            'v0': Vel,
            'heading_deg': headangl_deg
        })
    def Turnline(self,turn_rate: float ,turn_duration: float, v0: float):
        '''
        ang_vel - угловая скорость 
        turn_duration - длительность поворота 
        v0 - скорость 
        '''
        self.total_duration += turn_duration
        turn_samp = int(turn_duration/self.dt)

        
        for _ in range(turn_samp):
            gyro = np.array([0.0, 0.0, turn_rate])
    
            centripetal_ned = np.array([
                -v0 * turn_rate * np.sin(self.current_yaw),
                 v0 * turn_rate * np.cos(self.current_yaw),
                 0.0
            ])

            centripetal_body = self._body_from_ned(centripetal_ned)
            g_body = self._body_from_ned(self.g_ned)
            acc = centripetal_body - g_body


            if not self._record_state(gyro, acc):
                break
    
            self.current_yaw += turn_rate * self.dt
        
            self.current_vel = np.array([
                v0 * np.cos(self.current_yaw),
                v0 * np.sin(self.current_yaw),
                0.0
            ])

            self.current_pos = self.current_pos + self.current_vel * self.dt
        
        self.metadata['maneuvers'].append({
            'type': 'turn',
            'v0': v0,
            'turn_rate_dps': turn_rate,
            'duration': turn_duration,
            'total_angl': np.degrees(turn_rate * turn_duration)
            })


    def save(self, filename):
        """Сохранить траекторию в .npz файл"""
        np.savez(
            filename,
            time=self.time,
            pos_ned=self.pos_ned,
            vel_ned=self.vel_ned,
            quat=self.quat,
            acc_body=self.acc_body,
            gyro_body=self.gyro_body,
            metadata=json.dumps(self.metadata)
        )
        print(f"Траектория сохранена в {filename}")

    def load(self ):
        pass
    

if __name__ == "__main__":
    gen = TraceGenerator(sampling=100, duration=60.0)

    gen.StraightLine(10.0, 20.0, 40.0)
    gen.Turnline(turn_rate=0.2,turn_duration=20.0, v0=20.0)

    # Визуализация
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # Позиция
    axes[0, 0].plot(gen.time, gen.pos_ned[:, 0], label='North')
    axes[0, 0].plot(gen.time, gen.pos_ned[:, 1], label='East')
    axes[0, 0].plot(gen.time, gen.pos_ned[:, 2], label='Down')
    axes[0, 0].set_title('Position (NED)')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Position (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Скорость
    axes[0, 1].plot(gen.time, gen.vel_ned[:, 0], label='Vn')
    axes[0, 1].plot(gen.time, gen.vel_ned[:, 1], label='Ve')
    axes[0, 1].plot(gen.time, gen.vel_ned[:, 2], label='Vd')
    axes[0, 1].set_title('Velocity (NED)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Velocity (m/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Ускорение IMU
    axes[1, 0].plot(gen.time, gen.acc_body[:, 0], label='Ax')
    axes[1, 0].plot(gen.time, gen.acc_body[:, 1], label='Ay')
    axes[1, 0].plot(gen.time, gen.acc_body[:, 2], label='Az')
    axes[1, 0].set_title('IMU Acceleration (Body Frame)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Acceleration (m/s²)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Угловая скорость IMU
    axes[1, 1].plot(gen.time, gen.gyro_body[:, 0], label='ωx')
    axes[1, 1].plot(gen.time, gen.gyro_body[:, 1], label='ωy')
    axes[1, 1].plot(gen.time, gen.gyro_body[:, 2], label='ωz')
    axes[1, 1].set_title('IMU Angular Rate (Body Frame)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Angular Rate (rad/s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Траектория в плане
    axes[2, 0].plot(gen.pos_ned[:, 1], gen.pos_ned[:, 0], 'b-', linewidth=2)
    axes[2, 0].set_title('Trajectory (Top View)')
    axes[2, 0].set_xlabel('East (m)')
    axes[2, 0].set_ylabel('North (m)')
    axes[2, 0].grid(True)
    axes[2, 0].axis('equal')
    
    # Ориентация (Yaw)
    yaw = np.degrees(2 * np.arctan2(gen.quat[:, 3], gen.quat[:, 0]))
    axes[2, 1].plot(gen.time, yaw)
    axes[2, 1].set_title('Yaw Angle')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].set_ylabel('Yaw (degrees)')
    axes[2, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('trajectory_ground_truth.png', dpi=150)
    plt.show()
    
    print(f"Сгенерировано {gen.n_samples} отсчетов")
    print(f"Длительность: {gen.TotalTime} с")
    print(f"Конечная позиция: N={gen.pos_ned[-1, 0]:.2f}, E={gen.pos_ned[-1, 1]:.2f}")