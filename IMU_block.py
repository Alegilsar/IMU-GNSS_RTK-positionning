import numpy as np
from dataclasses import dataclass, field
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt


@dataclass
class IMUParams:
    # === gyro effects ===
    gyro_bias: float = 0.0              # Постоянное смещение, °/ч
    gyro_noise_density: float = 0.0     # Белый шум, °/ч/√ч (ARW)
    gyro_bias_instability: float = 0.0  # Случайное блуждание, °/ч
    gyro_bias_correlation_time: float = 3600.0  # Время корреляции, с (обычно ~1 час)
    gyro_scale_factor: float = 0.0      # Ошибка масштабного коэффициента, ppm (1e-6)
    
    # === acc effects  ===
    acc_bias: float = 0.0               # Постоянное смещение, мкг (1e-6 g)
    acc_noise_density: float = 0.0      # Белый шум, мкг/√Гц (VRW)
    acc_bias_instability: float = 0.0   # Случайное блуждание, мкг
    acc_bias_correlation_time: float = 3600.0  # Время корреляции, с
    acc_scale_factor: float = 0.0       # Ошибка масштабного коэффициента, ppm
    
    
    misalignment_deg: float = 0.0       
    
    sample_rate_hz: float = 100.0       # Частота дискретизации
    
    @property
    def dt(self):
        return 1.0 / self.sample_rate_hz
    
CONSUMER_GRADE = IMUParams(
    
    gyro_bias=10.0 * 3600,         #  °/ч
    gyro_noise_density=0.005,      # °/s/√Hz 
    gyro_bias_instability=50.0,    #  °/ч
    gyro_scale_factor=10000.0,     # %
    acc_bias=40000.0,              #  mg
    acc_noise_density=400.0,       #  мкг/√Гц
    acc_bias_instability=10000.0,  #  mg
    acc_scale_factor=10000.0,
    sample_rate_hz=100.0
)

class IMUSimulator:
    """Simulate real process with noise """
    
    def __init__(self, params: IMUParams, seed=None):
        self.p = params
        self.rng = np.random.default_rng(seed)
        
    def simulate(self, gt_acc_body, gt_gyro_body):
        """
        Input:
            gt_acc_body:  (N, 3) ideal acc body frame, м/с²
            gt_gyro_body: (N, 3) ideal gyro в body frame, рад/с
        
        Output:
            acc_meas:  (N, 3) noised acc, м/с²
            gyro_meas: (N, 3) noised gyro, рад/с
            
        """
        N = gt_acc_body.shape[0]
        dt = self.p.dt
        

        # --- Gyro ---
        
        gyro_bias_const = self.rng.normal(0, self._dph_to_radps(self.p.gyro_bias), 3)
        
  
        gyro_white_sigma = self._dph_to_radps(self.p.gyro_noise_density) / np.sqrt(dt)
        gyro_white = self.rng.normal(0, gyro_white_sigma, (N, 3))
        
        # Bias instability 
        gyro_bias_rw = self._generate_markov_process(
            N, dt, 
            sigma=self._dph_to_radps(self.p.gyro_bias_instability),
            tau=self.p.gyro_bias_correlation_time
        )
        
        # --- Acc ---
        acc_bias_const = self._ug_to_ms2(self.p.acc_bias) * self.rng.normal(0, 1, 3)
        
        acc_white_sigma = self._ug_to_ms2(self.p.acc_noise_density) / np.sqrt(dt)
        acc_white = self.rng.normal(0, acc_white_sigma, (N, 3))
        
        acc_bias_rw = self._generate_markov_process(
            N, dt,
            sigma=self._ug_to_ms2(self.p.acc_bias_instability),
            tau=self.p.acc_bias_correlation_time
        )
        
        #== scale factor and miss alagiment 
        gyro_SF = np.eye(3) * (1.0 + self.p.gyro_scale_factor * 1e-6)
        acc_SF = np.eye(3) * (1.0 + self.p.acc_scale_factor * 1e-6)
        
        if abs(self.p.misalignment_deg) > 1e-9:
            mis = np.radians(self.p.misalignment_deg)
            M_gyro = np.eye(3) + self.rng.uniform(-mis, mis, (3, 3))
            M_acc = np.eye(3) + self.rng.uniform(-mis, mis, (3, 3))
            np.fill_diagonal(M_gyro, 1.0)
            np.fill_diagonal(M_acc, 1.0)
        else:
            M_gyro = np.eye(3)
            M_acc = np.eye(3)
        

        # meas = SF @ (M @ true + bias_const + bias_rw) + white
        
        gyro_meas = np.zeros_like(gt_gyro_body)
        acc_meas = np.zeros_like(gt_acc_body)
        
        for i in range(N):
            
            true_g = gt_gyro_body[i]
            g_with_errors = M_gyro @ true_g + gyro_bias_const + gyro_bias_rw[i]
            gyro_meas[i] = gyro_SF @ g_with_errors + gyro_white[i]
            
            
            true_a = gt_acc_body[i]
            a_with_errors = M_acc @ true_a + acc_bias_const + acc_bias_rw[i]
            acc_meas[i] = acc_SF @ a_with_errors + acc_white[i]
        
        info = {
            'gyro_bias_const': gyro_bias_const,
            'gyro_bias_rw': gyro_bias_rw,
            'gyro_white': gyro_white,
            'acc_bias_const': acc_bias_const,
            'acc_bias_rw': acc_bias_rw,
            'acc_white': acc_white,
            'M_gyro': M_gyro,
            'M_acc': M_acc,
        }
        
        return acc_meas, gyro_meas, info
    

    def _generate_markov_process(self, N, dt, sigma, tau):
        """
        Markov proces
        dx = -x/τ dt + σ·√(2/τ)·dW
        
        """
        if sigma < 1e-20 or tau < 1e-20:
            return np.zeros((N, 3))
        
        a = np.exp(-dt / tau)
        b = sigma * np.sqrt(1 - a**2)
        
        x = np.zeros((N, 3))
        w = self.rng.normal(0, 1, (N, 3))
        
        for i in range(1, N):
            x[i] = a * x[i-1] + b * w[i]
        
        return x
    
    @staticmethod
    def _dph_to_radps(dph):
        """°/ч → рад/с"""
        return dph * np.pi / 180.0 / 3600.0
    
    @staticmethod
    def _radps_to_dph(radps):
        """рад/с → °/ч"""
        return radps * 180.0 / np.pi * 3600.0
    
    @staticmethod
    def _ug_to_ms2(ug):
        """мкг (micro-g) → м/с²"""
        return ug * 1e-6 * 9.80665
    
    @staticmethod
    def _ms2_to_ug(ms2):
        """м/с² → мкг"""
        return ms2 / 9.80665 * 1e6
    
if __name__ == "__main__":
    
    from trace_generator import TraceGenerator
    
    gen = TraceGenerator(sampling=100, duration=60.0)
    gen.StraightLine(Vel=10.0, headangl_deg=0.0, duration=20.0)
    gen.Turnline(v0=10.0, turn_rate=18.0, turn_duration=10.0)
    gen.StraightLine(Vel=10.0,headangl_deg= 0.0,  duration=30.0)
    
    gt_acc = gen.acc_body
    gt_gyro = gen.gyro_body
    
    imus = {
        'Consumer': CONSUMER_GRADE,
    }
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    
    colors = {'Consumer': 'red'}
    
    for name, params in imus.items():
        sim = IMUSimulator(params, seed=42)
        acc_meas, gyro_meas, info = sim.simulate(gt_acc, gt_gyro)
        
        # Ошибки
        gyro_err_dph = (gyro_meas - gt_gyro) * 180/np.pi * 3600  # °/ч
        acc_err_mg = (acc_meas - gt_acc) / 9.80665 * 1e3         # мг
        
        
        axes[0, 0].plot(gen.time, gyro_err_dph[:, 2], 
                       color=colors[name], label=name, alpha=0.8)
        
        
        axes[0, 1].plot(gen.time, acc_err_mg[:, 0], 
                       color=colors[name], label=name, alpha=0.8)
        
        
        axes[1, 0].plot(gen.time, 
                       IMUSimulator._radps_to_dph(info['gyro_bias_rw'][:, 0]),
                       color=colors[name], label=name)
        
       
        angle_err_deg = np.cumsum(gyro_err_dph[:, 2]) * gen.dt
        axes[1, 1].plot(gen.time, angle_err_deg, 
                       color=colors[name], label=name)
        
        
        axes[2, 0].hist(gyro_err_dph[:, 0].flatten(), bins=100, 
                       alpha=0.5, color=colors[name], label=name, density=True)
        
       
        axes[2, 1].hist(acc_err_mg[:, 0].flatten(), bins=100, 
                       alpha=0.5, color=colors[name], label=name, density=True)
    
    axes[0, 0].set_title('Ошибка гироскопа Z (ось поворота), °/ч')
    axes[0, 0].set_xlabel('Время, с')
    axes[0, 0].set_ylabel('°/ч')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    axes[0, 0].set_yscale('symlog', linthresh=10)
    
    axes[0, 1].set_title('Ошибка акселерометра X (продольная), мг')
    axes[0, 1].set_xlabel('Время, с')
    axes[0, 1].set_ylabel('мг')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    axes[0, 1].set_yscale('symlog', linthresh=10)
    
    axes[1, 0].set_title('Bias instability гироскопа X (один пример), °/ч')
    axes[1, 0].set_xlabel('Время, с')
    axes[1, 0].set_ylabel('°/ч')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].set_title('Накопленная ошибка угла от гироскопа Z, °')
    axes[1, 1].set_xlabel('Время, с')
    axes[1, 1].set_ylabel('°')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    axes[2, 0].set_title('Распределение ошибок гироскопа X')
    axes[2, 0].set_xlabel('°/ч')
    axes[2, 0].set_ylabel('Плотность')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    axes[2, 0].set_xscale('symlog', linthresh=1)
    
    axes[2, 1].set_title('Распределение ошибок акселерометра X')
    axes[2, 1].set_xlabel('мг')
    axes[2, 1].set_ylabel('Плотность')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    axes[2, 1].set_xscale('symlog', linthresh=1)
    
    plt.tight_layout()
    plt.savefig('imu_simulation.png', dpi=150)
    plt.show()
    
    # === Статистика по каждому классу ===
    print("\n=== Статистика ошибок (1-σ) ===")
    print(f"{'Класс':<15} {'Гиро bias, °/ч':<18} {'Гиро шум, °/ч/√ч':<20} {'Акк bias, мг':<15} {'Акк шум, мкг/√Гц':<20}")
    for name, p in imus.items():
        print(f"{name:<15} {p.gyro_bias:<18.2f} {p.gyro_noise_density:<20.3f} "
              f"{p.acc_bias/1000:<15.2f} {p.acc_noise_density:<20.1f}")