"""Realistic MEMS IMU noise and Brownian-motion bias model for Isaac Sim."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class ImuNoiseConfig:
    """Continuous-time MEMS IMU noise specs."""
    enabled: bool = True
    # White noise densities
    gyro_noise_density: float = 1.7e-4
    accel_noise_density: float = 2.0e-3
    # Bias random walk (Brownian motion)
    gyro_bias_rw: float = 2.0e-5
    accel_bias_rw: float = 1.0e-4
    # Constant turn-on bias (rad/s and m/s^2)
    init_gyro_bias: Tuple[float, float, float] = (0.002, -0.002, 0.005)
    init_accel_bias: Tuple[float, float, float] = (0.03, -0.02, 0.04)
    seed: Optional[int] = 42

@dataclass(frozen=True)
class ImuSample:
    """Single decimated IMU reading in body frame."""
    orientation_wxyz: np.ndarray       # (4,) GT orientation for diagnostics
    angular_velocity: np.ndarray       # (3,) noisy + biased body gyro
    linear_acceleration: np.ndarray    # (3,) noisy + biased specific force
    gt_gyro_bias: np.ndarray           # (3,) GT gyro bias for audit
    gt_accel_bias: np.ndarray          # (3,) GT accel bias for audit

class ImuNoiseModel:
    """Applies discrete-time white noise and bias random walk to Isaac IMUSensor output."""

    def __init__(self, dt: float, config: Optional[ImuNoiseConfig] = None):
        self.dt = float(dt)
        self.cfg = config or ImuNoiseConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        self.gyro_bias = np.array(self.cfg.init_gyro_bias, dtype=np.float64)
        self.accel_bias = np.array(self.cfg.init_accel_bias, dtype=np.float64)

        inv_sqrt_dt = 1.0 / np.sqrt(max(self.dt, 1e-9))
        sqrt_dt = np.sqrt(max(self.dt, 1e-9))
        self.sigma_g = self.cfg.gyro_noise_density * inv_sqrt_dt
        self.sigma_a = self.cfg.accel_noise_density * inv_sqrt_dt
        self.sigma_bg = self.cfg.gyro_bias_rw * sqrt_dt
        self.sigma_ba = self.cfg.accel_bias_rw * sqrt_dt

    @property
    def gyro_cov_diag(self) -> Tuple[float, float, float]:
        var = float(self.sigma_g ** 2) if self.cfg.enabled else 0.0
        return (var, var, var)

    @property
    def accel_cov_diag(self) -> Tuple[float, float, float]:
        var = float(self.sigma_a ** 2) if self.cfg.enabled else 0.0
        return (var, var, var)

    def reset(self) -> None:
        self.gyro_bias = np.array(self.cfg.init_gyro_bias, dtype=np.float64)
        self.accel_bias = np.array(self.cfg.init_accel_bias, dtype=np.float64)

    def corrupt(
        self,
        orientation_wxyz: np.ndarray,
        angular_velocity: np.ndarray,
        linear_acceleration: np.ndarray,
    ) -> ImuSample:
        ori = np.asarray(orientation_wxyz, dtype=np.float64).reshape(4).copy()
        omega = np.asarray(angular_velocity, dtype=np.float64).reshape(3).copy()
        accel = np.asarray(linear_acceleration, dtype=np.float64).reshape(3).copy()

        if not self.cfg.enabled:
            zeros = np.zeros(3, dtype=np.float64)
            return ImuSample(ori, omega, accel, zeros, zeros)

        self.gyro_bias += self.rng.normal(0.0, self.sigma_bg, size=3)
        self.accel_bias += self.rng.normal(0.0, self.sigma_ba, size=3)

        omega_noisy = omega + self.gyro_bias + self.rng.normal(0.0, self.sigma_g, size=3)
        accel_noisy = accel + self.accel_bias + self.rng.normal(0.0, self.sigma_a, size=3)

        return ImuSample(
            orientation_wxyz=ori,
            angular_velocity=omega_noisy,
            linear_acceleration=accel_noisy,
            gt_gyro_bias=self.gyro_bias.copy(),
            gt_accel_bias=self.accel_bias.copy(),
        )