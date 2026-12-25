"""
Contact-Aided Right-Invariant Extended Kalman Filter (RI-EKF) for SILVER2.

Implements the "Imperfect" RI-EKF on SE_{N+2}(3) x R^6 following:
  - Hartley et al. (2020), "Contact-Aided Invariant Extended Kalman Filtering
    for Legged Robot State Estimation", IJRR.
  - Camurri et al. (2017, 2020), touchdown impact covariance scaling & Pronto
    asynchronous heading update pattern.
  - Jenelten et al. (2019), slip-safe contact gating (marginalizing slipping
    feet and inflating covariance on marginal slip probabilities).

Pure NumPy for real-time execution and fast offline replay benchmarks.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.scripts.estimation.leg_kinematics import (
    Silver2Kinematics,
    quat_wxyz_to_rotmat,
)

# World-frame gravity vector (+Z up)
GRAVITY_W = np.array([0.0, 0.0, -9.81], dtype=np.float64)


# Lie-Group Utilities: SO(3) and SE_{N+2}(3)

def skew(v: np.ndarray) -> np.ndarray:
    """Maps a 3-vector to its 3x3 skew-symmetric matrix (v)_x."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )

def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Closed-form Rodrigues exponential map so(3) -> SO(3)."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + s * K + c * (K @ K)

def left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian J_l(phi) of SO(3) used in the SE_{N+2}(3) exponential map."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-6:
        return np.eye(3, dtype=np.float64) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    theta2 = theta * theta
    a = (1.0 - math.cos(theta)) / theta2
    b = (theta - math.sin(theta)) / (theta2 * theta)
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)

def rotmat_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """Extracts ZYX (roll, pitch, yaw) Euler angles in radians from R_wb."""
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw

def wrap_angle(rad: float) -> float:
    """Wraps an angle in radians to (-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi

def project_so3(R: np.ndarray) -> np.ndarray:
    """Projects a near-orthogonal 3x3 matrix back onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


# Configuration & Output Packets

@dataclass
class InEKFConfig:
    """Noise densities, contact gating, and ZUPT settings for ContactInEKF."""
    # Continuous-time IMU noise densities
    gyro_noise_std: float = 5.0e-4
    accel_noise_std: float = 1.0e-2
    gyro_bias_rw_std: float = 5.0e-5
    accel_bias_rw_std: float = 5.0e-4

    # Continuous-time contact-point random walk
    contact_rw_std: float = 0.025

    # Forward-kinematics measurement noise (body frame)
    encoder_std_rad: float = 0.005
    kinematics_pos_std: float = 0.012
    contact_init_std: float = 0.015

    # Slip-safe contact gating & covariance scaling
    contact_threshold: float = 0.50 
    slip_threshold: float = 0.50
    slip_cov_exp_gain: float = 6.0
    impact_window_ticks: int = 3
    impact_cov_scale: float = 4.0
    mahalanobis_gate: Optional[float] = 16.27

    # Zero-Velocity & Zero-Angular-Rate Update (ZUPT) for yaw gyro-bias lock
    enable_zupt: bool = True
    zupt_min_contacts: int = 3
    zupt_max_qdot: float = 0.025
    zupt_max_accel_err: float = 0.60
    zupt_vel_std: float = 0.008
    zupt_omega_std: float = 0.003

    # Initial covariance standard deviations
    init_rot_std: float = 0.10
    init_vel_std: float = 0.10
    init_pos_std: float = 0.01
    init_bg_std: float = 0.02
    init_ba_std: float = 0.10

@dataclass(frozen=True)
class InEKFState:
    """Snapshot of the RI-EKF state."""
    R_wb: np.ndarray
    v_world: np.ndarray
    v_body: np.ndarray
    p_world: np.ndarray
    gyro_bias: np.ndarray
    accel_bias: np.ndarray
    omega_body_corrected: np.ndarray
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    active_legs: Tuple[int, ...]
    zupt_active: bool


# Contact-Aided Right-Invariant EKF

class ContactInEKF:
    """
    Contact-Aided Right-Invariant EKF on SE_{N+2}(3) x R^6 with online IMU bias
    estimation, dynamic 0..6 foot contact switching, ZUPT, and Pronto heading hook.
    """

    def __init__(
        self,
        dt: float,
        config: Optional[InEKFConfig] = None,
        kinematics: Optional[Silver2Kinematics] = None,
    ):
        self.dt = float(dt)
        self.cfg = config or InEKFConfig()
        self.kine = kinematics or Silver2Kinematics()
        self.num_legs = self.kine.num_legs

        # Precompute static continuous noise covariance blocks
        self._Qg = (self.cfg.gyro_noise_std ** 2) * np.eye(3, dtype=np.float64)
        self._Qa = (self.cfg.accel_noise_std ** 2) * np.eye(3, dtype=np.float64)
        self._Qd = (self.cfg.contact_rw_std ** 2) * np.eye(3, dtype=np.float64)
        self._Qbg = (self.cfg.gyro_bias_rw_std ** 2) * np.eye(3, dtype=np.float64)
        self._Qba = (self.cfg.accel_bias_rw_std ** 2) * np.eye(3, dtype=np.float64)
        self._Sigma_q = (self.cfg.encoder_std_rad ** 2) * np.eye(3, dtype=np.float64)
        self._Sigma_kin = (self.cfg.kinematics_pos_std ** 2) * np.eye(3, dtype=np.float64)
        self._Sigma_init = (self.cfg.contact_init_std ** 2) * np.eye(3, dtype=np.float64)

        self.reset()

    def reset(
        self,
        R0: Optional[np.ndarray] = None,
        v0: Optional[np.ndarray] = None,
        p0: Optional[np.ndarray] = None,
        bg0: Optional[np.ndarray] = None,
        ba0: Optional[np.ndarray] = None,
    ) -> None:
        """Initializes filter state (0 active contacts) and prior covariance."""
        self.R = np.eye(3, dtype=np.float64) if R0 is None else project_so3(np.asarray(R0, dtype=np.float64))
        self.v = np.zeros(3, dtype=np.float64) if v0 is None else np.asarray(v0, dtype=np.float64).reshape(3).copy()
        self.p = np.zeros(3, dtype=np.float64) if p0 is None else np.asarray(p0, dtype=np.float64).reshape(3).copy()
        self.bg = np.zeros(3, dtype=np.float64) if bg0 is None else np.asarray(bg0, dtype=np.float64).reshape(3).copy()
        self.ba = np.zeros(3, dtype=np.float64) if ba0 is None else np.asarray(ba0, dtype=np.float64).reshape(3).copy()

        # Dynamic contact list: maps active slot idx -> canonical leg_id (0..5)
        self.active_legs: List[int] = []
        self.contacts: Dict[int, np.ndarray] = {}      # d_l in world frame (3,)
        self.contact_age: Dict[int, int] = {}          # ticks since touchdown

        # Error state order: [xi_R(3), xi_v(3), xi_p(3), xi_d_0..N-1(3N), zeta_bg(3), zeta_ba(3)]
        diag_std = np.concatenate(
            [
                np.full(3, self.cfg.init_rot_std),
                np.full(3, self.cfg.init_vel_std),
                np.full(3, self.cfg.init_pos_std),
                np.full(3, self.cfg.init_bg_std),
                np.full(3, self.cfg.init_ba_std),
            ]
        )
        self.P = np.diag(diag_std ** 2)
        self._last_omega_corr = np.zeros(3, dtype=np.float64)
        self._last_zupt_active = False

    def initialize_from_static_imu(
        self,
        accel_samples: np.ndarray,
        gyro_samples: np.ndarray,
        yaw0_rad: float = 0.0,
        p0: Optional[np.ndarray] = None,
    ) -> None:
        """
        Seeds roll/pitch from static gravity alignment and initial gyro bias from
        still-water settling samples (hardware-available initialization).
        """
        a_mean = np.mean(np.asarray(accel_samples, dtype=np.float64).reshape(-1, 3), axis=0)
        w_mean = np.mean(np.asarray(gyro_samples, dtype=np.float64).reshape(-1, 3), axis=0)

        # At rest, a_mean points along body-frame world +Z: R_wb^T @ [0, 0, +1]
        a_norm = np.linalg.norm(a_mean)
        if a_norm > 1.0:
            z_b = a_mean / a_norm  # world +Z expressed in body frame
            roll0 = math.atan2(float(z_b[1]), float(z_b[2]))
            pitch0 = math.asin(float(np.clip(-z_b[0], -1.0, 1.0)))
        else:
            roll0, pitch0 = 0.0, 0.0

        cr, sr = math.cos(roll0), math.sin(roll0)
        cp, sp = math.cos(pitch0), math.sin(pitch0)
        cy, sy = math.cos(yaw0_rad), math.sin(yaw0_rad)
        R0 = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )
        # Residual specific force after removing rotated gravity estimates initial accel bias
        ba0 = a_mean - R0.T @ (-GRAVITY_W)
        self.reset(R0=R0, v0=np.zeros(3), p0=p0, bg0=w_mean, ba0=ba0)

    def initialize_from_quaternion(
        self,
        quat_wxyz: np.ndarray,
        v0: Optional[np.ndarray] = None,
        p0: Optional[np.ndarray] = None,
        bg0: Optional[np.ndarray] = None,
        ba0: Optional[np.ndarray] = None,
    ) -> None:
        """Convenience initializer from a [w, x, y, z] orientation quaternion."""
        R0 = quat_wxyz_to_rotmat(np.asarray(quat_wxyz, dtype=np.float64).reshape(4))
        self.reset(R0=R0, v0=v0, p0=p0, bg0=bg0, ba0=ba0)


    # 1. IMU Propagation (Hartley et al. 2020, Sec. IV.D)

    def _build_system_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Builds continuous-time linearized error dynamics A_t and transformed
        process noise Qc_t = Ad_X * Cov(w) * Ad_X^T for the current N contacts.
        """
        N = len(self.active_legs)
        dim_x = 9 + 3 * N
        dim = dim_x + 6
        idx_bg = dim_x
        idx_ba = dim_x + 3

        A = np.zeros((dim, dim), dtype=np.float64)
        # Autonomous Lie-group error block A_X (Hartley Eq. 7)
        A[3:6, 0:3] = skew(GRAVITY_W)
        A[6:9, 3:6] = np.eye(3, dtype=np.float64)

        # Bias coupling block A_{X, theta} (Hartley Eq. 20)
        R = self.R
        A[0:3, idx_bg:idx_bg + 3] = -R
        A[3:6, idx_bg:idx_bg + 3] = -skew(self.v) @ R
        A[3:6, idx_ba:idx_ba + 3] = -R
        A[6:9, idx_bg:idx_bg + 3] = -skew(self.p) @ R
        for slot, leg_id in enumerate(self.active_legs):
            s = 9 + 3 * slot
            A[s:s + 3, idx_bg:idx_bg + 3] = -skew(self.contacts[leg_id]) @ R

        # Group adjoint Ad_{X_hat} on noise (Hartley Eq. 20, Sec. IV.D)
        # Block-diagonal [Ad_X, I_6] maps body-frame noise into right-invariant error
        Ad = np.zeros((dim, dim), dtype=np.float64)
        Ad[0:3, 0:3] = R
        Ad[3:6, 0:3] = skew(self.v) @ R
        Ad[3:6, 3:6] = R
        Ad[6:9, 0:3] = skew(self.p) @ R
        Ad[6:9, 6:9] = R
        for slot, leg_id in enumerate(self.active_legs):
            s = 9 + 3 * slot
            Ad[s:s + 3, 0:3] = skew(self.contacts[leg_id]) @ R
            Ad[s:s + 3, s:s + 3] = R
        Ad[dim_x:, dim_x:] = np.eye(6, dtype=np.float64)

        # Raw continuous-time process noise covariance Cov(w)
        Q_raw = np.zeros((dim, dim), dtype=np.float64)
        Q_raw[0:3, 0:3] = self._Qg
        Q_raw[3:6, 3:6] = self._Qa
        # Position block (6:9) has zero direct noise
        for slot in range(N):
            s = 9 + 3 * slot
            Q_raw[s:s + 3, s:s + 3] = self._Qd
        Q_raw[idx_bg:idx_bg + 3, idx_bg:idx_bg + 3] = self._Qbg
        Q_raw[idx_ba:idx_ba + 3, idx_ba:idx_ba + 3] = self._Qba

        Qc = Ad @ Q_raw @ Ad.T
        return A, Qc

    def predict(
        self,
        imu_gyro: np.ndarray,
        imu_accel: np.ndarray,
        dt: Optional[float] = None,
    ) -> None:
        """
        Propagates state (R, v, p, d_l, b_g, b_a) and covariance P using IMU
        measurements over dt. Run BEFORE ContactSlipEstimator so the
        Slip HMM receives the inertial velocity prediction v_{k|k-1}.
        """
        step_dt = self.dt if dt is None else float(dt)
        omega_meas = np.asarray(imu_gyro, dtype=np.float64).reshape(3)
        accel_meas = np.asarray(imu_accel, dtype=np.float64).reshape(3)

        omega = omega_meas - self.bg
        accel = accel_meas - self.ba
        self._last_omega_corr = omega.copy()

        # Build A_t and Qc_t at pre-step linearization point
        A, Qc = self._build_system_matrices()

        # Exact matrix exponential Phi = exp_m(A * dt): A^4 == 0 identically!
        dim = A.shape[0]
        Adt = A * step_dt
        Adt2 = Adt @ Adt
        Adt3 = Adt2 @ Adt
        Phi = np.eye(dim, dtype=np.float64) + Adt + 0.5 * Adt2 + (1.0 / 6.0) * Adt3

        # Discrete-time covariance propagation (Hartley Sec. IV.D)
        Qd = (Phi @ Qc @ Phi.T) * step_dt
        P_pred = Phi @ self.P @ Phi.T + Qd
        self.P = 0.5 * (P_pred + P_pred.T)

        # Deterministic strapdown IMU state propagation (stationary footholds & biases)
        a_world = self.R @ accel + GRAVITY_W
        self.p = self.p + self.v * step_dt + 0.5 * a_world * (step_dt * step_dt)
        self.v = self.v + a_world * step_dt
        self.R = project_so3(self.R @ exp_so3(omega * step_dt))


    # 2. Dynamic Contact Switching (Hartley et al. 2020, Sec. V)

    def _marginalize_contacts(self, legs_to_remove: Sequence[int]) -> None:
        """Removes lifted or slipping legs from SE_{N+2}(3) and slices P cleanly."""
        if not legs_to_remove:
            return
        remove_set = set(legs_to_remove)
        N = len(self.active_legs)
        dim_x = 9 + 3 * N

        keep_indices: List[int] = list(range(9))
        new_active: List[int] = []
        for slot, leg_id in enumerate(self.active_legs):
            if leg_id in remove_set:
                self.contacts.pop(leg_id, None)
                self.contact_age.pop(leg_id, None)
            else:
                s = 9 + 3 * slot
                keep_indices.extend([s, s + 1, s + 2])
                new_active.append(leg_id)
        # Keep trailing 6 bias indices
        keep_indices.extend(range(dim_x, dim_x + 6))

        idx = np.asarray(keep_indices, dtype=np.int64)
        self.P = self.P[np.ix_(idx, idx)]
        self.P = 0.5 * (self.P + self.P.T)
        self.active_legs = new_active

    def _augment_contact(
        self,
        leg_id: int,
        p_foot_body: np.ndarray,
        J_foot_body: np.ndarray,
    ) -> None:
        """
        Adds a newly grounded foot to SE_{N+2}(3) via forward kinematics:
            d_l = p + R * h_p(q_l),  xi^{d_l} = xi^p + R * (J_l * w^q + w^init)
        (Hartley Eq. 21).
        """
        N = len(self.active_legs)
        dim_old = 9 + 3 * N + 6
        dim_new = dim_old + 3
        ins = 9 + 3 * N  # insert new contact right before the 6 bias states

        # Initialize world foothold mean
        self.contacts[leg_id] = self.p + self.R @ p_foot_body
        self.contact_age[leg_id] = 0
        self.active_legs.append(leg_id)

        # Linear augmentation map F_a: copies old state & ties xi^{d_new} to xi^p
        F_a = np.zeros((dim_new, dim_old), dtype=np.float64)
        F_a[:ins, :ins] = np.eye(ins, dtype=np.float64)
        F_a[ins:ins + 3, 6:9] = np.eye(3, dtype=np.float64)
        F_a[ins + 3:, ins:] = np.eye(6, dtype=np.float64)

        P_new = F_a @ self.P @ F_a.T

        # Add rotated kinematic + initial touchdown uncertainty on the new 3x3 block
        cov_body = J_foot_body @ self._Sigma_q @ J_foot_body.T + self._Sigma_init
        P_new[ins:ins + 3, ins:ins + 3] += self.R @ cov_body @ self.R.T
        self.P = 0.5 * (P_new + P_new.T)


    # Shared Right-Invariant Kalman Retraction Update

    def _retract_lie_group(self, d_xi: np.ndarray) -> None:
        """Applies X^+ = exp_{SE_{N+2}(3)}(d_xi) * X_hat (Hartley Eq. 14)."""
        d_phi = d_xi[0:3]
        dR = exp_so3(d_phi)
        Jl = left_jacobian_so3(d_phi)

        self.R = project_so3(dR @ self.R)
        self.v = dR @ self.v + Jl @ d_xi[3:6]
        self.p = dR @ self.p + Jl @ d_xi[6:9]
        for slot, leg_id in enumerate(self.active_legs):
            s = 9 + 3 * slot
            self.contacts[leg_id] = dR @ self.contacts[leg_id] + Jl @ d_xi[s:s + 3]

    def _apply_kalman_update(
        self, H: np.ndarray, z: np.ndarray, R_meas: np.ndarray
    ) -> None:
        """
        Applies a right-invariant Kalman update for measurements satisfying
        z = -H * e + noise, updating X^+ = exp(K_xi * z) * X, theta^+ = theta + K_zeta * z,
        and P^+ in symmetric Joseph form.
        """
        dim = self.P.shape[0]
        dim_x = dim - 6

        S = H @ self.P @ H.T + R_meas
        S = 0.5 * (S + S.T)
        # Solve S * K^T = H * P  =>  K = P * H^T * S^-1
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ z

        self._retract_lie_group(dx[:dim_x])
        self.bg = self.bg + dx[dim_x:dim_x + 3]
        self.ba = self.ba + dx[dim_x + 3:dim_x + 6]

        I_KH = np.eye(dim, dtype=np.float64) - K @ H
        P_new = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (P_new + P_new.T)


    # 3. Forward Kinematics Update (Hartley Sec. III.C & IV.C)

    def update_contacts(
        self,
        q: np.ndarray,
        contact_probs: np.ndarray,
        slip_probs: np.ndarray,
    ) -> int:
        """
        Reconciles active contacts against Phase 2 probabilities, runs the stacked
        right-invariant FK update on surviving reliable feet, and augments newly
        touched-down feet.

        Returns:
            Number of legs accepted into the FK measurement update this tick.
        """
        q_arr = np.asarray(q, dtype=np.float64).reshape(6, 3)
        p_c = np.asarray(contact_probs, dtype=np.float64).reshape(6)
        p_s = np.asarray(slip_probs, dtype=np.float64).reshape(6)

        reliable = (p_c >= self.cfg.contact_threshold) & (p_s < self.cfg.slip_threshold)

        # Marginalize lifted or slipping legs (Jenelten 2019: slip treated as swing)
        to_remove = [leg for leg in self.active_legs if not reliable[leg]]
        self._marginalize_contacts(to_remove)

        # Precompute analytical FK and Jacobians for all 6 legs once
        p_feet_b, J_feet_b = self.kine.fk_and_jacobian(q_arr)

        # Stacked right-invariant FK update on surviving active contacts
        N = len(self.active_legs)
        dim = 9 + 3 * N + 6
        H_rows: List[np.ndarray] = []
        z_rows: List[np.ndarray] = []
        N_blocks: List[np.ndarray] = []

        for slot, leg_id in enumerate(self.active_legs):
            self.contact_age[leg_id] = self.contact_age.get(leg_id, 0) + 1
            age = self.contact_age[leg_id]

            # Right-invariant innovation: z_l = R_hat * h_p(q_l) + p_hat - d_hat_l (Hartley Eq. 12)
            z_l = self.R @ p_feet_b[leg_id] + self.p - self.contacts[leg_id]

            # Exact state-independent Jacobian H_l = [0, 0, -I, ..., +I, ..., 0] (Hartley Eq. 13)
            H_l = np.zeros((3, dim), dtype=np.float64)
            H_l[:, 6:9] = -np.eye(3, dtype=np.float64)
            s = 9 + 3 * slot
            H_l[:, s:s + 3] = np.eye(3, dtype=np.float64)

            # Slip- & impact-scaled measurement covariance N_hat_l (Camurri 2017 + Jenelten 2019)
            cov_body = J_feet_b[leg_id] @ self._Sigma_q @ J_feet_b[leg_id].T + self._Sigma_kin
            slip_scale = math.exp(self.cfg.slip_cov_exp_gain * float(np.clip(p_s[leg_id], 0.0, 1.0)))
            impact_scale = self.cfg.impact_cov_scale if age <= self.cfg.impact_window_ticks else 1.0
            N_l = (slip_scale * impact_scale) * (self.R @ cov_body @ self.R.T)

            # Optional chi-squared Mahalanobis gate to reject sudden unflagged slips
            if self.cfg.mahalanobis_gate is not None:
                S_l = H_l @ self.P @ H_l.T + N_l
                maha2 = float(z_l @ np.linalg.solve(S_l, z_l))
                if maha2 > self.cfg.mahalanobis_gate:
                    continue

            H_rows.append(H_l)
            z_rows.append(z_l)
            N_blocks.append(N_l)

        used_count = len(H_rows)
        if used_count > 0:
            H = np.vstack(H_rows)
            z = np.concatenate(z_rows)
            R_meas = np.zeros((3 * used_count, 3 * used_count), dtype=np.float64)
            for k, blk in enumerate(N_blocks):
                R_meas[3 * k:3 * k + 3, 3 * k:3 * k + 3] = blk
            self._apply_kalman_update(H, z, R_meas)

        # 3. Augment newly reliable touchdown feet using freshly updated pose
        active_set = set(self.active_legs)
        for leg_id in range(self.num_legs):
            if reliable[leg_id] and leg_id not in active_set:
                self._augment_contact(leg_id, p_feet_b[leg_id], J_feet_b[leg_id])

        return used_count


    # 4. Static ZUPT & Pronto Asynchronous Heading Hook

    def update_zupt(
        self,
        imu_gyro: np.ndarray,
        imu_accel: np.ndarray,
        q_dot: np.ndarray,
        reliable_stance: np.ndarray,
        force_static: Optional[bool] = None,
    ) -> bool:
        """
        Applies Zero-Velocity (v = 0) and Zero-Angular-Rate (omega = 0) pseudo-
        measurements during static stance to lock in gyroscope yaw bias b_z^g.

        Returns:
            True if ZUPT fired on this tick.
        """
        if not self.cfg.enable_zupt and force_static is not True:
            self._last_zupt_active = False
            return False

        omega_meas = np.asarray(imu_gyro, dtype=np.float64).reshape(3)
        accel_meas = np.asarray(imu_accel, dtype=np.float64).reshape(3)
        qd = np.asarray(q_dot, dtype=np.float64).reshape(6, 3)
        rel = np.asarray(reliable_stance, dtype=bool).reshape(6)

        if force_static is None:
            is_static = (
                int(np.sum(rel)) >= self.cfg.zupt_min_contacts
                and float(np.max(np.abs(qd))) <= self.cfg.zupt_max_qdot
                and abs(float(np.linalg.norm(accel_meas)) - 9.81) <= self.cfg.zupt_max_accel_err
            )
        else:
            is_static = bool(force_static)

        self._last_zupt_active = is_static
        if not is_static:
            return False

        dim = self.P.shape[0]
        idx_bg = dim - 6

        # Stacked 6D measurement: [v_true = 0; omega_true = 0]
        # z_v = -v_hat = -xi_v + w_v         -> H_v has +I on [3:6]
        # z_w = omega_meas - b_g = -zeta_g + w_g -> H_w has +I on [idx_bg:idx_bg+3]
        H = np.zeros((6, dim), dtype=np.float64)
        H[0:3, 3:6] = np.eye(3, dtype=np.float64)
        H[3:6, idx_bg:idx_bg + 3] = np.eye(3, dtype=np.float64)

        z = np.concatenate([-self.v, omega_meas - self.bg])
        R_meas = np.diag(
            [self.cfg.zupt_vel_std ** 2] * 3 + [self.cfg.zupt_omega_std ** 2] * 3
        )
        self._apply_kalman_update(H, z, R_meas)
        self._last_omega_corr = omega_meas - self.bg
        return True

    def update_heading(self, psi_meas_rad: float, var_psi_rad2: float) -> None:
        """
        Pronto-style asynchronous scalar yaw update hook (Camurri et al., 2020)
        for magnetometer, acoustic beacon, or visual-odometry heading fusion.
        """
        _, _, yaw_est = rotmat_to_rpy(self.R)
        z = np.array([wrap_angle(float(psi_meas_rad) - yaw_est)], dtype=np.float64)

        dim = self.P.shape[0]
        H = np.zeros((1, dim), dtype=np.float64)
        H[0, 2] = 1.0  # right-invariant yaw error component xi_z^R = yaw_hat - yaw

        R_meas = np.array([[max(float(var_psi_rad2), 1e-8)]], dtype=np.float64)
        self._apply_kalman_update(H, z, R_meas)


    # State Snapshot

    def get_state(self) -> InEKFState:
        """Returns an immutable snapshot of the current estimated state."""
        roll, pitch, yaw = rotmat_to_rpy(self.R)
        return InEKFState(
            R_wb=self.R.copy(),
            v_world=self.v.copy(),
            v_body=(self.R.T @ self.v).copy(),
            p_world=self.p.copy(),
            gyro_bias=self.bg.copy(),
            accel_bias=self.ba.copy(),
            omega_body_corrected=self._last_omega_corr.copy(),
            roll_rad=roll,
            pitch_rad=pitch,
            yaw_rad=yaw,
            active_legs=tuple(self.active_legs),
            zupt_active=self._last_zupt_active,
        )