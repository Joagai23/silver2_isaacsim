"""
Sensorless probabilistic Contact & Slip HMM estimator for SILVER2.

References:
  - Camurri et al. (2017): Torque-to-GRF logistic contact probability (compensated
    for underwater submerged leg weight & swing drag).
  - Hwangbo et al. (2016) & Jenelten et al. (2019): Multi-modal Contact HMM fusing
    forward kinematics (height above local stance plane), differential kinematics
    (foot velocity in control frame), dynamics (GRF), and analytical vertical-velocity
    touchdown/lift-off transition models.
  - Jenelten et al. (2019) + Hexapod Consensus: Parallel Slip HMM driven by tangential
    foot speed and inter-leg velocity consistency, gated by contact probability.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from src.scripts.estimation.leg_kinematics import (
    Silver2Kinematics,
    tilt_rotmat_from_gravity,
)

@dataclass
class ContactSlipConfig:
    """Calibrated parameters for ContactSlipEstimator."""
    # Free-water leg torque regression weights: shape (6, 3, 6) stored as nested lists
    free_water_weights: Optional[list] = None
    # Per-leg logistic GRF parameters: P_dyn = sigmoid(beta1[l] * fz_hat + beta0[l])
    grf_beta0: Tuple[float, ...] = (-1.5,) * 6
    grf_beta1: Tuple[float, ...] = (1.0,) * 6

    # Tempered Bayes measurement weights (kinematics weighted higher for 1 kg wet weight)
    w_kin: float = 1.0       # Forward kinematics (foot clearance above local plane)
    w_dkin: float = 0.85     # Differential kinematics (foot speed in control frame)
    w_dyn: float = 0.35      # Underwater GRF dynamics confirming cue

    # Forward kinematics height sigmoid: P_kin = sigmoid(-(h - h_thresh) / h_scale)
    height_thresh_m: float = 0.009
    height_scale_m: float = 0.0035
    plane_alpha: float = 0.20          # EMA smoothing for local stance terrain plane

    # Differential kinematics speed likelihood
    sigma_vz_stance: float = 0.035     # m/s vertical foot speed std in stance
    sigma_vxy_contact: float = 0.14    # m/s horizontal speed std for stance vs swing
    lambda_trans_z: float = 120.0      # Jenelten transition sensitivity on v_z^2
    trans_base_contact: float = 0.03   # Base transition prob per tick (~105 Hz)
    trans_gain_contact: float = 0.85   # Analytical transition peak gain

    # Parallel Slip HMM parameters (Jenelten Eqs. 9-16)
    sigma_slip_xy: float = 0.055       # m/s tangential foot speed scale for slip CDF
    trans_base_slip: float = 0.04
    trans_gain_slip: float = 0.85

    # Complementary IMU tilt filter (used only when external R_wb is not provided)
    imu_tilt_alpha: float = 0.03
    vel_ema_alpha: float = 0.35        # Smoothing for standalone consensus body velocity

    # Binary decision thresholds (diagnostics / RI-EKF gating)
    contact_threshold: float = 0.50
    slip_threshold: float = 0.50

@dataclass
class ContactSlipOutput:
    """Per-step probabilistic outputs and diagnostic signals."""
    contact_probs: np.ndarray        # (6,) P(X_t = N) in [0, 1]
    slip_probs: np.ndarray           # (6,) P(Y_t = S) in [0, 1]
    reliable_stance: np.ndarray      # (6,) bool: contact AND not slipping
    grf_hat_body: np.ndarray         # (6, 3) estimated body-frame GRF (N)
    foot_height_m: np.ndarray        # (6,) clearance above local stance plane (m)
    foot_vel_ctrl: np.ndarray        # (6, 3) estimated foot velocity in control frame (m/s)
    v_body_ctrl_est: np.ndarray      # (3,) body velocity used for differential kinematics


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_logistic_1d(
    x: np.ndarray, y: np.ndarray, reg: float = 1e-2, max_iter: int = 30
) -> Tuple[float, float]:
    """Pure-NumPy regularized Newton-Raphson logistic regression: P(y=1|x) = sig(b1*x + b0)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    b0, b1 = 0.0, 0.5
    for _ in range(max_iter):
        p = _sigmoid(b1 * x + b0)
        w = p * (1.0 - p)
        g0 = np.sum(p - y)
        g1 = np.sum((p - y) * x) + reg * b1
        h00 = np.sum(w) + 1e-6
        h01 = np.sum(w * x)
        h11 = np.sum(w * x * x) + reg
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        db0 = (h11 * g0 - h01 * g1) / det
        db1 = (-h01 * g0 + h00 * g1) / det
        b0 -= db0
        b1 -= db1
        if abs(db0) + abs(db1) < 1e-7:
            break
    # Enforce physically sensible non-negative slope (higher upward GRF -> higher contact prob)
    if b1 < 0.05:
        b1 = 0.05
    return float(b0), float(b1)

class ContactSlipEstimator:
    """
    Real-time sensorless Contact & Slip HMM estimator for SILVER2.

    Operates strictly on hardware-available proprioception (q, q_dot, tau, body IMU)
    and optionally accepts (R_wb, v_body_world) from ContactInEKF.
    """

    def __init__(
        self,
        dt: float,
        config: Optional[ContactSlipConfig] = None,
        kinematics: Optional[Silver2Kinematics] = None,
    ):
        self.dt = float(dt)
        self.cfg = config or ContactSlipConfig()
        self.kine = kinematics or Silver2Kinematics()
        self.num_legs = self.kine.num_legs

        if self.cfg.free_water_weights is not None:
            self._fw_weights = np.asarray(self.cfg.free_water_weights, dtype=np.float64)
        else:
            self._fw_weights = np.zeros((self.num_legs, 3, 6), dtype=np.float64)

        self._beta0 = np.asarray(self.cfg.grf_beta0, dtype=np.float64)
        self._beta1 = np.asarray(self.cfg.grf_beta1, dtype=np.float64)

        self.reset()

    def reset(self) -> None:
        """Resets HMM beliefs, local terrain plane, and complementary tilt state."""
        # Start with high prior on contact (robot begins settled on seafloor)
        self.p_contact = np.full(self.num_legs, 0.85, dtype=np.float64)
        self.p_slip = np.full(self.num_legs, 0.05, dtype=np.float64)

        self._prev_c_down = np.zeros(self.num_legs, dtype=np.float64)
        self._prev_c_up = np.zeros(self.num_legs, dtype=np.float64)
        self._prev_c_slip = np.zeros(self.num_legs, dtype=np.float64)

        self._plane_coeffs: Optional[np.ndarray] = None  # [a, b, c] for z = a*x + b*y + c
        self._g_body_est = np.array([0.0, 0.0, 9.81], dtype=np.float64)
        self._v_body_ctrl_est = np.zeros(3, dtype=np.float64)
        self._initialized = False

    def _update_gravity_body(self, omega_b: np.ndarray, accel_b: np.ndarray) -> np.ndarray:
        """Lightweight complementary tilt filter."""
        if not self._initialized:
            an = np.linalg.norm(accel_b)
            if an > 1.0:
                self._g_body_est = accel_b * (9.81 / an)
            return self._g_body_est

        # Rotate gravity vector inversely by body gyro: dg/dt = -omega x g
        g_pred = self._g_body_est - np.cross(omega_b, self._g_body_est) * self.dt
        gn = np.linalg.norm(g_pred)
        if gn > 1e-6:
            g_pred *= 9.81 / gn

        # Blend toward measured specific force when total accel is near 1g
        an = np.linalg.norm(accel_b)
        if 7.5 < an < 12.5:
            a_unit = accel_b * (9.81 / an)
            alpha = self.cfg.imu_tilt_alpha
            g_pred = (1.0 - alpha) * g_pred + alpha * a_unit
            g_pred *= 9.81 / max(np.linalg.norm(g_pred), 1e-6)

        self._g_body_est = g_pred
        return self._g_body_est

    def _update_local_ground_plane(self, p_ctrl: np.ndarray) -> np.ndarray:
        """
        Fits z = a*x + b*y + c in control frame using the lowest/grounded feet.
        Returns per-leg clearance h_l = p_z - z_plane(x, y).
        """
        # Always anchor to the 3 lowest feet + any leg with strong contact belief
        order = np.argsort(p_ctrl[:, 2])
        lowest_mask = np.zeros(self.num_legs, dtype=bool)
        lowest_mask[order[:3]] = True

        stance_mask = lowest_mask | (
            (self.p_contact > 0.60) & (p_ctrl[:, 2] <= p_ctrl[order[2], 2] + 0.012)
        )
        pts = p_ctrl[stance_mask]

        # Fit plane z = a*x + b*y + c with gentle slope regularization
        A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
        reg = np.diag([0.05, 0.05, 0.0])
        coeffs = np.linalg.solve(A.T @ A + reg, A.T @ pts[:, 2])
        coeffs[0] = np.clip(coeffs[0], -0.45, 0.45)
        coeffs[1] = np.clip(coeffs[1], -0.45, 0.45)

        if self._plane_coeffs is None:
            self._plane_coeffs = coeffs
        else:
            a = self.cfg.plane_alpha
            self._plane_coeffs = (1.0 - a) * self._plane_coeffs + a * coeffs

        z_plane = (
            self._plane_coeffs[0] * p_ctrl[:, 0]
            + self._plane_coeffs[1] * p_ctrl[:, 1]
            + self._plane_coeffs[2]
        )
        return p_ctrl[:, 2] - z_plane

    def _estimate_consensus_body_velocity(
        self, v_rel_ctrl: np.ndarray, h_clear: np.ndarray
    ) -> np.ndarray:
        """
        Hexapod robust consensus body velocity from grounded non-slipping legs:
        each stance leg l votes v_b,l = -v_rel,l. Component-wise median rejects
        single-leg outliers (slips).
        """
        # Prefer legs that are low, grounded, and not currently flagged as slipping
        w = self.p_contact * (1.0 - 0.85 * self.p_slip) * (h_clear < self.cfg.height_thresh_m * 1.5)
        active = np.where(w > 0.25)[0]
        if len(active) < 2:
            active = np.argsort(h_clear)[:3]

        votes = -v_rel_ctrl[active]  # (K, 3)
        v_med = np.median(votes, axis=0)
        if not self._initialized:
            self._v_body_ctrl_est = v_med
        else:
            a = self.cfg.vel_ema_alpha
            self._v_body_ctrl_est = (1.0 - a) * self._v_body_ctrl_est + a * v_med
        return self._v_body_ctrl_est

    def step(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        tau: np.ndarray,
        imu_gyro: np.ndarray,
        imu_accel: np.ndarray,
        R_wb_est: Optional[np.ndarray] = None,
        v_body_world_est: Optional[np.ndarray] = None,
    ) -> ContactSlipOutput:
        """
        Runs one decimated Contact HMM + Parallel Slip HMM update.

        Args:
            q, q_dot, tau: Canonical leg states, shape (6, 3).
            imu_gyro, imu_accel: Noisy body IMU readings, shape (3,).
            R_wb_est: Optional (3, 3) orientation from RI-EKF.
            v_body_world_est: Optional (3,) world velocity from RI-EKF.
        """
        q = np.asarray(q, dtype=np.float64).reshape(6, 3)
        q_dot = np.asarray(q_dot, dtype=np.float64).reshape(6, 3)
        tau = np.asarray(tau, dtype=np.float64).reshape(6, 3)
        omega_b = np.asarray(imu_gyro, dtype=np.float64).reshape(3)
        accel_b = np.asarray(imu_accel, dtype=np.float64).reshape(3)

        # 1. Analytical FK, Jacobian, and free-water compensated GRF
        p_b, J_b = self.kine.fk_and_jacobian(q)
        Phi = self.kine.free_water_features(q, q_dot)               # (6, 3, 6)
        tau_free = np.einsum("ljk,ljk->lj", Phi, self._fw_weights)  # (6, 3)
        grf_b = self.kine.estimate_grf(J_b, tau, tau_free)          # (6, 3)

        # 2. Control frame C (yaw-free, aligned with gravity-up)
        if R_wb_est is not None:
            g_body = R_wb_est.T @ np.array([0.0, 0.0, 9.81], dtype=np.float64)
        else:
            g_body = self._update_gravity_body(omega_b, accel_b)
        R_cb = tilt_rotmat_from_gravity(g_body)

        p_ctrl = (R_cb @ p_b.T).T                                   # (6, 3)
        v_rel_b = np.cross(omega_b[None, :], p_b) + np.einsum("lij,lj->li", J_b, q_dot)
        v_rel_ctrl = (R_cb @ v_rel_b.T).T                           # (6, 3)
        grf_ctrl = (R_cb @ grf_b.T).T                               # (6, 3)

        # 3. Local terrain plane clearance h_l & body velocity in control frame
        h_clear = self._update_local_ground_plane(p_ctrl)
        if R_wb_est is not None and v_body_world_est is not None:
            v_b_body = R_wb_est.T @ np.asarray(v_body_world_est, dtype=np.float64).reshape(3)
            v_body_ctrl = R_cb @ v_b_body
        else:
            v_body_ctrl = self._estimate_consensus_body_velocity(v_rel_ctrl, h_clear)

        v_foot_ctrl = v_body_ctrl[None, :] + v_rel_ctrl             # (6, 3)

        # 4. Contact HMM Measurement Model (3 fused cues)
        eps = 1e-4
        # (a) Forward kinematics clearance cue
        p_kin = np.clip(
            _sigmoid(-(h_clear - self.cfg.height_thresh_m) / max(self.cfg.height_scale_m, 1e-4)),
            eps, 1.0 - eps,
        )
        # (b) Differential kinematics cue (vertical + horizontal foot speed)
        vz = v_foot_ctrl[:, 2]
        vxy2 = v_foot_ctrl[:, 0] ** 2 + v_foot_ctrl[:, 1] ** 2
        lam_vz = 0.5 / max(self.cfg.sigma_vz_stance ** 2, 1e-6)
        lam_vxy = 0.5 / max(self.cfg.sigma_vxy_contact ** 2, 1e-6)
        p_dkin = np.clip(np.exp(-(lam_vz * (vz ** 2) + lam_vxy * vxy2)), eps, 1.0 - eps)
        # (c) Compensated GRF logistic cue (Camurri 2017)
        p_dyn = np.clip(_sigmoid(self._beta1 * grf_ctrl[:, 2] + self._beta0), eps, 1.0 - eps)

        # Tempered log-opinion pool fusion
        log_on = (
            self.cfg.w_kin * np.log(p_kin)
            + self.cfg.w_dkin * np.log(p_dkin)
            + self.cfg.w_dyn * np.log(p_dyn)
        )
        log_off = (
            self.cfg.w_kin * np.log(1.0 - p_kin)
            + self.cfg.w_dkin * np.log(1.0 - p_dkin)
            + self.cfg.w_dyn * np.log(1.0 - p_dyn)
        )
        # Shift for numerical stability
        m_log = np.maximum(log_on, log_off)
        like_on = np.exp(log_on - m_log)
        like_off = np.exp(log_off - m_log)

        # 5. Contact HMM Analytical Transition Model (Jenelten Eqs. 6-8)
        vz_up = np.maximum(vz, 0.0)
        vz_down = np.minimum(vz, 0.0)
        c_up = 1.0 - np.exp(-self.cfg.lambda_trans_z * (vz_up ** 2))
        c_down = 1.0 - np.exp(-self.cfg.lambda_trans_z * (vz_down ** 2))

        if not self._initialized:
            p_f2n = np.full(self.num_legs, self.cfg.trans_base_contact)
            p_n2f = np.full(self.num_legs, self.cfg.trans_base_contact)
        else:
            td_peak = np.maximum(self._prev_c_down - c_down, 0.0)
            lo_peak = np.maximum(c_up - self._prev_c_up, 0.0)
            p_f2n = np.clip(
                self.cfg.trans_base_contact + self.cfg.trans_gain_contact * td_peak, 0.01, 0.99
            )
            p_n2f = np.clip(
                self.cfg.trans_base_contact + self.cfg.trans_gain_contact * lo_peak, 0.01, 0.99
            )

        self._prev_c_down = c_down
        self._prev_c_up = c_up

        # Forward HMM belief update for Contact state X_t in {N, F}
        pred_on = (1.0 - p_n2f) * self.p_contact + p_f2n * (1.0 - self.p_contact)
        pred_off = p_n2f * self.p_contact + (1.0 - p_f2n) * (1.0 - self.p_contact)
        alpha_on = like_on * pred_on
        alpha_off = like_off * pred_off
        self.p_contact = alpha_on / np.maximum(alpha_on + alpha_off, 1e-12)

        # 6. Parallel Slip HMM (Jenelten Eqs. 9-16) + Hexapod Inter-Leg Consistency
        lam_s = 0.5 / max(self.cfg.sigma_slip_xy ** 2, 1e-6)
        c_slip = 1.0 - np.exp(-lam_s * vxy2)  # P(u | Y=S) before contact gating

        # Heuristic contact gating (Eqs. 10-11): foot cannot slip during swing
        like_slip = np.clip(c_slip * self.p_contact, eps, 1.0 - eps)
        like_fixed = np.clip((1.0 - c_slip) * self.p_contact + (1.0 - self.p_contact), eps, 1.0 - eps)

        if not self._initialized:
            p_d2s = np.full(self.num_legs, self.cfg.trans_base_slip)
            p_s2d = np.full(self.num_legs, self.cfg.trans_base_slip)
        else:
            d_slip = c_slip - self._prev_c_slip
            p_d2s = np.clip(
                self.cfg.trans_base_slip + self.cfg.trans_gain_slip * np.maximum(d_slip, 0.0),
                0.01, 0.99,
            )
            p_s2d = np.clip(
                self.cfg.trans_base_slip + self.cfg.trans_gain_slip * np.maximum(-d_slip, 0.0),
                0.01, 0.99,
            )

        self._prev_c_slip = c_slip

        pred_slip = (1.0 - p_s2d) * self.p_slip + p_d2s * (1.0 - self.p_slip)
        pred_fixed = p_s2d * self.p_slip + (1.0 - p_d2s) * (1.0 - self.p_slip)
        beta_slip = like_slip * pred_slip
        beta_fixed = like_fixed * pred_fixed
        self.p_slip = beta_slip / np.maximum(beta_slip + beta_fixed, 1e-12)

        self._initialized = True
        reliable = (self.p_contact >= self.cfg.contact_threshold) & (
            self.p_slip < self.cfg.slip_threshold
        )

        return ContactSlipOutput(
            contact_probs=self.p_contact.copy(),
            slip_probs=self.p_slip.copy(),
            reliable_stance=reliable,
            grf_hat_body=grf_b,
            foot_height_m=h_clear,
            foot_vel_ctrl=v_foot_ctrl,
            v_body_ctrl_est=v_body_ctrl.copy(),
        )

    @classmethod
    def fit_from_rollouts(
        cls,
        rollouts: Sequence[Dict[str, np.ndarray]],
        dt: float,
        fz_contact_thresh: float = 0.5,
        fz_swing_max: float = 0.05,
        base_config: Optional[ContactSlipConfig] = None,
    ) -> ContactSlipConfig:
        """
        Calibrates free-water leg dynamics weights (on swing frames) and per-leg
        Camurri logistic GRF weights (beta0, beta1) across one or more training rollouts.
        """
        kine = Silver2Kinematics()
        cfg = ContactSlipConfig(**asdict(base_config)) if base_config else ContactSlipConfig()

        q_all = np.concatenate([r["q"] for r in rollouts], axis=0)
        qd_all = np.concatenate([r["q_dot"] for r in rollouts], axis=0)
        tau_all = np.concatenate([r["tau"] for r in rollouts], axis=0)
        fz_all = np.concatenate([r["gt_contact_forces"][:, :, 2] for r in rollouts], axis=0)

        # 1. Fit free-water torque model tau_free(q, q_dot) on pure swing samples (GRF == 0)
        Phi_all = kine.free_water_features(q_all, qd_all)  # (N, 6, 3, 6)
        swing_mask = fz_all <= fz_swing_max                # (N, 6)
        weights = np.zeros((6, 3, 6), dtype=np.float64)
        ridge = 1e-3 * np.eye(6)
        for leg in range(6):
            idx = swing_mask[:, leg]
            if idx.sum() < 20:
                continue
            for j in range(3):
                X = Phi_all[idx, leg, j, :]
                y = tau_all[idx, leg, j]
                weights[leg, j] = np.linalg.solve(X.T @ X + ridge, X.T @ y)

        # 2. Compute compensated GRF across all training frames and fit per-leg logistic MLE
        _, J_all = kine.fk_and_jacobian(q_all)
        tau_free_all = np.einsum("nljk,ljk->nlj", Phi_all, weights)
        grf_all = kine.estimate_grf(J_all, tau_all, tau_free_all)

        y_contact = (fz_all >= fz_contact_thresh).astype(np.float64)
        beta0_list, beta1_list = [], []
        for leg in range(6):
            b0, b1 = _fit_logistic_1d(grf_all[:, leg, 2], y_contact[:, leg])
            beta0_list.append(b0)
            beta1_list.append(b1)

        cfg.free_water_weights = weights.tolist()
        cfg.grf_beta0 = tuple(beta0_list)
        cfg.grf_beta1 = tuple(beta1_list)
        return cfg

    def save_calibration(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self.cfg), f, indent=2)

    @classmethod
    def load_calibration(cls, path: Path) -> ContactSlipConfig:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["grf_beta0"] = tuple(data["grf_beta0"])
        data["grf_beta1"] = tuple(data["grf_beta1"])
        return ContactSlipConfig(**data)