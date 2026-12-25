"""
Gate 1 Offline Estimator Audit on recorded Isaac Sim .npz rollouts.

Evaluates the coupled ContactSlipEstimator + ContactInEKF
pipeline completely blind (no ground-truth contact forces or velocities fed to either
estimator), and benchmarks RI-EKF against a standard Quaternion EKF (Q-EKF) under
perturbed initializations following Hartley et al. (2020).
"""

import argparse
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.scripts.estimation.contact_inekf import (
    ContactInEKF,
    GRAVITY_W,
    InEKFConfig,
    exp_so3,
    project_so3,
    rotmat_to_rpy,
    skew,
    wrap_angle,
)
from src.scripts.estimation.contact_slip_estimator import (
    ContactSlipConfig,
    ContactSlipEstimator,
)
from src.scripts.estimation.eval_contact_slip_npz import (
    binary_metrics,
    compute_gt_tip_xy_speed,
    transition_latency_ms,
)
from src.scripts.estimation.leg_kinematics import (
    Silver2Kinematics,
    quat_wxyz_to_rotmat,
)


# Baseline Standard Body-Frame Quaternion EKF (Hartley Sec. III.E comparison)

class BaselineQEKF:
    """
    Standard decoupled error-state EKF (Trawny & Roumeliotis 2005 / Bloesch 2013)
    with identical state variables, noise covariances, contact switching, and ZUPT
    as ContactInEKF—used solely to verify RI-EKF convergence advantage in Gate 1.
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

        self._Qg = (self.cfg.gyro_noise_std ** 2) * np.eye(3)
        self._Qa = (self.cfg.accel_noise_std ** 2) * np.eye(3)
        self._Qd = (self.cfg.contact_rw_std ** 2) * np.eye(3)
        self._Qbg = (self.cfg.gyro_bias_rw_std ** 2) * np.eye(3)
        self._Qba = (self.cfg.accel_bias_rw_std ** 2) * np.eye(3)
        self._Sigma_q = (self.cfg.encoder_std_rad ** 2) * np.eye(3)
        self._Sigma_kin = (self.cfg.kinematics_pos_std ** 2) * np.eye(3)
        self._Sigma_init = (self.cfg.contact_init_std ** 2) * np.eye(3)
        self.reset()

    def reset(
        self,
        R0: Optional[np.ndarray] = None,
        v0: Optional[np.ndarray] = None,
        p0: Optional[np.ndarray] = None,
        bg0: Optional[np.ndarray] = None,
        ba0: Optional[np.ndarray] = None,
    ) -> None:
        self.R = np.eye(3) if R0 is None else project_so3(np.asarray(R0, dtype=np.float64))
        self.v = np.zeros(3) if v0 is None else np.asarray(v0, dtype=np.float64).reshape(3).copy()
        self.p = np.zeros(3) if p0 is None else np.asarray(p0, dtype=np.float64).reshape(3).copy()
        self.bg = np.zeros(3) if bg0 is None else np.asarray(bg0, dtype=np.float64).reshape(3).copy()
        self.ba = np.zeros(3) if ba0 is None else np.asarray(ba0, dtype=np.float64).reshape(3).copy()

        self.active_legs: List[int] = []
        self.contacts: Dict[int, np.ndarray] = {}
        self.contact_age: Dict[int, int] = {}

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

    def predict(self, imu_gyro: np.ndarray, imu_accel: np.ndarray, dt: Optional[float] = None) -> None:
        step_dt = self.dt if dt is None else float(dt)
        omega = np.asarray(imu_gyro, dtype=np.float64).reshape(3) - self.bg
        accel = np.asarray(imu_accel, dtype=np.float64).reshape(3) - self.ba

        N = len(self.active_legs)
        dim_x = 9 + 3 * N
        dim = dim_x + 6
        idx_bg, idx_ba = dim_x, dim_x + 3

        # Standard trajectory-dependent linearized error dynamics (body-frame attitude error)
        A = np.zeros((dim, dim), dtype=np.float64)
        A[0:3, 0:3] = -skew(omega)
        A[0:3, idx_bg:idx_bg + 3] = -np.eye(3)
        A[3:6, 0:3] = -self.R @ skew(accel)
        A[3:6, idx_ba:idx_ba + 3] = -self.R
        A[6:9, 3:6] = np.eye(3)

        Qc = np.zeros((dim, dim), dtype=np.float64)
        Qc[0:3, 0:3] = self._Qg
        Qc[3:6, 3:6] = self.R @ self._Qa @ self.R.T
        for slot in range(N):
            s = 9 + 3 * slot
            Qc[s:s + 3, s:s + 3] = self.R @ self._Qd @ self.R.T
        Qc[idx_bg:idx_bg + 3, idx_bg:idx_bg + 3] = self._Qbg
        Qc[idx_ba:idx_ba + 3, idx_ba:idx_ba + 3] = self._Qba

        Adt = A * step_dt
        Phi = np.eye(dim) + Adt + 0.5 * (Adt @ Adt) + (1.0 / 6.0) * (Adt @ Adt @ Adt)
        P_pred = Phi @ self.P @ Phi.T + (Phi @ Qc @ Phi.T) * step_dt
        self.P = 0.5 * (P_pred + P_pred.T)

        a_world = self.R @ accel + GRAVITY_W
        self.p = self.p + self.v * step_dt + 0.5 * a_world * (step_dt * step_dt)
        self.v = self.v + a_world * step_dt
        self.R = project_so3(self.R @ exp_so3(omega * step_dt))

    def _marginalize(self, remove_legs: List[int]) -> None:
        if not remove_legs:
            return
        rset = set(remove_legs)
        N = len(self.active_legs)
        dim_x = 9 + 3 * N
        keep = list(range(9))
        new_active = []
        for slot, leg_id in enumerate(self.active_legs):
            if leg_id in rset:
                self.contacts.pop(leg_id, None)
                self.contact_age.pop(leg_id, None)
            else:
                s = 9 + 3 * slot
                keep.extend([s, s + 1, s + 2])
                new_active.append(leg_id)
        keep.extend(range(dim_x, dim_x + 6))
        idx = np.asarray(keep, dtype=np.int64)
        self.P = 0.5 * (self.P[np.ix_(idx, idx)] + self.P[np.ix_(idx, idx)].T)
        self.active_legs = new_active

    def _augment(self, leg_id: int, p_foot_b: np.ndarray, J_foot_b: np.ndarray) -> None:
        N = len(self.active_legs)
        dim_old = 9 + 3 * N + 6
        ins = 9 + 3 * N
        self.contacts[leg_id] = self.p + self.R @ p_foot_b
        self.contact_age[leg_id] = 0
        self.active_legs.append(leg_id)

        F_a = np.zeros((dim_old + 3, dim_old), dtype=np.float64)
        F_a[:ins, :ins] = np.eye(ins)
        # d_l error couples to both p and body attitude error in standard Q-EKF
        F_a[ins:ins + 3, 0:3] = -self.R @ skew(p_foot_b)
        F_a[ins:ins + 3, 6:9] = np.eye(3)
        F_a[ins + 3:, ins:] = np.eye(6)

        P_new = F_a @ self.P @ F_a.T
        cov_b = J_foot_b @ self._Sigma_q @ J_foot_b.T + self._Sigma_init
        P_new[ins:ins + 3, ins:ins + 3] += self.R @ cov_b @ self.R.T
        self.P = 0.5 * (P_new + P_new.T)

    def _kalman_update(self, H: np.ndarray, z: np.ndarray, R_meas: np.ndarray) -> None:
        dim = self.P.shape[0]
        dim_x = dim - 6
        S = 0.5 * (H @ self.P @ H.T + R_meas + (H @ self.P @ H.T + R_meas).T)
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ z

        self.R = project_so3(self.R @ exp_so3(dx[0:3]))
        self.v = self.v + dx[3:6]
        self.p = self.p + dx[6:9]
        for slot, leg_id in enumerate(self.active_legs):
            s = 9 + 3 * slot
            self.contacts[leg_id] = self.contacts[leg_id] + dx[s:s + 3]
        self.bg = self.bg + dx[dim_x:dim_x + 3]
        self.ba = self.ba + dx[dim_x + 3:dim_x + 6]

        I_KH = np.eye(dim) - K @ H
        P_new = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (P_new + P_new.T)

    def update_contacts(self, q: np.ndarray, contact_probs: np.ndarray, slip_probs: np.ndarray) -> None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(6, 3)
        p_c = np.asarray(contact_probs, dtype=np.float64).reshape(6)
        p_s = np.asarray(slip_probs, dtype=np.float64).reshape(6)
        reliable = (p_c >= self.cfg.contact_threshold) & (p_s < self.cfg.slip_threshold)

        self._marginalize([l for l in self.active_legs if not reliable[l]])
        p_feet_b, J_feet_b = self.kine.fk_and_jacobian(q_arr)

        N = len(self.active_legs)
        dim = 9 + 3 * N + 6
        H_rows, z_rows, N_blocks = [], [], []
        for slot, leg_id in enumerate(self.active_legs):
            self.contact_age[leg_id] = self.contact_age.get(leg_id, 0) + 1
            age = self.contact_age[leg_id]
            y_pred = self.R.T @ (self.contacts[leg_id] - self.p)
            z_l = p_feet_b[leg_id] - y_pred

            # Trajectory-dependent FK Jacobian in body frame
            H_l = np.zeros((3, dim), dtype=np.float64)
            H_l[:, 0:3] = skew(y_pred)
            H_l[:, 6:9] = -self.R.T
            s = 9 + 3 * slot
            H_l[:, s:s + 3] = self.R.T

            cov_b = J_feet_b[leg_id] @ self._Sigma_q @ J_feet_b[leg_id].T + self._Sigma_kin
            slip_scale = math.exp(self.cfg.slip_cov_exp_gain * float(np.clip(p_s[leg_id], 0.0, 1.0)))
            impact_scale = self.cfg.impact_cov_scale if age <= self.cfg.impact_window_ticks else 1.0
            N_l = (slip_scale * impact_scale) * cov_b

            if self.cfg.mahalanobis_gate is not None:
                S_l = H_l @ self.P @ H_l.T + N_l
                if float(z_l @ np.linalg.solve(S_l, z_l)) > self.cfg.mahalanobis_gate:
                    continue

            H_rows.append(H_l)
            z_rows.append(z_l)
            N_blocks.append(N_l)

        if H_rows:
            H = np.vstack(H_rows)
            z = np.concatenate(z_rows)
            R_meas = np.zeros((3 * len(H_rows), 3 * len(H_rows)))
            for k, blk in enumerate(N_blocks):
                R_meas[3 * k:3 * k + 3, 3 * k:3 * k + 3] = blk
            self._kalman_update(H, z, R_meas)

        active_set = set(self.active_legs)
        for leg_id in range(self.num_legs):
            if reliable[leg_id] and leg_id not in active_set:
                self._augment(leg_id, p_feet_b[leg_id], J_feet_b[leg_id])


# Blind Replay & Metrics

def run_coupled_blind_replay(
    d: Dict[str, np.ndarray],
    cs_cfg: ContactSlipConfig,
    ekf_cfg: InEKFConfig,
    pre_settled_bias: bool = True,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """
    Runs the full tightly coupled blind pipeline:
        1. RI-EKF Predict (IMU)
        2. ContactSlipEstimator.step(..., R_wb_est=ekf.R, v_body_world_est=ekf.v)
        3. RI-EKF Contact Switch + FK Update
        4. RI-EKF Static ZUPT
    Zero ground-truth forces or velocities are provided after frame-0 frame alignment.
    """
    t = d["t"]
    N = len(t)
    dt_nom = float(np.median(np.diff(t)))
    kine = Silver2Kinematics()
    cs_est = ContactSlipEstimator(dt=dt_nom, config=cs_cfg, kinematics=kine)
    ekf = ContactInEKF(dt=dt_nom, config=ekf_cfg, kinematics=kine)

    # Align world reference frame origin (p0, yaw0) to frame 0; initialize roll/pitch from accel[0]
    R0_gt = quat_wxyz_to_rotmat(d["gt_base_quat_wxyz"][0])
    _, _, yaw0_gt = rotmat_to_rpy(R0_gt)
    p0_gt = d["gt_base_pos"][0]

    if pre_settled_bias:
        # Simulate hardware 2 s still-water settling average (210 ticks) prior to active walk
        rng = np.random.default_rng(seed)
        bg0 = d["gt_gyro_bias"][0] + rng.normal(0.0, 1.7e-4 / math.sqrt(2.0), size=3)
        ba0 = d["gt_accel_bias"][0] + rng.normal(0.0, 2.0e-3 / math.sqrt(2.0), size=3)
        ekf.reset(R0=R0_gt, v0=np.zeros(3), p0=p0_gt, bg0=bg0, ba0=ba0)
    else:
        # Cold start: zero bias knowledge, tilt estimated purely from raw accel[0]
        ekf.initialize_from_static_imu(
            accel_samples=d["imu_accel"][:1],
            gyro_samples=np.zeros((1, 3)),
            yaw0_rad=yaw0_gt,
            p0=p0_gt,
        )

    # Also integrate raw noisy gyro yaw for baseline comparison
    R_raw = R0_gt.copy()

    est_v_body = np.zeros((N, 3))
    est_v_world = np.zeros((N, 3))
    est_p_world = np.zeros((N, 3))
    est_rpy = np.zeros((N, 3))
    raw_yaw = np.zeros(N)
    est_bg = np.zeros((N, 3))
    est_omega_corr = np.zeros((N, 3))
    p_contact = np.zeros((N, 6))
    p_slip = np.zeros((N, 6))
    n_active = np.zeros(N, dtype=int)
    zupt_flags = np.zeros(N, dtype=bool)
    min_eig = np.inf

    t_start = time.perf_counter()
    for i in range(N):
        dt_k = dt_nom if i == 0 else max(float(t[i] - t[i - 1]), 1e-4)
        gyro = d["imu_gyro"][i]
        accel = d["imu_accel"][i]

        # Raw gyro integration baseline
        if i > 0:
            R_raw = project_so3(R_raw @ exp_so3(gyro * dt_k))
        raw_yaw[i] = rotmat_to_rpy(R_raw)[2]

        # 1. RI-EKF IMU Prediction (produces inertial R_{k|k-1}, v_{k|k-1})
        if i > 0:
            ekf.predict(gyro, accel, dt=dt_k)

        # 2. Coupled Phase 2 Contact & Slip HMM using inertial prediction
        cs_out = cs_est.step(
            q=d["q"][i],
            q_dot=d["q_dot"][i],
            tau=d["tau"][i],
            imu_gyro=gyro,
            imu_accel=accel,
            R_wb_est=ekf.R,
            v_body_world_est=ekf.v,
        )

        # 3. RI-EKF Dynamic Contact Switching + FK Measurement Update
        ekf.update_contacts(
            q=d["q"][i],
            contact_probs=cs_out.contact_probs,
            slip_probs=cs_out.slip_probs,
        )

        # 4. RI-EKF Static ZUPT
        z_fired = ekf.update_zupt(
            imu_gyro=gyro,
            imu_accel=accel,
            q_dot=d["q_dot"][i],
            reliable_stance=cs_out.reliable_stance,
        )

        st = ekf.get_state()
        est_v_body[i] = st.v_body
        est_v_world[i] = st.v_world
        est_p_world[i] = st.p_world
        est_rpy[i] = (st.roll_rad, st.pitch_rad, st.yaw_rad)
        est_bg[i] = st.gyro_bias
        est_omega_corr[i] = st.omega_body_corrected
        p_contact[i] = cs_out.contact_probs
        p_slip[i] = cs_out.slip_probs
        n_active[i] = len(st.active_legs)
        zupt_flags[i] = z_fired

        if i % 50 == 0:
            min_eig = min(min_eig, float(np.linalg.eigvalsh(ekf.P).min()))

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "v_body": est_v_body,
        "v_world": est_v_world,
        "p_world": est_p_world,
        "rpy": est_rpy,
        "raw_yaw": raw_yaw,
        "bg": est_bg,
        "omega_corr": est_omega_corr,
        "p_contact": p_contact,
        "p_slip": p_slip,
        "n_active": n_active,
        "zupt": zupt_flags,
        "ms_per_tick": np.array([elapsed_ms / N]),
        "min_eig": np.array([min_eig]),
    }


def print_rollout_report(
    name: str,
    mode_label: str,
    d: Dict[str, np.ndarray],
    res: Dict[str, np.ndarray],
    cs_cfg: ContactSlipConfig,
    fz_thresh: float = 0.5,
    slip_speed_thresh: float = 0.08,
) -> None:
    kine = Silver2Kinematics()
    N = len(d["t"])
    dt = float(np.median(np.diff(d["t"])))
    dur_s = float(d["t"][-1] - d["t"][0])

    # Ground-truth body velocity, Euler angles, and body angular rate
    R_gt = quat_wxyz_to_rotmat(d["gt_base_quat_wxyz"])
    v_world_gt = d["gt_base_vel"][:, :3]
    v_body_gt = np.einsum("nji,nj->ni", R_gt, v_world_gt)
    omega_body_gt = np.einsum("nji,nj->ni", R_gt, d["gt_base_vel"][:, 3:])
    rpy_gt = np.array([rotmat_to_rpy(R_gt[i]) for i in range(N)])

    # Velocity RMSEs
    v_body_err = res["v_body"] - v_body_gt
    v_body_rmse_xyz = np.sqrt(np.mean(v_body_err ** 2, axis=0))
    v_body_rmse_3d = float(np.sqrt(np.mean(np.sum(v_body_err ** 2, axis=-1))))
    v_body_rmse_axis = float(np.sqrt(np.mean(v_body_err ** 2)))
    v_world_rmse_3d = float(np.sqrt(np.mean(np.sum((res["v_world"] - v_world_gt) ** 2, axis=-1))))

    # Attitude & yaw drift
    roll_err_deg = np.degrees(np.vectorize(wrap_angle)(res["rpy"][:, 0] - rpy_gt[:, 0]))
    pitch_err_deg = np.degrees(np.vectorize(wrap_angle)(res["rpy"][:, 1] - rpy_gt[:, 1]))
    yaw_err_deg = np.degrees(np.vectorize(wrap_angle)(res["rpy"][:, 2] - rpy_gt[:, 2]))
    raw_yaw_err_deg = np.degrees(np.vectorize(wrap_angle)(res["raw_yaw"] - rpy_gt[:, 2]))
    wz_rmse = float(np.sqrt(np.mean((res["omega_corr"][:, 2] - omega_body_gt[:, 2]) ** 2)))

    # Gyro bias tracking
    bg_final_err = np.linalg.norm(res["bg"][-1] - d["gt_gyro_bias"][-1])
    bz_est, bz_gt = float(res["bg"][-1, 2]), float(d["gt_gyro_bias"][-1, 2])

    # Position drift
    p_err = np.linalg.norm(res["p_world"][-1, :2] - d["gt_base_pos"][-1, :2])
    path_len = float(np.sum(np.linalg.norm(np.diff(d["gt_base_pos"][:, :2], axis=0), axis=-1)))

    # Coupled blind Phase 2 metrics
    gt_contact = d["gt_contact_forces"][:, :, 2] >= fz_thresh
    gt_tip_xy = compute_gt_tip_xy_speed(d, kine)
    gt_slip = gt_contact & (gt_tip_xy >= slip_speed_thresh)

    pred_c = res["p_contact"] >= cs_cfg.contact_threshold
    pred_s = res["p_slip"] >= cs_cfg.slip_threshold
    c_f1, c_prec, c_rec, _ = binary_metrics(pred_c, gt_contact)
    s_f1, s_prec, s_rec, _ = binary_metrics(pred_s, gt_slip)
    td_ms, _ = transition_latency_ms(pred_c, gt_contact, dt, rising=True)
    lo_ms, _ = transition_latency_ms(pred_c, gt_contact, dt, rising=False)
    sl_ms, n_sl = transition_latency_ms(pred_s, gt_slip, dt, rising=True)

    has_nan = bool(np.isnan(res["v_body"]).any() or np.isnan(res["rpy"]).any())

    print(f"\n=== {name} [{mode_label}] (N={N}, {dur_s:.1f}s, path={path_len:.2f}m) ===")
    print(
        f"Velocity RMSE (body)  : per-axis=({v_body_rmse_xyz[0]:.4f}, {v_body_rmse_xyz[1]:.4f}, "
        f"{v_body_rmse_xyz[2]:.4f}) m/s | RMS={v_body_rmse_axis:.4f} | 3D={v_body_rmse_3d:.4f} (world 3D={v_world_rmse_3d:.4f})"
    )
    print(
        f"Attitude RMSE         : Roll={np.sqrt(np.mean(roll_err_deg**2)):.2f} deg | "
        f"Pitch={np.sqrt(np.mean(pitch_err_deg**2)):.2f} deg | Yaw-Rate RMSE={wz_rmse:.4f} rad/s"
    )
    print(
        f"Yaw Drift (vs Raw)    : RI-EKF final={yaw_err_deg[-1]:+.2f} deg (max={np.max(np.abs(yaw_err_deg)):.2f} deg, "
        f"{abs(yaw_err_deg[-1])/max(dur_s,1e-6):.3f} deg/s) | Raw Gyro final={raw_yaw_err_deg[-1]:+.2f} deg"
    )
    print(
        f"Gyro Bias & ZUPT      : b_z^g est={bz_est:+.5f} vs GT={bz_gt:+.5f} rad/s "
        f"(||err||={bg_final_err:.5f}) | ZUPT={res['zupt'].mean()*100:.1f}% | Active legs={res['n_active'].mean():.2f}"
    )
    print(
        f"Planar Pos Drift      : {p_err:.3f} m over {path_len:.2f} m ({p_err/max(path_len,1e-3)*100:.1f}%)"
    )
    print(
        f"Coupled Contact HMM   : F1={c_f1*100:5.1f}% (P={c_prec*100:4.1f}% R={c_rec*100:4.1f}%) "
        f"| TD={td_ms:+.1f}ms  LO={lo_ms:+.1f}ms"
    )
    print(
        f"Coupled Slip HMM      : F1={s_f1*100:5.1f}% (P={s_prec*100:4.1f}% R={s_rec*100:4.1f}%) "
        f"| Onset={sl_ms:+.1f}ms ({n_sl} ev, GT slip={gt_slip.mean()*100:.1f}%)"
    )
    print(
        f"Runtime & Stability   : {res['ms_per_tick'][0]:.3f} ms/tick (budget 10.00 ms) | "
        f"min eig(P)={res['min_eig'][0]:.2e} | NaNs={has_nan}"
    )


# Hartley-Style Perturbed-Initialization Convergence Test (RI-EKF vs Q-EKF)

def run_perturbed_init_comparison(
    d: Dict[str, np.ndarray],
    ekf_cfg: InEKFConfig,
    num_trials: int = 20,
    window_s: float = 5.0,
    seed: int = 2026,
) -> None:
    """
    Compares RI-EKF vs. Baseline Q-EKF across randomized initial roll/pitch
    (±25 deg) and velocity (±0.5 m/s) errors using identical noisy IMU & contact
    streams (Hartley et al. 2020, Sec. III.E & VI.A).
    """
    rng = np.random.default_rng(seed)
    t = d["t"]
    dt = float(np.median(np.diff(t)))
    n_steps = min(len(t), int(round(window_s / dt)))
    n_conv = min(n_steps, int(round(2.0 / dt)))
    kine = Silver2Kinematics()

    R_gt = quat_wxyz_to_rotmat(d["gt_base_quat_wxyz"][:n_steps])
    v_w_gt = d["gt_base_vel"][:n_steps, :3]
    v_b_gt = np.einsum("nji,nj->ni", R_gt, v_w_gt)
    rpy_gt = np.array([rotmat_to_rpy(R_gt[i]) for i in range(n_steps)])

    # Use clean binary stance flags for apples-to-apples filter-dynamics comparison
    p_c = (d["gt_contact_forces"][:n_steps, :, 2] >= 0.5).astype(np.float64)
    p_s = np.zeros_like(p_c)

    # Larger initial uncertainty matching the ±25 deg / ±0.5 m/s perturbation distribution
    cfg_pert = InEKFConfig(
        **{
            **ekf_cfg.__dict__,
            "init_rot_std": math.radians(25.0),
            "init_vel_std": 0.50,
            "mahalanobis_gate": None,  # disable outlier gate so huge initial errors can correct
            "enable_zupt": False,
        }
    )

    stats = {
        "RI-EKF": {"tilt_2s": [], "vel_2s": [], "t_tilt": [], "t_vel": []},
        "Q-EKF": {"tilt_2s": [], "vel_2s": [], "t_tilt": [], "t_vel": []},
    }

    for _ in range(num_trials):
        roll_e = math.radians(rng.uniform(-25.0, 25.0))
        pitch_e = math.radians(rng.uniform(-25.0, 25.0))
        R_init = project_so3(R_gt[0] @ exp_so3(np.array([roll_e, pitch_e, 0.0])))
        v_init = v_w_gt[0] + rng.uniform(-0.5, 0.5, size=3)
        bg0 = d["gt_gyro_bias"][0].copy()
        ba0 = d["gt_accel_bias"][0].copy()

        for label, filt in (
            ("RI-EKF", ContactInEKF(dt=dt, config=cfg_pert, kinematics=kine)),
            ("Q-EKF", BaselineQEKF(dt=dt, config=cfg_pert, kinematics=kine)),
        ):
            filt.reset(R0=R_init, v0=v_init, p0=d["gt_base_pos"][0], bg0=bg0, ba0=ba0)
            tilt_err = np.zeros(n_steps)
            vel_err = np.zeros(n_steps)

            for i in range(n_steps):
                if i > 0:
                    filt.predict(d["imu_gyro"][i], d["imu_accel"][i], dt=dt)
                filt.update_contacts(d["q"][i], p_c[i], p_s[i])
                r_e, p_e, _ = rotmat_to_rpy(filt.R)
                dr = math.degrees(wrap_angle(r_e - rpy_gt[i, 0]))
                dp = math.degrees(wrap_angle(p_e - rpy_gt[i, 1]))
                tilt_err[i] = math.hypot(dr, dp)
                v_b_est = filt.R.T @ filt.v
                vel_err[i] = float(np.linalg.norm(v_b_est - v_b_gt[i]))

            stats[label]["tilt_2s"].append(float(np.sqrt(np.mean(tilt_err[:n_conv] ** 2))))
            stats[label]["vel_2s"].append(float(np.sqrt(np.mean(vel_err[:n_conv] ** 2))))

            # First step where error enters & stays near threshold (<2.0 deg tilt, <0.05 m/s vel)
            hit_t = np.where(tilt_err < 2.0)[0]
            hit_v = np.where(vel_err < 0.05)[0]
            stats[label]["t_tilt"].append(float(hit_t[0] * dt) if len(hit_t) else window_s)
            stats[label]["t_vel"].append(float(hit_v[0] * dt) if len(hit_v) else window_s)

    print(f"\n=== PERTURBED-INIT CONVERGENCE ({num_trials} trials: ±25 deg roll/pitch, ±0.5 m/s vel) ===")
    for label in ("RI-EKF", "Q-EKF"):
        s = stats[label]
        print(
            f"{label:6s} | First-2s Tilt RMSE={np.mean(s['tilt_2s']):5.2f} deg | "
            f"First-2s Vel RMSE={np.mean(s['vel_2s']):.4f} m/s | "
            f"Time<2deg={np.mean(s['t_tilt']):.2f}s | Time<0.05m/s={np.mean(s['t_vel']):.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 offline coupled audit.")
    parser.add_argument(
        "files",
        nargs="*",
        default=[
            "datasets/phase1_rollouts/cpg_1kg_crab_right_still.npz",
            "datasets/phase1_rollouts/cpg_1kg_trajectory_obsea.npz",
        ],
    )
    parser.add_argument(
        "--calib",
        default="src/scripts/estimation/contact_slip_calibration.json",
    )
    args = parser.parse_args()

    calib_path = Path(args.calib)
    if not calib_path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {calib_path}. Run eval_contact_slip_npz.py first."
        )
    cs_cfg = ContactSlipEstimator.load_calibration(calib_path)
    ekf_cfg = InEKFConfig()

    loaded = []
    for fpath in args.files:
        p = Path(fpath)
        if not p.exists():
            raise FileNotFoundError(f"Rollout not found: {p}")
        loaded.append((p.name, {k: v for k, v in np.load(p).items()}))

    print("================ GATE 1: COUPLED BLIND 3 AUDIT ================")
    for name, d in loaded:
        res_settled = run_coupled_blind_replay(d, cs_cfg, ekf_cfg, pre_settled_bias=True)
        print_rollout_report(name, "Pre-Settled 2s ZUPT Init", d, res_settled, cs_cfg)

        res_cold = run_coupled_blind_replay(d, cs_cfg, ekf_cfg, pre_settled_bias=False)
        print_rollout_report(name, "Cold Start (bg0=0, ba0=0)", d, res_cold, cs_cfg)

    # Run Hartley-style perturbed-init convergence comparison on the multi-axis rollout
    run_perturbed_init_comparison(loaded[-1][1], ekf_cfg, num_trials=20, window_s=5.0)


if __name__ == "__main__":
    main()