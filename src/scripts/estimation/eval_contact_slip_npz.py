"""Offline calibration and exit-gate benchmark on recorded .npz rollouts."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from src.scripts.estimation.contact_slip_estimator import (
    ContactSlipConfig,
    ContactSlipEstimator,
)
from src.scripts.estimation.leg_kinematics import (
    Silver2Kinematics,
    quat_wxyz_to_rotmat,
)


def compute_gt_tip_xy_speed(d: Dict[str, np.ndarray], kine: Silver2Kinematics) -> np.ndarray:
    """Reconstructs true distal foot-tip horizontal world speed (N, 6) in m/s."""
    p_b, J_b = kine.fk_and_jacobian(d["q"])
    R_wb = quat_wxyz_to_rotmat(d["gt_base_quat_wxyz"])
    omega_b = np.einsum("nij,nj->ni", np.swapaxes(R_wb, -1, -2), d["gt_base_vel"][:, 3:])
    v_rel_b = np.cross(omega_b[:, None, :], p_b) + np.einsum("nlij,nlj->nli", J_b, d["q_dot"])
    v_tip_w = d["gt_base_vel"][:, None, :3] + np.einsum("nij,nlj->nli", R_wb, v_rel_b)
    return np.linalg.norm(v_tip_w[:, :, :2], axis=-1)


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
    pred_b = pred.astype(bool).ravel()
    gt_b = gt.astype(bool).ravel()
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    tn = int(np.sum(~pred_b & ~gt_b))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    acc = (tp + tn) / max(len(gt_b), 1)
    return f1, prec, rec, acc


def transition_latency_ms(
    pred: np.ndarray, gt: np.ndarray, dt: float, rising: bool = True, max_window_s: float = 0.20
) -> Tuple[float, int]:
    """Median detection latency (ms) on rising (0->1) or falling (1->0) GT events."""
    max_steps = int(round(max_window_s / dt))
    delays = []
    N, L = gt.shape
    for leg in range(L):
        g = gt[:, leg].astype(int)
        p = pred[:, leg].astype(int)
        events = np.where((g[1:] - g[:-1]) == (1 if rising else -1))[0] + 1
        target_val = 1 if rising else 0
        for ev in events:
            # Search from slightly early (-3 ticks) up to max_steps after GT transition
            lo = max(0, ev - 3)
            hi = min(N, ev + max_steps)
            hits = np.where(p[lo:hi] == target_val)[0]
            if len(hits) > 0:
                delays.append((lo + hits[0] - ev) * dt * 1000.0)
    if not delays:
        return float("nan"), 0
    return float(np.median(delays)), len(delays)


def slice_rollout(d: Dict[str, np.ndarray], start: int, end: int) -> Dict[str, np.ndarray]:
    return {k: v[start:end] for k, v in d.items()}


def evaluate_rollout(
    name: str,
    d: Dict[str, np.ndarray],
    cfg: ContactSlipConfig,
    dt: float,
    fz_thresh: float = 0.5,
    slip_speed_thresh: float = 0.08,
    use_gt_base_vel_for_slip_preview: bool = False,
) -> None:
    kine = Silver2Kinematics()
    est = ContactSlipEstimator(dt=dt, config=cfg, kinematics=kine)
    N = len(d["t"])

    p_c = np.zeros((N, 6))
    p_s = np.zeros((N, 6))
    fz_hat = np.zeros((N, 6))

    R_wb_all = quat_wxyz_to_rotmat(d["gt_base_quat_wxyz"]) if use_gt_base_vel_for_slip_preview else None

    for i in range(N):
        out = est.step(
            q=d["q"][i],
            q_dot=d["q_dot"][i],
            tau=d["tau"][i],
            imu_gyro=d["imu_gyro"][i],
            imu_accel=d["imu_accel"][i],
            R_wb_est=R_wb_all[i] if use_gt_base_vel_for_slip_preview else None,
            v_body_world_est=d["gt_base_vel"][i, :3] if use_gt_base_vel_for_slip_preview else None,
        )
        p_c[i] = out.contact_probs
        p_s[i] = out.slip_probs
        fz_hat[i] = out.grf_hat_body[:, 2]

    gt_fz = d["gt_contact_forces"][:, :, 2]
    gt_contact = gt_fz >= fz_thresh
    gt_tip_xy = compute_gt_tip_xy_speed(d, kine)
    gt_slip = gt_contact & (gt_tip_xy >= slip_speed_thresh)

    pred_contact = p_c >= cfg.contact_threshold
    pred_slip = p_s >= cfg.slip_threshold

    c_f1, c_prec, c_rec, c_acc = binary_metrics(pred_contact, gt_contact)
    s_f1, s_prec, s_rec, _ = binary_metrics(pred_slip, gt_slip)
    td_ms, n_td = transition_latency_ms(pred_contact, gt_contact, dt, rising=True)
    lo_ms, n_lo = transition_latency_ms(pred_contact, gt_contact, dt, rising=False)
    sl_ms, n_sl = transition_latency_ms(pred_slip, gt_slip, dt, rising=True)
    grf_corr = float(np.corrcoef(fz_hat.ravel(), gt_fz.ravel())[0, 1])

    mode_tag = "RI-EKF Vel Preview" if use_gt_base_vel_for_slip_preview else "Standalone Blind (IMU + Leg Consensus)"
    print(f"\n--- {name} [{mode_tag}] (N={N}) ---")
    print(f"Compensated GRF Fz_hat vs GT Fz corr : {grf_corr:+.3f}")
    print(
        f"Contact  | F1={c_f1*100:5.1f}%  Prec={c_prec*100:5.1f}%  Rec={c_rec*100:5.1f}%  "
        f"Acc={c_acc*100:5.1f}% | TD={td_ms:+.1f}ms ({n_td})  LO={lo_ms:+.1f}ms ({n_lo})"
    )
    per_leg_f1 = [round(binary_metrics(pred_contact[:, l], gt_contact[:, l])[0] * 100, 1) for l in range(6)]
    print(f"Per-leg Contact F1 (%)               : {per_leg_f1}")
    print(
        f"Slip>{slip_speed_thresh:.2f} | F1={s_f1*100:5.1f}%  Prec={s_prec*100:5.1f}%  Rec={s_rec*100:5.1f}%  "
        f"| Onset Latency={sl_ms:+.1f}ms ({n_sl} events, GT slip rate={gt_slip.mean()*100:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate & benchmark Contact/Slip HMM.")
    parser.add_argument(
        "files",
        nargs="*",
        default=[
            "datasets/phase1_rollouts/cpg_1kg_crab_right_still.npz",
            "datasets/phase1_rollouts/cpg_1kg_trajectory_obsea.npz",
        ],
    )
    parser.add_argument(
        "--out-calib",
        default="src/scripts/estimation/contact_slip_calibration.json",
    )
    parser.add_argument("--train-frac", type=float, default=0.70)
    args = parser.parse_args()

    loaded: List[Tuple[str, Dict[str, np.ndarray]]] = []
    for fpath in args.files:
        p = Path(fpath)
        if not p.exists():
            raise FileNotFoundError(f"Rollout not found: {p}")
        loaded.append((p.name, {k: v for k, v in np.load(p).items()}))

    dt = float(np.median(np.diff(loaded[0][1]["t"])))
    train_splits, test_splits = [], []
    for name, d in loaded:
        split = int(len(d["t"]) * args.train_frac)
        train_splits.append(slice_rollout(d, 0, split))
        test_splits.append((name, slice_rollout(d, split, len(d["t"]))))

    print(f"[INFO] Fitting free-water dynamics & Camurri GRF logistic weights on {len(train_splits)} rollouts (dt={dt*1000:.2f} ms)...")
    cfg = ContactSlipEstimator.fit_from_rollouts(train_splits, dt=dt)
    print("  Learned GRF beta0:", [round(x, 3) for x in cfg.grf_beta0])
    print("  Learned GRF beta1:", [round(x, 3) for x in cfg.grf_beta1])

    est = ContactSlipEstimator(dt=dt, config=cfg)
    est.save_calibration(Path(args.out_calib))
    print(f"[INFO] Saved calibration -> {args.out_calib}")

    print("\n================ HELD-OUT 30% TEST BENCHMARK ================")
    for name, d_test in test_splits:
        evaluate_rollout(name, d_test, cfg, dt, use_gt_base_vel_for_slip_preview=False)
        evaluate_rollout(name, d_test, cfg, dt, use_gt_base_vel_for_slip_preview=True)


if __name__ == "__main__":
    main()