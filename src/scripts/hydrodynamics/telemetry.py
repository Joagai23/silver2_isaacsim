"""
Standalone locomotion benchmark telemetry and summary reporting for SILVER2.

Zero Isaac Sim dependencies (pure Python, NumPy, and PyTorch) so it can be shared
across CPG/ODG simulation bridges, replay scripts, and offline unit tests.
"""

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import torch


class BenchmarkTelemetry:
    """
    Tracks chassis stability (relative tilt, height drift, yaw error), energetics
    (mechanical energy, Cost of Transport), contact loads, and force-clamp events
    relative to a settled underwater baseline pose.
    """

    def __init__(
        self,
        settled_pos: torch.Tensor,
        settled_rot: torch.Tensor,
        robot_weight: float,
        sim_dt: float,
        ramp_steps: int,
        static_submerged_weight_n: float = 20.54,
    ):
        pos_1d = settled_pos[0] if settled_pos.ndim > 1 else settled_pos
        rot_1d = settled_rot[0] if settled_rot.ndim > 1 else settled_rot

        self.start_pos = pos_1d.detach().clone()
        self.settled_z = float(self.start_pos[2].item())
        # Isaac Sim quaternion order: (w, x, y, z)
        self._q0 = (
            float(rot_1d[0].item()),
            float(rot_1d[1].item()),
            float(rot_1d[2].item()),
            float(rot_1d[3].item()),
        )

        self.robot_weight = float(robot_weight)
        self.sim_dt = float(sim_dt)
        self.ramp_steps = int(ramp_steps)
        self.static_submerged_weight_n = float(static_submerged_weight_n)

        self.peak_impact_n: float = 0.0
        self.total_energy: float = 0.0
        self.clipped_force_steps: int = 0

        self.tilt_samples: List[float] = []
        self.tilt_deg_samples: List[float] = []
        self.z_force_history: List[float] = []
        self.z_samples: List[float] = []
        self.yaw_samples: List[float] = []

    def record_pose(self, curr_pos: torch.Tensor, curr_rot: torch.Tensor) -> None:
        """
        Records chassis height, tilt, and yaw deviation relative to settled stance
        (q_rel = q_settled^-1 * q_curr, with quaternions in Isaac Sim w,x,y,z order).
        """
        pos_1d = curr_pos[0] if curr_pos.ndim > 1 else curr_pos
        rot_1d = curr_rot[0] if curr_rot.ndim > 1 else curr_rot

        w0, x0, y0, z0 = self._q0
        w1 = float(rot_1d[0].item())
        x1 = float(rot_1d[1].item())
        y1 = float(rot_1d[2].item())
        z1 = float(rot_1d[3].item())

        # Relative quaternion components (Hamilton product: q_0^* * q_1)
        q_rel_x = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
        q_rel_y = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
        q_rel_z = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1

        # Quadratic tilt metric (1 - cos(theta_tilt)) for fitness parity
        tilt_quad = 2.0 * (q_rel_x ** 2 + q_rel_y ** 2)
        self.tilt_samples.append(tilt_quad)

        # True physical tilt angle in degrees
        sin_half_tilt = min(1.0, math.sqrt(q_rel_x ** 2 + q_rel_y ** 2))
        tilt_rad = 2.0 * math.asin(sin_half_tilt)
        self.tilt_deg_samples.append(math.degrees(tilt_rad))

        self.z_samples.append(float(pos_1d[2].item()))
        self.yaw_samples.append(2.0 * (q_rel_z ** 2))

    def record_substep(
        self,
        step: int,
        tau_efforts: torch.Tensor,
        q_vels: torch.Tensor,
        filtered_forces: torch.Tensor,
        canonical_contact_forces: torch.Tensor,
        was_clipped: bool = False,
    ) -> None:
        """Accumulates per-substep mechanical energy, force clipping, and post-ramp contact loads."""
        if was_clipped:
            self.clipped_force_steps += 1

        step_power = float(torch.sum(torch.abs(tau_efforts * q_vels)).item())
        self.total_energy += step_power * self.sim_dt

        if step >= self.ramp_steps:
            step_peak = float(torch.norm(filtered_forces, dim=-1).max().item())
            if step_peak > self.peak_impact_n:
                self.peak_impact_n = step_peak
            self.z_force_history.append(float(canonical_contact_forces[:, 2].sum().item()))

    def compute_summary(
        self,
        final_pos: torch.Tensor,
        duration_s: float,
        total_steps: int,
        active_cmd: Any,
        ocean_current_xyz: Sequence[float],
    ) -> Dict[str, Any]:
        """Computes all scalar benchmark metrics and returns them as a dictionary."""
        pos_1d = final_pos[0] if final_pos.ndim > 1 else final_pos
        delta_xy = pos_1d[:2] - self.start_pos[:2]
        dx = float(delta_xy[0].item())
        dy = float(delta_xy[1].item())
        total_planar_dist = float(torch.linalg.norm(delta_xy).item())

        cmd_vx = float(active_cmd.vx)
        cmd_vy = float(active_cmd.vy)
        cmd_wz = float(active_cmd.wz)
        cmd_speed = math.hypot(cmd_vx, cmd_vy)
        cmd_heading_deg = math.degrees(math.atan2(cmd_vy, cmd_vx)) if cmd_speed > 1e-4 else 0.0

        mean_planar_velocity = total_planar_dist / float(duration_s) if duration_s > 0.0 else 0.0
        trajectory_heading_deg = math.degrees(math.atan2(dy, dx))
        vel_tracking_ratio = (mean_planar_velocity / cmd_speed * 100.0) if cmd_speed > 1e-4 else 0.0

        safe_disp = max(0.02, total_planar_dist)
        cost_of_transport = self.total_energy / (self.robot_weight * safe_disp)
        mean_sum_fz = float(np.mean(self.z_force_history)) if self.z_force_history else 0.0

        sigma_height = float(np.std(self.z_samples)) if self.z_samples else 0.0
        mean_height_drift = abs(float(np.mean(self.z_samples)) - self.settled_z) if self.z_samples else 0.0

        mean_tilt = float(np.mean(self.tilt_samples)) if self.tilt_samples else 0.0
        mean_tilt_deg = float(np.mean(self.tilt_deg_samples)) if self.tilt_deg_samples else 0.0
        max_tilt_deg = float(np.max(self.tilt_deg_samples)) if self.tilt_deg_samples else 0.0

        mean_yaw_err = float(np.mean(self.yaw_samples)) if self.yaw_samples else 0.0
        chassis_variability = sigma_height + mean_height_drift + mean_tilt + 2.0 * mean_yaw_err

        curr_xyz = [float(c) for c in ocean_current_xyz]
        current_speed = float(np.linalg.norm(curr_xyz))

        return {
            "dx": dx,
            "dy": dy,
            "total_planar_dist": total_planar_dist,
            "mean_planar_velocity": mean_planar_velocity,
            "cmd_vx": cmd_vx,
            "cmd_vy": cmd_vy,
            "cmd_wz": cmd_wz,
            "cmd_speed": cmd_speed,
            "cmd_heading_deg": cmd_heading_deg,
            "trajectory_heading_deg": trajectory_heading_deg,
            "vel_tracking_ratio": vel_tracking_ratio,
            "cost_of_transport": cost_of_transport,
            "total_energy": self.total_energy,
            "peak_impact_n": self.peak_impact_n,
            "mean_sum_fz": mean_sum_fz,
            "sigma_height": sigma_height,
            "mean_height_drift": mean_height_drift,
            "mean_tilt_quad": mean_tilt,
            "mean_tilt_deg": mean_tilt_deg,
            "max_tilt_deg": max_tilt_deg,
            "mean_yaw_err": mean_yaw_err,
            "chassis_variability": chassis_variability,
            "ocean_current_xyz": curr_xyz,
            "ocean_current_speed": current_speed,
            "clipped_force_steps": self.clipped_force_steps,
            "total_steps": int(total_steps),
        }

    def print_summary(
        self,
        final_pos: torch.Tensor,
        duration_s: float,
        total_steps: int,
        active_cmd: Any,
        controller_label: str,
        ocean_current_xyz: Sequence[float],
        max_phys_accel: float = 20.0,
    ) -> Dict[str, Any]:
        """Computes, prints, and returns the formatted gait benchmark summary."""
        m = self.compute_summary(final_pos, duration_s, total_steps, active_cmd, ocean_current_xyz)
        cx, cy, cz = m["ocean_current_xyz"]

        print("\n" + "=" * 85, flush=True)
        print(f"GAIT BENCHMARK SUMMARY | {controller_label}", flush=True)
        print("=" * 85, flush=True)
        print(
            f"Last Twist Cmd (Vx, Vy, Wz)   : ({m['cmd_vx']:+.3f} m/s, {m['cmd_vy']:+.3f} m/s, "
            f"{m['cmd_wz']:+.3f} rad/s) | Dir={m['cmd_heading_deg']:.1f}°",
            flush=True,
        )
        print(
            f"Ocean Current (Vx, Vy, Vz)    : ({cx:+.3f}, {cy:+.3f}, {cz:+.3f}) m/s "
            f"(|v_c|={m['ocean_current_speed']:.3f} m/s)",
            flush=True,
        )
        print("-" * 85, flush=True)
        print(f"Total Planar Distance (XY)    : {m['total_planar_dist']:.3f} m", flush=True)
        print(f"  --> Longitudinal Disp (X)   : {m['dx']:.3f} m", flush=True)
        print(f"  --> Lateral Disp      (Y)   : {m['dy']:.3f} m", flush=True)
        print(
            f"Mean Planar Velocity          : {m['mean_planar_velocity']:.3f} m/s "
            f"(Target: {m['cmd_speed']:.3f} m/s -> {m['vel_tracking_ratio']:.1f}%)",
            flush=True,
        )
        print(
            f"Trajectory Heading Angle      : {m['trajectory_heading_deg']:.2f}° "
            f"(Commanded: {m['cmd_heading_deg']:.2f}°)",
            flush=True,
        )
        print(f"Cost of Transport (CoT)       : {m['cost_of_transport']:.2f}", flush=True)
        print(f"Total Mechanical Energy       : {m['total_energy']:.2f} J", flush=True)
        print(f"Peak Impact Force             : {m['peak_impact_n']:.1f} N", flush=True)
        print(
            f"Mean Chassis Tilt             : {m['mean_tilt_deg']:.2f}° "
            f"(Max: {m['max_tilt_deg']:.2f}° | Quad: {m['mean_tilt_quad']:.6f})",
            flush=True,
        )
        print(
            f"Chassis Variability           : {m['chassis_variability']:.5f} "
            f"(Z_std: {m['sigma_height']:.4f} m, Yaw_err: {m['mean_yaw_err']:.5f})",
            flush=True,
        )
        print(
            f"Mean Total Vertical Load (Fz) : {m['mean_sum_fz']:.2f} N "
            f"(Static W_sub: {self.static_submerged_weight_n:.2f} N)",
            flush=True,
        )
        if m["clipped_force_steps"] > 0:
            print(
                f"[WARN] Dynamic force clamp triggered on {m['clipped_force_steps']}/{m['total_steps']} steps "
                f"(MAX_PHYS_ACCEL={max_phys_accel:.1f} m/s²)",
                flush=True,
            )
        print("=" * 85 + "\n", flush=True)
        return m