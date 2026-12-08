"""
Unified locomotion controller adapters for SILVER2 (CPG and ODG).
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional

import torch
import warp as wp

from src.scripts.silver2_constants.isaac_constants import (
        SILVER2_LINKS,
        SILVER2_MOUNTS,
        SILVER2_STANDING_ANGLES_DEG,
    )
from src.scripts.silver2_constants.twist_interface import TwistCommand, TwistMapper

# Verified 5 cm clearance crabbing champion parameters for SILVER2 CPG
DEFAULT_CPG_PARAMS: Dict[str, float] = {
    "l2": 0.00502,
    "k1": 0.64525,
    "k2": 0.02947,
    "k3": 1.00000,
    "epsilon": 0.51559,
    "total_period": 1.99355,
    "coupling_strength": 0.89948,
    "b": 2.75621,
    "f_touch": 4.64885,
    "f_release": 1.33892,
}

class BaseLocomotionAdapter(ABC):
    """Common interface for SILVER2 locomotion controllers."""

    @abstractmethod
    def step(
        self,
        cmd: TwistCommand,
        ramp: float,
        contact_forces: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """
        Computes joint position targets for the current decimated control step.

        Args:
            cmd: Canonical REP-103 planar velocity command (vx, vy, wz).
            ramp: Startup ramp scalar in [0, 1].
            contact_forces: Filtered canonical foot contact forces of shape (6, 3).
            step_idx: Current simulation substep index.

        Returns:
            Joint position targets tensor of shape (1, 18) in Newton DOF order.
        """

    @abstractmethod
    def summary_header(self) -> str:
        """Returns a concise controller label for the benchmark summary."""

    def reset(self) -> None:
        """Optional hook to reset internal gait phase/state between trials."""


class CPGAdapter(BaseLocomotionAdapter):
    """Adapter around WarpHexapodCPGController using canonical REP-103 Twist commands."""

    def __init__(
        self,
        ctrl_dt: float,
        canonical_to_newton: torch.Tensor,
        twist_mapper: TwistMapper,
        gait: str = "tripod",
        cpg_params: Optional[Dict[str, float]] = None,
        device: str = "cuda:0",
    ):
        from src.scripts.central_pattern_generator.newton.warp_cpg_controller import (
            WarpHexapodCPGController,
        )

        self.device = device
        self.gait = gait
        self.canonical_to_newton = canonical_to_newton
        self.mapper = twist_mapper

        self.cpg = WarpHexapodCPGController(
            leg_mounts=SILVER2_MOUNTS,
            link_lengths=SILVER2_LINKS,
            dt=float(ctrl_dt),
            gait=gait,
            device=device,
        )

        params = dict(DEFAULT_CPG_PARAMS)
        if cpg_params is not None:
            params.update(cpg_params)
        self.cpg.update_parameters(**params)

        # Compute empirical foot baseline directly from standing joint configuration
        self.calibrated_feet_body = self.cpg.compute_default_feet_body(SILVER2_STANDING_ANGLES_DEG)

    def step(
        self,
        cmd: TwistCommand,
        ramp: float,
        contact_forces: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        cpg_cmd = self.mapper.to_cpg(cmd, ramp=ramp)
        contact_forces_wp = wp.from_torch(contact_forces.contiguous(), dtype=wp.vec3)

        warp_targets = self.cpg.compute_joint_targets(
            default_feet_pos_body=self.calibrated_feet_body,
            dir_angle_rad=cpg_cmd.dir_angle_rad,
            stride_forward=cpg_cmd.stride_forward,
            stride_lateral=cpg_cmd.stride_lateral,
            yaw_rate=cpg_cmd.yaw_rate,
            yaw_gain=cpg_cmd.yaw_gain,
            ramp=cpg_cmd.ramp_scale,
            contact_forces=contact_forces_wp,
        )

        torch_targets = wp.to_torch(warp_targets).reshape(-1)
        return torch_targets[self.canonical_to_newton].unsqueeze(0)

    def summary_header(self) -> str:
        return f"CPG ({self.gait.capitalize()}) | Period={self.cpg.total_period:.3f} s"

class ODGAdapter(BaseLocomotionAdapter):
    """Adapter around OmnidirectionalGaitController using canonical REP-103 Twist commands."""

    def __init__(
        self,
        ctrl_dt: float,
        canonical_to_newton: torch.Tensor,
        standing_targets_canonical: torch.Tensor,
        standing_targets_newton: torch.Tensor,
        twist_mapper: TwistMapper,
        gait_type: str = "tripod",
        step_height: float = 0.05,
        gait_period: float = 2.00,
        device: str = "cuda:0",
    ):
        from src.scripts.omnidirectional_gait.omnidirectional_gait_controller import (
            OmnidirectionalGaitController,
        )

        self.device = device
        self.ctrl_dt = float(ctrl_dt)
        self.gait_type = gait_type
        self.step_height = float(step_height)
        self.canonical_to_newton = canonical_to_newton
        self.standing_targets_newton = standing_targets_newton
        self.mapper = twist_mapper

        # Hardware drive polarities matching OmnidirectionalGaitController kinematics
        self.joint_signs = torch.tensor([-1.0, -1.0, 1.0] * 6, device=device, dtype=torch.float32)
        self.phase_normalized = 0.0

        self.odg = OmnidirectionalGaitController(
            gait_type=gait_type,
            step_height=self.step_height,
            gait_period=float(gait_period),
            device=device,
        )

        # Compute kinematic foot baseline in body frame from standing pose
        q_standing_kine = (standing_targets_canonical * self.joint_signs).reshape(6, 3)
        local_standing_feet = self.odg.batch_leg_for_kine(q_standing_kine)
        self.default_feet_body = self.odg.local_to_body_frame(local_standing_feet)
        self.odg.default_feet_body = self.default_feet_body

    def reset(self) -> None:
        self.phase_normalized = 0.0

    def step(
        self,
        cmd: TwistCommand,
        ramp: float,
        contact_forces: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        odg_cmd = self.mapper.to_odg(cmd, ramp=ramp)
        if not odg_cmd.active:
            return self.standing_targets_newton.clone()

        # Advance continuous normalized gait phase: d_tau = dt / T
        self.phase_normalized = (self.phase_normalized + self.ctrl_dt / self.odg.T) % 1.0
        equiv_t = self.phase_normalized * self.odg.T

        # Compute 3D Cartesian foot targets in internal RFU body frame
        feet_targets_body = self.odg.compute_foot_trajectories(
            t=equiv_t,
            vx=odg_cmd.vx,
            vy=odg_cmd.vy,
            wz=odg_cmd.wz,
            default_feet_body=self.default_feet_body,
        )

        # Body frame -> local Coxa mount frames -> closed-form IK
        feet_targets_local = self.odg.body_to_local_frame(feet_targets_body)
        q_kine, is_admissible = self.odg.batch_leg_inv_kine(feet_targets_local)

        if not is_admissible.all() and step_idx % 200 == 0:
            failing_legs = torch.where(~is_admissible)[0].tolist()
            print(
                f"[WARN] IK workspace limit touched at step {step_idx} on leg(s): {failing_legs}",
                flush=True,
            )

        # Convert kinematic angles -> Newton joint order & polarity
        q_newton_flat = q_kine.reshape(-1) * self.joint_signs
        return q_newton_flat[self.canonical_to_newton].unsqueeze(0)

    def summary_header(self) -> str:
        return (
            f"ODG ({self.gait_type.capitalize()}) | Period={self.odg.T:.3f} s "
            f"| Step H={self.step_height * 100:.2f} cm"
        )

def build_controller(
    controller_type: str,
    ctrl_dt: float,
    canonical_to_newton: torch.Tensor,
    standing_targets_canonical: torch.Tensor,
    standing_targets_newton: torch.Tensor,
    twist_mapper: TwistMapper,
    device: str = "cuda:0",
    cpg_params: Optional[Dict[str, float]] = None,
    odg_step_height: float = 0.05,
    odg_gait_period: float = 2.00,
) -> BaseLocomotionAdapter:
    """
    Factory that instantiates either CPGAdapter or ODGAdapter based on `controller_type`.
    Accepts "cpg" or "odg" (case-insensitive).
    """
    key = controller_type.strip().lower()
    if key == "cpg":
        return CPGAdapter(
            ctrl_dt=ctrl_dt,
            canonical_to_newton=canonical_to_newton,
            twist_mapper=twist_mapper,
            cpg_params=cpg_params,
            device=device,
        )
    if key == "odg":
        return ODGAdapter(
            ctrl_dt=ctrl_dt,
            canonical_to_newton=canonical_to_newton,
            standing_targets_canonical=standing_targets_canonical,
            standing_targets_newton=standing_targets_newton,
            twist_mapper=twist_mapper,
            step_height=odg_step_height,
            gait_period=odg_gait_period,
            device=device,
        )
    raise ValueError(f"Unknown controller_type '{controller_type}'. Expected 'cpg' or 'odg'.")
