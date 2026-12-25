"""
Isaac Sim (Newton) environment wrapper for SILVER2 hydrodynamics experiments.

Encapsulates:
  - Cross-device safe torch assign patch
  - USD stage loading, joint drive repair, and Newton solver setup
  - Articulation, link-pose, and foot-contact RigidPrim views
  - Warp GPU hydrodynamics stepping with per-link dynamic force clamping
  - Underwater stance settling and clean shutdown

IMPORTANT: Only import this module AFTER `SimulationApp(...)` has been created
and the Newton / ROS 2 extensions have been enabled.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import isaacsim.core.utils.torch as torch_utils
import isaacsim.core.utils.torch.tensor as torch_tensor_utils
import isaacsim.physics.newton as newton_ext
import numpy as np
import omni
import torch
from isaacsim.core.api.world import World
from isaacsim.core.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.stage import get_current_stage
from pxr import Gf, Sdf, Usd, UsdPhysics

from src.scripts.hydrodynamics.warp_hydrodynamics_wrapper import WarpHydrodynamicsWrapper
from src.scripts.silver2_constants.isaac_constants import (
    K_D,
    K_P,
    MAX_TORQUE,
    SILVER2_STANDING_ANGLES_DEG,
)

_TORCH_ASSIGN_PATCHED = False

def patch_torch_assign() -> None:
    global _TORCH_ASSIGN_PATCHED
    if _TORCH_ASSIGN_PATCHED:
        return

    orig_assign = torch_tensor_utils.assign

    def _safe_assign(dst, src, indices):
        if isinstance(dst, torch.Tensor):
            dev = dst.device
            if isinstance(src, torch.Tensor):
                if src.device != dev:
                    src = src.to(dev)
            elif isinstance(src, (np.ndarray, list, tuple, float, int)):
                src = torch.as_tensor(src, device=dev)

            if indices is not None:
                if isinstance(indices, (list, tuple)):
                    new_indices = []
                    for idx in indices:
                        if isinstance(idx, torch.Tensor):
                            new_indices.append(idx.to(dev) if idx.device != dev else idx)
                        elif isinstance(idx, np.ndarray):
                            new_indices.append(torch.as_tensor(idx, device=dev))
                        else:
                            new_indices.append(idx)
                    indices = tuple(new_indices)
                elif isinstance(indices, torch.Tensor) and indices.device != dev:
                    indices = indices.to(dev)

        return orig_assign(dst, src, indices)

    torch_tensor_utils.assign = _safe_assign
    if hasattr(torch_utils, "assign"):
        torch_utils.assign = _safe_assign
    _TORCH_ASSIGN_PATCHED = True

def audit_and_repair_joints(stage, robot_root_path: str) -> None:
    """Configures explicit UsdPhysics.DriveAPI limits/gains and tibia contact reporting."""
    robot_prim = stage.GetPrimAtPath(robot_root_path)
    if not robot_prim.IsValid():
        raise RuntimeError(f"Robot root prim not found at {robot_root_path}")

    for prim in Usd.PrimRange(robot_prim):
        if prim.IsA(UsdPhysics.Joint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr().Set("force")
            drive.CreateStiffnessAttr().Set(float(np.deg2rad(K_P)))
            drive.CreateDampingAttr().Set(float(np.deg2rad(K_D)))
            drive.CreateMaxForceAttr().Set(float(MAX_TORQUE))

            rev = UsdPhysics.RevoluteJoint(prim)
            rev.CreateLowerLimitAttr().Set(-180.0)
            rev.CreateUpperLimitAttr().Set(180.0)

        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim_name = prim.GetName().lower()
            if "tibia" in prim_name or "foot" in prim_name:
                if not prim.HasAttribute("physics:contactReport"):
                    prim.CreateAttribute("physics:contactReport", Sdf.ValueTypeNames.Bool).Set(True)
                else:
                    prim.GetAttribute("physics:contactReport").Set(True)


def setup_newton_scene(
    stage,
    physics_scene_path: str = "/physicsScene",
    sim_dt: float = 0.002,
) -> None:
    """Configures USD PhysicsScene attributes and locks all Newton/MuJoCo clocks to sim_dt."""
    scene_prim = stage.GetPrimAtPath(physics_scene_path)
    if not scene_prim.IsValid():
        scene = UsdPhysics.Scene.Define(stage, physics_scene_path)
        scene_prim = scene.GetPrim()

    scene = UsdPhysics.Scene(scene_prim)
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    if scene_prim.HasAttribute("physics:engine"):
        scene_prim.GetAttribute("physics:engine").Set("Newton")
    else:
        scene_prim.CreateAttribute("physics:engine", Sdf.ValueTypeNames.Token).Set("Newton")

    # Lock MuJoCo and Newton USD scene clocks to sim_dt
    sim_hz = int(round(1.0 / float(sim_dt)))
    if scene_prim.HasAttribute("mjc:option:timestep"):
        scene_prim.GetAttribute("mjc:option:timestep").Set(float(sim_dt))
    else:
        scene_prim.CreateAttribute("mjc:option:timestep", Sdf.ValueTypeNames.Double).Set(float(sim_dt))

    if scene_prim.HasAttribute("newton:timeStepsPerSecond"):
        scene_prim.GetAttribute("newton:timeStepsPerSecond").Set(sim_hz)
    else:
        scene_prim.CreateAttribute("newton:timeStepsPerSecond", Sdf.ValueTypeNames.Int).Set(sim_hz)


def get_silver2_link_paths(stage, robot_root_path: str) -> List[str]:
    """Discovers all 19 rigid-body link prim paths under the SILVER2 hierarchy."""
    root_prim = stage.GetPrimAtPath(robot_root_path)
    if not root_prim.IsValid():
        raise RuntimeError(f"Robot prim not found at {robot_root_path}")
    return [
        prim.GetPath().pathString
        for prim in Usd.PrimRange(root_prim)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]


class Silver2SimEnv:
    """Manages the Isaac Sim / Newton stage, SILVER2 views, and Warp hydrodynamics."""

    def __init__(
        self,
        usd_path: Union[str, Path],
        hydro_json_path: Union[str, Path],
        sim_dt: float,
        render_interval: int,
        render_sim: bool = True,
        robot_prim_path: str = "/World/SILVER2",
        physics_scene_path: str = "/physicsScene",
        ocean_current: Optional[Sequence[float]] = None,
        max_phys_accel: float = 20.0,
        device: str = "cuda:0",
    ):
        patch_torch_assign()

        self.device = device
        self.sim_dt = float(sim_dt)
        self.render_interval = int(render_interval)
        self.render_sim = bool(render_sim)
        self.robot_prim_path = robot_prim_path
        self.max_phys_accel = float(max_phys_accel)

        self._last_lin_vel: Optional[torch.Tensor] = None
        self._last_ang_vel: Optional[torch.Tensor] = None

        # Load USD stage and configure Newton physics scene
        usd_path_str = str(Path(usd_path).resolve())
        stage_name = Path(usd_path_str).name
        usd_context = omni.usd.get_context()
        current_stage_url = usd_context.get_stage_url() or ""
        if stage_name not in current_stage_url:
            print(f"[INFO] Loading stage into Newton environment: {usd_path_str}")
            usd_context.open_stage(usd_path_str)

        stage = get_current_stage()
        audit_and_repair_joints(stage, robot_root_path=robot_prim_path)
        setup_newton_scene(stage, physics_scene_path, sim_dt=self.sim_dt)
        SimulationManager.switch_physics_engine("newton")

        # Initialize World and Newton solver settings
        world = World.instance()
        if world is None:
            world = World(
                physics_dt=self.sim_dt,
                rendering_dt=self.sim_dt,
                stage_units_in_meters=1.0,
                physics_prim_path=physics_scene_path,
                backend="torch",
                device=self.device,
            )
        self.world = world
        self.world.initialize_physics()

        ns = newton_ext.acquire_stage()
        if ns is not None:
            ns.cfg.physics_frequency = float(round(1.0 / self.sim_dt))
            ns.cfg.solver_cfg.nconmax = 1000
            ns.cfg.solver_cfg.njmax = 1200
            if hasattr(ns.cfg.solver_cfg, "num_iterations"):
                ns.cfg.solver_cfg.num_iterations = 32
            if hasattr(ns.cfg.solver_cfg, "num_ls_iterations"):
                ns.cfg.solver_cfg.num_ls_iterations = 6
        phys_dt = float(self.world.get_physics_dt())
        rend_dt = float(self.world.get_rendering_dt())
        assert abs(phys_dt - self.sim_dt) < 1e-6 and abs(rend_dt - self.sim_dt) < 1e-6, (
            f"Timestep mismatch! sim_dt={self.sim_dt}, physics_dt={phys_dt}, rendering_dt={rend_dt}"
        )

        # Discover rigid links and build RigidPrim / Articulation views
        link_paths = get_silver2_link_paths(stage, robot_prim_path)
        print(f"[INFO] Discovered {len(link_paths)} rigid body links for SILVER2 hydrodynamics.")

        self.robot_links_view = RigidPrim(
            prim_paths_expr=link_paths,
            name="silver2_hydro_links",
            reset_xform_properties=False,
        )
        self.world.scene.add(self.robot_links_view)

        self.hydro = WarpHydrodynamicsWrapper.from_json(
            json_path=hydro_json_path,
            link_names_or_paths=link_paths,
            device=self.device,
            ocean_current=ocean_current,
        )
        self.active_ocean_current = self.hydro.get_ocean_current()[0].clone()
        self.ocean_current_xyz: Tuple[float, float, float] = tuple(
            float(v) for v in self.active_ocean_current.detach().cpu().tolist()
        )
        cx, cy, cz = self.ocean_current_xyz
        print(
            f"[INFO] HydrodynamicsBehavior (Warp GPU) initialized for {len(link_paths)} SILVER2 links "
            f"| Ocean Current: ({cx:+.3f}, {cy:+.3f}, {cz:+.3f}) m/s"
        )

        tibia_prim_paths = [f"{robot_prim_path}/Tibia_{i}" for i in range(6)]
        self.feet_view = RigidPrim(
            prim_paths_expr=tibia_prim_paths,
            name="silver2_feet_contact_view",
            track_contact_forces=True,
            prepare_contact_sensors=True,
        )
        self.world.scene.add(self.feet_view)

        robot_name = "SILVER2_robot"
        if self.world.scene.object_exists(robot_name):
            self.robot_view = self.world.scene.get_object(robot_name)
        else:
            self.robot_view = Articulation(
                prim_paths_expr=robot_prim_path,
                name=robot_name,
                reset_xform_properties=False,
            )
            self.world.scene.add(self.robot_view)

        self.world.reset()
        if not self.world.is_playing():
            self.world.play()

        # Masses, drive gains, DOF/foot index mappings, and standing pose
        self.link_masses = self.robot_links_view.get_masses().to(dtype=torch.float32).view(-1, 1)

        self.joint_kps = torch.full((1, 18), K_P, device=self.device)
        self.joint_kds = torch.full((1, 18), K_D, device=self.device)
        self.max_efforts = torch.full((1, 18), MAX_TORQUE, device=self.device)
        self.robot_view.set_gains(kps=self.joint_kps, kds=self.joint_kds)
        self.robot_view.set_max_efforts(self.max_efforts)

        canonical_joint_names = []
        canonical_foot_indices = []
        view_paths = self.feet_view.prim_paths

        for leg_idx in range(6):
            canonical_joint_names.extend([
                f"Joint_Body_Coxa_{leg_idx}",
                f"Joint_Coxa_Femur_{leg_idx}",
                f"Joint_Femur_Tibia_{leg_idx}",
            ])
            for view_idx, path in enumerate(view_paths):
                path_lower = path.lower()
                if f"_{leg_idx}" in path_lower or f"tibia{leg_idx}" in path_lower:
                    canonical_foot_indices.append(view_idx)
                    break

        assert len(canonical_foot_indices) == 6, (
            f"Failed to match all 6 feet! Found {len(canonical_foot_indices)} in {view_paths}"
        )
        self.feet_to_canonical = torch.tensor(canonical_foot_indices, dtype=torch.long, device=self.device)

        self.dof_names = list(self.robot_view.dof_names)
        self.canonical_to_newton = torch.tensor(
            [canonical_joint_names.index(name) for name in self.dof_names],
            dtype=torch.long,
            device=self.device,
        )
        self.newton_to_canonical = torch.argsort(self.canonical_to_newton)

        standing_deg = np.array(SILVER2_STANDING_ANGLES_DEG, dtype=np.float32).flatten()
        standing_rad = np.deg2rad(standing_deg).astype(np.float32)
        self.standing_targets_canonical = torch.as_tensor(standing_rad, dtype=torch.float32, device=self.device)
        self.standing_targets_newton = self.standing_targets_canonical[self.canonical_to_newton].unsqueeze(0)

        self.robot_view.set_joint_positions(self.standing_targets_newton)
        self.robot_view.set_joint_velocities(torch.zeros_like(self.standing_targets_newton))

        self._last_q_curr = self.standing_targets_newton.clone()
        self._last_q_vels = torch.zeros_like(self.standing_targets_newton)
        self._last_tau_efforts = torch.zeros_like(self.standing_targets_newton)

    def set_ocean_current_scale(self, scale: float) -> None:
        """Scales the active ocean current vector."""
        self.hydro.set_ocean_current(self.active_ocean_current * float(scale))

    def step_hydrodynamics(self) -> bool:
        """
        Computes and applies Warp GPU hydrodynamic wrenches for all 19 links.
        Returns True if the per-link dynamic force safety clamp engaged.
        """
        positions, orientations = self.robot_links_view.get_world_poses()
        velocities = self.robot_links_view.get_velocities()

        linear_velocity = velocities[:, :3].to(dtype=torch.float32).contiguous()
        angular_velocity = velocities[:, 3:].to(dtype=torch.float32).contiguous()
        positions = positions.to(dtype=torch.float32).contiguous()
        orientations = orientations.to(dtype=torch.float32).contiguous()
        # Isaac Sim (w, x, y, z) -> Warp (x, y, z, w)
        orientation = orientations[:, [1, 2, 3, 0]].contiguous()

        if self._last_lin_vel is None:
            lin_acc = torch.zeros_like(linear_velocity)
            ang_acc = torch.zeros_like(angular_velocity)
        else:
            lin_acc = torch.clamp(
                (linear_velocity - self._last_lin_vel) / self.sim_dt,
                -self.max_phys_accel,
                self.max_phys_accel,
            )
            ang_acc = torch.clamp(
                (angular_velocity - self._last_ang_vel) / self.sim_dt,
                -self.max_phys_accel,
                self.max_phys_accel,
            )

        (
            t_buoyancy_force,
            t_drag_force,
            t_lift_force,
            t_drag_torque,
            t_added_mass_force,
            t_added_mass_torque,
            t_center_of_buoyancy,
            t_center_of_pressure,
        ) = self.hydro.calculate_hydrodynamic_forces(
            positions, orientation, linear_velocity, angular_velocity, lin_acc, ang_acc
        )

        t_torque_buoyancy = torch.cross(t_center_of_buoyancy - positions, t_buoyancy_force, dim=-1)
        t_torque_drag = torch.cross(t_center_of_pressure - positions, t_drag_force, dim=-1)
        t_torque_lift = torch.cross(t_center_of_pressure - positions, t_lift_force, dim=-1)

        dynamic_force = t_drag_force + t_lift_force + t_added_mass_force
        dynamic_torque = t_torque_drag + t_torque_lift + t_drag_torque + t_added_mass_torque

        max_force = self.link_masses * self.max_phys_accel
        force_mag = torch.norm(dynamic_force, dim=-1, keepdim=True)
        scale = torch.clamp(max_force / (force_mag + 1e-6), max=1.0)
        was_clipped = bool((scale < 1.0).any().item())

        net_force = t_buoyancy_force + (dynamic_force * scale)
        net_torque = t_torque_buoyancy + (dynamic_torque * scale)

        self.robot_links_view.apply_forces_and_torques_at_pos(
            forces=net_force.contiguous(),
            torques=net_torque.contiguous(),
            is_global=True,
        )

        self._last_lin_vel = linear_velocity.clone()
        self._last_ang_vel = angular_velocity.clone()
        return was_clipped

    def step_physics(
        self, newton_targets: torch.Tensor, step_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Applies joint position targets, advances Newton by one substep, and returns:
        (q_curr, q_vels, tau_efforts, continuous_contact_forces).
        """
        self.robot_view.set_joint_position_targets(newton_targets)
        should_render = self.render_sim and ((step_idx + 1) % self.render_interval == 0)
        self.world.step(render=should_render)

        q_curr = self.robot_view.get_joint_positions(clone=False)
        q_vels = self.robot_view.get_joint_velocities(clone=False)

        continuous_forces = self.feet_view.get_net_contact_forces(dt=self.sim_dt, clone=False)
        if continuous_forces.dim() == 3:
            continuous_forces = continuous_forces.squeeze(0)

        tau_efforts = torch.clamp(
            self.joint_kps * (newton_targets - q_curr) - self.joint_kds * q_vels,
            -MAX_TORQUE,
            MAX_TORQUE,
        )
        
        self._last_q_curr = q_curr
        self._last_q_vels = q_vels
        self._last_tau_efforts = tau_efforts
        return q_curr, q_vels, tau_efforts, continuous_forces

    def get_canonical_joint_state(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns latest (q, q_dot, tau) reshaped to canonical leg order (6, 3)."""
        n2c = self.newton_to_canonical
        return (
            self._last_q_curr[0, n2c].reshape(6, 3),
            self._last_q_vels[0, n2c].reshape(6, 3),
            self._last_tau_efforts[0, n2c].reshape(6, 3),
        )

    def get_canonical_feet_kinematics(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ground-truth world-frame tibia positions (6, 3) and linear velocities (6, 3) in canonical order."""
        f_pos, _ = self.feet_view.get_world_poses(clone=False)
        f_vel = self.feet_view.get_velocities(clone=False)
        if f_pos.dim() == 3:
            f_pos = f_pos.squeeze(0)
        if f_vel.dim() == 3:
            f_vel = f_vel.squeeze(0)
        idx = self.feet_to_canonical
        return f_pos[idx], f_vel[idx, :3]

    def settle(
        self,
        duration_s: float = 2.0,
        settle_in_still_water: bool = True,
        ramp_ocean_current: bool = False,
        ros_bridge=None,
        decimation: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Settles SILVER2 in its standing pose underwater and returns (settled_pos, settled_rot).
        """
        if settle_in_still_water:
            self.hydro.set_ocean_current((0.0, 0.0, 0.0))

        settling_steps = int(round(duration_s / self.sim_dt))
        print(f"[INFO] Settling robot underwater for {settling_steps} steps...")
        for settle_step in range(settling_steps):
            self.step_hydrodynamics()
            q_s, dq_s, eff_s, _ = self.step_physics(self.standing_targets_newton, settle_step)

            if ros_bridge is not None and settle_step % decimation == 0:
                ros_bridge.publish_joint_states(
                    q_s[0].detach().cpu().tolist(),
                    dq_s[0].detach().cpu().tolist(),
                    eff_s[0].detach().cpu().tolist(),
                )
                ros_bridge.spin_once()

        settled_pos, settled_rot = self.robot_view.get_world_poses(clone=True)
        print(f"[INFO] Settling complete. Base Z: {settled_pos[0, 2]:.4f} m. State buffers established.")

        if settle_in_still_water and not ramp_ocean_current:
            self.hydro.set_ocean_current(self.active_ocean_current)

        return settled_pos, settled_rot

    def set_ocean_current(self, current_xyz: Sequence[float]) -> None:
        """Updates the active world-frame ocean current vector (m/s) in real simulation time."""
        new_vec = (float(current_xyz[0]), float(current_xyz[1]), float(current_xyz[2]))
        if new_vec == self.ocean_current_xyz:
            return
        self.ocean_current_xyz = new_vec
        self.active_ocean_current = torch.tensor(new_vec, dtype=torch.float32, device=self.device)
        self.hydro.set_ocean_current(new_vec)

    def close(self) -> None:
        """Stops the Isaac Sim world cleanly."""
        if self.world is not None:
            self.world.stop()