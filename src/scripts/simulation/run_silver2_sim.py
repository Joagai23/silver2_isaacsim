"""
Unified SILVER2 hydrodynamics simulation runner (CPG & ODG).
"""

import sys
from pathlib import Path
import time

# Simulation & Controller Configuration
RENDER_SIMULATION = True
CONTROLLER_TYPE = "cpg"  # Switch between "cpg" and "odg"

DEVICE = "cuda:0"
SIM_HZ = 420.0
SIM_DT = 1.0 / SIM_HZ
RENDER_FPS = 60.0
RENDER_INTERVAL = int(round((1.0 / RENDER_FPS) / SIM_DT))

DECIMATION_RATIO = 4
CTRL_DT = SIM_DT * DECIMATION_RATIO
TARGET_SPEED = 0.200
STRIDE_FWD_CMD = 0.010
STRIDE_LAT_CMD = 0.010

# Ocean Current Configuration (None -> load globals.oceanCurrent from JSON)
OCEAN_CURRENT_OVERRIDE = (0.0, 0.0, 0.0)
SETTLE_IN_STILL_WATER = True
RAMP_OCEAN_CURRENT = False
SETTLE_DURATION_S = 2.0

# ROS 2 Bridge Configuration
ENABLE_ROS2_BRIDGE = True
ROS2_CMD_TIMEOUT_S = None  # Set e.g. 0.5 for live teleop watchdog; None holds last --once cmd
RECORD_SIM_BAG = True
BAG_STORAGE_ID = "mcap"

TEST_DURATION_S = 65.0
NUM_SIM_STEPS = int(round(TEST_DURATION_S / SIM_DT))
MAX_PHYS_ACCEL = 20.0
RAMP_STEPS = 210

# Load Isaac Sim & Extensions 
import isaacsim
from isaacsim.simulation_app import SimulationApp

simulation_app = SimulationApp({"headless": not RENDER_SIMULATION, "physics_engine": "Newton"})

from isaacsim.core.utils.extensions import enable_extension
for _ext in (
    "omni.usd.schema.newton",
    "isaacsim.physics.newton",
    "isaacsim.physics.newton.tensors",
    "isaacsim.ros2.bridge",
    "isaacsim.sensors.experimental.physics"
):
    enable_extension(_ext)
simulation_app.update()

# Path Setup & Refactored Module Imports
import torch
import warp as wp
import numpy as np

wp.init()
torch.set_default_device(DEVICE)

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = next((p for p in SCRIPT_PATH.parents if (p / "src").is_dir()), SCRIPT_PATH.parents[2])
for _p in (str(PROJECT_ROOT), str(SCRIPT_PATH.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaacsim.sensors.experimental.physics import IMU, IMUSensor
from controller_adapters import build_controller
from src.scripts.ros2.ros2_sim_bridge import Silver2ROS2Bridge
from sim_env import Silver2SimEnv
from src.scripts.silver2_constants.isaac_constants import SILVER2_TOTAL_MASS
from src.scripts.silver2_constants.twist_interface import TwistCommand, TwistMapper
from telemetry import BenchmarkTelemetry

USD_PATH = PROJECT_ROOT / "src/scenes/newton/silver2_scaffolding.usd"
JSON_CONFIG_PATH = PROJECT_ROOT / "src/scripts/hydrodynamics/silver_hydro_config.json"
SIM_BAG_OUTPUT_DIR = PROJECT_ROOT / "bags" / "sim"
ROBOT_WEIGHT = SILVER2_TOTAL_MASS * 9.81
DEFAULT_TWIST_CMD = TwistCommand(vx=0.000, vy=0.000, wz=0.000)

def main() -> None:
    env = None
    ros_bridge = None
    try:
        env = Silver2SimEnv(
            usd_path=USD_PATH,
            hydro_json_path=JSON_CONFIG_PATH,
            sim_dt=SIM_DT,
            render_interval=RENDER_INTERVAL,
            render_sim=RENDER_SIMULATION,
            ocean_current=OCEAN_CURRENT_OVERRIDE,
            max_phys_accel=MAX_PHYS_ACCEL,
            device=DEVICE,
        )

        imu_sensor = IMUSensor(
            IMU(
                "/World/SILVER2/Body/Imu",
                translations=np.array([[0.0, 0.0, 0.0]]),
                orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
                linear_acceleration_filter_size=5,
                angular_velocity_filter_size=5,
                orientation_filter_size=1,
            )
        )

        twist_mapper = TwistMapper(
            cpg_ref_speed=TARGET_SPEED,
            cpg_max_stride_fwd=STRIDE_FWD_CMD,
            cpg_max_stride_lat=STRIDE_LAT_CMD,
            cpg_yaw_gain=0.05,
        )

        controller = build_controller(
            controller_type=CONTROLLER_TYPE,
            ctrl_dt=CTRL_DT,
            canonical_to_newton=env.canonical_to_newton,
            standing_targets_canonical=env.standing_targets_canonical,
            standing_targets_newton=env.standing_targets_newton,
            twist_mapper=twist_mapper,
            device=DEVICE,
        )

        if ENABLE_ROS2_BRIDGE:
            ros_bridge = Silver2ROS2Bridge(
              joint_names=env.dof_names,
              node_name=f"silver2_{CONTROLLER_TYPE.lower()}_sim_bridge",
              default_cmd=DEFAULT_TWIST_CMD,
              cmd_timeout_s=ROS2_CMD_TIMEOUT_S,
              record_bag_dir=SIM_BAG_OUTPUT_DIR if RECORD_SIM_BAG else None,
              bag_name=f"silver2_{CONTROLLER_TYPE.lower()}_{time.strftime('%Y%m%d_%H%M%S')}",
              bag_storage_id=BAG_STORAGE_ID,
              default_ocean_current=env.ocean_current_xyz,
          )

        settled_pos, settled_rot = env.settle(
            duration_s=SETTLE_DURATION_S,
            settle_in_still_water=SETTLE_IN_STILL_WATER,
            ramp_ocean_current=RAMP_OCEAN_CURRENT,
            ros_bridge=ros_bridge,
            decimation=DECIMATION_RATIO,
        )
        telemetry = BenchmarkTelemetry(
            settled_pos=settled_pos,
            settled_rot=settled_rot,
            robot_weight=ROBOT_WEIGHT,
            sim_dt=SIM_DT,
            ramp_steps=RAMP_STEPS,
        )

        active_cmd = DEFAULT_TWIST_CMD
        newton_targets = env.standing_targets_newton.clone()
        accumulated_forces = torch.zeros((6, 3), device=DEVICE)
        filtered_forces = torch.zeros((6, 3), device=DEVICE)

        if ros_bridge is not None:
            if not ros_bridge.has_received_cmd:
                ros_bridge.record_twist_command(DEFAULT_TWIST_CMD)

            if not ros_bridge.has_received_ocean_current:
                ros_bridge.record_ocean_current(env.ocean_current_xyz)

            settle_imu = imu_sensor.get_data()
            yaw_bias = ros_bridge.tare_yaw_from_quaternion(settle_imu["orientation"])
            print(f"[INFO] Tared IMU yaw offset: {yaw_bias:+.4f} rad", flush=True)

        print(f"[INFO] Running {NUM_SIM_STEPS} active steps ({controller.summary_header()})...")
        for step in range(NUM_SIM_STEPS):
            # Decimated Control Step
            if step % DECIMATION_RATIO == 0:
                ramp = min(1.0, (step + 1) / float(RAMP_STEPS))

                if ros_bridge is not None:
                    ros_bridge.publish_clock(step * SIM_DT)
                    active_cmd = ros_bridge.get_twist_command()
                    imu_frame = imu_sensor.get_data()
                    ros_bridge.publish_imu(
                        orientation_wxyz=imu_frame["orientation"],
                        angular_velocity=imu_frame["angular_velocity"],
                        linear_acceleration=imu_frame["linear_acceleration"],
                    )
                    env.set_ocean_current(ros_bridge.get_ocean_current())

                if SETTLE_IN_STILL_WATER and RAMP_OCEAN_CURRENT:
                    env.set_ocean_current_scale(ramp)

                if step > 0:
                    mean_forces = accumulated_forces / float(DECIMATION_RATIO)
                    accumulated_forces.zero_()
                    filtered_forces = 0.8 * filtered_forces + 0.2 * mean_forces[env.feet_to_canonical]

                newton_targets = controller.step(active_cmd, ramp, filtered_forces, step)
                curr_pos, curr_rot = env.robot_view.get_world_poses(clone=False)
                telemetry.record_pose(curr_pos, curr_rot)

            # Hydrodynamics & Physics Substep
            was_clipped = env.step_hydrodynamics()
            q_curr, q_vels, tau_efforts, continuous_forces = env.step_physics(newton_targets, step)
            accumulated_forces += continuous_forces

            # Telemetry & ROS 2 State Publishing
            telemetry.record_substep(
                step=step,
                tau_efforts=tau_efforts,
                q_vels=q_vels,
                filtered_forces=filtered_forces,
                canonical_contact_forces=continuous_forces[env.feet_to_canonical],
                was_clipped=was_clipped,
            )
            if ros_bridge is not None and step % DECIMATION_RATIO == 0:
                ros_bridge.publish_joint_states(
                    q_curr[0].detach().cpu().tolist(),
                    q_vels[0].detach().cpu().tolist(),
                    tau_efforts[0].detach().cpu().tolist(),
                )

        curr_pos, _ = env.robot_view.get_world_poses()
        telemetry.print_summary(
            final_pos=curr_pos[0],
            duration_s=TEST_DURATION_S,
            total_steps=NUM_SIM_STEPS,
            active_cmd=active_cmd,
            controller_label=controller.summary_header(),
            ocean_current_xyz=env.ocean_current_xyz,
            max_phys_accel=MAX_PHYS_ACCEL,
        )
    finally:
        if ros_bridge is not None:
            ros_bridge.close()
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()