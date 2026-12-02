<div align="center">

<img src="media/WizardCrabLogo.png" alt="SILVER2 Mascot" width="150"/>

# SILVER2 - Isaac Sim Environment

**GPU-accelerated hydrodynamics, closed-loop locomotion, and evolutionary gait optimization for the SILVER2 underwater hexapod in NVIDIA Isaac Sim (Newton).**

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac_Sim_6.1_(Newton)-green.svg)](https://developer.nvidia.com/isaac-sim)
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E.svg)](https://docs.ros.org/en/jazzy/)

</div>

---

## 🌊 Overview

This repository contains the USD robot models, GPU hydrodynamics kernels, locomotion controllers, and ROS 2 Jazzy bridges for the **SILVER2** benthic hexapod in **NVIDIA Isaac Sim 6.1** running on the **Newton** physics engine.

Unlike standard rigid-body simulations, SILVER2 uses a **vectorized NVIDIA Warp hydrodynamics engine** captured in a CUDA Graph. It evaluates Fossen's 6-DOF hydrodynamic forces and torques per link—including continuous sub-voxel buoyancy, hybrid quadratic/linear drag, lift, anisotropic added mass with Coriolis–centripetal (Munk) moments, and configurable **ocean currents**—enabling realistic underwater walking, lateral crabbing, parallel evolutionary gait optimization, and sim-to-real validation.

<div align="center">
  <img src="media/SILVER2_Newton_Hero.png" width="600" alt="Newton Ocean Current Drift Test"/>

  *SILVER2 initialized in the Newton underwater simulation environment (`src/scenes/newton/silver2_scaffolding.usd`).*
</div>

---

## 🚀 Key Features

### 1. Vectorized Warp Hydrodynamics Engine (Fossen 6-DOF)
Implemented in `src/scripts/hydrodynamics/warp_hydrodynamics.py` and `warp_hydrodynamics_wrapper.py` with zero-copy PyTorch tensor views and CUDA Graph replay:
* **Continuous Sub-Voxel Buoyancy:** 27-point voxel sampling per link (`calculate_submersion_and_cob`) computes smooth submersion ratios and Center of Buoyancy (CoB) without surface-sticking artifacts.
* **Hybrid Drag & Upstream CoP:** Combines quadratic pressure drag ($\frac{1}{2}\rho C_d A \Vert{}\mathbf{v}_r\Vert{}\mathbf{v}_r$) projected onto upstream-facing surfaces with linear viscous damping ($-d_{\text{lin}}\mathbf{v}_r$).
* **Dynamic Lift:** Computes angle-of-attack lift perpendicular to the relative fluid velocity.
* **Added Mass & Coriolis–Centripetal ($-\mathbf{M}_A\dot{\nu}_r - \mathbf{C}_A(\nu_r)\nu_r$):** Body-frame anisotropic added mass including off-diagonal Coriolis coupling and destabilizing **Munk moments** in oblique flows.
* **Ocean Currents & Batched RL Randomization:** Evaluates fluid forces using relative velocity $\mathbf{v}_r = \mathbf{v} - \mathbf{v}_c$. Supports constant global currents, per-environment domain randomization (`randomize_ocean_current`), and partial `env_ids` resets without breaking CUDA Graph memory addresses.

### 2. Dual Locomotion Controllers & Evolutionary Optimization
* **Warp CPG Controller (`src/scripts/central_pattern_generator/newton/`):** GPU-accelerated Central Pattern Generator (`WarpHexapodCPGController`) with contact-force touchdown/release feedback for adaptive tripod locomotion.
* **Omnidirectional Gait Controller (`src/scripts/omnidirectional_gait/`):** Analytical model-based Cartesian foot trajectory generator (`OmnidirectionalGaitController`) with closed-form leg inverse kinematics.
* **Parallel Evolutionary Optimization (`src/scripts/central_pattern_generator/evolutionary_algorithm/`):** Batched genetic algorithm pipelines (`evo_train_cpg_parallel.py`, `evo_train_cpg_parallel_hydro.py`) optimizing gait parameters across multi-robot grids in Newton.
* **NumPy Reference Controller (`src/scripts/central_pattern_generator/numpy/`):** Pure CPU NumPy implementation (`numpy_cpg_controller.py`) for inspecting oscillator math, plotting joint trajectories, and rapid prototyping.

### 3. Unified REP-103 Twist Interface & Native ROS 2 Bridge
* **Canonical Command Mapping (`src/scripts/silver2_constants/twist_interface.py`):** Standardizes planar velocity commands in ROS 2 REP-103 FLU coordinates (`vx` forward, `vy` left, `wz` counter-clockwise yaw) and maps them consistently to both CPG and ODG.
* **Modular Standalone Runner (`src/scripts/hydrodynamics/`):** `run_silver2_sim.py` switches between CPG and ODG via `CONTROLLER_TYPE`, integrates `Silver2ROS2Bridge` (`/joint_states` publisher + `/cmd_vel` subscriber) in both GUI and headless modes, and logs standardized gait metrics (`BenchmarkTelemetry`).

---

## 📂 Repository Structure

```text
silver2_isaacsim/
├── media/                                    # Logos, validation GIFs, and demo recordings
├── requirements.txt                          # Frozen Python environment dependencies
└── src/
    ├── assets/
    │   ├── models/                           # SILVER2 link meshes (.usd / .obj) & seabed geometry
    │   └── textures/                         # PBR textures and HDRI environment maps
    ├── scenes/
    │   ├── newton/                           # Active Newton physics USD stages
    │   │   ├── silver2_scaffolding.usd       # Main single-robot underwater locomotion stage
    │   │   ├── silver2_training_grid*.usd    # Multi-robot parallel grids for GA optimization
    │   │   └── hydro_cube.usd                # Single-body buoyancy & ocean-current test stage
    │   └── *.usd                             # Legacy PhysX & OBSEA observatory scenes
    └── scripts/
        ├── hydrodynamics/                    # Warp hydrodynamics, modular sim runner & ROS 2 bridge
        │   ├── warp_hydrodynamics.py         # Static Warp @wp.func & @wp.kernel solvers
        │   ├── warp_hydrodynamics_wrapper.py # CUDA Graph wrapper & RL current randomization API
        │   ├── silver_hydro_config.json      # Fluid globals & per-link hydrodynamic parameters
        │   ├── sim_env.py                    # Isaac Sim / Newton stage & hydrodynamics environment
        │   ├── controller_adapters.py        # Unified CPGAdapter & ODGAdapter factory
        │   ├── telemetry.py                  # Tilt, yaw error, CoT & benchmark summary metrics
        │   ├── ros2_sim_bridge.py            # Non-blocking rclpy /joint_states & /cmd_vel node
        │   ├── run_silver2_sim.py            # Main standalone entry point (CONTROLLER_TYPE switch)
        │   ├── xbox_silver2.yaml             # Holonomic teleop_twist_joy config for Xbox controller
        │   └── tests/                        # Headless GPU pytest suite & Newton cube drop test
        ├── central_pattern_generator/
        │   ├── newton/                       # GPU Warp CPG controller & standalone bridge
        │   ├── evolutionary_algorithm/       # Parallel GA gait optimization (dry & hydrodynamic)
        │   ├── numpy/                        # Pure NumPy CPG controller & CPU bridge
        │   ├── test/                         # Oscillator math, servo lag & touchdown sync tests
        │   └── runs/                         # Saved evolutionary optimization runs
        ├── omnidirectional_gait/             # Analytical omnidirectional gait & closed-form IK
        ├── silver2_constants/                # Robot dimensions, PD gains & REP-103 TwistMapper
        └── legacy_code/                      # Archived PhysX / GUI behavior scripts
```

## 🎥 Gallery

### Warp Hydrodynamics & Ocean Current Drift (Newton)
Validation of the vectorized Fossen 6-DOF hydrodynamics solver (`test_cube_drop.py`) in Newton, demonstrating sub-voxel buoyancy settling, quadratic/linear drag, added mass, and downstream entrainment under a horizontal current.

<div align="center">
  <img src="media/Newton_Current_Drift.gif" width="600" alt="Newton Ocean Current Drift Test"/>
</div>

### Unified Twist Control: CPG vs. ODG Lateral Crabbing
`run_silver2_sim.py` driving SILVER2 through identical REP-103 `/cmd_vel` planar commands (`vx, vy, wz`) by switching `CONTROLLER_TYPE` between the GPU **Warp CPG** controller and the analytical **Omnidirectional Gait (ODG)** controller.

<div align="center">
  <img src="media/CPG_vs_ODG_Crabbing.gif" width="600" alt="CPG vs ODG Lateral Crabbing"/>
</div>

### Parallel Evolutionary Gait Optimization
Batched multi-robot evaluation in Newton (`evo_train_cpg_parallel_hydro.py`) optimizing CPG locomotion parameters under hydrodynamic loads.

<div align="center">
  <img src="media/Parallel_Training_Grid.png" width="600" alt="Parallel CPG Optimization Grid"/>
</div>

---

## 🛠️ Installation & Usage

### 1. Prerequisites
* **OS:** Ubuntu 24.04 LTS
* **Hardware:** NVIDIA GeForce RTX™ 5090 GPU with updated CUDA drivers
* **Simulation:** NVIDIA Isaac Sim 6.1 (Python 3.12 standalone installation)
* **Middleware:** ROS 2 Jazzy (sourced on host for `/cmd_vel` and `/joint_states`)

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/Joagai23/silver2_isaacsim.git
cd silver2_isaacsim

source /opt/ros/jazzy/setup.bash
python3.12 -m venv --system-site-packages env_isaacsim
source env_isaacsim/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Unified Hydrodynamics Simulation (CPG or ODG)
Configure the active controller and ocean current at the top of `src/scripts/hydrodynamics/run_silver2_sim.py`:
```python
RENDER_SIMULATION = True
CONTROLLER_TYPE = "cpg"                   # Switch between "cpg" and "odg"
OCEAN_CURRENT_OVERRIDE = (0.0, 0.0, 0.0)  # World-frame (vx, vy, vz) in m/s, or None for JSON
```

Source ROS 2 Jazzy and launch the standalone simulation:
```bash
source /opt/ros/jazzy/setup.bash
source env_isaacsim/bin/activate

python src/scripts/hydrodynamics/run_silver2_sim.py
```
SILVER2 will settle underwater in its standing pose for 2 seconds and then begin publishing `/joint_states` (105 Hz) while listening for `geometry_msgs/msg/Twist` commands on `/cmd_vel`.

### 4. ROS 2 Teleoperation & Telemetry
In a second terminal (with `source /opt/ros/jazzy/setup.bash`):

* **Inspect live joint states:**
  ```bash
  ros2 topic hz /joint_states
  ros2 topic echo /joint_states --once
  ```

* **Send planar REP-103 `Twist` commands (`+X` forward, `+Y` left, `+Z` CCW yaw):**
  ```bash
  # Crab left at 0.20 m/s
  ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.20}, angular: {z: 0.0}}"

  # Rotate counter-clockwise in place at 0.40 rad/s
  ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.0}, angular: {z: 0.40}}"

  # Stop and hold standing pose
  ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.0}, angular: {z: 0.0}}"
  ```

* **Holonomic Xbox Controller Teleop:**
  Install `ros-jazzy-joy` and `ros-jazzy-teleop-twist-joy`, set `ROS2_CMD_TIMEOUT_S = 0.5` in `run_silver2_sim.py` as a safety watchdog, and launch:
  ```bash
  ros2 launch teleop_twist_joy teleop-launch.py \
    config_filepath:=$(pwd)/src/scripts/hydrodynamics/xbox_silver2.yaml
  ```
  *(Hold **LB** to enable motion, **RB** for turbo speed, Left Stick for forward/lateral crabbing, and Right Stick horizontal for yaw.)*

### 5. Running Standalone Controllers & Parallel GA Optimization
* **Standalone CPG / ODG / NumPy bridges:**
  ```bash
  python src/scripts/central_pattern_generator/newton/isaac_cpg_bridge.py
  python src/scripts/omnidirectional_gait/isaac_omni_bridge.py
  python src/scripts/central_pattern_generator/numpy/isaac_numpy_bridge.py
  ```
* **Parallel Evolutionary Gait Optimization (with Hydrodynamics):**
  ```bash
  python src/scripts/central_pattern_generator/evolutionary_algorithm/evo_train_cpg_parallel_hydro.py
  ```

---

## 🧪 Verification & Tests

Run the headless CUDA GPU hydrodynamics test suite (verifies Galilean invariance, Munk moments, upstream Center of Pressure, and batched per-environment RL current randomization without launching Isaac Sim):
```bash
python -m pytest -v src/scripts/hydrodynamics/tests/test_warp_hydrodynamics_currents.py
```

Run the Newton single-body buoyancy and ocean-current drop test:
```bash
python src/scripts/hydrodynamics/tests/test_cube_drop.py
```

Run the CPG oscillator math and servo unit tests:
```bash
python -m pytest -v src/scripts/central_pattern_generator/test/
```

---

## ⚙️ Configuration (`silver_hydro_config.json`)

Hydrodynamic properties are loaded from `src/scripts/hydrodynamics/silver_hydro_config.json` via `WarpHydrodynamicsWrapper.from_json(...)`.

### Global Fluid Parameters (`"globals"`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `waterDensity` | `1025.0` | Seawater density $\rho$ in $\text{kg/m}^3$. |
| `gravity` | `9.81` | Gravitational acceleration $g$ in $\text{m/s}^2$. |
| `oceanCurrent` | `[0.0, 0.0, 0.0]` | Default world-frame ocean current velocity $(v_{cx}, v_{cy}, v_{cz})$ in $\text{m/s}$. |

### Per-Link Parameters (`"parts"`)

Each link prim path is matched by substring against the keys in `"parts"` (`body`, `coxa`, `femur`, `tibia`):

| Parameter | `body` | `coxa` | `femur` | `tibia` | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `xDimension` | `0.26` | `0.06` | `0.06` | `0.06` | Bounding box X dimension ($\text{m}$). |
| `yDimension` | `0.26` | `0.06` | `0.09` | `0.09` | Bounding box Y dimension ($\text{m}$). |
| `zDimension` | `0.27` | `0.09` | `0.06` | `0.06` | Bounding box Z dimension ($\text{m}$). |
| `linearDragCoefficient` | `1.26` | `1.28` | `1.12` | `1.12` | Quadratic translational drag coefficient ($C_d$). |
| `angularDragCoefficient` | `0.10` | `0.05` | `0.05` | `0.05` | Quadratic rotational drag coefficient. |
| `linearDamping` | `3.0` | `0.15` | `0.15` | `0.15` | Linear translational damping ($\text{N}\cdot\text{s/m}$). |
| `angularDamping` | `0.25` | `0.015` | `0.015` | `0.015` | Linear rotational damping ($\text{N}\cdot\text{m}\cdot\text{s/rad}$). |
| `linearAddedMassCoefficient` | `0.25` | `0.20` | `0.20` | `0.20` | Translational added mass scaling factor. |
| `angularAddedMassCoefficient` | `0.10` | `0.10` | `0.10` | `0.10` | Rotational added mass scaling factor. |
| `liftCoefficient` | `0.10` | `0.05` | `0.05` | `0.05` | Angle-of-attack lift coefficient multiplier. |

---

## 🦀 The SILVER2 Project

SILVER2 is a bio-inspired underwater legged robot designed for low-impact seabed exploration. This Isaac Sim / Newton repository is part of a multi-simulator validation suite:
* **Stonefish Repo:** [Joagai23/silver2_stonefish](https://github.com/Joagai23/silver2_stonefish)
* **Gazebo Repo:** [Joagai23/silver2_gz](https://github.com/Joagai23/silver2_gz)

### Acknowledgements
This project is carried out within the framework of the activities of the Spanish Government through the “Severo Ochoa Centre of Excellence” granted to ICM-CSIC (`CEX2024-001494-S`) and the Research Unit Tecnoterra (ICM-CSIC/UPC).

This work is supported by the Horizon Europe [**MERLIN Project**](https://merlin-project.org/) (grant number `GAP-01189796`), the [**Blue Project**](https://www.blue-project.eu/) (grant number `101061354`), and the ‘‘la Caixa’’ Foundation [grant ID `100010434`, fellowship code `161835`].

<div align="center">

<img src="media/WizardCrabLogo.png" width="80"/>

<sub><i>"Magic happens at the bottom of the sea."</i></sub>

</div>