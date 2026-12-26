# LeRobot Plugins: Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0

Two standalone, pip-installable LeRobot plugins for operating the **Seeed reBot Arm B601 RS** (6× RobStride CAN arm motors, stock Motor 7 removed) fitted with the **PaXini Tactile Gripper v2.0.0** (3× Feetech STS servos + 2× CP-L5325-Omega 6-DOF/239-taxel sensors) using a **Meta Quest 3** WebXR controller.

## Packages

| Directory | Pip / Import Name | LeRobot Registry Type | Purpose |
| --- | --- | --- | --- |
| [lerobot-robot-seeed-b601-paxini-gripper](lerobot-robot-seeed-b601-paxini-gripper/) | `lerobot_robot_seeed_b601_paxini_gripper` | `seeed_b601_rs_paxini_follower` | 9-DOF LeRobot `Robot` plugin (6-DOF RS arm + 3-DOF PaXini tactile gripper, force guard, switchable tactile obs, updated RS gravity compensation, full offline mock mode) |
| [lerobot-teleoperator-b601-paxini-meta-quest-3](lerobot-teleoperator-b601-paxini-meta-quest-3/) | `lerobot_teleoperator_b601_paxini_meta_quest_3` | `b601_paxini_meta_quest_3` | 9-DOF LeRobot `Teleoperator` plugin (Meta Quest 3 WebXR AR, combined B601-RS + PaXini v2 URDF, Pinocchio IK at `gripper_tcp_link`, 10-joint MeshCat 3D preview, precision mode & anti-crosstalk mapping) |

## Installation

Activate your LeRobot Python environment (conda/venv) and install the gripper dependency plus both plugins from the repository root:

```bash
# 1. Install the PaXini Tactile Gripper control package + PaXini SDK (installs pyserial, PyYAML & paxini-sdk)
#    Clone it if you don't already have a local copy:
#    git clone https://github.com/NguyenLe15325/paxini_tactile_gripper.git
pip install -e "/path/to/paxini_tactile_gripper/software[paxini]"

# 2. Install both standalone LeRobot plugins
pip install -e ./lerobot-robot-seeed-b601-paxini-gripper --no-deps
pip install -e ./lerobot-teleoperator-b601-paxini-meta-quest-3 --no-deps

# 3. Install Rerun visualization (--display_data=true) & Intel RealSense D405 SDK
#    (installed directly so pip does not overwrite a local editable LeRobot install;
#     on macOS use pyrealsense2-macosx instead of pyrealsense2)
pip install "rerun-sdk>=0.24.0,<0.34.0" pyrealsense2

# 4. Install LeRobot dataset, recording, replay & training dependencies
#    (needed for lerobot-record, lerobot-dataset-viz, lerobot-replay, lerobot-train, lerobot-rollout)
pip install "av>=15.0.0,<16.0.0" "datasets>=4.8.0,<6.0.0" "pandas>=2.0.0,<3.0.0" "jsonlines>=4.0.0,<5.0.0" "deepdiff>=7.0.1,<9.0.0" "pynput>=1.7.8,<1.9.0" "accelerate>=1.14.0,<2.0.0" "trackio>=0.44.0,<1.0.0"
```

*(Omit `--no-deps` — or use `pip install -e "./lerobot-robot-seeed-b601-paxini-gripper[all]"` — if your environment does not already have `lerobot`, `motorbridge`, `pin`, `meshcat`, `websockets`, `cryptography`, `scipy`, and `numpy` installed.)*

## Quickstart

### 1. Offline Simulation & Closed-Loop Mock Test (No Hardware Needed)

```bash
# Dry-run Pinocchio IK + MeshCat 3D preview + Mock B601-RS/PaXini Robot (45 mm virtual object)
python lerobot-teleoperator-b601-paxini-meta-quest-3/scripts/test_teleop_sim.py --mock figure8 --with-mock-robot
```

### 2. Calibration & Recalibration

- **One-time PaXini gripper hardware check** (Feetech servos use assembly-calibrated single-turn EEPROM limits and do not need LeRobot zero-calibration):

```bash
paxini-gripper inspect-eeprom      # Verify single-turn [0, 4095] servo limits
paxini-gripper bind-sensors        # Tap LEFT pad to bind Left/Right channels
paxini-gripper calibrate-sensors   # Hardware zero calibration (keep pads untouched!)
```

- **6-DOF B601-RS arm calibration:** Keep the same `--robot.id` across runs to automatically reuse `~/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_paxini_follower/<robot.id>.json`. To calibrate or recalibrate intentionally (press `c` when prompted, or delete the saved `.json` file):

```bash
lerobot-calibrate --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan
```

### 3. Physical Robot Teleoperation (`lerobot-teleoperate`)

Default setup with **Intel RealSense D405** as wrist camera (`pip install pyrealsense2`; replace `'RealSense D405'` with your serial from `lerobot-find-cameras realsense` if multiple RealSense cameras are connected):

```bash
lerobot-teleoperate --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=true --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --teleop.type=b601_paxini_meta_quest_3 --teleop.id=quest3_leader --teleop.enable_visualizer=false --fps=30 --display_data=true
```

*(Single-line commands work identically in Windows PowerShell, CMD, Linux bash, and macOS zsh. Omit `--robot.cameras=...` and `--display_data=true` to run without a camera.)*

### 4. Downstream Imitation Learning (Record, Visualize, Replay, Train, Rollout)

See **[IMITATION_LEARNING.md](IMITATION_LEARNING.md)** for the full end-to-end guide covering camera setup, tactile observation options, `lerobot-record`, `lerobot-dataset-viz`, `lerobot-replay`, `lerobot-train` (local & HF Jobs), and `lerobot-rollout` (`base`, `episodic`, `sentry`, `dagger`).

### 5. Run Full Test Suites

```bash
pytest lerobot-robot-seeed-b601-paxini-gripper/tests lerobot-teleoperator-b601-paxini-meta-quest-3/tests -v
```
