# LeRobot Teleoperator: Meta Quest 3 WebXR for Seeed reBot B601 RS + PaXini Tactile Gripper v2.0.0

Standalone LeRobot `Teleoperator` plugin (`b601_paxini_meta_quest_3`) for **9-DOF** teleoperation of the **Seeed reBot Arm B601 RS** equipped with the **PaXini Tactile Gripper v2.0.0** over **WebXR Passthrough AR**, with **Pinocchio** inverse kinematics targeting the true tactile pinch center (`gripper_tcp_link`) and live **MeshCat** 10-joint 3D visual preview.

## Features

- **Drop-in LeRobot plugin (`b601_paxini_meta_quest_3`)**: Subclasses `lerobot.teleoperators.Teleoperator` and registers via `@TeleoperatorConfig.register_subclass("b601_paxini_meta_quest_3")`, coexisting cleanly alongside stock `meta_quest_3`.
- **9-DOF Action Space matching `seeed_b601_rs_paxini_follower`**:
  - 6 arm joints (follower degrees): `shoulder_pan.pos` .. `wrist_roll.pos`
  - 3 PaXini gripper joints: `gripper.pos` (`0.0–102.0 mm`), `left_finger.pos` (`-158.0..+158.0 deg`), `right_finger.pos` (`-158.0..+158.0 deg`)
- **Combined B601-RS + PaXini v2.0.0 URDF & MeshCat 3D Preview**: Pivots 6-DOF rotations accurately around `gripper_tcp_link` (`152.95 mm` from the `2-M7-STATOR` flange) and animates arm + opposing jaw sliders + `±160°` rotating tactile fingers in real time.
- **Zero-Jump Startup Sync**: Starts at exact hardware neutral (`arm = [0..0]°`, `gripper = 102.0 mm` open, `fingers = 0.0°`) matching `SeeedB601RSPaxiniFollower.connect()`.
- **Industrial Teleop Ergonomics**:
  - Default `joystick_precision` profile: Thumbstick Y = finger pitch (Up/Forward = pitch down, Down/Back = pitch up, `±158°`), Thumbstick X = handed jaw width (Right hand: Right = open / Left = grip; Left hand: Left = open / Right = grip) with dominant-axis anti-crosstalk, Index Trigger hold = precision snail mode (`0.35×` arm with discontinuity-free re-anchoring, `0.2×` jaws & fingers, active with or without arm clutch), Click Thumbstick = smooth finger-only home (`0°`), A/X = arm-only home.
  - Optional `trigger_jaws` profile: Index Trigger = analog jaw width, Thumbstick Y = sync finger pitch, Thumbstick X = differential finger roll.
  - `send_feedback()` anti-windup clamp + live WebXR tactile force HUD + controller haptic pulse on tactile contact / force guard.

## Controls (Meta Quest 3 Single Controller — Default `joystick_precision`)

| Control | Function |
| --- | --- |
| **Grip (Squeeze)** | **Deadman clutch** — hold to track 6-DOF arm motion; release to freeze & reposition hand |
| **Thumbstick Up / Down (Y)** | **Continuous finger pitch** (`±158°`, synchronized `L == R`) — Up/Forward pitches fingertips DOWN (`+deg`), Down/Back pitches fingertips UP (`-deg`); release holds |
| **Thumbstick Left / Right (X)** | **Continuous jaw open / grip** (`0–102 mm`, handedness-aware) — **Right hand**: Right = Open, Left = Grip; **Left hand**: Left = Open, Right = Grip; release holds |
| **Index Trigger (Hold)** | **Precision ("Snail") Mode** — smoothly scales arm speed to `0.35×` (`precision_scale`) and jaw/finger speed & step caps to `0.2×` (`gripper_precision_scale`) for delicate tactile work (works with or without Grip clutch held) |
| **Click Thumbstick** | **Smooth Finger-Only Home** — smoothly centers L/R rotating fingers to `0°` (keeps arm pose & jaw width untouched) |
| **A (Right) / X (Left)** | **Smooth Arm-Only Home** — returns 6-DOF arm → `0°` (keeps jaw width & rotating finger angles untouched) |
| **B (Right) / Y (Left)** | Single tap: toggle orientation lock (position-only arm) · **Double-tap**: align / lock forward (`+X`) to controller pointer |

## Installation

```bash
# Activate your LeRobot environment, then install this plugin:
pip install -e ./lerobot-teleoperator-b601-paxini-meta-quest-3 --no-deps
```

*(Omit `--no-deps` if your environment does not already have `lerobot`, `pin`, `meshcat`, `websockets`, `cryptography`, `scipy`, and `numpy` installed.)*

## Standalone Simulation & End-to-End Mock Testing (No Hardware Required)

```bash
# 1. Dry-run trajectory (Pinocchio IK + MeshCat 3D preview of B601-RS + PaXini v2)
python scripts/test_teleop_sim.py --mock figure8

# 2. Full end-to-end closed-loop mock test (Teleop <-> Mock Robot with 45 mm virtual tactile object & force guard)
python scripts/test_teleop_sim.py --mock figure8 --with-mock-robot

# 3. Live Meta Quest 3 over Wi-Fi (HTTPS + Passthrough AR)
python scripts/test_teleop_sim.py --hand right

# 4. Live Meta Quest 3 over USB-C (adb reverse, no SSL warning)
adb reverse tcp:8443 tcp:8443
python scripts/test_teleop_sim.py --no-ssl --hand right
```

## Usage with LeRobot & Physical B601-RS + PaXini v2

```bash
lerobot-teleoperate \
  --teleop.type=b601_paxini_meta_quest_3 \
  --teleop.id=quest3_leader \
  --robot.type=seeed_b601_rs_paxini_follower \
  --robot.id=b601_rs_paxini \
  --robot.port=can0 \
  --robot.can_adapter=socketcan \
  --robot.max_relative_target=5.0 \
  --robot.gravity_compensation=true
```

Optional flags: add `--teleop.wait_for_client=false` (skip waiting for Quest 3 before starting the loop), `--teleop.handedness=left`, `--teleop.control_profile=trigger_jaws`, `--teleop.use_ssl=false` (with USB-C `adb reverse`), or `--teleop.enable_visualizer=false` (headless). Active URLs are also saved to `~/.cache/lerobot_teleoperator_b601_paxini_meta_quest_3/urls.txt`.

### Calibration & Recalibration

- **Keep the same `--robot.id`:** On the first run for a given `--robot.id`, the B601-RS follower calibrates the 6 arm joints' zero offsets (sit-down zero pose) and saves them to `~/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_paxini_follower/<robot.id>.json`. Subsequent runs with the **same `--robot.id`** reuse that saved calibration automatically (skipping the calibration prompt; changing `--robot.id` triggers calibration again).
- **PaXini Gripper (no LeRobot zero-calibration needed):** The 3 Feetech STS servos use assembly-calibrated single-turn EEPROM limits (`[0, 4095]`) verified automatically on `connect()`, then auto-open to `102 mm`, center fingers to `0°`, and software-tare the tactile pads in free air. For first-time gripper hardware setup or if sensor ports change, run:

```bash
paxini-gripper inspect-eeprom      # Read-only single-turn EEPROM safety check
paxini-gripper bind-sensors        # Tap LEFT pad to bind Left/Right PaXini channels
paxini-gripper calibrate-sensors   # Hardware zero calibration (keep pads untouched!)
```

- **To recalibrate the 6-DOF arm intentionally** (press `c` when prompted, or delete the saved `.json` file):

```bash
lerobot-calibrate \
  --robot.type=seeed_b601_rs_paxini_follower \
  --robot.id=b601_rs_paxini \
  --robot.port=can0 \
  --robot.can_adapter=socketcan
```

## Running Tests

```bash
pytest tests/ -v
```
