# LeRobot Robot Plugin: Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0

Standalone LeRobot `Robot` plugin (`seeed_b601_rs_paxini_follower`) integrating the **Seeed reBot Arm B601 RS** (6× RobStride CAN arm motors — stock Motor 7 removed) with the **PaXini Tactile Gripper v2.0.0** (3× Feetech STS servos on FE-URT-1 + 2× CP-L5325-Omega 6-DOF/239-taxel tactile sensors).

## Features

- **Automatic LeRobot Discovery**: Package name `lerobot_robot_seeed_b601_paxini_gripper` registers `@RobotConfig.register_subclass("seeed_b601_rs_paxini_follower")` for `lerobot-teleoperate`, `lerobot-record`, and `lerobot-calibrate`.
- **9-DOF Unified Action Space**:
  - 6 arm joints (deg): `shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_yaw.pos`, `wrist_roll.pos`
  - 3 tactile gripper joints: `gripper.pos` (jaw opening `0.0–102.0 mm`), `left_finger.pos` (`-158.0..+158.0 deg`), `right_finger.pos` (`-158.0..+158.0 deg`)
- **Switchable LeRobot-Native Observation Space**:
  - Always on: 9-DOF proprioception (`.pos`) + configured cameras
  - `include_tactile_wrench=True` *(default)*: 18 floats — per-pad 6-DOF wrenches (`tactile_{left,right}_{fx,fy,fz,tx,ty,tz}` in pad or base frame) + combined 6-DOF TCP wrench (`tactile_tcp_{fx..tz}` in `gripper_base_link`)
  - `include_tactile_cop=False`: +7 floats — per-pad 3D Center of Pressure + `tactile_healthy`
  - `include_tactile_images=False`: 2× `(128, 64, 3)` `uint8` tactile images (`tactile_left_img`, `tactile_right_img`) rendered in `< 0.5 ms` from the 239 curved taxels (compatible with `lerobot-record` `libsvtav1`, Rerun `--display_data=true`, and vision policies)
  - `include_arm_vel_torque=False`: optional arm `.vel` and `.torque`
  - Lossless `(239, 3)` distributed taxels always accessible via `robot.last_gripper_state`
- **Industrial Hardware Safety**:
  - Single-turn `[0, 4095]` Feetech EEPROM safety verification before enabling gripper torque
  - Safe auto-homing on `connect()` (`open 102 mm → center fingers 0° → tare tactile in free air`) so Tick 1 matches the teleoperator with zero jump and zero pad self-contact
  - 3-layer tactile force-guarded closing (`max_grasp_force_n` clamped `<= max_safe_force_n` hardware ceiling, tactile disconnect fail-safe `hold`/`disable`, emergency STS3250 jam cutoff) + anti-windup applied-action return
  - Per-tick slew caps on both arm (`max_relative_target`) and gripper (`max_gripper_step_mm`, `max_finger_step_deg`)
  - RobStride MOS overheat protection (`115°C` warn / `125°C` abort / `135°C` emergency disable), Feetech thermal/voltage warnings, and two-stage arm `safe_zero()` on disconnect (preserving gripped payloads by default)
  - Non-blocking background USB recovery (`auto_reconnect_usb=True`) for FE-URT-1 servos (re-verifies single-turn `[0, 4095]` EEPROM limits and syncs live pose without dropping objects), PaXini tactile board (preserves free-air tare offsets and resumes force guard), and USB cameras (serves cached frames while reconnecting so the 6-DOF arm never drops mid-air)
  - Updated RS gravity compensation using the combined B601-RS + PaXini v2 inertial URDF (accounting for live jaw width and finger angles)
- **Full Offline Mock Mode**: Set `mock_arm=True` and `gripper_mock=True` to test end-to-end pipelines with virtual tactile object contact without hardware.

## Installation

```bash
# Activate your LeRobot environment, then install the gripper package (+ paxini-sdk) and this plugin:
pip install -e "/path/to/paxini_tactile_gripper/software[paxini]"
pip install -e ./lerobot-robot-seeed-b601-paxini-gripper
```

## Usage with LeRobot

```bash
# Live teleoperation with Meta Quest 3
lerobot-teleoperate \
  --robot.type=seeed_b601_rs_paxini_follower \
  --robot.id=b601_rs_paxini \
  --robot.port=can0 \
  --robot.can_adapter=socketcan \
  --robot.max_relative_target=5.0 \
  --robot.gravity_compensation=true \
  --teleop.type=b601_paxini_meta_quest_3 \
  --teleop.id=quest3_leader

# Offline mock test (no physical arm or gripper required)
lerobot-teleoperate \
  --robot.type=seeed_b601_rs_paxini_follower \
  --robot.id=b601_rs_mock \
  --robot.mock_arm=true \
  --robot.gripper_mock=true \
  --teleop.type=b601_paxini_meta_quest_3 \
  --teleop.id=quest3_leader
```

### Calibration & Recalibration

- **Keep the same `--robot.id`:** On the first run for a given `--robot.id`, the follower guides you to place the 6-DOF B601-RS arm in its zero pose and saves calibration to `~/.cache/huggingface/lerobot/calibration/robots/seeed_b601_rs_paxini_follower/<robot.id>.json`. Reusing the same `--robot.id` loads that file automatically; changing `--robot.id` triggers calibration again.
- **PaXini Gripper setup:** The 3 Feetech servos rely on their assembly-configured single-turn EEPROM limits (never overwritten by LeRobot). On `connect()`, the robot verifies EEPROM safety, opens the jaws to `102 mm`, centers both fingers to `0°`, and tares the tactile sensors in free air. Use the `paxini-gripper` CLI for initial hardware checks or sensor rebinding:

```bash
paxini-gripper inspect-eeprom      # Verify single-turn [0, 4095] servo EEPROM limits
paxini-gripper bind-sensors        # Tap LEFT pad to bind Left/Right channels on 5-port board
paxini-gripper calibrate-sensors   # Hardware zero calibration (keep both pads completely untouched!)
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
