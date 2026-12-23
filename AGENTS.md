# Project Rules: Seeed reBot B601 RS + PaXini Tactile Gripper LeRobot Plugins

## Repository Scope & Code Style
- This repo contains two standalone, editable-installed LeRobot plugins:
  - `lerobot-robot-seeed-b601-paxini-gripper` (registry type: `seeed_b601_rs_paxini_follower`)
  - `lerobot-teleoperator-b601-paxini-meta-quest-3` (registry type: `b601_paxini_meta_quest_3`)
- **Do not modify upstream `lerobot`** outside this repository; keep all compatibility fixes self-contained here.
- Prefer minimal, low-complexity fixes over heavy abstractions.
- Keep all paths, configs, and docs portable across machines (never hardcode machine-specific user paths).

## Hardware Safety Guardrails
- **Never move physical robot or gripper hardware** from terminal commands without explicit user confirmation.
- **PaXini Gripper (Feetech STS servos on FE-URT-1)**:
  - Never disable single-turn `[0, 4095]` safety checks.
  - Never write Feetech EEPROM from software.
  - Never command `speed=0` or `acc=0`.
  - Keep `force_guard=True` (latched with hysteresis to prevent pumping oscillation on elastic objects) and the Layer-2 tactile disconnect fail-safe intact.
  - Maintain `_call_gripper_io()` retry + hard USB-drop isolation (`_gripper_bus_lost`) so a gripper serial drop never kills the 6-DOF arm.
- **320° Rotating Finger Range (`±160°` HW / `±158°` SW)**:
  - Keep URDFs (both robot & teleop), Pinocchio IK limits, `mapping.py`, teleop config defaults, and `webxr/index.html` HUD bar scaling (`/ 160.0`) synchronized if finger limits ever change.
- **RobStride RS-06 CAN Timeout (Motors 1–3)**:
  - Motors 1–3 (`rs-06`) ship with `can_timeout=4000` (~200 ms, vs ~4 s on `rs-00` Motors 4–6).
  - In `connect()`, always initialize gripper and gravity-compensation pairing **before** `configure()` enables arm motors.
  - In `configure()`, always clear errors, verify MIT mode (`0x7005 == 0`), enable motors, and immediately send zero-`kp` damping keepalive frames so Motors 1–3 do not time out with zero torque.
- **Safe Shutdown & Ctrl+C**:
  - `safe_zero()` must bypass `max_relative_target`.
  - `disconnect()` must skip blocking gripper shutdown motion on a 2nd `Ctrl+C` (`KeyboardInterrupt`) or `_emergency_disable_requested`, and its `finally:` block must always flush CAN disable frames and disable gripper torque.
- **Gripper-Only Actions**:
  - Do not force `wrist_yaw = 0.0` or inject `"wrist_yaw.pos"` into `applied_action` when `send_action()` receives a gripper-only action dict (`arm_goal_pos` empty).

## VR Teleoperation UX Invariants
- Keep `wait_for_client=True` by default so logs wait for headset WebXR connection before streaming.
- Keep MeshCat visualizer updates on a non-blocking background daemon thread (prevents control loop saturation).
- **Controller Mapping (User-Confirmed)**:
  - Thumbstick Y: finger pitch up/down (standard intuitive direction).
  - Thumbstick X: open/grip, handedness-aware (right controller: right=open, left=grip; left controller: left=open, right=grip).
  - Button A / X: smooth **arm-only** home.
  - Thumbstick click (`button_stick`): smooth **finger-only** home to `0°` (leaves arm and jaw gripping servo untouched).
  - Button B / Y: single-tap toggles position-only orientation lock; double-tap aligns forward `+X`.

## Upstream LeRobot & Camera Compatibility
- Upstream `lerobot/rollout/context.py` only forwards `.pos`/`.vel` float scalars for real robots (images always pass through). Default record/rollout workflows must use `--robot.include_tactile_wrench=false --robot.include_tactile_images=true`.
- Default `libsvtav1` encoder requires image width and height `>= 64`; keep tactile image defaults at `128×64` or larger.
- Upstream `ensure_safe_goal_position` strictly requires `float`; always coerce `int` `max_relative_target` to `float`.
- The user's wrist camera is **Intel RealSense D405**, which registers as `'RealSense D405'` (not `'Intel RealSense D405'`) and does not support manual exposure, gain, or white-balance overrides.
