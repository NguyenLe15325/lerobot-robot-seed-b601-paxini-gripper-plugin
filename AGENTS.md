# Project Rules: Seeed reBot B601 RS + PaXini Tactile Gripper LeRobot Plugins

## Repository Scope & Code Style
- This repo contains two standalone, editable-installed LeRobot plugins:
  - `lerobot-robot-seeed-b601-paxini-gripper` (registry type: `seeed_b601_rs_paxini_follower`)
  - `lerobot-teleoperator-b601-paxini-meta-quest-3` (registry type: `b601_paxini_meta_quest_3`)
- **Do not modify upstream `lerobot`** outside this repository; keep all compatibility fixes self-contained here.
- Prefer minimal, low-complexity fixes over heavy abstractions.
- Keep all paths, configs, and docs portable across machines (never hardcode machine-specific user paths).
- Write all documented and suggested CLI commands as **single-line cross-platform commands** (no bash `\` continuations) and avoid `<...>` angle-bracket placeholders in paths or `--dataset.repo_id` (Windows rejects `<`/`>` with `WinError 123`; use plain placeholders like `your_hf_user`).

## Hardware Safety Guardrails
- **Never move physical robot or gripper hardware** from terminal commands without explicit user confirmation.
- **PaXini Gripper (Feetech STS servos on FE-URT-1)**:
  - Never disable single-turn `[0, 4095]` safety checks.
  - Never write Feetech EEPROM from software.
  - Never command `speed=0` or `acc=0`.
  - Keep `force_guard=True` (latched with hysteresis to prevent pumping oscillation on elastic objects) and the Layer-2 tactile disconnect fail-safe intact.
  - Maintain `_call_gripper_io()` retry + hard USB-drop isolation (`_gripper_bus_lost`) so a gripper serial drop never kills the 6-DOF arm.
- **Background USB Recovery (`usb_recovery.py`) & Single-Owner Hardware I/O**:
  - All FE-URT-1, PaXini tactile board, and USB camera reconnect attempts must run on background daemon threads (never blocking the 6-DOF arm CAN loop / RS-06 ~200 ms watchdog) and close stale handles first so Windows releases the COM/USB port.
  - FE-URT-1 recovery must re-verify single-turn `[0, 4095]` EEPROM safety on all 3 servos before re-enabling torque and sync to live physical positions (never auto-open/drop a held object).
  - PaXini tactile recovery must exclude active FE-URT-1 and serial CAN ports, preserve initial free-air tare offsets (never re-tare on a held object), and defer any post-fault Feetech torque restore to the main thread (single-owner servo I/O; never call Feetech I/O from the tactile thread).
  - `disconnect()` and `_cleanup_partial_connect()` must cancel recovery threads immediately (`_recovery.stop_event.set()`) before shutdown; `disable_torque()` must permanently prevent recovery from re-enabling torque.
  - Never blind-auto-re-enable 6-DOF arm CAN motors mid-air after persistent CAN faults/watchdogs (prevents violent high-torque snaps).
- **Hot-Loop Efficiency**:
  - Reuse fresh `get_observation()` CAN telemetry in `send_action()` (`poll_bus=not self._obs_fresh_for_action`) and cache the loaded gravity `PurePyModel` instead of re-resolving URDF paths per tick.
- **Gripper Force & 320° Rotating Finger Range (`±160°` HW / `±158°` SW)**:
  - Keep URDFs (both robot & teleop), Pinocchio IK limits, `mapping.py`, teleop config defaults, `webxr/index.html` HUD bar scaling (`/ 160.0`), and the editable sibling `paxini_tactile_gripper` repo (`config.py`, `gripper_v2.yaml`, URDF/MJCF) synchronized if finger limits or `max_safe_force_n` ceiling (`18.0 N` HW / `14.0 N` plugin default) change.
- **RobStride RS-06 CAN Timeout (Motors 1–3)**:
  - Motors 1–3 (`rs-06`) ship with `can_timeout=4000` (~200 ms, vs ~4 s on `rs-00` Motors 4–6).
  - In `connect()`, always initialize gripper and gravity-compensation pairing **before** `configure()` enables arm motors.
  - In `configure()`, always clear errors, verify MIT mode (`0x7005 == 0`), enable motors, and immediately send zero-`kp` damping keepalive frames so Motors 1–3 do not time out with zero torque.
  - **Do not add an in-process Python background CAN keepalive thread** to mask inter-episode `save_episode()` pauses (it shares the GIL with video encoders/Rerun, cannot guarantee hard real-time deadlines against tighter watchdogs or weaker CPUs, and upstream `rebot_b601_follower` deliberately omits it); never disable `can_timeout` (`0`) as a workaround.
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
  - Index Trigger (hold, `joystick_precision`): Precision ("Snail") mode scales arm speed (`precision_scale=0.35`) independently from jaw & rotating finger speed/step caps (`gripper_precision_scale=0.2`), works with or without Grip clutch held, and must show active Precision status in both `webxr/index.html` and MeshCat even when clutch is released.
  - Button A / X: smooth **arm-only** home.
  - Thumbstick click (`button_stick`): smooth **finger-only** home to `0°` (leaves arm and jaw gripping servo untouched).
  - Button B / Y: single-tap toggles position-only orientation lock; double-tap aligns forward `+X`.
- **Zero-Snap Mid-Clutch Re-Anchoring**: Any mid-clutch mode transition (Precision Mode toggle, Button B/Y orientation-lock toggle, or double-tap align forward) must re-anchor pose (`_reanchor_pose`) so neither TCP position nor wrist orientation ever snaps.

## Upstream LeRobot & Camera Compatibility
- Upstream `lerobot/rollout/context.py` only forwards `.pos`/`.vel` float scalars for real robots (images always pass through). Default record/rollout workflows must use `--robot.include_tactile_wrench=false --robot.include_tactile_images=true`.
- Default `libsvtav1` encoder requires image width and height `>= 64`; keep tactile image defaults at `128×64` or larger.
- Upstream `ensure_safe_goal_position` strictly requires `float`; always coerce `int` `max_relative_target` to `float`.
- The user's wrist camera is **Intel RealSense D405**, which registers as `'RealSense D405'` (not `'Intel RealSense D405'`) and does not support manual exposure, gain, or white-balance overrides.
