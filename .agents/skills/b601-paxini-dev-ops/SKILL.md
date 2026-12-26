---
name: b601-paxini-dev-ops
description: >-
  Run unit/integration tests, diagnose RobStride CAN / PaXini gripper / RealSense D405
  hardware issues, and verify LeRobot teleop or imitation-learning workflows in this repository.
  Use when running pytest, troubleshooting hardware bring-up or teleop disconnects, or
  preparing lerobot-calibrate, lerobot-teleoperate, lerobot-record, lerobot-train, or lerobot-rollout runs.
---

# B601 RS + PaXini Gripper Dev & Ops Runbook

## 1. Running the Test Suite

Run both plugin test suites from the repository root:

```powershell
pytest lerobot-robot-seeed-b601-paxini-gripper/tests lerobot-teleoperator-b601-paxini-meta-quest-3/tests -v
```

- Both plugins **and** the sibling `paxini_tactile_gripper` package are editable-installed (`pip install -e`) in the `rebot` conda env, so Python/YAML source edits take effect immediately on the next process start (re-run `pip install -e ...` only if `pyproject.toml` dependencies or entry points change).
- **Fresh Windows PowerShell sessions (unactivated conda)**: Avoid `conda run -n rebot pytest ...` (it buffers stdout and can appear hung). Instead, locate the `rebot` env path via `conda info --envs` and invoke its Python directly:
  ```powershell
  & (Join-Path (conda info --base) "envs\rebot\python.exe") -m pytest lerobot-robot-seeed-b601-paxini-gripper/tests lerobot-teleoperator-b601-paxini-meta-quest-3/tests -v
  ```
- **Windows PowerShell 5.1 note**: Avoid inline `python -c "..."` with nested double quotes (PowerShell strips inner quotes and can cause `SyntaxError: leading zeros in decimal integer literals`). Pipe a here-string instead:
  ```powershell
  @'
  import lerobot_robot_seeed_b601_paxini_gripper
  print("OK")
  '@ | python -
  ```
- **Known harmless warning**: `ERROR:root:Could not import third-party plugin: lerobot_teleoperator_meta_quest` comes from stale package metadata in the local env and does not affect `b601_paxini_meta_quest_3`.

## 2. Hardware Diagnostics (Read-Only Checks First)

> Never command physical robot/gripper motion without explicit user confirmation.

### RobStride Arm (Motors 1–3 `rs-06`, Motors 4–6 `rs-00`)
- **Symptom**: Motors 1–3 have zero torque while Motors 4–6 hold.
  - **Root cause**: RS-06 `can_timeout` (`0x7028`) defaults to `4000` (~200 ms). Any pause >200 ms between CAN frames (e.g., during startup or multi-episode `lerobot-record` `save_episode()` pauses) trips the watchdog.
  - **Check**: Inspect per-motor `run_mode` (`0x7005`), `can_timeout` (`0x7028`), `lim_tq` (`0x700B`), `vbus`, and `fault` via `motorbridge` / `motorbridge-gateway`. For multi-episode recording, recommend raising `0x7028` via `motorbridge-gateway`.

### PaXini Tactile Gripper (FE-URT-1 + CP-L5325-Omega)
- **Verify servo single-turn EEPROM limits** (read-only):
  ```powershell
  paxini-gripper inspect-eeprom
  ```
  Expected IDs: ID 1 (`gripper`, STS3250), ID 2 (`left_finger`, STS3215), ID 3 (`right_finger`, STS3215).
- **`SensorPortMismatchError` (only 1 channel detected)** or **`FileNotFoundError` opening tactile COM port**: Check/reseat the PaXini high-speed board USB cable and individual pad flex cables.
- **Transient glitches vs USB disconnects (`auto_reconnect_usb=True`)**:
  - Transient `FeetechBusError` misses are retried once.
  - Hard USB drops isolate the failed peripheral while keeping the 6-DOF arm alive and run non-blocking background recovery (`usb_recovery.py`): watch logs for `[GRIPPER USB LOST]` → `[GRIPPER RECOVERED]` (FE-URT-1, re-verifies EEPROM safety & live pose), `[TACTILE RECOVERY]` → `[TACTILE RECOVERED]` (PaXini board, preserves free-air tare), and `[CAMERA USB LOST]` → `[CAMERA RECOVERED]` (holds cached frames while reconnecting).
  - Runtime health properties: `robot.gripper_bus_lost`, `robot.tactile_fault_active`, `robot.force_guard_active`, `robot.lost_cameras`.

### Intel RealSense D405 Wrist Camera
- Discover connected cameras:
  ```powershell
  lerobot-find-cameras realsense
  ```
- Use exact device name `'RealSense D405'` (or its serial number if multiple RealSense units are attached), `640×480 @ 30 FPS`.

## 3. Downstream LeRobot Workflow Verification

Refer to [IMITATION_LEARNING.md](../../../IMITATION_LEARNING.md) for full single-line cross-platform commands. Before running recording/training/visualization:
- **Installing missing downstream deps safely**: Never run `pip install "lerobot[dataset]"` against a local editable `lerobot` checkout (pip can overwrite the editable install). Install missing packages directly instead:
  - Visualization: `rerun-sdk>=0.24.0,<0.34.0`, `pyrealsense2`
  - Recording / replay / training: `av`, `datasets`, `pandas`, `jsonlines`, `deepdiff`, `pynput`, `accelerate`, `trackio` (plus `diffusers` for Diffusion Policy)
- **Feature parity**: Confirm `--robot.include_tactile_wrench=false --robot.include_tactile_images=true` for real-robot recording and `lerobot-rollout`.
- **Maintaining 30 Hz recording cadence & clean episode boundaries on Windows**:
  - Pass **`--display_data=false`** during `lerobot-record` (live Rerun streaming of raw `640×480` + tactile images costs ~32 ms/tick, dragging a 30 Hz loop down to ~16.5 Hz and warping synthesized `frame_index / fps` timestamps by ~1.8×); inspect episodes offline with `lerobot-dataset-viz`.
  - Pass **`--play_sounds=false`** so Windows PowerShell `System.Speech` TTS does not stall for 5 s between episodes.
  - Prefer **`--dataset.rgb_encoder.vcodec=h264`** (or `auto` → `h264_nvenc` on NVIDIA GPUs) over `libsvtav1` for 3-stream streaming encoding (~6× faster episode start with lower GIL contention).
  - Pass **`--dataset.push_to_hub=false`** for local-only recording (avoids `401 Unauthorized` on exit without a Hugging Face Write token).
  - **Reset-window workflow**: During `reset_time_s`, press **A/X** (arm-only home) before pressing `→` to save and advance — keeps the arm parked during `save_episode()` (avoiding mid-air CAN watchdog sag) and ensures consistent episode start poses for training.
