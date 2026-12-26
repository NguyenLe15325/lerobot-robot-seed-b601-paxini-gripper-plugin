# Imitation Learning Guide — B601-RS + PaXini Tactile Gripper v2.0.0

End-to-end downstream workflow for **Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0** teleoperated with **Meta Quest 3**, mirroring the official [LeRobot Real-World Imitation Learning](https://huggingface.co/docs/lerobot/main/en/il_robots) pipeline:

1. [Set Up Cameras & Choose Tactile Features](#1-set-up-cameras--choose-tactile-features)
2. [Teleoperate with Live Visualization](#2-teleoperate-with-live-visualization)
3. [Record a Dataset (`lerobot-record`)](#3-record-a-dataset-lerobot-record)
4. [Visualize a Dataset](#4-visualize-a-dataset)
5. [Replay an Episode (`lerobot-replay`)](#5-replay-an-episode-lerobot-replay)
6. [Train a Policy (`lerobot-train`)](#6-train-a-policy-lerobot-train)
7. [Evaluate & Deploy Your Policy (`lerobot-rollout`)](#7-evaluate--deploy-your-policy-lerobot-rollout)

> **Prerequisites:** Complete hardware setup, PaXini EEPROM/sensor checks, and 6-DOF arm calibration (`lerobot-calibrate`) from [README.md](README.md) first. Always reuse the **same `--robot.id`** (`b601_rs_paxini`) across calibration, teleop, recording, replay, and rollout so your saved calibration is loaded automatically.
>
> **Downstream Dependencies (Recording, Replay & Training):** If your LeRobot environment was installed minimally (hardware-only), install the dataset, video-encoding, keyboard-control, and training dependencies before running `lerobot-record` or `lerobot-train` (installed directly so pip does not overwrite a local editable LeRobot install):
> ```bash
> pip install "av>=15.0.0,<16.0.0" "datasets>=4.8.0,<6.0.0" "pandas>=2.0.0,<3.0.0" "jsonlines>=4.0.0,<5.0.0" "deepdiff>=7.0.1,<9.0.0" "pynput>=1.7.8,<1.9.0" "accelerate>=1.14.0,<2.0.0" "trackio>=0.44.0,<1.0.0"
> ```

---

## 1. Set Up Cameras & Choose Tactile Features

### Discover Connected Cameras

**OpenCV / USB webcams:**
```bash
lerobot-find-cameras opencv
```

**Intel RealSense cameras (D405 / D435 / D435i / D455) & Rerun (`--display_data=true`):**
```bash
# One-time SDK install (use pyrealsense2-macosx on macOS)
pip install "rerun-sdk>=0.24.0,<0.34.0" pyrealsense2

# List connected RealSense serial numbers and supported profiles
lerobot-find-cameras realsense
```

Note the camera indices (OpenCV) or serial numbers (RealSense). The names you pick in `--robot.cameras` (e.g. `wrist`, `top`) become `observation.images.wrist` and `observation.images.top` in the dataset (plus `observation.images.<name>_depth` if `use_depth: true` is enabled on RealSense).

#### Example `--robot.cameras` Configurations

- **Intel RealSense D405 wrist camera (default setup in this guide):**
  ```bash
  --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }"
  ```
- **Intel RealSense D405 RGB-D (RGB + 16-bit depth in mm as `observation.images.wrist_depth`):**
  ```bash
  --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30, use_depth: true} }"
  ```
- **Mixed setup (D405 wrist + OpenCV overhead camera):**
  ```bash
  --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }"
  ```
- **OpenCV USB cameras only:**
  ```bash
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }"
  ```

> **RealSense D405 Tips:**
> - Always use a **USB 3.0+** cable/port (USB 2.0 restricts resolution/FPS and causes warmup timeouts).
> - `'RealSense D405'` works directly when a single D405 is attached; use the numeric serial number from `lerobot-find-cameras realsense` if connecting multiple RealSense cameras.
> - Use `rotation: 90` / `180` / `270` if your wrist D405 is mounted sideways or upside down.
> - Do not set manual `exposure`/`gain`/`white_balance` on the D405 (its RGB stream comes from the Stereo Module rather than a dedicated RGB sensor).
> - Only enable `use_depth: true` if your policy consumes `(H, W, 1)` `uint16` depth maps; standard RGB policies (ACT / Diffusion / SmolVLA) work out of the box with `use_depth: false` (default).
> - On Windows, avoid sharing the same unpowered USB hub between a RealSense camera and the FE-URT-1 / PaXini serial boards.

### Choose Your Tactile Observation Mode (Keep It Identical Across Record, Train & Rollout!)

`seeed_b601_rs_paxini_follower` exposes switchable tactile features that policies consume automatically:

| Flag | Default | Dataset Keys Added | Recommended For |
| --- | --- | --- | --- |
| `--robot.include_tactile_images=true` | `false` | `observation.images.tactile_left_img` & `tactile_right_img` `(128, 64, 3)` `uint8` | **Recommended for `lerobot-record` → `lerobot-train` → `lerobot-rollout`** (all 239 3-axis taxels encoded spatially; passes through stock `lerobot-rollout` and `libsvtav1` cleanly) |
| `--robot.include_tactile_wrench=true` | `true` | 18 floats in `observation.state` (L/R/TCP `Fx,Fy,Fz,Tx,Ty,Tz`) | Live Rerun telemetry & custom Python scripts (see compatibility note below before using with `lerobot-rollout`) |
| `--robot.tactile_wrench_frame=pad` | `pad` | `pad` (sensor frame) or `base` (gripper base frame) | Use `base` if rotating fingers heavily while logging wrenches |
| `--robot.include_tactile_cop=true` | `false` | 7 floats in `observation.state` (L/R 3D CoP + `tactile_healthy`) | Custom Python scripts / offline analysis |
| `--robot.include_arm_vel_torque=true` | `false` | 12 floats in `observation.state` (arm joint velocities & torques) | Custom Python scripts (note: `.vel` passes `lerobot-rollout`, `.torque` does not) |

> **Important (`lerobot-rollout` compatibility):** Stock LeRobot's `lerobot-rollout` (`lerobot/rollout/context.py`) currently filters real-robot `observation.state` float keys to **only `.pos` and `.vel`**, while passing **all image streams** (`observation.images.*`) through unchanged.
> - To guarantee identical feature dimensions across `lerobot-record` → `lerobot-train` → `lerobot-rollout` on unmodified LeRobot, the record/rollout commands below use **`--robot.include_tactile_wrench=false --robot.include_tactile_images=true`** (9-D `observation.state` + `(128, 64, 3)` RGB tactile pad images).
> - Always keep `--robot.cameras` and `--robot.include_tactile_*` **identical** between recording and rollout.

> **Cross-Platform Commands:** All CLI commands below are written as single-line commands with cross-platform quoting so you can copy-paste them directly into **Windows PowerShell, Windows CMD, Linux bash, or macOS zsh** without line-continuation edits. Replace `your_hf_user` with your Hugging Face username (or `local` when using `--dataset.push_to_hub=false`), and set `--robot.port` / `--robot.can_adapter` for your CAN interface (e.g. `--robot.port=COM5 --robot.can_adapter=damiao` on Windows). `--play_sounds=false` is included on `lerobot-record` so Windows PowerShell TTS does not block for 5 s between episodes and trip the RS-06 CAN watchdog.

---

## 2. Teleoperate with Live Visualization

Test your cameras, 9-DOF state, and tactile streams in Rerun before recording:

```bash
lerobot-teleoperate --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=true --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --teleop.type=b601_paxini_meta_quest_3 --teleop.id=quest3_leader --fps=30 --display_data=true
```

*(Pass `--teleop.enable_visualizer=false` if you don't need the extra MeshCat browser preview while Rerun is open.)*

<details>
<summary><strong>Python API Example (Teleoperate + Rerun)</strong></summary>

```python
import time
from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)
from lerobot_robot_seeed_b601_paxini_gripper import (
    SeeedB601RSPaxiniFollower,
    SeeedB601RSPaxiniFollowerConfig,
)
from lerobot_teleoperator_b601_paxini_meta_quest_3 import (
    B601PaxiniMetaQuest3Teleop,
    B601PaxiniMetaQuest3TeleopConfig,
)

robot = SeeedB601RSPaxiniFollower(
    SeeedB601RSPaxiniFollowerConfig(
        id="b601_rs_paxini",
        port="can0",
        can_adapter="socketcan",
        gravity_compensation=True,
        max_relative_target=5.0,
        include_tactile_wrench=True,
        include_tactile_images=True,
        cameras={
            "wrist": RealSenseCameraConfig(
                serial_number_or_name="RealSense D405",
                width=640,
                height=480,
                fps=30,
            ),
        },
    )
)
teleop = B601PaxiniMetaQuest3Teleop(
    B601PaxiniMetaQuest3TeleopConfig(id="quest3_leader", enable_visualizer=False)
)

init_visualization("rerun", session_name="b601_paxini_teleop")
teleop.connect()
robot.connect()

TARGET_HZ = 30
try:
    while True:
        t0 = time.perf_counter()
        obs = robot.get_observation()
        action = teleop.get_action()
        robot.send_action(action)
        teleop.send_feedback(
            {
                "gripper.pos": obs["gripper.pos"],
                "tactile_left_fz": obs["tactile_left_fz"],
                "tactile_right_fz": obs["tactile_right_fz"],
                "force_guard_active": robot.force_guard_active,
                "tactile_healthy": not robot.tactile_fault_active,
            }
        )
        log_visualization_data("rerun", observation=obs, action=action)
        dt = (1.0 / TARGET_HZ) - (time.perf_counter() - t0)
        if dt > 0:
            time.sleep(dt)
except KeyboardInterrupt:
    pass
finally:
    shutdown_visualization("rerun")
    teleop.disconnect()
    robot.disconnect()
```

</details>

---

## 3. Record a Dataset (`lerobot-record`)

### Log In to Hugging Face Hub (Optional if Recording Locally)

Generate a write-access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), then log in:

```bash
hf auth login --token "<YOUR_HF_TOKEN>" --add-to-git-credential
hf auth whoami
```

*(Pass `--dataset.push_to_hub=false` to keep datasets strictly local without logging in.)*

### Record Episodes

```bash
lerobot-record --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=false --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --teleop.type=b601_paxini_meta_quest_3 --teleop.id=quest3_leader --teleop.enable_visualizer=false --display_data=false --play_sounds=false --dataset.repo_id="your_hf_user/b601_paxini_pick_place" --dataset.num_episodes=20 --dataset.fps=30 --dataset.episode_time_s=45 --dataset.reset_time_s=15 --dataset.single_task="Pick up the object and place it in the bin" --dataset.streaming_encoding=true --dataset.encoder_threads=2 --dataset.rgb_encoder.vcodec=h264 --dataset.push_to_hub=false
```

> **Note on Timestamped Dataset Names:** By default, `lerobot-record` appends `_YYYYMMDD_HHMMSS` to `--dataset.repo_id` (e.g. `your_hf_user/b601_paxini_pick_place_20261223_193000`). Use that full timestamped name in all downstream commands below, or pass `--dataset.no_stamp=true` to keep the exact repo ID.

> **Local-Only Recording:** Add `--dataset.push_to_hub=false` to skip Hub upload. Datasets are saved locally under `~/.cache/huggingface/lerobot/<repo_id>`.

### Keyboard Shortcuts During Recording

- **`→` (Right Arrow) or `n`**: Finish the current episode (or reset timer) early and move to the next one.
- **`←` (Left Arrow) or `r`**: Discard the current episode and re-record it.
- **`ESC` or `q`**: Stop recording immediately, encode videos, and finalize/upload the dataset.

### Resuming an Interrupted Recording

Pass `--resume=true` with the **full timestamped `repo_id`** and set `--dataset.num_episodes` to the number of **additional** episodes to add:

```bash
lerobot-record --resume=true --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=false --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --teleop.type=b601_paxini_meta_quest_3 --teleop.id=quest3_leader --teleop.enable_visualizer=false --play_sounds=false --dataset.repo_id="your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS" --dataset.num_episodes=10 --dataset.fps=30 --dataset.single_task="Pick up the object and place it in the bin"
```

### Practical Data-Collection Tips for B601-RS + PaXini v2

- **Watch the cadence summary** printed after each episode: make sure effective cadence stays close to `--dataset.fps` (`30 Hz` is ideal for cameras + tactile + Feetech servos). Keep `--display_data=false` during recording — live Rerun streaming of raw `640×480` + tactile images adds ~30 ms/tick (dropping 30 Hz down to ~16 Hz) and can spike >700 ms on startup; inspect episodes offline with `lerobot-dataset-viz` instead (or pass `--display_compressed_images=true` if you need live preview).
- **Use `--dataset.rgb_encoder.vcodec=h264` (or `auto`)** when recording 3 streams (`wrist` + left/right tactile): `libsvtav1` takes ~250 ms and creates GIL stalls every time a new episode starts, whereas `h264` starts ~6× faster.
- **Consistent startup pose between episodes:** Use the **A/X** button (arm-only home) and **Click Thumbstick** (finger-only home to `0°`) during the reset window so each episode starts cleanly.
- **RS-06 CAN watchdog tip:** If saving an episode between recordings pauses the loop for >200 ms and triggers an `[ARM MOTOR FAULT/DISABLED]` warning on Motors 1–3, raise RobStride register `0x7028` (`can_timeout`) on IDs 1–3 in `motorbridge-gateway` (e.g. `20000` ≈ 1 s).
- **Start small, scale deliberately:** Collect ~20–50 clean episodes from a few fixed object positions first; verify the trained policy works before expanding to wider randomization.

---

## 4. Visualize a Dataset

### Option A — Hugging Face Web Visualizer (Uploaded Datasets)

Open your uploaded dataset directly in the browser:

```text
https://huggingface.co/spaces/lerobot/visualize_dataset?path=/your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS/episode_0
```

### Option B — Local Offline Visualizer (`lerobot-dataset-viz`)

Inspect cameras, 9-DOF actions, and `(128, 64, 3)` tactile pad images locally in Rerun:

```bash
lerobot-dataset-viz --repo-id="your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS" --episode-index=0
```

---

## 5. Replay an Episode (`lerobot-replay`)

Replay a recorded episode open-loop on the physical robot to verify repeatability and hardware timing before spending GPU hours training:

```bash
lerobot-replay --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.gravity_compensation=true --robot.max_relative_target=5.0 --dataset.repo_id="your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS" --dataset.episode=0
```

> **Safety:** Clear the workspace before running `lerobot-replay` and place the object in the same starting position as episode 0. Tactile `force_guard` remains active automatically during replay.

---

## 6. Train a Policy (`lerobot-train`)

`lerobot-train` automatically inspects your dataset's `observation.state` (9-DOF positions + tactile wrenches), `observation.images.*` (cameras + optional tactile pad images), and 9-DOF `action` vector.

### Local GPU Training (ACT Example)

```bash
lerobot-train --dataset.repo_id="your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS" --policy.type=act --output_dir=outputs/train/act_b601_paxini --job_name=act_b601_paxini --policy.device=cuda --steps=50000 --batch_size=8 --save_freq=10000 --trackio.enable=true --policy.repo_id="your_hf_user/act_b601_paxini"
```

- Pass `--policy.push_to_hub=false` to train strictly locally without uploading to the Hub.
- Swap `--policy.type=act` for `--policy.type=diffusion` (requires `pip install "diffusers>=0.38.0,<0.40.0"`) or VLA policies like SmolVLA / Pi0 (requires `transformers` plus `num2words` / `sentencepiece`) depending on your hardware and dataset size.
- View live training curves with `trackio show --project lerobot`.

### Resume Training from Checkpoint

```bash
lerobot-train --config_path=outputs/train/act_b601_paxini/checkpoints/last/pretrained_model/train_config.json --resume=true
```

### Cloud GPU Training via Hugging Face Jobs

If your workstation doesn't have enough VRAM, offload training directly to a Hub GPU:

```bash
lerobot-train --dataset.repo_id="your_hf_user/b601_paxini_pick_place_YYYYMMDD_HHMMSS" --policy.type=act --policy.repo_id="your_hf_user/act_b601_paxini" --job.target=a10g-small --save_checkpoint_to_hub=true
```

Monitor or cancel with `hf jobs logs <job-id>` / `hf jobs cancel <job-id>`.

### Manual Checkpoint Upload

```bash
hf upload "your_hf_user/act_b601_paxini" outputs/train/act_b601_paxini/checkpoints/last/pretrained_model
```

---

## 7. Evaluate & Deploy Your Policy (`lerobot-rollout`)

Use `lerobot-rollout` to run your trained policy autonomously on the B601-RS + PaXini Gripper.

> **Pre-Rollout Safety Checklist:**
> 1. Match `--robot.id`, `--robot.cameras`, `--robot.include_tactile_*`, and `--robot.tactile_wrench_frame` **exactly** to your training dataset.
> 2. Keep `--robot.max_relative_target=5.0` and `--robot.force_guard=true` enabled so an unexpected policy output cannot jerk the arm or crush objects.
> 3. Keep one hand near `Ctrl+C` or your emergency power cutoff during the first rollout.

### Mode A — Base Rollout (Quick Autonomous Evaluation, No Recording)

```bash
lerobot-rollout --strategy.type=base --policy.path="outputs/train/act_b601_paxini/checkpoints/last/pretrained_model" --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=false --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --task="Pick up the object and place it in the bin" --duration=60
```

*(You can also point `--policy.path` directly to your Hugging Face Hub repo `your_hf_user/act_b601_paxini`, and optionally pin a step with `--policy.pretrained_revision=020000`.)*

### Mode B — Episodic / Sentry Rollout (Evaluate & Record Evaluation Episodes)

Datasets saved by `lerobot-rollout` must have a name starting with `rollout_`:

```bash
lerobot-rollout --strategy.type=episodic --policy.path="your_hf_user/act_b601_paxini" --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=false --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --dataset.repo_id="your_hf_user/rollout_b601_paxini_eval" --dataset.num_episodes=5 --dataset.episode_time_s=45 --dataset.reset_time_s=15 --dataset.single_task="Pick up the object and place it in the bin"
```

### Mode C — Human-in-the-Loop DAgger (`--strategy.type=dagger`) with Meta Quest 3

Run the policy autonomously and seamlessly intervene with your Meta Quest 3 controller whenever the policy makes a mistake to collect corrective demonstrations:

```bash
lerobot-rollout --strategy.type=dagger --policy.path="your_hf_user/act_b601_paxini" --robot.type=seeed_b601_rs_paxini_follower --robot.id=b601_rs_paxini --robot.port=can0 --robot.can_adapter=socketcan --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: 'RealSense D405', width: 640, height: 480, fps: 30} }" --robot.include_tactile_wrench=false --robot.include_tactile_images=true --robot.gravity_compensation=true --robot.max_relative_target=5.0 --teleop.type=b601_paxini_meta_quest_3 --teleop.id=quest3_leader --teleop.enable_visualizer=false --teleop.wait_for_client=false --dataset.repo_id="your_hf_user/rollout_b601_paxini_dagger" --dataset.single_task="Pick up the object and place it in the bin" --duration=300
```

### Available Rollout Strategies

| `--strategy.type` | Description |
| --- | --- |
| `base` | Autonomous rollout with no dataset recording (quickest eval). |
| `episodic` | Episode-based evaluation with reset phases between episodes. |
| `sentry` | Continuous recording with periodic auto-upload (`--strategy.upload_every_n_episodes=5`). |
| `highlight` | Ring-buffer recording that saves clips on keystroke. |
| `dagger` | Human-in-the-loop corrective data collection using your teleoperator. |

*(For slower VLA models like Pi0 / SmolVLA, add `--inference.type=rtc` for smooth real-time action chunking.)*
