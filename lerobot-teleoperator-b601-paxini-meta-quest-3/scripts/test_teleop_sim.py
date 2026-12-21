#!/usr/bin/env python3
"""Standalone simulation & closed-loop mock test runner for B601-RS + PaXini v2 Meta Quest 3 Teleop.

Usage:
    # 1. Dry-run without headset (Pinocchio IK + MeshCat 3D preview of B601-RS + PaXini v2):
    python scripts/test_teleop_sim.py --mock figure8 --duration 15

    # 2. Full end-to-end closed-loop mock test (Teleop <-> Mock Robot + virtual 45 mm object + tactile force guard):
    python scripts/test_teleop_sim.py --mock figure8 --with-mock-robot --duration 15

    # 3. Live Meta Quest 3 over Wi-Fi (HTTPS + Passthrough AR + MeshCat 3D preview):
    python scripts/test_teleop_sim.py --hand right

    # 4. Live Meta Quest 3 over USB-C (`adb reverse tcp:8443 tcp:8443`, no SSL warning):
    python scripts/test_teleop_sim.py --no-ssl --hand right --with-mock-robot
"""

from __future__ import annotations

import argparse
import logging
import math
import time

from scipy.spatial.transform import Rotation

from lerobot_teleoperator_b601_paxini_meta_quest_3 import (
    B601PaxiniMetaQuest3Teleop,
    B601PaxiniMetaQuest3TeleopConfig,
)
from lerobot_teleoperator_b601_paxini_meta_quest_3.kinematics.mapping import ControllerState


def _build_mock_state(mode: str, t: float, hand: str) -> ControllerState:
    """Generate synthetic 6-DOF arm motion + sequential jaw grasp & in-hand finger roll."""
    clutch = 1.0 if t >= 0.3 else 0.0
    tau = max(0.0, t - 0.3)

    if mode == "circle":
        radius = 0.055
        omega = 1.0
        xr_x = radius * math.sin(omega * tau)
        xr_y = 0.06 + radius * (1.0 - math.cos(omega * tau))
        xr_z = -0.04 * (1.0 - math.cos(0.5 * omega * tau))
        yaw = 0.20 * math.sin(omega * tau)
        pitch = 0.12 * (1.0 - math.cos(omega * tau))
        roll = 0.18 * math.sin(0.5 * omega * tau)
    elif mode == "figure8":
        omega = 0.9
        xr_x = 0.075 * math.sin(omega * tau)
        xr_y = 0.085 * (1.0 - math.cos(0.5 * omega * tau)) + 0.025 * math.sin(2.0 * omega * tau)
        xr_z = -0.035 * (1.0 - math.cos(0.5 * omega * tau))
        yaw = 0.22 * math.sin(omega * tau)
        pitch = 0.14 * math.sin(omega * tau)
        roll = 0.18 * (1.0 - math.cos(omega * tau))
    else:
        xr_x = xr_y = xr_z = 0.0
        yaw = pitch = roll = 0.0

    ramp = min(1.0, tau / 0.5)
    xr_x *= ramp
    xr_y *= ramp
    xr_z *= ramp

    quat = Rotation.from_euler("xyz", [pitch * ramp, yaw * ramp, roll * ramp]).as_quat()

    # Cycle sequentially: grip inward -> pitch fingers DOWN -> pitch fingers UP -> open outward.
    inward_x = 0.85 if hand == "left" else -0.85
    phase = tau % 8.0
    if phase < 2.0:
        stick = (inward_x, 0.0)   # Inward -> grip/close jaws
    elif phase < 4.0:
        stick = (0.0, -0.75)      # Up/Forward -> pitch fingers DOWN (+deg)
    elif phase < 6.0:
        stick = (0.0, 0.75)       # Down/Back  -> pitch fingers UP (-deg)
    else:
        stick = (-inward_x, 0.0)  # Outward -> open jaws

    return ControllerState(
        connected=True,
        timestamp=time.monotonic(),
        handedness=hand,
        pos=(xr_x, xr_y, xr_z),
        quat_xyzw=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        head_pos=(0.0, 1.5, 0.0),
        head_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grip=clutch,
        trigger=0.0,
        thumbstick=stick,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test B601PaxiniMetaQuest3Teleop standalone with Pinocchio IK + MeshCat."
    )
    parser.add_argument("--hand", choices=["right", "left"], default="right")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--no-ssl", action="store_true")
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument(
        "--control-profile",
        choices=["joystick_precision", "trigger_jaws"],
        default="joystick_precision",
    )
    parser.add_argument(
        "--frame-alignment",
        choices=["controller_yaw", "head_yaw", "fixed"],
        default="controller_yaw",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Start streaming immediately without waiting for Quest 3 headset to connect.",
    )
    parser.add_argument("--mock", choices=["none", "circle", "figure8"], default="none")
    parser.add_argument(
        "--with-mock-robot",
        action="store_true",
        help="Pair with SeeedB601RSPaxiniFollower(mock_arm=True, gripper_mock=True) closed-loop.",
    )
    parser.add_argument("--mock-object-mm", type=float, default=45.0)
    parser.add_argument("--max-force-n", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    robot = None
    if args.with_mock_robot:
        from lerobot_robot_seeed_b601_paxini_gripper import (
            SeeedB601RSPaxiniFollower,
            SeeedB601RSPaxiniFollowerConfig,
        )

        robot = SeeedB601RSPaxiniFollower(
            SeeedB601RSPaxiniFollowerConfig(
                id="b601_rs_paxini_sim",
                mock_arm=True,
                gripper_mock=True,
                gripper_mock_object_width_mm=args.mock_object_mm,
                max_grasp_force_n=args.max_force_n,
                gravity_compensation=True,
            )
        )
        robot.connect()

    wait_for_headset = (args.mock == "none") and (not args.no_wait)
    teleop = B601PaxiniMetaQuest3Teleop(
        B601PaxiniMetaQuest3TeleopConfig(
            id="quest3_sim_rs_paxini",
            port=args.port,
            use_ssl=not args.no_ssl,
            start_server=(args.mock == "none"),
            wait_for_client=wait_for_headset,
            handedness=args.hand,
            control_profile=args.control_profile,
            frame_alignment=args.frame_alignment,
            enable_visualizer=not args.no_viz,
            open_browser=not args.no_browser,
        )
    )
    try:
        teleop.connect()
    except KeyboardInterrupt:
        print("\nCancelled before headset connected.")
        if robot is not None:
            robot.disconnect()
        return

    if not wait_for_headset:
        print("\n" + "=" * 74)
        print("reBot B601-RS + PaXini Gripper v2 Meta Quest 3 Teleop — Simulation Runner")
        print("=" * 74)
        if teleop.visualizer_url:
            print(f"  MeshCat 3D Preview : {teleop.visualizer_url}")
        if args.mock == "none":
            print("  Quest 3 WebXR URLs :")
            for url in teleop.webxr_urls:
                print(f"    - {url}")
            print(f"  USB-C adb reverse  : adb reverse tcp:{args.port} tcp:{args.port}")
        else:
            print(f"  Mock Trajectory    : {args.mock}")
        if robot is not None:
            print(
                f"  Mock Robot Loop    : ON (virtual object={args.mock_object_mm:.1f} mm, "
                f"max_force={args.max_force_n:.1f} N)"
            )
        print("  Press Ctrl+C to stop.")
        print("=" * 74 + "\n")
    else:
        if robot is not None:
            print(
                f"Mock Robot Loop: ON (virtual object={args.mock_object_mm:.1f} mm, "
                f"max_force={args.max_force_n:.1f} N) — Press Ctrl+C to stop.\n",
                flush=True,
            )
        else:
            print("Streaming live Quest 3 teleop — Press Ctrl+C to stop.\n", flush=True)

    period = 1.0 / max(1.0, args.fps)
    t_start = time.monotonic()
    last_print = 0.0
    step_count = 0

    try:
        while True:
            loop_t0 = time.monotonic()
            elapsed = loop_t0 - t_start
            if args.duration > 0.0 and elapsed >= args.duration:
                break

            if args.mock != "none":
                teleop.inject_controller_state(_build_mock_state(args.mock, elapsed, args.hand))

            action = teleop.get_action()
            tactile_str = ""
            if robot is not None:
                applied = robot.send_action(action)
                obs = robot.get_observation()
                teleop.send_feedback(
                    {
                        "actual_gripper_mm": applied["gripper.pos"],
                        "force_guard_active": robot.force_guard_active,
                        "tactile_left_fz": obs["tactile_left_fz"],
                        "tactile_right_fz": obs["tactile_right_fz"],
                        "tactile_healthy": True,
                    }
                )
                fg = "FG!" if robot.force_guard_active else "ok "
                tactile_str = (
                    f" | F=({obs['tactile_left_fz']:.2f},{obs['tactile_right_fz']:.2f})N[{fg}]"
                )

            step_count += 1
            if loop_t0 - last_print >= 0.2:
                last_print = loop_t0
                tel = teleop.last_telemetry
                if tel is not None:
                    mode_tag = (
                        "HOME"
                        if tel.homing
                        else (
                            "PREC"
                            if tel.precision_mode
                            else ("CLUTCH" if tel.clutch_engaged else "IDLE")
                        )
                    )
                    ik_tag = "OK" if (tel.converged and not tel.limit_hit) else "LIM!"
                    hz = step_count / max(1e-3, elapsed)
                    print(
                        f"[{mode_tag:6s}|{ik_tag:4s}] "
                        f"TCP=({tel.fk_pos[0]:+.3f},{tel.fk_pos[1]:+.3f},{tel.fk_pos[2]:+.3f})m "
                        f"W={tel.gripper_width_mm:5.1f}mm "
                        f"Fing=({tel.left_finger_deg:+5.1f},{tel.right_finger_deg:+5.1f})deg"
                        f"{tactile_str} {hz:4.1f}Hz",
                        end="\r",
                        flush=True,
                    )

            sleep_s = period - (time.monotonic() - loop_t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\nStopping simulation...")
    finally:
        print()
        teleop.disconnect()
        if robot is not None:
            robot.disconnect()


if __name__ == "__main__":
    main()
