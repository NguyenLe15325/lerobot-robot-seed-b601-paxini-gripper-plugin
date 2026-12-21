"""Configuration dataclass for Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.robots.config import RobotConfig

from .seeed_b601_paxini_follower import SeeedB601PaxiniFollowerConfigBase


@RobotConfig.register_subclass("seeed_b601_rs_paxini_follower")
@dataclass
class SeeedB601RSPaxiniFollowerConfig(RobotConfig, SeeedB601PaxiniFollowerConfigBase):
    """Configuration for the 6-DOF Seeed reBot B601-RS arm paired with PaXini Tactile Gripper v2.0.0."""

    # MIT control parameters for RS arm joints (ID1-ID6) when gravity_compensation=False.
    mit_kp: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 50.0,
            "shoulder_lift": 150.0,
            "elbow_flex": 150.0,
            "wrist_flex": 50.0,
            "wrist_yaw": 50.0,
            "wrist_roll": 50.0,
        }
    )

    mit_kd: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 3.0,
            "shoulder_lift": 10.0,
            "elbow_flex": 10.0,
            "wrist_flex": 5.0,
            "wrist_yaw": 4.0,
            "wrist_roll": 4.0,
        }
    )

    # MIT control parameters tuned for gravity-compensation feedforward (gravity_compensation=True).
    gravity_mit_kp: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 50.0,
            "shoulder_lift": 50.0,
            "elbow_flex": 50.0,
            "wrist_flex": 30.0,
            "wrist_yaw": 50.0,
            "wrist_roll": 50.0,
        }
    )

    gravity_mit_kd: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 3.0,
            "shoulder_lift": 5.0,
            "elbow_flex": 5.0,
            "wrist_flex": 3.0,
            "wrist_yaw": 4.0,
            "wrist_roll": 4.0,
        }
    )

    # 6 RobStride arm motors ONLY (stock Motor 7 0x07 is removed and replaced by PaXini v2.0.0).
    motor_can_ids: dict[str, tuple[int, int]] = field(
        default_factory=lambda: {
            "shoulder_pan": (0x01, 0xFD),
            "shoulder_lift": (0x02, 0xFD),
            "elbow_flex": (0x03, 0xFD),
            "wrist_flex": (0x04, 0xFD),
            "wrist_yaw": (0x05, 0xFD),
            "wrist_roll": (0x06, 0xFD),
        }
    )

    joint_limits: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "shoulder_pan": (-145.0, 145.0),
            "shoulder_lift": (0.0, 170.0),
            "elbow_flex": (0.0, 200.0),
            "wrist_flex": (-80.0, 90.0),
            "wrist_yaw": (-90.0, 90.0),
            "wrist_roll": (-130.0, 130.0),
        }
    )

    joint_directions: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 1.0,
            "shoulder_lift": 1.0,
            "elbow_flex": -1.0,
            "wrist_flex": -1.0,
            "wrist_yaw": -1.0,
            "wrist_roll": 1.0,
        }
    )

    # Combined B601-RS + PaXini v2.0.0 inertial URDF for gravity compensation.
    gravity_compensation: bool = False
    gravity_urdf_path: str = str(
        Path(__file__).resolve().parent / "assets" / "rebot_b601_rs_paxini.urdf"
    )

    pos_vel_velocity: float | list[float] = field(
        default_factory=lambda: [50.0, 0.4, 0.4, 50.0, 50.0, 50.0]
    )

    # Temperature protection thresholds (RobStride motor family).
    temp_alarm_threshold_c: float = 115.0
    temp_overheat_threshold_c: float = 125.0
    temp_emergency_disable_threshold_c: float = 135.0
