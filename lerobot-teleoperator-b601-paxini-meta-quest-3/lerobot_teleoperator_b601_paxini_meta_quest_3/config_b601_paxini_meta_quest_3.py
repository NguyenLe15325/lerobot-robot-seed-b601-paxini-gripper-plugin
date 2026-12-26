"""Configuration dataclass for Meta Quest 3 WebXR 9-DOF teleoperation of B601-RS + PaXini v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lerobot.teleoperators.config import TeleoperatorConfig

from .kinematics.b601_paxini_ik import ArmVariant
from .kinematics.mapping import ControlProfile, FrameAlignment

ActionSpaceMode = Literal["seeed_b601_paxini_follower", "urdf_deg", "urdf_rad"]


@TeleoperatorConfig.register_subclass("b601_paxini_meta_quest_3")
@dataclass
class B601PaxiniMetaQuest3TeleopConfig(TeleoperatorConfig):
    """Configuration for Meta Quest 3 WebXR teleoperation of Seeed reBot B601 RS + PaXini Gripper v2."""

    # Robot kinematics variant (B601-RS + PaXini v2.0.0 is the supported hardware target).
    arm_variant: ArmVariant = "rs"
    urdf_path: str | None = None
    ee_frame_name: str | None = None
    use_follower_limits: bool = True

    # Output action space formatting:
    # - "seeed_b601_paxini_follower": 6 arm joints in follower degrees + gripper.pos (mm, 0..102)
    #   + left_finger.pos / right_finger.pos (deg, -158..+158).
    # - "urdf_deg": raw URDF motor degrees for arm + mm + deg for gripper.
    # - "urdf_rad": raw URDF radians for arm + meters (jaw width) + radians for fingers.
    action_space_mode: ActionSpaceMode = "seeed_b601_paxini_follower"

    # WebXR HTTP(S) + WebSocket server settings.
    host: str = "0.0.0.0"
    port: int = 8443
    use_ssl: bool = True
    cert_dir: str | None = None
    start_server: bool = True
    wait_for_client: bool = True

    # Quest 3 controller pose mapping.
    handedness: Literal["right", "left"] = "right"
    clutch_threshold: float = 0.5
    pos_scale: float = 1.0
    rot_scale: float = 1.0
    frame_alignment: FrameAlignment = "controller_yaw"
    base_yaw_offset_deg: float = 0.0
    smoothing_alpha: float = 0.35
    packet_timeout_s: float = 0.25

    # Control profile for the 3-DOF PaXini tactile gripper + Index Trigger:
    # - "joystick_precision" (default):
    #     Thumbstick Y = continuous finger pitch (Up/Forward = pitch DOWN, Down/Back = pitch UP),
    #     Thumbstick X = continuous jaw width (Right hand: Right=open / Left=grip;
    #                    Left hand: Left=open / Right=grip),
    #     Hold Index Trigger = Precision "Snail Mode" (arm: precision_scale, jaws & fingers: gripper_precision_scale),
    #     Click Thumbstick = smoothly home fingers to 0 deg (without moving jaw servo).
    # - "trigger_jaws":
    #     Index Trigger = continuous analog jaw width (squeeze closes),
    #     Thumbstick Y = sync finger pitch, Thumbstick X = differential finger roll.
    control_profile: ControlProfile = "joystick_precision"
    precision_scale: float = 0.35
    gripper_precision_scale: float = 0.2
    trigger_precision_threshold: float = 0.35

    # Thumbstick shaping & anti-crosstalk (prevents accidental finger twist while grasping).
    stick_deadzone: float = 0.14
    stick_axis_dominance_ratio: float = 2.0

    # PaXini jaw width bounds & continuous speed (mm).
    gripper_min_width_mm: float = 0.0
    gripper_max_width_mm: float = 102.0
    initial_gripper_width_mm: float = 102.0  # Starts open to match Robot.connect() auto-home & tare!
    gripper_speed_mm_s: float = 70.0
    gripper_max_step_mm: float = 6.0
    gripper_invert: bool = False
    gripper_requires_clutch: bool = False
    trigger_smoothing_alpha: float = 0.45
    trigger_deadzone: float = 0.02

    # PaXini rotating fingers bounds & continuous speed (deg).
    finger_min_deg: float = -158.0
    finger_max_deg: float = 158.0
    initial_left_finger_deg: float = 0.0
    initial_right_finger_deg: float = 0.0
    finger_speed_deg_s: float = 90.0
    finger_max_step_deg: float = 10.0
    finger_invert: bool = False
    finger_requires_clutch: bool = False
    finger_center_duration_s: float = 0.6
    double_tap_window_s: float = 0.35

    # Home pose & smooth homing duration (triggered by A/X button).
    home_q: list[float] | None = None
    home_duration_s: float = 1.2
    home_opens_gripper: bool = False  # Keep jaw width by default so held objects aren't dropped!

    # Pinocchio DLS IK parameters & safety slew-rate cap.
    ik_max_iter: int = 120
    ik_tolerance: float = 1e-4
    ik_step_size: float = 0.5
    ik_damping: float = 1e-4
    max_joint_step_rad: float = 0.12
    ik_position_tol_m: float = 5e-3
    ik_orientation_tol_rad: float = 0.05

    # MeshCat visual simulation of commanded 10-joint motion.
    enable_visualizer: bool = True
    visualizer_fps: float = 30.0
    open_browser: bool = True
    meshcat_zmq_url: str | None = None
