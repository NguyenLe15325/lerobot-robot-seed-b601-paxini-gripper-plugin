"""Base LeRobot Robot implementation for Seeed reBot B601 (6-DOF) + PaXini Tactile Gripper v2.0.0."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Literal, TypeVar

import numpy as np
from lerobot.cameras import CameraConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import MotorCalibration
from lerobot.processor import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from paxini_gripper.config import load_config as load_paxini_config
from paxini_gripper.controller import GripperController, GripperState
from paxini_gripper.drivers.feetech_bus import (
    FeetechBusError,
    FeetechSTSBus,
    SafetyLimitError,
)
from paxini_gripper.drivers.paxini_sensor import PaxiniHighSpeedSensor

try:
    from serial import SerialException
except ImportError:  # pragma: no cover
    SerialException = OSError  # type: ignore[misc, assignment]

from .gravity import compute_generalized_gravity, load_dynamics_model
from .mock_motorbridge import MockMotorBridgeController
from .tactile_image import TactileImageEncoding, TactileImageRenderer

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

TactileWrenchFrame = Literal["pad", "base"]
TactileFaultAction = Literal["hold", "disable"]

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)

URDF_ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

GRIPPER_WIDTH_KEY = "gripper.pos"
LEFT_FINGER_KEY = "left_finger.pos"
RIGHT_FINGER_KEY = "right_finger.pos"
GRIPPER_ACTION_KEYS: tuple[str, ...] = (
    GRIPPER_WIDTH_KEY,
    LEFT_FINGER_KEY,
    RIGHT_FINGER_KEY,
)

TACTILE_WRENCH_KEYS: tuple[str, ...] = (
    "tactile_left_fx",
    "tactile_left_fy",
    "tactile_left_fz",
    "tactile_left_tx",
    "tactile_left_ty",
    "tactile_left_tz",
    "tactile_right_fx",
    "tactile_right_fy",
    "tactile_right_fz",
    "tactile_right_tx",
    "tactile_right_ty",
    "tactile_right_tz",
    "tactile_tcp_fx",
    "tactile_tcp_fy",
    "tactile_tcp_fz",
    "tactile_tcp_tx",
    "tactile_tcp_ty",
    "tactile_tcp_tz",
)

TACTILE_COP_KEYS: tuple[str, ...] = (
    "tactile_left_cop_x",
    "tactile_left_cop_y",
    "tactile_left_cop_z",
    "tactile_right_cop_x",
    "tactile_right_cop_y",
    "tactile_right_cop_z",
    "tactile_healthy",
)

LONG_TIMEOUT_SEC = 0.1
MEDIUM_TIMEOUT_SEC = 0.01


def _looks_like_serial_port(port: str) -> bool:
    p = port.strip().lower()
    return p.startswith("com") or p.startswith("/dev/tty") or p.startswith("/dev/cu.")


@dataclass
class SeeedB601PaxiniFollowerConfigBase:
    """Base configuration for a 6-DOF Seeed reBot B601 arm + 3-DOF PaXini Tactile Gripper v2.0.0."""

    # CAN interface for the 6 arm joints (e.g., "can0" for SocketCAN).
    port: str = "can0"
    can_adapter: str = "socketcan"
    dm_serial_baud: int = 921600

    # Full offline mock mode for the 6-DOF arm (no CAN adapter required).
    mock_arm: bool = False

    disable_torque_on_disconnect: bool = True

    # Max relative step for arm joints in degrees (safety slew cap).
    max_relative_target: float | dict[str, float] | None = None

    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # 6 arm motors ONLY (stock Motor 7 is physically replaced by PaXini Tactile Gripper v2.0.0).
    motor_can_ids: dict[str, tuple[int, int]] = field(default_factory=dict)
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_directions: dict[str, float] = field(default_factory=dict)
    pos_vel_velocity: float | list[float] = field(default_factory=list)

    # Gravity-compensation feedforward added to MIT tau for the 6 RS arm joints.
    gravity_compensation: bool = False
    gravity_urdf_path: str | None = None

    # RobStride / arm motor MOS temperature protection thresholds (deg C).
    temp_alarm_threshold_c: float = 80.0
    temp_overheat_threshold_c: float = 100.0
    temp_emergency_disable_threshold_c: float = 135.0

    # --- PaXini Tactile Gripper v2.0.0 configuration ---
    gripper_config_path: str | None = None
    gripper_servo_port: str | None = None      # None -> use YAML ("auto")
    gripper_tactile_port: str | None = None    # None -> use YAML ("auto")
    gripper_mock: bool = False
    gripper_mock_object_width_mm: float | None = 45.0

    enable_tactile: bool = True
    tare_tactile_on_connect: bool = True
    tactile_tare_warn_threshold_n: float = 0.8

    # Safe startup homing: open jaws first -> center fingers to 0 deg -> tare tactile in free air.
    home_gripper_on_connect: bool = True
    startup_gripper_width_mm: float = 102.0
    startup_gripper_speed_ticks_s: int = 600   # Must be > 0 (Feetech 0 = unrestricted max!)

    # Optional runtime Feetech servo motion overrides (must be > 0 if specified).
    gripper_speed_ticks_s: int | None = None
    gripper_acc: int | None = None

    # Tactile fail-safe force guard on closing moves (hard-clamped <= hardware 8.0 N ceiling).
    force_guard: bool = True
    max_grasp_force_n: float = 5.0
    on_tactile_fault: TactileFaultAction | None = None  # None -> use YAML ("hold" or "disable")

    # Contact-aware closing feathering & anti-pumping latch (prevents limit-cycle oscillation
    # on elastic/compliant objects like water bottles or hot-glue sticks).
    contact_slowdown_force_n: float = 0.3
    contact_min_step_mm: float = 0.5
    contact_max_step_mm: float = 1.8
    contact_speed_ticks_s: int = 450               # Must be > 0 (Feetech 0 = unrestricted max!)
    force_guard_release_ratio: float = 0.5         # Hysteresis fraction of max_grasp_force_n
    force_guard_overshoot_ratio: float = 1.35      # Pull back to cur_w only on sharp peak overshoot

    # Per-tick gripper slew caps (mirroring max_relative_target for the arm).
    max_gripper_step_mm: float | None = 8.0
    max_finger_step_deg: float | None = 12.0

    # Feetech servo thermal & voltage monitoring thresholds (throttled warnings).
    gripper_temp_warn_c: float = 60.0
    gripper_min_voltage_v: float = 9.0
    gripper_max_voltage_v: float = 13.5

    # Disconnect behavior: keep held payload safe by default (do not unexpectedly drop).
    open_gripper_on_disconnect: bool = False
    reset_fingers_on_disconnect: bool = True
    disconnect_contact_threshold_n: float = 0.5

    # Non-blocking background USB recovery for FE-URT-1 servos, PaXini tactile board, and cameras.
    auto_reconnect_usb: bool = True
    usb_reconnect_interval_s: float = 1.5
    tactile_reconnect_stale_s: float = 1.5

    # --- Switchable LeRobot observation space ---
    include_tactile_wrench: bool = True
    tactile_wrench_frame: TactileWrenchFrame = "pad"
    include_tactile_cop: bool = False
    include_tactile_images: bool = False
    tactile_image_height: int = 128
    tactile_image_width: int = 64
    tactile_image_encoding: TactileImageEncoding = "rgb_force"
    tactile_image_max_force_n: float = 0.5
    include_arm_vel_torque: bool = False


class SeeedB601PaxiniFollowerBase(Robot):
    """Base Robot class composing the 6-DOF Seeed B601 arm and 3-DOF PaXini Tactile Gripper v2.0.0."""

    motor_type: str = ""
    supports_position_hold: bool = True

    def __init__(self, config: SeeedB601PaxiniFollowerConfigBase) -> None:
        super().__init__(config)
        self.config = config
        self.bus: Any = None
        self.motors: dict[str, Any] = {}
        self.motor_names: list[str] = list(config.motor_can_ids.keys())

        self.gripper: GripperController | None = None
        self._last_gripper_state: GripperState | None = None
        self._obs_fresh_for_action: bool = False
        self._last_gripper_cmd_mm: float = float(config.startup_gripper_width_mm)
        self._last_left_finger_cmd_deg: float = 0.0
        self._last_right_finger_cmd_deg: float = 0.0
        self._force_guard_active: bool = False
        self._force_guard_latched: bool = False
        self._force_guard_hold_mm: float | None = None
        self._force_guard_req_anchor_mm: float | None = None
        self._tactile_fault_active: bool = False
        self._last_gripper_health_warn_t: float = 0.0
        self._gripper_bus_lost: bool = False
        self._consecutive_gripper_errors: int = 0
        self._consecutive_arm_send_errors: int = 0
        self._last_arm_fault_warn_t: float = 0.0

        # Non-blocking background USB recovery state (FE-URT-1, PaXini board, USB cameras).
        self._recovery_lock = threading.RLock()
        self._recovery_stop_event = threading.Event()
        self._gripper_bus_recovery_thread: threading.Thread | None = None
        self._tactile_recovery_thread: threading.Thread | None = None
        self._camera_recovery_threads: dict[str, threading.Thread] = {}
        self._camera_lost: set[str] = set()
        self._last_camera_frames: dict[str, Any] = {}
        self._gripper_servo_port_cfg: str = "auto"
        self._gripper_tactile_port_cfg: str = "auto"
        self._gripper_should_enable_torque: bool = True
        self._tactile_unhealthy_since: float | None = None

        self._in_safe_zero = False
        self._emergency_disable_requested = False
        self._skip_safe_zero_on_disconnect = False

        # Joint-name -> URDF q_idx mapping for gravity compensation.
        self._gravity_arm_pairing: dict[str, int] | None = None
        self._gravity_gripper_qidx: dict[str, int] = {}

        # Optional fast 2D tactile image renderer.
        self._tactile_renderer: TactileImageRenderer | None = (
            TactileImageRenderer(
                height=config.tactile_image_height,
                width=config.tactile_image_width,
                encoding=config.tactile_image_encoding,
                max_force_n=config.tactile_image_max_force_n,
            )
            if config.include_tactile_images
            else None
        )

        self.cameras = make_cameras_from_configs(config.cameras)

    # ------------------------------------------------------------------
    # Properties & LeRobot Feature Schema
    # ------------------------------------------------------------------
    @property
    def _arm_action_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.motor_names}

    @property
    def _gripper_action_ft(self) -> dict[str, type]:
        return {key: float for key in GRIPPER_ACTION_KEYS}

    @property
    def _motors_obs_ft(self) -> dict[str, type]:
        features: dict[str, type] = {}
        for motor in self.motor_names:
            features[f"{motor}.pos"] = float
            if self.config.include_arm_vel_torque:
                features[f"{motor}.vel"] = float
                features[f"{motor}.torque"] = float
        for key in GRIPPER_ACTION_KEYS:
            features[key] = float
        return features

    @property
    def _tactile_obs_ft(self) -> dict[str, type | tuple[int, int, int]]:
        features: dict[str, type | tuple[int, int, int]] = {}
        if self.config.include_tactile_wrench:
            for key in TACTILE_WRENCH_KEYS:
                features[key] = float
        if self.config.include_tactile_cop:
            for key in TACTILE_COP_KEYS:
                features[key] = float
        if self.config.include_tactile_images:
            img_shape = (self.config.tactile_image_height, self.config.tactile_image_width, 3)
            features["tactile_left_img"] = img_shape
            features["tactile_right_img"] = img_shape
        return features

    @property
    def _cameras_ft(self) -> dict[str, tuple[int, int, int]]:
        features: dict[str, tuple[int, int, int]] = {}
        for cam_name, cam_obj in self.cameras.items():
            cfg = self.config.cameras[cam_name]
            h = getattr(cam_obj, "height", None) or cfg.height
            w = getattr(cam_obj, "width", None) or cfg.width
            if getattr(cfg, "use_rgb", True):
                features[cam_name] = (h, w, 3)
            if getattr(cfg, "use_depth", False):
                features[f"{cam_name}_depth"] = (h, w, 1)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_obs_ft, **self._tactile_obs_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {**self._arm_action_ft, **self._gripper_action_ft}

    @property
    def is_connected(self) -> bool:
        return (
            self.bus is not None
            and self.gripper is not None
            and all(
                cam.is_connected or (cam_key in self._camera_lost)
                for cam_key, cam in self.cameras.items()
            )
        )

    @property
    def is_calibrated(self) -> bool:
        return bool(self.calibration)

    @property
    def last_gripper_state(self) -> GripperState | None:
        """Most recent full PaXini GripperState (including lossless 239x3 taxels & servo telemetry)."""
        return self._last_gripper_state

    @property
    def force_guard_active(self) -> bool:
        """True if the most recent jaw closing command was clamped by tactile force/jam protection."""
        return self._force_guard_active

    @property
    def tactile_fault_active(self) -> bool:
        """True if tactile sensors are unhealthy/disconnected while enabled."""
        return self._tactile_fault_active

    @property
    def gripper_bus_lost(self) -> bool:
        """True while the Feetech FE-URT-1 servo USB bus is disconnected / recovering."""
        return self._gripper_bus_lost

    @property
    def lost_cameras(self) -> tuple[str, ...]:
        """Sorted names of cameras currently disconnected and awaiting background USB recovery."""
        return tuple(sorted(self._camera_lost))

    def _add_motors_to_bus(self) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Connection, Calibration & Gripper Safe Startup
    # ------------------------------------------------------------------
    def _validate_gripper_runtime_settings(self) -> None:
        if self.config.startup_gripper_speed_ticks_s <= 0:
            raise ValueError(
                "startup_gripper_speed_ticks_s must be > 0 (0 means unrestricted max speed on Feetech STS)."
            )
        if self.config.gripper_speed_ticks_s is not None and self.config.gripper_speed_ticks_s <= 0:
            raise ValueError(
                "gripper_speed_ticks_s must be > 0 (0 means unrestricted max speed on Feetech STS)."
            )
        if self.config.gripper_acc is not None and self.config.gripper_acc <= 0:
            raise ValueError(
                "gripper_acc must be > 0 (0 means unrestricted max acceleration on Feetech STS)."
            )
        if self.config.contact_speed_ticks_s <= 0:
            raise ValueError(
                "contact_speed_ticks_s must be > 0 (0 means unrestricted max speed on Feetech STS)."
            )

    def _connect_arm_bus(self) -> None:
        if self.config.mock_arm:
            logger.info("Connecting MOCK 6-DOF B601 arm bus (no physical CAN adapter)...")
            self.bus = MockMotorBridgeController(channel=self.config.port)
        else:
            from motorbridge import Controller as MotorBridgeController

            logger.info("Connecting arm on %s (adapter=%s)...", self.config.port, self.config.can_adapter)
            if self.config.can_adapter == "damiao":
                self.bus = MotorBridgeController.from_dm_serial(
                    serial_port=self.config.port,
                    baud=self.config.dm_serial_baud,
                )
            elif self.config.can_adapter == "robstride":
                raise NotImplementedError(
                    "RobStride dedicated USB-to-CAN adapter is not yet supported in motorbridge Python SDK."
                )
            else:
                self.bus = MotorBridgeController(channel=self.config.port)

        self._add_motors_to_bus()

    def _connect_gripper(self, *, enable_torque: bool, run_home_and_tare: bool) -> None:
        self._validate_gripper_runtime_settings()

        g_cfg = load_paxini_config(self.config.gripper_config_path)
        if self.config.gripper_servo_port is not None:
            g_cfg.servos.port = self.config.gripper_servo_port
        if self.config.gripper_tactile_port is not None:
            g_cfg.tactile.port = self.config.gripper_tactile_port
        if self.config.on_tactile_fault is not None:
            g_cfg.control.on_tactile_fault = self.config.on_tactile_fault

        # Defer tactile tare until AFTER opening jaws & centering fingers so pads are untouched.
        g_cfg.tactile.tare_on_connect = False
        g_cfg.validate()

        # Preserve configured port strings ("auto" or explicit COM/tty) for background USB recovery.
        self._gripper_servo_port_cfg = str(g_cfg.servos.port)
        self._gripper_tactile_port_cfg = str(g_cfg.tactile.port)
        self._gripper_should_enable_torque = bool(enable_torque)
        self._tactile_unhealthy_since = None

        ctrl = GripperController(
            config=g_cfg,
            mock=self.config.gripper_mock,
            enable_tactile=self.config.enable_tactile,
            enable_torque_on_connect=enable_torque,
            mock_object_width_mm=self.config.gripper_mock_object_width_mm,
        )

        # Protect serial CAN bridges from PaXini USB auto-discovery probing.
        if (
            not self.config.mock_arm
            and _looks_like_serial_port(self.config.port)
            and isinstance(ctrl.sensor, PaxiniHighSpeedSensor)
        ):
            ctrl.sensor._exclude_ports.add(self.config.port)

        # Connects FE-URT-1, verifies single-turn [0, 4095] EEPROM limits BEFORE torque-on,
        # sets torque limits, and starts the PaXini background tactile stream.
        ctrl.connect(enable_torque=enable_torque)
        self.gripper = ctrl

        try:
            if run_home_and_tare and enable_torque and self.config.home_gripper_on_connect:
                spd = int(self.config.startup_gripper_speed_ticks_s)
                open_w = float(self.config.startup_gripper_width_mm)
                logger.info(
                    "Homing PaXini gripper: opening jaws to %.1f mm, then centering fingers to 0.0 deg...",
                    open_w,
                )
                # Step 1: Open jaws first (always safe, creates full clearance for finger rotation).
                ctrl.set_width(open_w, speed=spd, wait=True, timeout_s=5.0, force_guard=False)
                # Step 2: Center both fingers to 0.0 deg (computed from live EEPROM midpoints).
                ctrl.set_finger_angles(0.0, 0.0, speed=spd, wait=True, timeout_s=4.0)

            if (
                run_home_and_tare
                and self.config.enable_tactile
                and self.config.tare_tactile_on_connect
                and ctrl.sensor is not None
            ):
                # Wait briefly for first live tactile frame before checking baseline & taring.
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if ctrl.is_tactile_healthy():
                        break
                    time.sleep(0.02)
                tf = ctrl.get_tactile()
                max_pre = max(tf.left.normal_force_n, tf.right.normal_force_n)
                if max_pre > self.config.tactile_tare_warn_threshold_n:
                    logger.warning(
                        "PaXini tactile pads appear loaded before startup tare "
                        "(left=%.2f N, right=%.2f N > %.2f N). Verify pads are untouched!",
                        tf.left.normal_force_n,
                        tf.right.normal_force_n,
                        self.config.tactile_tare_warn_threshold_n,
                    )
                ctrl.tare_tactile()

            st = ctrl.get_state()
            self._last_gripper_state = st
            self._last_gripper_cmd_mm = float(st.width_mm)
            self._last_left_finger_cmd_deg = float(st.left_finger_deg)
            self._last_right_finger_cmd_deg = float(st.right_finger_deg)
            self._force_guard_active = False
            self._force_guard_latched = False
            self._force_guard_hold_mm = None
            self._force_guard_req_anchor_mm = None
            self._tactile_fault_active = bool(self.config.enable_tactile and not st.tactile_healthy)
            self._gripper_bus_lost = False
            self._consecutive_gripper_errors = 0
            self._consecutive_arm_send_errors = 0
        except Exception:
            try:
                ctrl.close(disable_torque=True)
            except Exception:
                pass
            self.gripper = None
            raise

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        self._recovery_stop_event.clear()
        self._camera_lost.clear()
        self._last_camera_frames.clear()
        self._tactile_unhealthy_since = None

        try:
            self._connect_arm_bus()

            if not self.is_calibrated and calibrate and not self.config.mock_arm:
                logger.info(
                    "No calibration file found for id '%s'; starting 6-DOF arm calibration.",
                    self.id,
                )
                self.calibrate()
                self._skip_safe_zero_on_disconnect = False

            for cam in self.cameras.values():
                cam.connect()

            # Connect & home PaXini gripper and load gravity URDF BEFORE enabling the arm!
            # Gripper homing + tactile tare blocks for several seconds with zero arm CAN
            # traffic, which otherwise trips RS-06 CAN watchdogs (e.g. can_timeout=4000 ->
            # ~200 ms) and leaves Motors 1-3 disabled with zero torque before teleop starts.
            self._connect_gripper(
                enable_torque=bool(calibrate),
                run_home_and_tare=bool(calibrate),
            )
            self._build_gravity_pairing()

            # Configure & enable arm motors LAST so control frames begin immediately.
            self.configure()
            logger.info("%s connected.", self)
        except Exception:
            self._cleanup_partial_connect()
            raise

    def _cleanup_partial_connect(self) -> None:
        if self.gripper is not None:
            try:
                self.gripper.close(disable_torque=True)
            except Exception:
                pass
            self.gripper = None
        for cam in self.cameras.values():
            if cam.is_connected:
                try:
                    cam.disconnect()
                except Exception:
                    pass
        if self.bus is not None:
            for motor in self.motors.values():
                try:
                    motor.disable()
                    motor.close()
                except Exception:
                    pass
            try:
                self.bus.close()
            except Exception:
                pass
            self.bus = None
            self.motors.clear()

    def calibrate(self) -> None:
        """Calibrate the 6 B601 arm motors' zero position (PaXini servos use assembly EEPROM)."""
        self._skip_safe_zero_on_disconnect = True
        if self.calibration:
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, "
                f"or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info("Using calibration file associated with id %s", self.id)
                return

        logger.info("\nRunning 6-DOF arm calibration for %s", self)
        self.bus.disable_all()

        print(
            "\nCalibration: Set B601-RS Arm Zero Position (6 Arm Joints)\n"
            "Please MANUALLY move the 6-DOF arm to its ZERO POSITION (default sit-down pose).\n"
            "Note: The PaXini Tactile Gripper uses assembly-calibrated Feetech EEPROM limits and\n"
            "does not require LeRobot zero calibration.\n"
        )
        input("Press ENTER when ready...")

        for motor in self.motors.values():
            motor.set_zero_position()
            time.sleep(LONG_TIMEOUT_SEC)

        logger.info("Arm 6-DOF zero position set.")
        self.calibration = {}
        for motor_name, (send_id, _recv_id) in self.config.motor_can_ids.items():
            self.calibration[motor_name] = MotorCalibration(
                id=send_id,
                drive_mode=0,
                homing_offset=0,
                range_min=-90,
                range_max=90,
            )
        self._save_calibration()
        print(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        """Configure all 6 arm motors to their operating mode and enable arm torque."""
        if self.config.mock_arm:
            self.bus.disable_all()
            for motor in self.motors.values():
                motor.clear_error()
                motor.ensure_mode("MIT" if self.motor_type == "rs" else "POS_VEL")
            self.bus.enable_all()
            if self.motor_type == "rs":
                for motor_name, motor in self.motors.items():
                    kd = float(getattr(self.config, "mit_kd", {}).get(motor_name, 2.0))
                    motor.send_mit(0.0, 0.0, 0.0, min(kd, 3.0), 0.0)
            return

        from motorbridge import Mode as MotorBridgeMode

        # Clear any latched motor faults (e.g. prior CAN watchdog timeout) before mode switch.
        for motor_name, motor in self.motors.items():
            try:
                motor.clear_error()
            except Exception as exc:
                logger.warning("clear_error failed for %s: %s", motor_name, exc)

        self.bus.disable_all()
        if self.motor_type == "rs":
            # Match motorbridge CLI sequencing: some RobStride firmwares ignore
            # run_mode writes sent immediately after disable.
            time.sleep(0.06)

        num_retry = 9
        target_mode = MotorBridgeMode.MIT if self.motor_type == "rs" else MotorBridgeMode.POS_VEL
        for motor_name, motor in self.motors.items():
            for attempt in range(num_retry + 1):
                try:
                    motor.ensure_mode(target_mode)
                    if self.motor_type == "rs" and hasattr(motor, "robstride_get_param_i8"):
                        time.sleep(0.02)
                        actual_mode = motor.robstride_get_param_i8(0x7005, 200)
                        if actual_mode != 0:
                            raise RuntimeError(f"RobStride run_mode readback {actual_mode} != 0 (MIT)")
                    break
                except Exception as exc:
                    if attempt == num_retry:
                        raise exc
                    time.sleep(MEDIUM_TIMEOUT_SEC)
            logger.info("%s ensure mode %s", motor_name, target_mode)

        self.bus.enable_all()

        if self.motor_type == "rs":
            time.sleep(0.02)
            # Send an immediate zero-kp damping keepalive so RS-06 CAN watchdogs start fresh
            # right as connect() returns and live motor status/fault telemetry is populated.
            for motor_name, motor in self.motors.items():
                kd = float(getattr(self.config, "mit_kd", {}).get(motor_name, 2.0))
                motor.send_mit(0.0, 0.0, 0.0, min(kd, 3.0), 0.0)
            try:
                self.bus.poll_feedback_once()
            except Exception:
                pass
            for motor_name, motor in self.motors.items():
                st = motor.get_state()
                if st is not None:
                    fault_code = int(getattr(st, "fault_code", 0))
                    status_code = int(getattr(st, "status_code", 2))
                    if fault_code != 0 or status_code == 0:
                        logger.warning(
                            "[ARM ENABLE CHECK] %s reported status_code=%d, fault_code=0x%X after enable_all()",
                            motor_name,
                            status_code,
                            fault_code,
                        )

    def disable_torque(self) -> None:
        """Disable torque on both the 6 arm motors and the 3 PaXini gripper servos."""
        if self.bus is None and self.gripper is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self._gripper_should_enable_torque = False
        if self.bus is not None:
            try:
                self.bus.disable_all()
            except Exception as exc:
                logger.warning("bus.disable_all() failed during disable_torque: %s", exc)
        if self.gripper is not None and not self._gripper_bus_lost:
            try:
                self.gripper.set_torque(False)
            except Exception as exc:
                logger.warning("gripper.set_torque(False) failed during disable_torque: %s", exc)
        logger.info("%s torque disabled (arm + gripper).", self)

    # ------------------------------------------------------------------
    # Safety Monitoring (Arm MOS Temperatures + Gripper Servo Health)
    # ------------------------------------------------------------------
    def _read_motor_temperatures(self) -> dict[str, float]:
        for motor in self.motors.values():
            motor.request_feedback()
        try:
            self.bus.poll_feedback_once()
        except Exception:
            logger.warning("Temperature check poll feedback failed.")

        temps: dict[str, float] = {}
        now = time.monotonic()
        fault_msgs: list[str] = []
        for motor_name, motor in self.motors.items():
            state = motor.get_state()
            if state is not None:
                temps[motor_name] = float(state.t_mos)
                if self.motor_type == "rs" and not self.config.mock_arm:
                    fault_code = int(getattr(state, "fault_code", 0))
                    status_code = int(getattr(state, "status_code", 2))
                    if fault_code != 0 or status_code == 0:
                        fault_msgs.append(
                            f"{motor_name}(status={status_code}, fault=0x{fault_code:X})"
                        )
        if fault_msgs and (now - self._last_arm_fault_warn_t) >= 2.0:
            self._last_arm_fault_warn_t = now
            logger.warning(
                "[ARM MOTOR FAULT/DISABLED] %s — motor may have tripped CAN watchdog or fault.",
                ", ".join(fault_msgs),
            )
        return temps

    def _check_motor_temperatures(
        self,
        alarm_threshold_c: float,
        overheat_threshold_c: float,
        context: str = "",
    ) -> dict[str, float]:
        temperatures = self._read_motor_temperatures()
        label = f" in {context}" if context else ""
        for motor_name, temp_c in temperatures.items():
            if temp_c > alarm_threshold_c:
                logger.warning(
                    "[HIGH TEMP] %s t_mos=%.2fC > %.2fC",
                    motor_name,
                    temp_c,
                    alarm_threshold_c,
                )
            if temp_c > overheat_threshold_c:
                logger.error(
                    "Overheat detected%s: %s t_mos=%.2fC > %.2fC.",
                    label,
                    motor_name,
                    temp_c,
                    overheat_threshold_c,
                )
                raise KeyboardInterrupt("Overheat detected")
        return temperatures

    def _check_gripper_health(self, st: GripperState) -> None:
        now = time.monotonic()
        if now - self._last_gripper_health_warn_t < 2.0:
            return
        servos = (
            ("gripper_sts3250", st.gripper_servo),
            ("left_finger_sts3215", st.left_servo),
            ("right_finger_sts3215", st.right_servo),
        )
        warned = False
        for label, telem in servos:
            if telem.temperature_c >= self.config.gripper_temp_warn_c:
                logger.warning(
                    "[GRIPPER HIGH TEMP] %s temp=%dC >= %.1fC",
                    label,
                    telem.temperature_c,
                    self.config.gripper_temp_warn_c,
                )
                warned = True
            if (
                telem.voltage_v > 0.1
                and (
                    telem.voltage_v < self.config.gripper_min_voltage_v
                    or telem.voltage_v > self.config.gripper_max_voltage_v
                )
            ):
                logger.warning(
                    "[GRIPPER VOLTAGE] %s voltage=%.1fV outside [%.1f, %.1f]V",
                    label,
                    telem.voltage_v,
                    self.config.gripper_min_voltage_v,
                    self.config.gripper_max_voltage_v,
                )
                warned = True
        if self.config.enable_tactile and not st.tactile_healthy:
            logger.warning("[TACTILE FAULT] PaXini tactile stream is stale or disconnected!")
            warned = True
        if warned:
            self._last_gripper_health_warn_t = now

    # ------------------------------------------------------------------
    # RS Gravity Compensation (Combined B601-RS + PaXini v2 URDF)
    # ------------------------------------------------------------------
    def _build_gravity_pairing(self) -> None:
        """Explicitly pair the 6 arm motors to URDF joint1..joint6 and track gripper joint indices."""
        self._gravity_arm_pairing = None
        self._gravity_gripper_qidx = {}

        if not (self.config.gravity_compensation and self.motor_type == "rs"):
            return
        urdf = self.config.gravity_urdf_path
        if not urdf:
            logger.warning("gravity_urdf_path not set; gravity compensation disabled.")
            return

        model = load_dynamics_model(urdf_path=urdf)
        pairing: dict[str, int] = {}
        for motor_name, urdf_joint in zip(ARM_JOINT_NAMES, URDF_ARM_JOINT_NAMES):
            if motor_name not in self.motors:
                continue
            qi = model.joint_q_idx.get(urdf_joint)
            if qi is None:
                logger.warning(
                    "URDF joint %r not found in %s; gravity compensation disabled.",
                    urdf_joint,
                    urdf,
                )
                return
            pairing[motor_name] = qi

        if len(pairing) != len(self.motors):
            logger.warning(
                "Gravity pairing count mismatch (%d vs %d motors); gravity compensation disabled.",
                len(pairing),
                len(self.motors),
            )
            return

        self._gravity_arm_pairing = pairing
        for g_joint in (
            "left_slider_joint",
            "right_slider_joint",
            "left_finger_joint",
            "right_finger_joint",
        ):
            if g_joint in model.joint_q_idx:
                self._gravity_gripper_qidx[g_joint] = model.joint_q_idx[g_joint]

    def _gravity_feedforward(self) -> dict[str, float]:
        """Compute per-arm-motor gravity feedforward torque (N*m) using live arm + PaXini state."""
        pairing = self._gravity_arm_pairing
        if not pairing:
            return {}
        model = load_dynamics_model(urdf_path=self.config.gravity_urdf_path)
        q = np.zeros(model.nq, dtype=float)
        for motor_name, qi in pairing.items():
            motor = self.motors.get(motor_name)
            if motor is None:
                continue
            state = motor.get_state()
            if state is not None:
                q[qi] = float(state.pos)

        # Feed live PaXini jaw width & finger angles so distal CoM shifts are reflected in g(q).
        st = self._last_gripper_state
        if st is not None:
            slide_m = float(st.slide_m)
            if "left_slider_joint" in self._gravity_gripper_qidx:
                q[self._gravity_gripper_qidx["left_slider_joint"]] = slide_m
            if "right_slider_joint" in self._gravity_gripper_qidx:
                q[self._gravity_gripper_qidx["right_slider_joint"]] = slide_m
            if "left_finger_joint" in self._gravity_gripper_qidx:
                q[self._gravity_gripper_qidx["left_finger_joint"]] = float(st.left_finger_rad)
            if "right_finger_joint" in self._gravity_gripper_qidx:
                q[self._gravity_gripper_qidx["right_finger_joint"]] = float(st.right_finger_rad)

        tau = compute_generalized_gravity(model=model, q=q)
        return {name: float(tau[qi]) for name, qi in pairing.items()}

    # ------------------------------------------------------------------
    # Two-Stage Arm Safe Zero
    # ------------------------------------------------------------------
    def safe_zero(self, step_interval_s: float = 0.02, exit_on_complete: bool = True) -> None:
        """Move the 6 arm joints safely back to zero in two stages: (1,4,5,6) then (2,3)."""
        if self.bus is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if self._in_safe_zero:
            logger.warning("safe_zero skipped: already running.")
            return
        if step_interval_s < 0.0:
            raise ValueError("step_interval_s must be >= 0")

        self._in_safe_zero = True
        try:
            id_to_joint: dict[int, str] = {
                send_id: motor_name
                for motor_name, (send_id, _) in self.config.motor_can_ids.items()
            }
            stage_1 = [id_to_joint[i] for i in (1, 4, 5, 6) if i in id_to_joint]
            stage_2 = [id_to_joint[i] for i in (2, 3) if i in id_to_joint]
            if not (stage_1 or stage_2):
                logger.warning("safe_zero skipped: no arm joints mapped to CAN IDs 1-6.")
                return

            def _read_motor_deg(joint_name: str) -> float:
                motor = self.motors.get(joint_name)
                if motor is None:
                    raise RuntimeError(f"safe_zero failed: motor '{joint_name}' not found")
                max_retry = 10
                for attempt in range(1, max_retry + 1):
                    try:
                        motor.request_feedback()
                        self.bus.poll_feedback_once()
                    except Exception:
                        pass
                    state = motor.get_state()
                    if state is not None:
                        return math.degrees(state.pos)
                    if attempt < max_retry:
                        time.sleep(MEDIUM_TIMEOUT_SEC)
                raise RuntimeError(f"safe_zero failed: unable to read state for '{joint_name}'")

            def _interp_to_zero(active_starts: dict[str, float], hold_joints: dict[str, float]) -> bool:
                if not active_starts:
                    return False
                max_delta_deg = max((abs(v) for v in active_starts.values()), default=0.0)
                frames = max(1, math.ceil(max_delta_deg * 2.0))
                em_limit = self.config.temp_emergency_disable_threshold_c
                for frame in range(1, frames + 1):
                    temperatures = self._read_motor_temperatures()
                    for motor_name, temp_c in temperatures.items():
                        if temp_c > em_limit:
                            logger.error(
                                "Auto-disable on overtemperature during safe_zero: %s t_mos=%.2fC > %.2fC.",
                                motor_name,
                                temp_c,
                                em_limit,
                            )
                            self._emergency_disable_requested = True
                            self.disable_torque()
                            return True

                    ratio = frame / frames
                    action: RobotAction = {}
                    for joint, start in hold_joints.items():
                        d = self.config.joint_directions.get(joint, 1.0) or 1.0
                        action[f"{joint}.pos"] = start / d
                    for joint, start in active_starts.items():
                        d = self.config.joint_directions.get(joint, 1.0) or 1.0
                        action[f"{joint}.pos"] = (start * (1.0 - ratio)) / d
                    self.send_action(action)
                    if step_interval_s > 0.0:
                        time.sleep(step_interval_s)
                return False

            stage_1_start = {joint: _read_motor_deg(joint) for joint in stage_1}
            stage_2_start = {joint: _read_motor_deg(joint) for joint in stage_2}

            logger.info("safe_zero stage1 start: joints=%s", stage_1)
            if _interp_to_zero(stage_1_start, stage_2_start):
                return

            logger.info("safe_zero stage2 start: joints=%s", stage_2)
            if _interp_to_zero(stage_2_start, {joint: 0.0 for joint in stage_1}):
                return

            # Active settle hold (keeps RS-06 CAN watchdog fed instead of dead sleep).
            if not self.config.mock_arm:
                zero_action: RobotAction = {f"{joint}.pos": 0.0 for joint in self.motor_names}
                hold_steps = max(1, int(round(0.5 / max(step_interval_s, 0.02))))
                for _ in range(hold_steps):
                    self.send_action(zero_action)
                    if step_interval_s > 0.0:
                        time.sleep(step_interval_s)

            # Verify joints actually reached near zero instead of silently claiming success.
            try:
                self.bus.poll_feedback_once()
            except Exception:
                pass
            unfinished: list[str] = []
            for joint in stage_1 + stage_2:
                st = self.motors[joint].get_state()
                if st is not None:
                    deg = math.degrees(st.pos)
                    if abs(deg) > 10.0:
                        unfinished.append(f"{joint}={deg:.1f}deg")
            if unfinished:
                logger.warning(
                    "safe_zero finished with joints not at zero (%s) — arm may be stalled or disabled!",
                    ", ".join(unfinished),
                )
            else:
                logger.info("safe_zero done.")
            if exit_on_complete:
                raise KeyboardInterrupt("safe_zero completed")
        finally:
            self._in_safe_zero = False

    def _call_gripper_io(self, label: str, fn: Callable[[], _T]) -> tuple[bool, _T | None]:
        """Run a Feetech gripper I/O call with 1-shot retry and graceful USB-drop isolation.

        Never lets a dropped gripper serial packet or USB reset crash the 6-DOF arm mid-air.
        When `auto_reconnect_usb=True`, launches a non-blocking background recovery thread.
        """
        if self._gripper_bus_lost:
            return False, None

        for attempt in range(2):
            try:
                res = fn()
                self._consecutive_gripper_errors = 0
                return True, res
            except (SerialException, OSError) as exc:
                self._gripper_bus_lost = True
                logger.error(
                    "[GRIPPER USB LOST] %s failed (%s). Freezing gripper I/O and keeping 6-DOF arm alive%s.",
                    label,
                    exc,
                    " — attempting background USB recovery"
                    if self.config.auto_reconnect_usb
                    else " so you can safely park the arm and press Ctrl+C",
                )
                self._ensure_gripper_bus_recovery_thread()
                return False, None
            except FeetechBusError as exc:
                if attempt == 0:
                    continue
                self._consecutive_gripper_errors += 1
                if self._consecutive_gripper_errors >= 5:
                    self._gripper_bus_lost = True
                    logger.error(
                        "[GRIPPER BUS LOST] %s failed %d consecutive ticks (%s). Freezing gripper I/O "
                        "and keeping 6-DOF arm alive%s.",
                        label,
                        self._consecutive_gripper_errors,
                        exc,
                        " — attempting background USB recovery"
                        if self.config.auto_reconnect_usb
                        else "",
                    )
                    self._ensure_gripper_bus_recovery_thread()
                else:
                    logger.warning(
                        "[GRIPPER GLITCH] %s dropped after retry (%d/5): %s",
                        label,
                        self._consecutive_gripper_errors,
                        exc,
                    )
                return False, None
        return False, None

    # ------------------------------------------------------------------
    # Non-Blocking Background USB Recovery (FE-URT-1, PaXini Board, Cameras)
    # ------------------------------------------------------------------
    def _ensure_gripper_bus_recovery_thread(self) -> None:
        if not self.config.auto_reconnect_usb or self._recovery_stop_event.is_set():
            return
        with self._recovery_lock:
            if self.gripper is None:
                return
            t = self._gripper_bus_recovery_thread
            if t is not None and t.is_alive():
                return
            t = threading.Thread(
                target=self._gripper_bus_recovery_loop,
                name="b601-paxini-servo-recovery",
                daemon=True,
            )
            self._gripper_bus_recovery_thread = t
            t.start()

    def _gripper_bus_recovery_loop(self) -> None:
        gripper = self.gripper
        if gripper is None:
            return
        # Close stale handle first so Windows releases the COM port before replug.
        try:
            gripper.bus.close()
        except Exception:
            pass

        interval = max(0.05, float(self.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self._recovery_stop_event.is_set() and self._gripper_bus_lost:
            if self._recovery_stop_event.wait(timeout=wait_s):
                return
            wait_s = interval
            if self._try_reconnect_gripper_bus_once():
                return

    def _try_reconnect_gripper_bus_once(self) -> bool:
        gripper = self.gripper
        if gripper is None or self._recovery_stop_event.is_set():
            return False

        s_cfg = gripper.cfg.servos
        is_real_bus = isinstance(gripper.bus, FeetechSTSBus)
        cand_bus: Any = (
            FeetechSTSBus(
                port=self._gripper_servo_port_cfg,
                baudrate=s_cfg.baudrate,
                timeout_s=s_cfg.timeout_s,
            )
            if is_real_bus
            else gripper.bus
        )
        servo_map = (
            ("gripper", s_cfg.gripper),
            ("left_finger", s_cfg.left_finger),
            ("right_finger", s_cfg.right_finger),
        )
        try:
            cand_bus.connect()
            # Re-verify single-turn [0, 4095] EEPROM safety on ALL 3 servos before torque-on!
            eeprom_infos = {}
            for name, sc in servo_map:
                eeprom_infos[name] = cand_bus.verify_single_turn_safety(
                    sc.id,
                    tolerance_ticks=s_cfg.startup_position_tolerance_ticks,
                    require_non_wrapping=s_cfg.require_non_wrapping_eeprom,
                )

            tg = cand_bus.read_telemetry(s_cfg.gripper.id)
            tl = cand_bus.read_telemetry(s_cfg.left_finger.id)
            tr = cand_bus.read_telemetry(s_cfg.right_finger.id)
            cur_w = float(gripper.kin.tick_to_width_mm(tg.position_tick))
            cur_l = float(gripper.kin.tick_to_finger_deg("left", tl.position_tick))
            cur_r = float(gripper.kin.tick_to_finger_deg("right", tr.position_tick))

            with self._recovery_lock:
                if (
                    self._recovery_stop_event.is_set()
                    or self.gripper is not gripper
                    or self._emergency_disable_requested
                ):
                    if is_real_bus:
                        try:
                            cand_bus.close()
                        except Exception:
                            pass
                    return False

                want_torque = bool(
                    self._gripper_should_enable_torque
                    and not (
                        self._tactile_fault_active
                        and gripper.cfg.control.on_tactile_fault == "disable"
                    )
                )
                for _, sc in servo_map:
                    cand_bus.set_torque_limit(sc.id, s_cfg.default_torque_limit)
                    cand_bus.set_torque_enable(sc.id, want_torque)

                gripper.bus = cand_bus
                gripper.eeprom_info.update(eeprom_infos)
                gripper._torque_enabled = want_torque
                gripper._connected = True
                if (
                    is_real_bus
                    and isinstance(gripper.sensor, PaxiniHighSpeedSensor)
                    and getattr(cand_bus, "port", None)
                ):
                    gripper.sensor._exclude_ports.add(cand_bus.port)

                # Sync to live physical pose (never auto-open/drop a held object on reconnect!).
                self._last_gripper_cmd_mm = cur_w
                self._last_left_finger_cmd_deg = cur_l
                self._last_right_finger_cmd_deg = cur_r
                self._clear_force_guard_latch()
                self._obs_fresh_for_action = False
                self._consecutive_gripper_errors = 0
                self._gripper_bus_lost = False

            logger.info(
                "[GRIPPER RECOVERED] Reconnected Feetech FE-URT-1 on %s "
                "(width=%.1f mm, L=%.1f deg, R=%.1f deg, torque=%s).",
                getattr(cand_bus, "port", "mock"),
                cur_w,
                cur_l,
                cur_r,
                want_torque,
            )
            return True
        except SafetyLimitError as exc:
            logger.error(
                "[GRIPPER RECOVERY BLOCKED] Single-turn EEPROM safety check failed: %s — refusing torque.",
                exc,
            )
            if is_real_bus:
                try:
                    cand_bus.close()
                except Exception:
                    pass
            return False
        except Exception as exc:
            logger.debug("Feetech FE-URT-1 reconnect attempt failed: %s", exc)
            if is_real_bus:
                try:
                    cand_bus.close()
                except Exception:
                    pass
            return False

    def _maybe_start_tactile_recovery(self, tactile_healthy: bool) -> None:
        if not self.config.enable_tactile or self.gripper is None or self.gripper.sensor is None:
            return
        if tactile_healthy:
            self._tactile_unhealthy_since = None
            self._tactile_fault_active = False
            return

        self._tactile_fault_active = True
        now = time.monotonic()
        if self._tactile_unhealthy_since is None:
            self._tactile_unhealthy_since = now

        if not self.config.auto_reconnect_usb or self._recovery_stop_event.is_set():
            return

        sensor = self.gripper.sensor
        poll_thread = getattr(sensor, "_thread", None)
        stream_dead = isinstance(sensor, PaxiniHighSpeedSensor) and (
            poll_thread is None or not poll_thread.is_alive()
        )
        if stream_dead or (now - self._tactile_unhealthy_since) >= float(
            self.config.tactile_reconnect_stale_s
        ):
            self._ensure_tactile_recovery_thread()

    def _ensure_tactile_recovery_thread(self) -> None:
        if not self.config.auto_reconnect_usb or self._recovery_stop_event.is_set():
            return
        with self._recovery_lock:
            if self.gripper is None or self.gripper.sensor is None:
                return
            t = self._tactile_recovery_thread
            if t is not None and t.is_alive():
                return
            t = threading.Thread(
                target=self._tactile_recovery_loop,
                name="b601-paxini-tactile-recovery",
                daemon=True,
            )
            self._tactile_recovery_thread = t
            t.start()

    def _tactile_recovery_loop(self) -> None:
        gripper = self.gripper
        if gripper is None or gripper.sensor is None:
            return
        old_sensor = gripper.sensor
        is_real_sensor = isinstance(old_sensor, PaxiniHighSpeedSensor)

        # Preserve original free-air tare offsets so reconnecting while grasping an object
        # still reports true contact force instead of zeroing out the held object!
        saved_tare_l: np.ndarray | None = None
        saved_tare_r: np.ndarray | None = None
        saved_tare_tax_l: np.ndarray | None = None
        saved_tare_tax_r: np.ndarray | None = None
        if is_real_sensor:
            with old_sensor._lock:
                saved_tare_l = old_sensor._tare_left.copy()
                saved_tare_r = old_sensor._tare_right.copy()
                if old_sensor._tare_taxels_left is not None:
                    saved_tare_tax_l = old_sensor._tare_taxels_left.copy()
                if old_sensor._tare_taxels_right is not None:
                    saved_tare_tax_r = old_sensor._tare_taxels_right.copy()
            # Release stale COM port handle immediately while keeping old_sensor attached
            # so get_latest() keeps returning frozen frame & Layer-2 fail-safe stays active.
            try:
                old_sensor.close()
            except Exception:
                pass

        logger.warning(
            "[TACTILE RECOVERY] Starting background PaXini USB recovery (Layer-2 closing fail-safe remains active)."
        )
        interval = max(0.05, float(self.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self._recovery_stop_event.is_set() and self.gripper is gripper:
            if self._recovery_stop_event.wait(timeout=wait_s):
                return
            wait_s = interval
            if self._try_reconnect_tactile_once(
                gripper,
                old_sensor,
                is_real_sensor=is_real_sensor,
                saved_tare_l=saved_tare_l,
                saved_tare_r=saved_tare_r,
                saved_tare_tax_l=saved_tare_tax_l,
                saved_tare_tax_r=saved_tare_tax_r,
            ):
                return

    def _try_reconnect_tactile_once(
        self,
        gripper: GripperController,
        old_sensor: Any,
        *,
        is_real_sensor: bool,
        saved_tare_l: np.ndarray | None,
        saved_tare_r: np.ndarray | None,
        saved_tare_tax_l: np.ndarray | None,
        saved_tare_tax_r: np.ndarray | None,
    ) -> bool:
        if self._recovery_stop_event.is_set() or self.gripper is not gripper:
            return False

        new_sensor: Any = old_sensor
        try:
            if is_real_sensor:
                exclude_ports: set[str] = set()
                if not self.config.mock_arm and _looks_like_serial_port(self.config.port):
                    exclude_ports.add(self.config.port)
                if isinstance(gripper.bus, FeetechSTSBus) and gripper.bus.is_connected:
                    exclude_ports.add(gripper.bus.port)

                new_sensor = PaxiniHighSpeedSensor(
                    port=self._gripper_tactile_port_cfg,
                    left_channel=old_sensor.left_channel,
                    right_channel=old_sensor.right_channel,
                    poll_hz=getattr(old_sensor, "poll_hz", 100.0),
                    exclude_ports=exclude_ports,
                )
                if saved_tare_l is not None:
                    new_sensor._tare_left = saved_tare_l.copy()
                if saved_tare_r is not None:
                    new_sensor._tare_right = saved_tare_r.copy()
                if saved_tare_tax_l is not None:
                    new_sensor._tare_taxels_left = saved_tare_tax_l.copy()
                if saved_tare_tax_r is not None:
                    new_sensor._tare_taxels_right = saved_tare_tax_r.copy()

                new_sensor.connect(require_binding=True)

                # Wait briefly for first live auto-push frame before swapping sensor in.
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if self._recovery_stop_event.is_set():
                        new_sensor.close()
                        return False
                    if new_sensor.has_received_frame:
                        break
                    time.sleep(0.05)
                if not new_sensor.has_received_frame:
                    new_sensor.close()
                    return False
            else:
                if not getattr(old_sensor, "_connected", True):
                    old_sensor.connect()
                if not gripper.is_tactile_healthy():
                    return False

            with self._recovery_lock:
                if self._recovery_stop_event.is_set() or self.gripper is not gripper:
                    if is_real_sensor:
                        try:
                            new_sensor.close()
                        except Exception:
                            pass
                    return False

                gripper.sensor = new_sensor
                self._tactile_fault_active = False
                self._tactile_unhealthy_since = None

                # If on_tactile_fault='disable' cut gripper torque during the drop, safely restore
                # torque at the current physical pose ONLY after re-verifying single-turn EEPROM safety.
                if (
                    self._gripper_should_enable_torque
                    and not self._gripper_bus_lost
                    and not gripper.torque_enabled
                    and not self._emergency_disable_requested
                ):
                    s_cfg = gripper.cfg.servos

                    def _verify_and_enable_torque() -> None:
                        for sc in (s_cfg.gripper, s_cfg.left_finger, s_cfg.right_finger):
                            gripper.bus.verify_single_turn_safety(
                                sc.id,
                                tolerance_ticks=s_cfg.startup_position_tolerance_ticks,
                                require_non_wrapping=s_cfg.require_non_wrapping_eeprom,
                            )
                        gripper.set_torque(True)

                    ok, live_st = self._call_gripper_io("get_state(tactile_recover)", gripper.get_state)
                    if ok and live_st is not None:
                        self._last_gripper_cmd_mm = float(live_st.width_mm)
                        self._last_left_finger_cmd_deg = float(live_st.left_finger_deg)
                        self._last_right_finger_cmd_deg = float(live_st.right_finger_deg)
                        self._clear_force_guard_latch()
                        self._obs_fresh_for_action = False
                        try:
                            ok_t, _ = self._call_gripper_io(
                                "set_torque(tactile_recover)", _verify_and_enable_torque
                            )
                            if ok_t:
                                logger.info(
                                    "[TACTILE RECOVERED] Re-enabled gripper torque safely at current pose."
                                )
                        except SafetyLimitError as exc:
                            logger.error(
                                "[TACTILE RECOVERED] Refusing to re-enable gripper torque — "
                                "single-turn EEPROM safety check failed: %s",
                                exc,
                            )

            logger.info(
                "[TACTILE RECOVERED] Reconnected PaXini tactile board on %s "
                "(left=%s, right=%s; preserved free-air tare).",
                getattr(new_sensor, "port", "mock"),
                getattr(new_sensor, "left_channel", None),
                getattr(new_sensor, "right_channel", None),
            )
            return True
        except Exception as exc:
            logger.debug("PaXini tactile reconnect attempt failed: %s", exc)
            if is_real_sensor and new_sensor is not old_sensor:
                try:
                    new_sensor.close()
                except Exception:
                    pass
            return False

    def _fill_cached_camera_obs(
        self,
        obs_dict: dict[str, Any],
        cam_key: str,
        want_rgb: bool,
        want_depth: bool,
    ) -> None:
        if want_rgb:
            cached = self._last_camera_frames.get(cam_key)
            if cached is None:
                shape = self._cameras_ft.get(cam_key, (480, 640, 3))
                cached = np.zeros(shape, dtype=np.uint8)
            obs_dict[cam_key] = cached
        if want_depth:
            d_key = f"{cam_key}_depth"
            cached_d = self._last_camera_frames.get(d_key)
            if cached_d is None:
                shape_d = self._cameras_ft.get(d_key, (480, 640, 1))
                cached_d = np.zeros(shape_d, dtype=np.uint16)
            obs_dict[d_key] = cached_d

    def _ensure_camera_recovery_thread(self, cam_key: str) -> None:
        if not self.config.auto_reconnect_usb or self._recovery_stop_event.is_set():
            return
        with self._recovery_lock:
            if cam_key not in self.cameras:
                return
            t = self._camera_recovery_threads.get(cam_key)
            if t is not None and t.is_alive():
                return
            t = threading.Thread(
                target=self._camera_recovery_loop,
                args=(cam_key,),
                name=f"b601-camera-recovery-{cam_key}",
                daemon=True,
            )
            self._camera_recovery_threads[cam_key] = t
            t.start()

    def _camera_recovery_loop(self, cam_key: str) -> None:
        cam = self.cameras.get(cam_key)
        cfg = self.config.cameras.get(cam_key)
        if cam is None or cfg is None:
            return
        want_rgb = getattr(cam, "use_rgb", getattr(cfg, "use_rgb", True))
        want_depth = getattr(cam, "use_depth", getattr(cfg, "use_depth", False))

        # Release dead USB/pipeline handle first.
        try:
            cam.disconnect()
        except Exception:
            pass

        interval = max(0.05, float(self.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self._recovery_stop_event.is_set() and cam_key in self._camera_lost:
            if self._recovery_stop_event.wait(timeout=wait_s):
                return
            wait_s = interval
            try:
                cam.connect()
                rgb_frame = None
                depth_frame = None
                if want_rgb:
                    rgb_frame = cam.read_latest() if hasattr(cam, "read_latest") else cam.async_read()
                if want_depth:
                    depth_frame = (
                        cam.read_latest_depth()
                        if hasattr(cam, "read_latest_depth")
                        else cam.async_read_depth()
                    )

                with self._recovery_lock:
                    if self._recovery_stop_event.is_set():
                        try:
                            cam.disconnect()
                        except Exception:
                            pass
                        return
                    if rgb_frame is not None:
                        self._last_camera_frames[cam_key] = rgb_frame
                    if depth_frame is not None:
                        self._last_camera_frames[f"{cam_key}_depth"] = depth_frame
                    self._camera_lost.discard(cam_key)

                logger.info("[CAMERA RECOVERED] Reconnected camera '%s'.", cam_key)
                return
            except Exception as exc:
                logger.debug("Camera '%s' reconnect attempt failed: %s", cam_key, exc)
                try:
                    cam.disconnect()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Observation & Action
    # ------------------------------------------------------------------
    def get_observation(self) -> RobotObservation:
        """Read 6-DOF arm state, 3-DOF PaXini gripper state, configured tactile features, and cameras."""
        if not self.is_connected or self.gripper is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict: dict[str, Any] = {}

        # 1. Arm CAN telemetry
        for motor in self.motors.values():
            motor.request_feedback()
        try:
            self.bus.poll_feedback_once()
        except Exception:
            logger.warning("CAN bus poll feedback failed.")

        for motor_name, motor in self.motors.items():
            direction = self.config.joint_directions.get(motor_name, 1.0) or 1.0
            state = motor.get_state()
            if state is not None:
                obs_dict[f"{motor_name}.pos"] = math.degrees(state.pos) / direction
                if self.config.include_arm_vel_torque:
                    obs_dict[f"{motor_name}.vel"] = math.degrees(state.vel) / direction
                    obs_dict[f"{motor_name}.torque"] = float(state.torq) / direction
            else:
                obs_dict[f"{motor_name}.pos"] = 0.0
                if self.config.include_arm_vel_torque:
                    obs_dict[f"{motor_name}.vel"] = 0.0
                    obs_dict[f"{motor_name}.torque"] = 0.0

        # 2. PaXini 3-DOF Gripper + Tactile state
        ok, live_st = self._call_gripper_io("get_state", self.gripper.get_state)
        if ok and live_st is not None:
            st = live_st
            self._last_gripper_state = st
            self._obs_fresh_for_action = True
            self._maybe_start_tactile_recovery(bool(st.tactile_healthy))
            self._check_gripper_health(st)
        elif self._last_gripper_state is not None:
            st = self._last_gripper_state
            self._obs_fresh_for_action = False
            if self.config.enable_tactile and self.gripper.sensor is not None:
                try:
                    tactile_ok = self.gripper.is_tactile_healthy()
                except Exception:
                    tactile_ok = bool(st.tactile_healthy)
                self._maybe_start_tactile_recovery(tactile_ok)
        else:
            raise FeetechBusError("Gripper state unavailable and no cached state exists.")

        obs_dict[GRIPPER_WIDTH_KEY] = float(st.width_mm)
        obs_dict[LEFT_FINGER_KEY] = float(st.left_finger_deg)
        obs_dict[RIGHT_FINGER_KEY] = float(st.right_finger_deg)

        if self.config.include_tactile_wrench:
            if self.config.tactile_wrench_frame == "base":
                lf, lt = st.left_force_base_n, st.left_torque_base_nm
                rf, rt = st.right_force_base_n, st.right_torque_base_nm
            else:
                lf, lt = st.tactile.left.resultant_force_n, st.tactile.left.torque_nm
                rf, rt = st.tactile.right.resultant_force_n, st.tactile.right.torque_nm
            tf, tt = st.tcp_force_base_n, st.tcp_torque_base_nm

            obs_dict["tactile_left_fx"] = float(lf[0])
            obs_dict["tactile_left_fy"] = float(lf[1])
            obs_dict["tactile_left_fz"] = float(lf[2])
            obs_dict["tactile_left_tx"] = float(lt[0])
            obs_dict["tactile_left_ty"] = float(lt[1])
            obs_dict["tactile_left_tz"] = float(lt[2])

            obs_dict["tactile_right_fx"] = float(rf[0])
            obs_dict["tactile_right_fy"] = float(rf[1])
            obs_dict["tactile_right_fz"] = float(rf[2])
            obs_dict["tactile_right_tx"] = float(rt[0])
            obs_dict["tactile_right_ty"] = float(rt[1])
            obs_dict["tactile_right_tz"] = float(rt[2])

            obs_dict["tactile_tcp_fx"] = float(tf[0])
            obs_dict["tactile_tcp_fy"] = float(tf[1])
            obs_dict["tactile_tcp_fz"] = float(tf[2])
            obs_dict["tactile_tcp_tx"] = float(tt[0])
            obs_dict["tactile_tcp_ty"] = float(tt[1])
            obs_dict["tactile_tcp_tz"] = float(tt[2])

        if self.config.include_tactile_cop:
            l_cop = st.tactile.left.cop_m or (0.0, 0.0, 0.0)
            r_cop = st.tactile.right.cop_m or (0.0, 0.0, 0.0)
            obs_dict["tactile_left_cop_x"] = float(l_cop[0])
            obs_dict["tactile_left_cop_y"] = float(l_cop[1])
            obs_dict["tactile_left_cop_z"] = float(l_cop[2])
            obs_dict["tactile_right_cop_x"] = float(r_cop[0])
            obs_dict["tactile_right_cop_y"] = float(r_cop[1])
            obs_dict["tactile_right_cop_z"] = float(r_cop[2])
            obs_dict["tactile_healthy"] = 1.0 if st.tactile_healthy else 0.0

        if self.config.include_tactile_images and self._tactile_renderer is not None:
            obs_dict["tactile_left_img"] = self._tactile_renderer.render(st.tactile.left.taxels_n)
            obs_dict["tactile_right_img"] = self._tactile_renderer.render(st.tactile.right.taxels_n)

        # 3. Cameras (non-blocking read_latest with cached-frame fallback & background USB recovery)
        for cam_key, cam in self.cameras.items():
            cfg = self.config.cameras[cam_key]
            want_rgb = getattr(cam, "use_rgb", getattr(cfg, "use_rgb", True))
            want_depth = getattr(cam, "use_depth", getattr(cfg, "use_depth", False))

            if cam_key in self._camera_lost:
                self._fill_cached_camera_obs(obs_dict, cam_key, want_rgb, want_depth)
                continue

            try:
                if want_rgb:
                    frame = cam.read_latest() if hasattr(cam, "read_latest") else cam.async_read()
                    obs_dict[cam_key] = frame
                    self._last_camera_frames[cam_key] = frame
                if want_depth:
                    d_frame = (
                        cam.read_latest_depth()
                        if hasattr(cam, "read_latest_depth")
                        else cam.async_read_depth()
                    )
                    obs_dict[f"{cam_key}_depth"] = d_frame
                    self._last_camera_frames[f"{cam_key}_depth"] = d_frame
            except Exception as exc:
                if not self.config.auto_reconnect_usb:
                    raise
                with self._recovery_lock:
                    self._camera_lost.add(cam_key)
                logger.error(
                    "[CAMERA USB LOST] Camera '%s' read failed (%s). Holding last frame and keeping "
                    "6-DOF arm alive — attempting background USB recovery.",
                    cam_key,
                    exc,
                )
                self._fill_cached_camera_obs(obs_dict, cam_key, want_rgb, want_depth)
                self._ensure_camera_recovery_thread(cam_key)

        return obs_dict

    def _effective_max_grasp_force_n(self) -> float:
        assert self.gripper is not None
        hw_ceiling = float(self.gripper.cfg.control.max_safe_force_n)
        return max(0.05, min(float(self.config.max_grasp_force_n), hw_ceiling))

    def _clear_force_guard_latch(self) -> None:
        self._force_guard_latched = False
        self._force_guard_hold_mm = None
        self._force_guard_req_anchor_mm = None
        self._force_guard_active = False

    def _apply_gripper_width_action(self, requested_width_mm: float) -> float:
        """Apply jaw width with contact-aware feathering and an anti-pumping force-guard latch.

        Prevents limit-cycle oscillation on elastic/compliant objects (e.g. water bottles,
        hot-glue sticks) even when an upstream teleoperator holds a static stale closing target:
          1. In free air (max_F < contact_slowdown_force_n), closes at normal speed/slew cap.
          2. Once light contact is felt, feathers step size & speed down proportionally so the
             jaws do not slam past max_grasp_force_n.
          3. When max_grasp_force_n is reached, latches the feathered holding goal (preserving
             the tiny PD preload instead of zeroing torque and rebounding) and refuses further
             closing until the operator either opens wider or force drops below the hysteresis
             release threshold AND a new closing command arrives.
        """
        assert self.gripper is not None
        if self._gripper_bus_lost or not math.isfinite(requested_width_mm):
            return self._last_gripper_cmd_mm

        g_cfg = self.gripper.cfg.servos.gripper
        req_w = max(g_cfg.soft_min_width_mm, min(g_cfg.soft_max_width_mm, float(requested_width_mm)))

        if self._obs_fresh_for_action and self._last_gripper_state is not None:
            cur_w = float(self._last_gripper_state.width_mm)
        else:
            ok, w_read = self._call_gripper_io("get_width_mm", self.gripper.get_width_mm)
            cur_w = float(w_read) if (ok and w_read is not None) else self._last_gripper_cmd_mm
            if self._gripper_bus_lost:
                return self._last_gripper_cmd_mm

        if not self.config.force_guard:
            self._clear_force_guard_latch()
            if self.config.max_gripper_step_mm is not None and self.config.max_gripper_step_mm > 0.0:
                step = float(self.config.max_gripper_step_mm)
                target_w = max(cur_w - step, min(cur_w + step, req_w))
            else:
                target_w = req_w
            if abs(target_w - self._last_gripper_cmd_mm) < 0.25 and abs(cur_w - self._last_gripper_cmd_mm) < 1.0:
                return self._last_gripper_cmd_mm
            ok, tick = self._call_gripper_io(
                "set_width",
                lambda: self.gripper.set_width(  # type: ignore[union-attr]
                    target_w,
                    speed=self.config.gripper_speed_ticks_s,
                    acc=self.config.gripper_acc,
                    force_guard=False,
                ),
            )
            if not ok or tick is None:
                return self._last_gripper_cmd_mm
            applied_w = float(self.gripper.kin.tick_to_width_mm(tick))
            self._last_gripper_cmd_mm = applied_w
            return applied_w

        eff_force_limit = self._effective_max_grasp_force_n()
        tactile = self.gripper.get_tactile()
        tactile_healthy = self.gripper.is_tactile_healthy(tactile)
        max_f = float(tactile.max_normal_force_n) if tactile_healthy else 0.0

        # 1. Opening wider ALWAYS unlatches and executes immediately (skip redundant idle write
        #    when already unlatched and sitting within deadband of the last commanded width).
        hold_ref = (
            max(cur_w, self._force_guard_hold_mm)
            if (self._force_guard_latched and self._force_guard_hold_mm is not None)
            else cur_w
        )
        if req_w > hold_ref + 0.3:
            if (
                not self._force_guard_latched
                and abs(req_w - self._last_gripper_cmd_mm) < 0.25
                and abs(cur_w - self._last_gripper_cmd_mm) < 1.5
            ):
                self._force_guard_active = False
                return self._last_gripper_cmd_mm
            self._clear_force_guard_latch()
            if self.config.max_gripper_step_mm is not None and self.config.max_gripper_step_mm > 0.0:
                step = float(self.config.max_gripper_step_mm)
                target_w = min(cur_w + step, req_w)
            else:
                target_w = req_w
            ok, tick = self._call_gripper_io(
                "set_width(open)",
                lambda: self.gripper.set_width(  # type: ignore[union-attr]
                    target_w,
                    speed=self.config.gripper_speed_ticks_s,
                    acc=self.config.gripper_acc,
                    force_guard=True,
                    max_force_n=eff_force_limit,
                ),
            )
            if not ok or tick is None:
                return self._last_gripper_cmd_mm
            applied_w = float(self.gripper.kin.tick_to_width_mm(tick))
            self._last_gripper_cmd_mm = applied_w
            return applied_w

        # 2. Layer-2 tactile fault fail-safe (never bypass GripperController's hold/disable!).
        if self.gripper.sensor is not None and not tactile_healthy:
            self._maybe_start_tactile_recovery(False)
            self._force_guard_active = True
            if req_w < cur_w - 0.2:
                self._force_guard_latched = False
                ok, tick = self._call_gripper_io(
                    "set_width(tactile_fault)",
                    lambda: self.gripper.set_width(  # type: ignore[union-attr]
                        req_w,
                        speed=self.config.gripper_speed_ticks_s,
                        acc=self.config.gripper_acc,
                        force_guard=True,
                        max_force_n=eff_force_limit,
                    ),
                )
                if not ok or tick is None:
                    return self._last_gripper_cmd_mm
                applied_w = float(self.gripper.kin.tick_to_width_mm(tick))
                self._last_gripper_cmd_mm = applied_w
                return applied_w
            return cur_w

        # 3. Handle existing force-guard latch (anti-pumping hysteresis).
        if self._force_guard_latched:
            release_thresh = eff_force_limit * float(self.config.force_guard_release_ratio)
            force_released = max_f < release_thresh
            new_close_intent = (
                self._force_guard_req_anchor_mm is not None
                and req_w < self._force_guard_req_anchor_mm - 0.5
            )
            if force_released and new_close_intent:
                self._clear_force_guard_latch()
            else:
                # Track minimum requested width while latched so stale windup cannot re-trigger
                # closing later if an elastic object relaxes below release_thresh.
                if self._force_guard_req_anchor_mm is None or req_w < self._force_guard_req_anchor_mm:
                    self._force_guard_req_anchor_mm = req_w
                self._force_guard_active = True

                # Only pull back to cur_w on sharp peak force overshoot; otherwise keep the
                # existing servo holding goal so elastic preload is preserved without rebound.
                overshoot_thresh = eff_force_limit * float(self.config.force_guard_overshoot_ratio)
                if max_f >= overshoot_thresh:
                    ok, tick = self._call_gripper_io(
                        "set_width(overshoot_hold)",
                        lambda: self.gripper.set_width(  # type: ignore[union-attr]
                            cur_w,
                            speed=int(self.config.contact_speed_ticks_s),
                            acc=self.config.gripper_acc,
                            force_guard=False,
                        ),
                    )
                    if ok and tick is not None:
                        hold_w = float(self.gripper.kin.tick_to_width_mm(tick))
                        self._force_guard_hold_mm = hold_w
                        self._last_gripper_cmd_mm = hold_w
                        return hold_w

                return float(self._force_guard_hold_mm if self._force_guard_hold_mm is not None else cur_w)

        # 4. Not latched: check if closing has just reached max_grasp_force_n.
        closing = req_w < cur_w - 0.2
        if closing and max_f >= eff_force_limit:
            self._force_guard_latched = True
            self._force_guard_req_anchor_mm = req_w
            self._force_guard_active = True

            overshoot_thresh = eff_force_limit * float(self.config.force_guard_overshoot_ratio)
            deep_goal_queued = self._last_gripper_cmd_mm < cur_w - 1.2
            if max_f >= overshoot_thresh or deep_goal_queued:
                ok, tick = self._call_gripper_io(
                    "set_width(latch_hold)",
                    lambda: self.gripper.set_width(  # type: ignore[union-attr]
                        cur_w,
                        speed=int(self.config.contact_speed_ticks_s),
                        acc=self.config.gripper_acc,
                        force_guard=False,
                    ),
                )
                hold_w = float(self.gripper.kin.tick_to_width_mm(tick)) if (ok and tick is not None) else cur_w
            else:
                # Feathered gently into contact: preserve the tiny (<= 1.2 mm) holding preload.
                hold_w = float(max(cur_w - 1.2, min(self._last_gripper_cmd_mm, cur_w)))

            self._force_guard_hold_mm = hold_w
            self._last_gripper_cmd_mm = hold_w
            return hold_w

        # 5. Closing (below force limit) or stationary hold: apply contact-aware feathering.
        # Skip redundant UART round-trip when idle at target in free air (reduces FE-URT-1 traffic).
        if (
            not closing
            and max_f < float(self.config.contact_slowdown_force_n)
            and abs(req_w - self._last_gripper_cmd_mm) < 0.25
            and abs(cur_w - self._last_gripper_cmd_mm) < 1.0
        ):
            self._force_guard_active = False
            return self._last_gripper_cmd_mm

        cmd_speed = self.config.gripper_speed_ticks_s
        if closing and max_f >= float(self.config.contact_slowdown_force_n):
            span = max(eff_force_limit - float(self.config.contact_slowdown_force_n), 1e-6)
            margin = max(0.0, min(1.0, (eff_force_limit - max_f) / span))
            step = float(self.config.contact_min_step_mm) + margin * (
                float(self.config.contact_max_step_mm) - float(self.config.contact_min_step_mm)
            )
            if self.config.max_gripper_step_mm is not None and self.config.max_gripper_step_mm > 0.0:
                step = min(step, float(self.config.max_gripper_step_mm))
            target_w = max(cur_w - step, req_w)
            contact_spd = int(self.config.contact_speed_ticks_s)
            cmd_speed = min(contact_spd, int(cmd_speed)) if cmd_speed is not None else contact_spd
        elif self.config.max_gripper_step_mm is not None and self.config.max_gripper_step_mm > 0.0:
            step = float(self.config.max_gripper_step_mm)
            target_w = max(cur_w - step, min(cur_w + step, req_w))
        else:
            target_w = req_w

        ok, tick = self._call_gripper_io(
            "set_width",
            lambda: self.gripper.set_width(  # type: ignore[union-attr]
                target_w,
                speed=cmd_speed,
                acc=self.config.gripper_acc,
                force_guard=True,
                max_force_n=eff_force_limit,
            ),
        )
        if not ok or tick is None:
            return self._last_gripper_cmd_mm
        applied_w = float(self.gripper.kin.tick_to_width_mm(tick))
        if closing and applied_w > target_w + 0.5:
            # Clamped inside GripperController (e.g., emergency STS3250 jam) -> latch cleanly too.
            self._force_guard_latched = True
            self._force_guard_hold_mm = applied_w
            self._force_guard_req_anchor_mm = req_w
            self._force_guard_active = True
        else:
            self._force_guard_active = False
        self._last_gripper_cmd_mm = applied_w
        return applied_w

    def send_action(self, action: RobotAction) -> RobotAction:
        """Send 6-DOF arm action (CAN MIT) and 3-DOF PaXini gripper action (FE-URT-1 with force guard)."""
        if self.bus is None or (not self._in_safe_zero and self.gripper is None):
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if not self._in_safe_zero:
            self._check_motor_temperatures(
                self.config.temp_alarm_threshold_c,
                self.config.temp_overheat_threshold_c,
                context="send_action",
            )

        # Split arm keys vs gripper keys cleanly so unknown/NaN keys never pollute motor commands.
        arm_goal_pos: dict[str, float] = {}
        for motor_name in self.motor_names:
            key = f"{motor_name}.pos"
            if key in action:
                raw_val = float(action[key])
                if not math.isfinite(raw_val):
                    logger.warning("Ignoring non-finite action %s=%r.", key, raw_val)
                    continue
                direction = self.config.joint_directions.get(motor_name, 1.0)
                pos_deg = raw_val * direction
                if motor_name in self.config.joint_limits:
                    lo, hi = self.config.joint_limits[motor_name]
                    pos_deg = max(lo, min(hi, pos_deg))
                arm_goal_pos[motor_name] = pos_deg

        # Tolerate 5-DOF leaders missing wrist_yaw when arm keys are present and not in safe_zero.
        if arm_goal_pos and "wrist_yaw" in self.motors and "wrist_yaw" not in arm_goal_pos and not self._in_safe_zero:
            arm_goal_pos["wrist_yaw"] = 0.0

        # Arm per-step relative target safety cap (bypassed inside safe_zero's own 0.5 deg/tick ramp
        # so gravity + max_relative_target cannot freeze the arm mid-air during shutdown).
        if self.config.max_relative_target is not None and arm_goal_pos and not self._in_safe_zero:
            present_pos: dict[str, float] = {}
            for motor_name, motor in self.motors.items():
                state = motor.get_state()
                present_pos[motor_name] = math.degrees(state.pos) if state is not None else 0.0
            goal_present = {
                name: (g_pos, present_pos.get(name, g_pos)) for name, g_pos in arm_goal_pos.items()
            }
            max_rel = (
                float(self.config.max_relative_target)
                if isinstance(self.config.max_relative_target, (int, float))
                else self.config.max_relative_target
            )
            arm_goal_pos = ensure_safe_goal_position(goal_present, max_rel)

        # Gravity compensation feedforward for RS MIT control.
        gravity_tau = (
            self._gravity_feedforward()
            if (self.config.gravity_compensation and self.motor_type == "rs")
            else {}
        )

        # Dispatch 6 arm motors (isolate transient per-motor CAN errors; abort after 5 consecutive ticks).
        tick_can_err: Exception | None = None
        for motor_name, position_degrees in arm_goal_pos.items():
            motor = self.motors.get(motor_name)
            if motor is None or not math.isfinite(position_degrees):
                continue
            pos_rad = math.radians(position_degrees)
            try:
                if self.motor_type == "rs":
                    if self.config.gravity_compensation:
                        kp = getattr(self.config, "gravity_mit_kp", {}).get(motor_name, 0.0)
                        kd = getattr(self.config, "gravity_mit_kd", {}).get(motor_name, 0.0)
                    else:
                        kp = getattr(self.config, "mit_kp", {}).get(motor_name, 0.0)
                        kd = getattr(self.config, "mit_kd", {}).get(motor_name, 0.0)
                    tau = gravity_tau.get(motor_name, 0.0)
                    motor.send_mit(pos_rad, 0.0, kp, kd, tau)
                else:
                    motor.send_pos_vel(pos_rad, 32.0)
            except Exception as exc:
                tick_can_err = exc
                logger.warning("CAN send failed for %s: %s", motor_name, exc)

        if tick_can_err is not None:
            self._consecutive_arm_send_errors += 1
            if self._consecutive_arm_send_errors >= 5:
                raise RuntimeError(
                    f"Arm CAN send failed {self._consecutive_arm_send_errors} consecutive ticks"
                ) from tick_can_err
        else:
            self._consecutive_arm_send_errors = 0

        # Return applied arm positions in public/action sign frame so send_action() is idempotent
        # and matches get_observation() for lerobot-record, lerobot-replay, and ThreadSafeRobot.hold().
        applied_action: dict[str, float] = {
            f"{motor}.pos": val / (self.config.joint_directions.get(motor, 1.0) or 1.0)
            for motor, val in arm_goal_pos.items()
        }

        # Dispatch 3-DOF PaXini Tactile Gripper commands (skipped during arm-only safe_zero).
        has_width = GRIPPER_WIDTH_KEY in action
        has_left = LEFT_FINGER_KEY in action
        has_right = RIGHT_FINGER_KEY in action

        if has_width:
            applied_action[GRIPPER_WIDTH_KEY] = self._apply_gripper_width_action(
                float(action[GRIPPER_WIDTH_KEY])
            )

        if has_left or has_right:
            if self._gripper_bus_lost:
                if has_left:
                    applied_action[LEFT_FINGER_KEY] = self._last_left_finger_cmd_deg
                if has_right:
                    applied_action[RIGHT_FINGER_KEY] = self._last_right_finger_cmd_deg
            else:
                lf_cfg = self.gripper.cfg.servos.left_finger
                rf_cfg = self.gripper.cfg.servos.right_finger
                if self._obs_fresh_for_action and self._last_gripper_state is not None:
                    cur_l = float(self._last_gripper_state.left_finger_deg)
                    cur_r = float(self._last_gripper_state.right_finger_deg)
                else:
                    ok, ang = self._call_gripper_io("get_finger_angles", self.gripper.get_finger_angles)
                    if ok and ang is not None:
                        cur_l, cur_r = float(ang.left_deg), float(ang.right_deg)
                    else:
                        cur_l, cur_r = self._last_left_finger_cmd_deg, self._last_right_finger_cmd_deg

                raw_l = float(action[LEFT_FINGER_KEY]) if has_left else cur_l
                raw_r = float(action[RIGHT_FINGER_KEY]) if has_right else cur_r
                req_l = raw_l if math.isfinite(raw_l) else cur_l
                req_r = raw_r if math.isfinite(raw_r) else cur_r
                req_l = max(lf_cfg.soft_min_deg, min(lf_cfg.soft_max_deg, req_l))
                req_r = max(rf_cfg.soft_min_deg, min(rf_cfg.soft_max_deg, req_r))

                if self.config.max_finger_step_deg is not None and self.config.max_finger_step_deg > 0.0:
                    f_step = float(self.config.max_finger_step_deg)
                    target_l = max(cur_l - f_step, min(cur_l + f_step, req_l))
                    target_r = max(cur_r - f_step, min(cur_r + f_step, req_r))
                else:
                    target_l = req_l
                    target_r = req_r

                # Skip redundant finger UART writes when targets have not changed.
                if (
                    abs(target_l - self._last_left_finger_cmd_deg) < 0.25
                    and abs(target_r - self._last_right_finger_cmd_deg) < 0.25
                ):
                    applied_l = self._last_left_finger_cmd_deg
                    applied_r = self._last_right_finger_cmd_deg
                else:
                    ok, ticks = self._call_gripper_io(
                        "set_finger_angles",
                        lambda: self.gripper.set_finger_angles(  # type: ignore[union-attr]
                            target_l,
                            target_r,
                            speed=self.config.gripper_speed_ticks_s,
                            acc=self.config.gripper_acc,
                        ),
                    )
                    if ok and ticks is not None:
                        l_tick, r_tick = ticks
                        applied_l = float(self.gripper.kin.tick_to_finger_deg("left", l_tick))
                        applied_r = float(self.gripper.kin.tick_to_finger_deg("right", r_tick))
                        self._last_left_finger_cmd_deg = applied_l
                        self._last_right_finger_cmd_deg = applied_r
                    else:
                        applied_l = self._last_left_finger_cmd_deg
                        applied_r = self._last_right_finger_cmd_deg

                if has_left:
                    applied_action[LEFT_FINGER_KEY] = applied_l
                if has_right:
                    applied_action[RIGHT_FINGER_KEY] = applied_r

        self._obs_fresh_for_action = False
        return applied_action

    # ------------------------------------------------------------------
    # Safe Disconnect
    # ------------------------------------------------------------------
    def disconnect(self) -> None:
        any_open = (
            self.bus is not None
            or self.gripper is not None
            or bool(self._camera_lost)
            or any(cam.is_connected for cam in self.cameras.values())
        )
        if not any_open:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Immediately cancel any background USB recovery threads before shutdown.
        self._recovery_stop_event.set()

        safe_zero_interrupted = False
        try:
            if (
                self.bus is not None
                and not self._in_safe_zero
                and not self._emergency_disable_requested
                and not self._skip_safe_zero_on_disconnect
            ):
                try:
                    self.safe_zero(exit_on_complete=False)
                except KeyboardInterrupt:
                    safe_zero_interrupted = True
                    logger.warning("safe_zero interrupted by Ctrl+C — proceeding directly to torque disable.")
                except Exception:
                    logger.exception("safe_zero during disconnect failed.")
            elif self._skip_safe_zero_on_disconnect:
                logger.info("safe_zero skipped on disconnect (calibration context).")

            # Safe PaXini gripper shutdown motion (skipped on second Ctrl+C, emergency disable, or lost USB).
            if (
                self.gripper is not None
                and not safe_zero_interrupted
                and not self._emergency_disable_requested
            ):
                try:
                    if (
                        not self._gripper_bus_lost
                        and not self._skip_safe_zero_on_disconnect
                        and self.gripper.torque_enabled
                    ):
                        st = self.gripper.get_state()
                        holding_object = (
                            st.tactile_healthy
                            and st.tactile.max_normal_force_n
                            >= self.config.disconnect_contact_threshold_n
                        )
                        spd = int(self.config.startup_gripper_speed_ticks_s)
                        if self.config.open_gripper_on_disconnect:
                            self.gripper.set_width(
                                self.config.startup_gripper_width_mm,
                                speed=spd,
                                wait=True,
                                timeout_s=3.0,
                                force_guard=False,
                            )
                            holding_object = False
                        if self.config.reset_fingers_on_disconnect and not holding_object:
                            self.gripper.set_finger_angles(0.0, 0.0, speed=spd, wait=True, timeout_s=3.0)
                        elif self.config.reset_fingers_on_disconnect and holding_object:
                            logger.info(
                                "Skipping disconnect finger recenter: tactile contact detected (%.2f N).",
                                st.tactile.max_normal_force_n,
                            )
                except KeyboardInterrupt:
                    logger.warning("Gripper shutdown motion interrupted by Ctrl+C — disabling torque.")
                except Exception:
                    logger.exception("Gripper safe shutdown motion failed.")
        finally:
            # ALWAYS stop recovery threads, disable gripper & arm torque, and release hardware!
            self._recovery_stop_event.set()
            if not safe_zero_interrupted and not self._emergency_disable_requested:
                for rec_t in (
                    self._gripper_bus_recovery_thread,
                    self._tactile_recovery_thread,
                    *self._camera_recovery_threads.values(),
                ):
                    if rec_t is not None and rec_t.is_alive():
                        rec_t.join(timeout=0.25)
            self._gripper_bus_recovery_thread = None
            self._tactile_recovery_thread = None
            self._camera_recovery_threads.clear()
            self._camera_lost.clear()
            self._last_camera_frames.clear()
            self._tactile_unhealthy_since = None

            with self._recovery_lock:
                gripper_to_close = self.gripper
                self.gripper = None
            if gripper_to_close is not None:
                try:
                    gripper_to_close.close(disable_torque=self.config.disable_torque_on_disconnect)
                except Exception as exc:
                    logger.warning("Error closing PaXini gripper during disconnect: %s", exc)

            if self.bus is not None:
                if self.config.disable_torque_on_disconnect:
                    try:
                        self.bus.disable_all()
                    except Exception as exc:
                        logger.warning("bus.disable_all() failed during disconnect: %s", exc)
                    if not self.config.mock_arm:
                        time.sleep(0.05)

                for motor_name, motor in list(self.motors.items()):
                    try:
                        if self.config.disable_torque_on_disconnect:
                            motor.disable()
                        motor.clear_error()
                    except Exception as exc:
                        logger.warning("Error disabling motor %s during disconnect: %s", motor_name, exc)
                    finally:
                        try:
                            motor.close()
                        except Exception:
                            pass

                if self.config.disable_torque_on_disconnect and not self.config.mock_arm:
                    time.sleep(0.05)
                    if hasattr(self.bus, "shutdown"):
                        try:
                            self.bus.shutdown()
                        except Exception as exc:
                            logger.warning("bus.shutdown() failed during disconnect: %s", exc)

                try:
                    self.bus.close()
                except Exception as exc:
                    logger.warning("Error closing arm CAN bus during disconnect: %s", exc)
                self.bus = None
                self.motors.clear()

            for cam_name, cam in self.cameras.items():
                try:
                    if cam.is_connected:
                        cam.disconnect()
                except Exception as exc:
                    logger.warning("Error disconnecting camera %s: %s", cam_name, exc)

            self._emergency_disable_requested = False
            self._gripper_bus_lost = False
            self._consecutive_gripper_errors = 0
            self._consecutive_arm_send_errors = 0
            logger.info("%s disconnected.", self)
