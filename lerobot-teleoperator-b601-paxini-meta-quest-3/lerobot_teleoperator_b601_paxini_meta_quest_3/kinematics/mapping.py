"""Coordinate frame transformation, deadman clutch, precision mode, and 3-DOF PaXini gripper mapping.

Converts Meta Quest 3 WebXR telemetry (right-handed Y-up: +X right, +Y up, -Z forward)
into target SE(3) TCP poses in the B601-RS base frame (right-handed Z-up: +X forward,
+Y left, +Z up) plus continuous jaw width (mm) and dual rotating finger angles (deg).

Supported single-controller profiles:
  - "joystick_precision" (default):
      * Grip (squeeze)     : deadman clutch for 6-DOF arm tracking
      * Thumbstick Y       : continuous synchronized finger pitch (-158..+158 deg, release holds;
                             Up/Forward pitches fingertips DOWN toward +158 deg,
                             Down/Back pitches fingertips UP toward -158 deg)
      * Thumbstick X       : continuous jaw width (0..102 mm, release holds; handedness-aware:
                             Right hand: Right = Open, Left = Grip; Left hand: Left = Open, Right = Grip)
                             with dominant-axis anti-crosstalk shaping
      * Index Trigger hold : Precision "Snail Mode" (scales arm, jaw & finger speed with
                             seamless re-anchoring so there is never a position jump!)
      * Thumbstick Click   : smooth finger-only home (centers L/R fingers to 0 deg; keeps arm & jaws)
      * Button A / X       : smooth arm-only home return (arm -> 0; keeps jaw width & finger angles)
      * Button B / Y       : single tap toggles orientation lock; double-tap aligns forward (+X) to pointer
  - "trigger_jaws":
      * Index Trigger      : continuous analog jaw width (squeeze closes, release opens)
      * Thumbstick Y       : continuous synchronized finger pitch (Up = pitch DOWN, Down = pitch UP)
      * Thumbstick X       : continuous differential finger roll (left += d, right -= d)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FrameAlignment = Literal["controller_yaw", "head_yaw", "fixed"]
ControlProfile = Literal["joystick_precision", "trigger_jaws"]

R_XR_TO_ROBOT = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)


@dataclass
class ControllerState:
    """Thread-safe snapshot of Quest 3 controller + headset WebXR telemetry."""

    connected: bool = False
    timestamp: float = 0.0
    handedness: str = "right"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    ray_quat_xyzw: tuple[float, float, float, float] | None = None
    head_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    grip: float = 0.0
    trigger: float = 0.0
    thumbstick: tuple[float, float] = (0.0, 0.0)
    button_a: bool = False
    button_b: bool = False
    button_stick: bool = False


@dataclass
class MapperConfig:
    """Configuration for 6-DOF arm pose & 3-DOF PaXini gripper mapping."""

    clutch_threshold: float = 0.5
    pos_scale: float = 1.0
    rot_scale: float = 1.0
    frame_alignment: FrameAlignment = "controller_yaw"
    base_yaw_offset_deg: float = 0.0
    smoothing_alpha: float = 0.35
    packet_timeout_s: float = 0.25

    control_profile: ControlProfile = "joystick_precision"
    precision_scale: float = 0.35
    gripper_precision_scale: float = 0.2
    trigger_precision_threshold: float = 0.35

    stick_deadzone: float = 0.14
    stick_axis_dominance_ratio: float = 2.0

    gripper_min_width_mm: float = 0.0
    gripper_max_width_mm: float = 102.0
    gripper_speed_mm_s: float = 70.0
    gripper_max_step_mm: float = 6.0
    gripper_invert: bool = False
    gripper_requires_clutch: bool = False
    trigger_smoothing_alpha: float = 0.45
    trigger_deadzone: float = 0.02

    finger_min_deg: float = -158.0
    finger_max_deg: float = 158.0
    finger_speed_deg_s: float = 90.0
    finger_max_step_deg: float = 10.0
    finger_invert: bool = False
    finger_requires_clutch: bool = False
    double_tap_window_s: float = 0.35


@dataclass
class MapperOutput:
    """Output of a single QuestPoseMapper update tick."""

    target_pos: np.ndarray        # (3,) target TCP position in robot base frame (m)
    target_rot: np.ndarray        # (3, 3) target TCP rotation in robot base frame
    gripper_width_mm: float       # Continuous [0.0..102.0] mm
    left_finger_deg: float        # Continuous [-158.0..+158.0] deg
    right_finger_deg: float       # Continuous [-158.0..+158.0] deg
    clutch_engaged: bool
    precision_mode: bool
    position_only: bool
    home_requested: bool
    finger_center_requested: bool
    finger_input_active: bool
    forward_aligned: bool
    stale: bool


def _quat_to_rotmat(quat_xyzw: tuple[float, float, float, float]) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm < 1e-8 or not np.all(np.isfinite(q)):
        return np.eye(3, dtype=float)
    return Rotation.from_quat(q / norm).as_matrix()


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _extract_forward_yaw_robot(
    quat_xyzw: tuple[float, float, float, float],
    fallback_yaw_rad: float = 0.0,
) -> float:
    R_xr = _quat_to_rotmat(quat_xyzw)
    fwd_robot = R_XR_TO_ROBOT @ (R_xr @ np.array([0.0, 0.0, -1.0]))
    if float(np.hypot(fwd_robot[0], fwd_robot[1])) < 0.15:
        return fallback_yaw_rad
    return math.atan2(float(fwd_robot[1]), float(fwd_robot[0]))


def _scale_rotation(R_delta: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return R_delta
    rotvec = Rotation.from_matrix(R_delta).as_rotvec() * scale
    return Rotation.from_rotvec(rotvec).as_matrix()


def _slerp_rotmat(R_prev: np.ndarray, R_target: np.ndarray, alpha: float) -> np.ndarray:
    if alpha >= 1.0:
        return R_target.copy()
    if alpha <= 0.0:
        return R_prev.copy()
    key_rots = Rotation.from_matrix(np.stack([R_prev, R_target], axis=0))
    slerp = Slerp([0.0, 1.0], key_rots)
    return slerp([alpha])[0].as_matrix()


def _apply_deadzone(val: float, dz: float) -> float:
    v = float(np.clip(val, -1.0, 1.0))
    dz_c = float(np.clip(dz, 0.0, 0.9))
    av = abs(v)
    if av <= dz_c:
        return 0.0
    return math.copysign((av - dz_c) / (1.0 - dz_c), v)


class QuestPoseMapper:
    """Stateful clutch-relative 6-DOF pose + 3-DOF PaXini gripper mapper."""

    def __init__(
        self,
        initial_ee_pos: np.ndarray,
        initial_ee_rot: np.ndarray,
        config: MapperConfig | None = None,
        *,
        initial_gripper_width_mm: float = 102.0,
        initial_left_finger_deg: float = 0.0,
        initial_right_finger_deg: float = 0.0,
    ) -> None:
        self.config = config or MapperConfig()

        self._target_pos = np.asarray(initial_ee_pos, dtype=float).reshape(3).copy()
        self._target_rot = np.asarray(initial_ee_rot, dtype=float).reshape(3, 3).copy()
        self._gripper_width_mm = float(
            np.clip(
                initial_gripper_width_mm,
                self.config.gripper_min_width_mm,
                self.config.gripper_max_width_mm,
            )
        )
        self._left_finger_deg = float(
            np.clip(initial_left_finger_deg, self.config.finger_min_deg, self.config.finger_max_deg)
        )
        self._right_finger_deg = float(
            np.clip(initial_right_finger_deg, self.config.finger_min_deg, self.config.finger_max_deg)
        )
        self._closing_floor_mm: float | None = None

        self._clutch_engaged = False
        self._precision_mode = False
        self._position_only = False
        self._prev_button_a = False
        self._prev_button_b = False
        self._prev_button_stick = False
        self._last_button_b_press_t: float | None = None
        self._pre_tap_position_only: bool = False

        self._calibrated_yaw_rad: float | None = None
        self._last_valid_yaw_rad: float = 0.0
        self._last_update_now: float | None = None

        self._anchor_ctrl_pos_xr = np.zeros(3, dtype=float)
        self._anchor_ctrl_rot_xr = np.eye(3, dtype=float)
        self._anchor_ee_pos = self._target_pos.copy()
        self._anchor_ee_rot = self._target_rot.copy()
        self._R_map = self._build_map_matrix(head_yaw_rad=0.0)

    def _build_map_matrix(self, head_yaw_rad: float = 0.0) -> np.ndarray:
        yaw_offset = math.radians(self.config.base_yaw_offset_deg) - head_yaw_rad
        return _rot_z(yaw_offset) @ R_XR_TO_ROBOT

    def sync_target_pose(self, ee_pos: np.ndarray, ee_rot: np.ndarray) -> None:
        """Reset target and clutch anchors to the achieved TCP pose (e.g., after homing or feedback)."""
        self._target_pos = np.asarray(ee_pos, dtype=float).reshape(3).copy()
        self._target_rot = np.asarray(ee_rot, dtype=float).reshape(3, 3).copy()
        self._anchor_ee_pos = self._target_pos.copy()
        self._anchor_ee_rot = self._target_rot.copy()
        self._clutch_engaged = False

    def sync_gripper_width_mm(self, width_mm: float) -> None:
        """Sync commanded jaw width (e.g., anti-windup clamp from Robot force guard)."""
        self._gripper_width_mm = float(
            np.clip(width_mm, self.config.gripper_min_width_mm, self.config.gripper_max_width_mm)
        )

    def set_closing_floor_mm(self, floor_mm: float | None) -> None:
        """Set or clear a temporary lower bound on jaw width when robot force guard is active."""
        if floor_mm is None:
            self._closing_floor_mm = None
        else:
            clamped = float(
                np.clip(floor_mm, self.config.gripper_min_width_mm, self.config.gripper_max_width_mm)
            )
            self._closing_floor_mm = clamped
            if self._gripper_width_mm < clamped:
                self._gripper_width_mm = clamped

    def sync_finger_angles_deg(self, left_deg: float, right_deg: float) -> None:
        """Sync commanded finger angles (e.g., during smooth finger recenter or homing)."""
        self._left_finger_deg = float(
            np.clip(left_deg, self.config.finger_min_deg, self.config.finger_max_deg)
        )
        self._right_finger_deg = float(
            np.clip(right_deg, self.config.finger_min_deg, self.config.finger_max_deg)
        )

    def _reanchor_pose(
        self,
        ctrl_pos_xr: np.ndarray,
        ctrl_rot_xr: np.ndarray,
        current_ee_pos: np.ndarray,
        current_ee_rot: np.ndarray,
    ) -> None:
        self._anchor_ctrl_pos_xr = ctrl_pos_xr.copy()
        self._anchor_ctrl_rot_xr = ctrl_rot_xr.copy()
        self._anchor_ee_pos = np.asarray(current_ee_pos, dtype=float).reshape(3).copy()
        self._anchor_ee_rot = np.asarray(current_ee_rot, dtype=float).reshape(3, 3).copy()

    def _shape_thumbstick(self, thumbstick: tuple[float, float]) -> tuple[float, float]:
        """Return shaped (vx_right, vy_up) in [-1, 1] with deadzone & anti-crosstalk dominance."""
        raw_x = float(thumbstick[0])
        raw_y = -float(thumbstick[1])  # W3C WebXR gamepad: -1.0 is stick UP/forward
        vx = _apply_deadzone(raw_x, self.config.stick_deadzone)
        vy = _apply_deadzone(raw_y, self.config.stick_deadzone)

        ratio = float(self.config.stick_axis_dominance_ratio)
        if ratio > 1.0 and vx != 0.0 and vy != 0.0:
            if abs(vy) >= ratio * abs(vx):
                vx = 0.0
            elif abs(vx) >= ratio * abs(vy):
                vy = 0.0
        return vx, vy

    def _map_trigger_to_width_mm(self, trigger_raw: float) -> float:
        val = float(np.clip(trigger_raw, 0.0, 1.0))
        dz = float(np.clip(self.config.trigger_deadzone, 0.0, 0.45))
        if val <= dz:
            val = 0.0
        elif val >= 1.0 - dz:
            val = 1.0
        else:
            val = (val - dz) / (1.0 - 2.0 * dz)
        # Default (invert=False): squeezing trigger (0 -> 1) closes jaws (max -> min).
        open_ratio = val if self.config.gripper_invert else (1.0 - val)
        return self.config.gripper_min_width_mm + open_ratio * (
            self.config.gripper_max_width_mm - self.config.gripper_min_width_mm
        )

    def update(
        self,
        state: ControllerState,
        now: float,
        current_ee_pos: np.ndarray,
        current_ee_rot: np.ndarray,
    ) -> MapperOutput:
        """Advance pose & 3-DOF gripper mapper one step."""
        if self._last_update_now is None:
            dt = 0.0
        else:
            dt = float(np.clip(now - self._last_update_now, 0.0, 0.1))
        self._last_update_now = now

        stale = (not state.connected) or (
            state.timestamp > 0.0 and (now - state.timestamp) > self.config.packet_timeout_s
        )
        if stale:
            self._clutch_engaged = False
            self._precision_mode = False
            self._prev_button_a = False
            self._prev_button_b = False
            self._prev_button_stick = False
            return MapperOutput(
                target_pos=self._target_pos.copy(),
                target_rot=self._target_rot.copy(),
                gripper_width_mm=self._gripper_width_mm,
                left_finger_deg=self._left_finger_deg,
                right_finger_deg=self._right_finger_deg,
                clutch_engaged=False,
                precision_mode=False,
                position_only=self._position_only,
                home_requested=False,
                finger_center_requested=False,
                finger_input_active=False,
                forward_aligned=False,
                stale=True,
            )

        # Edge-triggered utility buttons:
        #   - Button A / X       : smooth arm-only home
        #   - Click Thumbstick   : smooth finger-only home (0 deg, does not move gripping jaw servo)
        #   - Button B / Y       : single-tap orientation lock; double-tap align forward (+X)
        home_requested = bool(state.button_a and not self._prev_button_a)
        finger_center_requested = bool(state.button_stick and not self._prev_button_stick)
        forward_aligned = False
        position_only_toggled = False
        if state.button_b and not self._prev_button_b:
            if (
                self._last_button_b_press_t is not None
                and (now - self._last_button_b_press_t) <= self.config.double_tap_window_s
            ):
                # Double-tap detected: restore pre-tap orientation lock state & align forward (+X)!
                self._position_only = self._pre_tap_position_only
                self._last_button_b_press_t = None
                forward_aligned = True
            else:
                self._pre_tap_position_only = self._position_only
                self._position_only = not self._position_only
                self._last_button_b_press_t = now
                position_only_toggled = True

        self._prev_button_a = bool(state.button_a)
        self._prev_button_b = bool(state.button_b)
        self._prev_button_stick = bool(state.button_stick)

        ctrl_pos_xr = np.asarray(state.pos, dtype=float).reshape(3)
        ctrl_rot_xr = _quat_to_rotmat(state.quat_xyzw)

        if forward_aligned:
            ray_q = state.ray_quat_xyzw if state.ray_quat_xyzw is not None else state.quat_xyzw
            self._calibrated_yaw_rad = _extract_forward_yaw_robot(
                ray_q, fallback_yaw_rad=self._last_valid_yaw_rad
            )
            self._last_valid_yaw_rad = self._calibrated_yaw_rad
            self._R_map = self._build_map_matrix(head_yaw_rad=self._calibrated_yaw_rad)
            if self._clutch_engaged:
                self._reanchor_pose(ctrl_pos_xr, ctrl_rot_xr, current_ee_pos, current_ee_rot)
                self._target_pos = self._anchor_ee_pos.copy()
                self._target_rot = self._anchor_ee_rot.copy()
        elif position_only_toggled and self._clutch_engaged:
            # Seamless re-anchoring on orientation-lock toggle mid-clutch (zero wrist snap!).
            self._reanchor_pose(ctrl_pos_xr, ctrl_rot_xr, current_ee_pos, current_ee_rot)
            self._target_pos = self._anchor_ee_pos.copy()
            self._target_rot = self._anchor_ee_rot.copy()

        # Precision ("Snail") mode in joystick_precision profile: hold Index Trigger.
        want_precision = (
            self.config.control_profile == "joystick_precision"
            and float(state.trigger) >= self.config.trigger_precision_threshold
        )

        # Deadman clutch logic.
        want_clutch = float(state.grip) >= self.config.clutch_threshold

        if want_clutch and not self._clutch_engaged:
            self._clutch_engaged = True
            self._precision_mode = want_precision
            self._reanchor_pose(ctrl_pos_xr, ctrl_rot_xr, current_ee_pos, current_ee_rot)
            self._target_pos = self._anchor_ee_pos.copy()
            self._target_rot = self._anchor_ee_rot.copy()

            if self._calibrated_yaw_rad is not None:
                yaw_rad = self._calibrated_yaw_rad
            elif self.config.frame_alignment == "controller_yaw":
                ray_q = state.ray_quat_xyzw if state.ray_quat_xyzw is not None else state.quat_xyzw
                yaw_rad = _extract_forward_yaw_robot(
                    ray_q, fallback_yaw_rad=self._last_valid_yaw_rad
                )
            elif self.config.frame_alignment == "head_yaw":
                yaw_rad = _extract_forward_yaw_robot(
                    state.head_quat_xyzw, fallback_yaw_rad=self._last_valid_yaw_rad
                )
            else:
                yaw_rad = 0.0
            self._last_valid_yaw_rad = yaw_rad
            self._R_map = self._build_map_matrix(head_yaw_rad=yaw_rad)
        elif not want_clutch and self._clutch_engaged:
            self._clutch_engaged = False
            self._precision_mode = want_precision
            self._target_pos = np.asarray(current_ee_pos, dtype=float).reshape(3).copy()
            self._target_rot = np.asarray(current_ee_rot, dtype=float).reshape(3, 3).copy()
        else:
            # Seamless re-anchoring whenever Precision Mode toggles mid-clutch (zero position jump!).
            if self._clutch_engaged and (want_precision != self._precision_mode):
                self._reanchor_pose(ctrl_pos_xr, ctrl_rot_xr, current_ee_pos, current_ee_rot)
                self._target_pos = self._anchor_ee_pos.copy()
                self._target_rot = self._anchor_ee_rot.copy()
            self._precision_mode = want_precision

        speed_mult = max(0.0, float(self.config.precision_scale)) if self._precision_mode else 1.0
        gripper_speed_mult = (
            max(0.0, float(self.config.gripper_precision_scale)) if self._precision_mode else 1.0
        )

        if self._clutch_engaged:
            eff_pos_scale = self.config.pos_scale * speed_mult
            eff_rot_scale = self.config.rot_scale * speed_mult

            delta_pos_robot = eff_pos_scale * (
                self._R_map @ (ctrl_pos_xr - self._anchor_ctrl_pos_xr)
            )
            raw_target_pos = self._anchor_ee_pos + delta_pos_robot

            if self._position_only:
                raw_target_rot = self._anchor_ee_rot
            else:
                delta_rot_xr = ctrl_rot_xr @ self._anchor_ctrl_rot_xr.T
                delta_rot_robot = self._R_map @ delta_rot_xr @ self._R_map.T
                delta_rot_robot = _scale_rotation(delta_rot_robot, eff_rot_scale)
                raw_target_rot = delta_rot_robot @ self._anchor_ee_rot

            alpha = float(np.clip(self.config.smoothing_alpha, 0.01, 1.0))
            self._target_pos = (1.0 - alpha) * self._target_pos + alpha * raw_target_pos
            self._target_rot = _slerp_rotmat(self._target_rot, raw_target_rot, alpha)

        # 3-DOF PaXini gripper mapping (jaw width + L/R rotating fingers).
        vx, vy = self._shape_thumbstick(state.thumbstick)
        finger_input_active = False

        allow_jaw = self._clutch_engaged or not self.config.gripper_requires_clutch
        allow_finger = self._clutch_engaged or not self.config.finger_requires_clutch

        if self.config.control_profile == "joystick_precision":
            # Horizontal X = jaw width (handedness-aware: outward = open, inward = grip).
            #   Right controller: +X (right) opens, -X (left) grips.
            #   Left controller:  -X (left)  opens, +X (right) grips.
            if allow_jaw and vx != 0.0:
                hand_sign = -1.0 if state.handedness == "left" else 1.0
                jaw_sign = (-1.0 if self.config.gripper_invert else 1.0) * hand_sign
                delta_mm = jaw_sign * vx * float(self.config.gripper_speed_mm_s) * gripper_speed_mult * dt
                if self.config.gripper_max_step_mm > 0.0:
                    max_step_mm = float(self.config.gripper_max_step_mm) * gripper_speed_mult
                    delta_mm = float(np.clip(delta_mm, -max_step_mm, max_step_mm))
                min_allowed = (
                    max(self.config.gripper_min_width_mm, self._closing_floor_mm)
                    if (self._closing_floor_mm is not None and delta_mm < 0.0)
                    else self.config.gripper_min_width_mm
                )
                self._gripper_width_mm = float(
                    np.clip(
                        self._gripper_width_mm + delta_mm,
                        min_allowed,
                        self.config.gripper_max_width_mm,
                    )
                )

            # Vertical Y = synchronized finger pitch (flight-stick / wrist-tilt convention):
            #   Push Up/Forward (vy > 0)   -> +deg (fingertips pitch DOWN/forward toward +158 deg)
            #   Pull Down/Back  (vy < 0)   -> -deg (fingertips pitch UP/back toward -158 deg)
            if allow_finger and vy != 0.0:
                finger_input_active = True
                f_sign = -1.0 if self.config.finger_invert else 1.0
                delta_deg = f_sign * vy * float(self.config.finger_speed_deg_s) * gripper_speed_mult * dt
                if self.config.finger_max_step_deg > 0.0:
                    max_step_deg = float(self.config.finger_max_step_deg) * gripper_speed_mult
                    delta_deg = float(np.clip(delta_deg, -max_step_deg, max_step_deg))
                self._left_finger_deg = float(
                    np.clip(
                        self._left_finger_deg + delta_deg,
                        self.config.finger_min_deg,
                        self.config.finger_max_deg,
                    )
                )
                self._right_finger_deg = float(
                    np.clip(
                        self._right_finger_deg + delta_deg,
                        self.config.finger_min_deg,
                        self.config.finger_max_deg,
                    )
                )
        else:
            # "trigger_jaws": Index Trigger = analog jaw width; Stick Y = sync pitch; Stick X = diff roll.
            if allow_jaw:
                desired_mm = self._map_trigger_to_width_mm(state.trigger)
                g_alpha = float(np.clip(self.config.trigger_smoothing_alpha, 0.01, 1.0))
                smoothed = (1.0 - g_alpha) * self._gripper_width_mm + g_alpha * desired_mm
                delta_mm = smoothed - self._gripper_width_mm
                if self.config.gripper_max_step_mm > 0.0:
                    delta_mm = float(
                        np.clip(delta_mm, -self.config.gripper_max_step_mm, self.config.gripper_max_step_mm)
                    )
                min_allowed = (
                    max(self.config.gripper_min_width_mm, self._closing_floor_mm)
                    if (self._closing_floor_mm is not None and delta_mm < 0.0)
                    else self.config.gripper_min_width_mm
                )
                self._gripper_width_mm = float(
                    np.clip(
                        self._gripper_width_mm + delta_mm,
                        min_allowed,
                        self.config.gripper_max_width_mm,
                    )
                )

            if allow_finger and (vy != 0.0 or vx != 0.0):
                finger_input_active = True
                f_sign = -1.0 if self.config.finger_invert else 1.0
                sync_d = f_sign * vy * float(self.config.finger_speed_deg_s) * dt
                diff_d = f_sign * vx * float(self.config.finger_speed_deg_s) * dt
                dl = sync_d + diff_d
                dr = sync_d - diff_d
                if self.config.finger_max_step_deg > 0.0:
                    cap = float(self.config.finger_max_step_deg)
                    dl = float(np.clip(dl, -cap, cap))
                    dr = float(np.clip(dr, -cap, cap))
                self._left_finger_deg = float(
                    np.clip(self._left_finger_deg + dl, self.config.finger_min_deg, self.config.finger_max_deg)
                )
                self._right_finger_deg = float(
                    np.clip(self._right_finger_deg + dr, self.config.finger_min_deg, self.config.finger_max_deg)
                )

        return MapperOutput(
            target_pos=self._target_pos.copy(),
            target_rot=self._target_rot.copy(),
            gripper_width_mm=self._gripper_width_mm,
            left_finger_deg=self._left_finger_deg,
            right_finger_deg=self._right_finger_deg,
            clutch_engaged=self._clutch_engaged,
            precision_mode=self._precision_mode,
            position_only=self._position_only,
            home_requested=home_requested,
            finger_center_requested=finger_center_requested,
            finger_input_active=finger_input_active,
            forward_aligned=forward_aligned,
            stale=False,
        )
