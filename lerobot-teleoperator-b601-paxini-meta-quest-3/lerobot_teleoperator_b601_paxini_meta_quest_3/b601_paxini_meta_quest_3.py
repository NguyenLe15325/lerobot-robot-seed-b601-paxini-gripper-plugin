"""LeRobot Teleoperator implementation: Meta Quest 3 WebXR for B601-RS + PaXini Tactile Gripper v2."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.processor import RobotAction
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from .config_b601_paxini_meta_quest_3 import B601PaxiniMetaQuest3TeleopConfig
from .kinematics.b601_paxini_ik import (
    ALL_ACTION_JOINT_NAMES,
    ARM_JOINT_NAMES,
    B601PaxiniKinematics,
    IKParams,
    IKStepResult,
)
from .kinematics.mapping import ControllerState, MapperConfig, QuestPoseMapper
from .viz.meshcat_viz import B601PaxiniMeshcatVisualizer, StatusColorName
from .webxr.server import WebXRServer

logger = logging.getLogger(__name__)


@dataclass
class TeleopTelemetry:
    """Snapshot of the most recent get_action() step for monitoring and logging."""

    client_connected: bool
    clutch_engaged: bool
    precision_mode: bool
    position_only: bool
    homing: bool
    finger_centering: bool
    gripper_width_mm: float
    left_finger_deg: float
    right_finger_deg: float
    target_pos: np.ndarray
    fk_pos: np.ndarray
    pos_error: float
    rot_error: float
    converged: bool
    limit_hit: bool
    step_clamped: bool
    q_arm_rad: np.ndarray
    action: dict[str, float]


class B601PaxiniMetaQuest3Teleop(Teleoperator):
    """Meta Quest 3 WebXR 9-DOF teleoperator for Seeed reBot B601-RS + PaXini Tactile Gripper v2.

    Reads 6-DOF controller pose, deadman clutch (grip), 2-axis thumbstick (finger pitch Y +
    handed jaw open/grip X with anti-crosstalk), Index Trigger (precision snail mode or
    analog jaws), and utility buttons (A/X=arm-only home, Click Thumbstick=finger-only home,
    B/Y=orientation lock / double-tap=align forward) over WebXR; solves Pinocchio CLIK at
    `gripper_tcp_link`; animates all 10 joints in MeshCat; and emits 9-DOF LeRobot actions
    compatible with `seeed_b601_rs_paxini_follower`.
    """

    config_class = B601PaxiniMetaQuest3TeleopConfig
    name = "b601_paxini_meta_quest_3"

    def __init__(self, config: B601PaxiniMetaQuest3TeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self._is_connected = False

        self._kin: B601PaxiniKinematics | None = None
        self._mapper: QuestPoseMapper | None = None
        self._server: WebXRServer | None = None
        self._viz: B601PaxiniMeshcatVisualizer | None = None

        self._home_q = np.zeros(6, dtype=float)
        self._q_arm = np.zeros(6, dtype=float)
        self._gripper_width_mm = float(config.initial_gripper_width_mm)
        self._left_finger_deg = float(config.initial_left_finger_deg)
        self._right_finger_deg = float(config.initial_right_finger_deg)

        # Smooth arm-only homing interpolation state (Button A/X).
        self._homing_active = False
        self._homing_start_t = 0.0
        self._homing_start_q = np.zeros(6, dtype=float)
        self._homing_start_width_mm = float(config.initial_gripper_width_mm)

        # Smooth finger-only homing interpolation state (Click Thumbstick).
        self._finger_center_active = False
        self._finger_center_start_t = 0.0
        self._finger_center_start_left_deg = 0.0
        self._finger_center_start_right_deg = 0.0

        # Optional tactile / force-guard telemetry from send_feedback().
        self._feedback_status: dict[str, Any] = {}
        self._last_telemetry: TeleopTelemetry | None = None

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{joint}.pos": float for joint in ALL_ACTION_JOINT_NAMES}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def visualizer_url(self) -> str | None:
        return self._viz.url if self._viz is not None else None

    @property
    def webxr_urls(self) -> list[str]:
        return self._server.connection_urls() if self._server is not None else []

    @property
    def last_telemetry(self) -> TeleopTelemetry | None:
        return self._last_telemetry

    @property
    def kinematics(self) -> B601PaxiniKinematics | None:
        return self._kin

    def inject_controller_state(self, state: ControllerState) -> None:
        """Inject synthetic controller state directly (for simulation dry-runs & tests)."""
        if self._server is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self._server.inject_state(state)

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        ik_params = IKParams(
            max_iter=self.config.ik_max_iter,
            tolerance=self.config.ik_tolerance,
            step_size=self.config.ik_step_size,
            damping=self.config.ik_damping,
            max_joint_step_rad=self.config.max_joint_step_rad,
            position_tol_m=self.config.ik_position_tol_m,
            orientation_tol_rad=self.config.ik_orientation_tol_rad,
        )
        self._kin = B601PaxiniKinematics(
            arm_variant=self.config.arm_variant,
            urdf_path=self.config.urdf_path,
            ee_frame_name=self.config.ee_frame_name,
            params=ik_params,
            use_follower_limits=self.config.use_follower_limits,
        )

        if self.config.home_q is not None:
            if len(self.config.home_q) != 6:
                raise ValueError(f"home_q must have 6 values, got {len(self.config.home_q)}.")
            self._home_q = np.clip(
                np.asarray(self.config.home_q, dtype=float),
                self._kin.lower_limits[:6],
                self._kin.upper_limits[:6],
            )
        else:
            self._home_q = self._kin.default_home_q()

        self._q_arm = self._home_q.copy()
        self._gripper_width_mm = float(
            np.clip(
                self.config.initial_gripper_width_mm,
                self.config.gripper_min_width_mm,
                self.config.gripper_max_width_mm,
            )
        )
        self._left_finger_deg = float(
            np.clip(
                self.config.initial_left_finger_deg,
                self.config.finger_min_deg,
                self.config.finger_max_deg,
            )
        )
        self._right_finger_deg = float(
            np.clip(
                self.config.initial_right_finger_deg,
                self.config.finger_min_deg,
                self.config.finger_max_deg,
            )
        )
        self._homing_active = False
        self._finger_center_active = False
        self._feedback_status.clear()

        init_pos, init_rot = self._kin.compute_fk(self._q_arm)
        mapper_cfg = MapperConfig(
            clutch_threshold=self.config.clutch_threshold,
            pos_scale=self.config.pos_scale,
            rot_scale=self.config.rot_scale,
            frame_alignment=self.config.frame_alignment,
            base_yaw_offset_deg=self.config.base_yaw_offset_deg,
            smoothing_alpha=self.config.smoothing_alpha,
            packet_timeout_s=self.config.packet_timeout_s,
            control_profile=self.config.control_profile,
            precision_scale=self.config.precision_scale,
            gripper_precision_scale=self.config.gripper_precision_scale,
            trigger_precision_threshold=self.config.trigger_precision_threshold,
            stick_deadzone=self.config.stick_deadzone,
            stick_axis_dominance_ratio=self.config.stick_axis_dominance_ratio,
            gripper_min_width_mm=self.config.gripper_min_width_mm,
            gripper_max_width_mm=self.config.gripper_max_width_mm,
            gripper_speed_mm_s=self.config.gripper_speed_mm_s,
            gripper_max_step_mm=self.config.gripper_max_step_mm,
            gripper_invert=self.config.gripper_invert,
            gripper_requires_clutch=self.config.gripper_requires_clutch,
            trigger_smoothing_alpha=self.config.trigger_smoothing_alpha,
            trigger_deadzone=self.config.trigger_deadzone,
            finger_min_deg=self.config.finger_min_deg,
            finger_max_deg=self.config.finger_max_deg,
            finger_speed_deg_s=self.config.finger_speed_deg_s,
            finger_max_step_deg=self.config.finger_max_step_deg,
            finger_invert=self.config.finger_invert,
            finger_requires_clutch=self.config.finger_requires_clutch,
            double_tap_window_s=self.config.double_tap_window_s,
        )
        self._mapper = QuestPoseMapper(
            initial_ee_pos=init_pos,
            initial_ee_rot=init_rot,
            config=mapper_cfg,
            initial_gripper_width_mm=self._gripper_width_mm,
            initial_left_finger_deg=self._left_finger_deg,
            initial_right_finger_deg=self._right_finger_deg,
        )

        self._server = WebXRServer(
            host=self.config.host,
            port=self.config.port,
            use_ssl=self.config.use_ssl,
            cert_dir=self.config.cert_dir,
            handedness=self.config.handedness,
        )

        try:
            if self.config.enable_visualizer:
                self._viz = B601PaxiniMeshcatVisualizer(
                    self._kin,
                    zmq_url=self.config.meshcat_zmq_url,
                    open_browser=self.config.open_browser,
                    max_fps=self.config.visualizer_fps,
                )
                q_full = self._kin.build_full_q(
                    self._q_arm,
                    self._gripper_width_mm,
                    self._left_finger_deg,
                    self._right_finger_deg,
                )
                self._viz.update(
                    q_full,
                    target_pos=init_pos,
                    target_rot=init_rot,
                    ee_pos=init_pos,
                    ee_rot=init_rot,
                    status="idle",
                    force=True,
                )

            if self.config.start_server:
                self._server.start()
                urls = self._server.connection_urls()
                self._write_connection_info(urls)

                if self._viz is not None:
                    # Allow MeshCat's background server subprocess to flush its startup line first
                    # so our Quest 3 connection banner stays cleanly at the bottom of the terminal.
                    time.sleep(0.15)

                lan_urls = [u for u in urls if "://localhost:" not in u]
                local_urls = [u for u in urls if "://localhost:" in u]

                if self.config.wait_for_client:
                    print("\n" + "=" * 72)
                    print("B601-RS + PaXini v2 — Meta Quest 3 WebXR Teleop")
                    for u in lan_urls:
                        print(f"  Quest 3 Wi-Fi URL  : {u}")
                    for u in local_urls:
                        print(f"  USB-C Local URL    : {u}")
                    print(
                        f"  USB-C adb reverse  : adb reverse tcp:{self._server.bound_port} tcp:{self._server.bound_port}"
                    )
                    if self._viz is not None:
                        print(f"  MeshCat 3D Preview : {self._viz.url}")
                    print("-" * 72)
                    print("Waiting for Quest 3 headset to connect (press Ctrl+C to cancel)...")
                    print("  1. Open the Quest 3 Wi-Fi URL above in the Meta Quest Browser.")
                    print("  2. Accept the self-signed certificate warning once.")
                    print("  3. Tap 'Start Passthrough AR' to begin streaming.")
                    print("=" * 72, flush=True)

                    ws_announced = False
                    while not self._server.get_state().connected:
                        if not ws_announced and self._server.has_ws_client:
                            ws_announced = True
                            print(
                                "  [OK] Quest 3 browser connected — tap 'Start Passthrough AR' to start streaming...",
                                flush=True,
                            )
                        elif ws_announced and not self._server.has_ws_client:
                            ws_announced = False
                        time.sleep(0.1)
                    print("  [OK] Quest 3 WebXR streaming active! Starting teleop...\n", flush=True)
                else:
                    logger.info("B601+PaXini Meta Quest 3 WebXR URLs: %s", ", ".join(urls))

            self._is_connected = True
            if calibrate:
                self.calibrate()
            self.configure()
        except BaseException:
            self._cleanup_resources()
            raise

    def _write_connection_info(self, urls: list[str]) -> None:
        try:
            info_dir = Path.home() / ".cache" / "lerobot_teleoperator_b601_paxini_meta_quest_3"
            info_dir.mkdir(parents=True, exist_ok=True)
            lines = []
            if self._viz is not None:
                lines.append(f"MeshCat: {self._viz.url}")
            for u in urls:
                lines.append(f"WebXR:   {u}")
            if self._server is not None:
                lines.append(
                    f"USB adb: adb reverse tcp:{self._server.bound_port} tcp:{self._server.bound_port}"
                )
            (info_dir / "urls.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def calibrate(self) -> None:
        logger.debug("%s uses clutch-relative WebXR mapping; no hardware calibration required.", self)

    def configure(self) -> None:
        pass

    def _to_action_dict(
        self,
        q_arm_rad: np.ndarray,
        gripper_width_mm: float,
        left_finger_deg: float,
        right_finger_deg: float,
    ) -> dict[str, float]:
        assert self._kin is not None
        mode = self.config.action_space_mode
        spec = self._kin.spec
        action: dict[str, float] = {}

        if mode == "urdf_rad":
            for idx, name in enumerate(ARM_JOINT_NAMES):
                action[f"{name}.pos"] = float(q_arm_rad[idx])
            action["gripper.pos"] = float(gripper_width_mm) / 1000.0
            action["left_finger.pos"] = math.radians(float(left_finger_deg))
            action["right_finger.pos"] = math.radians(float(right_finger_deg))
            return action

        if mode == "urdf_deg":
            for idx, name in enumerate(ARM_JOINT_NAMES):
                action[f"{name}.pos"] = float(math.degrees(q_arm_rad[idx]))
            action["gripper.pos"] = float(gripper_width_mm)
            action["left_finger.pos"] = float(left_finger_deg)
            action["right_finger.pos"] = float(right_finger_deg)
            return action

        # Default: "seeed_b601_paxini_follower" -> exact 9-DOF drop-in for seeed_b601_rs_paxini_follower.
        for idx, name in enumerate(ARM_JOINT_NAMES):
            motor_deg = math.degrees(float(q_arm_rad[idx]))
            direction = spec.follower_action_directions[name]
            action[f"{name}.pos"] = float(motor_deg / direction)

        action["gripper.pos"] = float(gripper_width_mm)
        action["left_finger.pos"] = float(left_finger_deg)
        action["right_finger.pos"] = float(right_finger_deg)
        return action

    def _step_homing(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._kin is not None
        assert self._mapper is not None
        duration = max(1e-3, float(self.config.home_duration_s))
        t = min(1.0, (now - self._homing_start_t) / duration)
        smooth_t = t * t * (3.0 - 2.0 * t)

        # Arm-only homing: never alters rotating finger angles (and keeps jaw width by default).
        self._q_arm = (1.0 - smooth_t) * self._homing_start_q + smooth_t * self._home_q

        if self.config.home_opens_gripper:
            target_w = float(self.config.initial_gripper_width_mm)
            self._gripper_width_mm = (
                (1.0 - smooth_t) * self._homing_start_width_mm + smooth_t * target_w
            )
            self._mapper.sync_gripper_width_mm(self._gripper_width_mm)

        fk_pos, fk_rot = self._kin.compute_fk(self._q_arm)
        self._mapper.sync_target_pose(fk_pos, fk_rot)
        if t >= 1.0:
            self._homing_active = False
        return self._q_arm.copy(), fk_pos, fk_rot

    def _step_finger_center(self, now: float) -> None:
        assert self._mapper is not None
        duration = max(1e-3, float(self.config.finger_center_duration_s))
        t = min(1.0, (now - self._finger_center_start_t) / duration)
        smooth_t = t * t * (3.0 - 2.0 * t)
        self._left_finger_deg = (1.0 - smooth_t) * self._finger_center_start_left_deg
        self._right_finger_deg = (1.0 - smooth_t) * self._finger_center_start_right_deg
        self._mapper.sync_finger_angles_deg(self._left_finger_deg, self._right_finger_deg)
        if t >= 1.0:
            self._finger_center_active = False

    def get_action(self) -> RobotAction:
        if not self.is_connected or self._kin is None or self._mapper is None or self._server is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        now = time.monotonic()
        state = self._server.get_state()
        cur_pos, cur_rot = self._kin.compute_fk(self._q_arm)
        mapped = self._mapper.update(state, now, cur_pos, cur_rot)

        self._gripper_width_mm = mapped.gripper_width_mm
        # Grace window (0.15 s) so slight thumbstick deflection during the click/release itself
        # does not immediately cancel finger-only homing.
        if (
            mapped.finger_input_active
            and self._finger_center_active
            and not state.button_stick
            and (now - self._finger_center_start_t) >= 0.15
        ):
            self._finger_center_active = False

        if mapped.finger_center_requested:
            self._finger_center_active = True
            self._finger_center_start_t = now
            self._finger_center_start_left_deg = self._left_finger_deg
            self._finger_center_start_right_deg = self._right_finger_deg

        if not self._finger_center_active:
            self._left_finger_deg = mapped.left_finger_deg
            self._right_finger_deg = mapped.right_finger_deg
        else:
            self._step_finger_center(now)

        if mapped.forward_aligned:
            logger.info("Forward (+X) direction aligned to controller pointer.")

        if mapped.home_requested:
            self._homing_active = True
            self._homing_start_t = now
            self._homing_start_q = self._q_arm.copy()
            self._homing_start_width_mm = self._gripper_width_mm
            if self._viz is not None:
                self._viz.clear_trail()

        if mapped.clutch_engaged and self._homing_active:
            self._homing_active = False

        ik_result: IKStepResult | None = None
        viz_status: StatusColorName = "idle"

        if self._homing_active:
            _, fk_pos, fk_rot = self._step_homing(now)
            target_pos, target_rot = fk_pos, fk_rot
            pos_err, rot_err = 0.0, 0.0
            converged, limit_hit, step_clamped = True, False, False
            viz_status = "homing"
        elif mapped.clutch_engaged:
            ik_result = self._kin.solve_ik(
                mapped.target_pos,
                None if mapped.position_only else mapped.target_rot,
                self._q_arm,
                position_only=mapped.position_only,
                gripper_width_mm=self._gripper_width_mm,
                left_finger_deg=self._left_finger_deg,
                right_finger_deg=self._right_finger_deg,
                apply_step_limit=True,
            )
            self._q_arm = ik_result.q_arm.copy()
            fk_pos, fk_rot = ik_result.fk_pos, ik_result.fk_rot
            target_pos, target_rot = mapped.target_pos, mapped.target_rot
            pos_err, rot_err = ik_result.pos_error, ik_result.rot_error
            converged = ik_result.converged
            limit_hit = ik_result.limit_hit
            step_clamped = ik_result.step_clamped
            if limit_hit or not converged:
                viz_status = "limit"
            elif mapped.precision_mode:
                viz_status = "precision"
            else:
                viz_status = "tracking"
        else:
            fk_pos, fk_rot = cur_pos, cur_rot
            target_pos, target_rot = mapped.target_pos, mapped.target_rot
            pos_err, rot_err = 0.0, 0.0
            converged, limit_hit, step_clamped = True, False, False
            viz_status = "precision" if mapped.precision_mode else "idle"

        q_full = self._kin.build_full_q(
            self._q_arm,
            self._gripper_width_mm,
            self._left_finger_deg,
            self._right_finger_deg,
        )
        if self._viz is not None:
            self._viz.update(
                q_full,
                target_pos=target_pos,
                target_rot=target_rot,
                ee_pos=fk_pos,
                ee_rot=fk_rot,
                status=viz_status,
                record_trail=mapped.clutch_engaged,
            )

        status_pkt: dict[str, Any] = {
            "clutch": mapped.clutch_engaged,
            "precision_mode": mapped.precision_mode,
            "precision_scale": float(self.config.precision_scale),
            "gripper_precision_scale": float(self.config.gripper_precision_scale),
            "position_only": mapped.position_only,
            "homing": self._homing_active,
            "finger_centering": self._finger_center_active,
            "converged": converged,
            "limit_hit": limit_hit,
            "step_clamped": step_clamped,
            "gripper_width_mm": round(self._gripper_width_mm, 1),
            "left_finger_deg": round(self._left_finger_deg, 1),
            "right_finger_deg": round(self._right_finger_deg, 1),
        }
        status_pkt.update(self._feedback_status)
        self._server.publish_status(status_pkt)

        action = self._to_action_dict(
            self._q_arm,
            self._gripper_width_mm,
            self._left_finger_deg,
            self._right_finger_deg,
        )
        self._last_telemetry = TeleopTelemetry(
            client_connected=not mapped.stale,
            clutch_engaged=mapped.clutch_engaged,
            precision_mode=mapped.precision_mode,
            position_only=mapped.position_only,
            homing=self._homing_active,
            finger_centering=self._finger_center_active,
            gripper_width_mm=self._gripper_width_mm,
            left_finger_deg=self._left_finger_deg,
            right_finger_deg=self._right_finger_deg,
            target_pos=target_pos,
            fk_pos=fk_pos,
            pos_error=pos_err,
            rot_error=rot_err,
            converged=converged,
            limit_hit=limit_hit,
            step_clamped=step_clamped,
            q_arm_rad=self._q_arm.copy(),
            action=action,
        )
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        """Accept optional robot feedback for anti-windup jaw sync, arm sync, and WebXR tactile HUD.

        Recognized optional keys:
          - `sync_q_rad`: (6,) URDF radians to re-sync arm IK seed & target pose while idle.
          - `gripper.pos` or `actual_gripper_mm`: physical jaw width (mm); when `force_guard_active`
            is True (or `sync_gripper_width` is True), clamps commanded width to eliminate windup!
          - `tactile_left_fz`, `tactile_right_fz`, `force_guard_active`, `tactile_healthy`:
            forwarded to Quest 3 WebXR HUD & controller haptics.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if not feedback:
            return

        if "sync_q_rad" in feedback and self._kin is not None and self._mapper is not None:
            q_sync = np.asarray(feedback["sync_q_rad"], dtype=float)
            if q_sync.shape == (6,):
                self._q_arm = np.clip(q_sync, self._kin.lower_limits[:6], self._kin.upper_limits[:6])
                pos, rot = self._kin.compute_fk(self._q_arm)
                self._mapper.sync_target_pose(pos, rot)

        actual_w = feedback.get("actual_gripper_mm", feedback.get("gripper.pos"))
        force_guard = bool(feedback.get("force_guard_active", False))
        sync_w = bool(feedback.get("sync_gripper_width", False))
        if self._mapper is not None:
            if actual_w is not None:
                actual_w_f = float(actual_w)
                if sync_w:
                    self._gripper_width_mm = actual_w_f
                    self._mapper.sync_gripper_width_mm(actual_w_f)
                if force_guard:
                    # Anti-windup floor: block closing below the force-guarded physical width!
                    self._mapper.set_closing_floor_mm(actual_w_f)
                    if self._gripper_width_mm < actual_w_f:
                        self._gripper_width_mm = actual_w_f
                else:
                    self._mapper.set_closing_floor_mm(None)
            elif "force_guard_active" in feedback and not force_guard:
                self._mapper.set_closing_floor_mm(None)

        for key in ("tactile_left_fz", "tactile_right_fz", "force_guard_active", "tactile_healthy"):
            if key in feedback:
                val = feedback[key]
                self._feedback_status[key] = float(val) if key.endswith("_fz") else bool(val)

    def _cleanup_resources(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        if self._viz is not None:
            self._viz.close()
            self._viz = None
        self._kin = None
        self._mapper = None
        self._is_connected = False

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        self._cleanup_resources()
        logger.info("%s disconnected.", self)
