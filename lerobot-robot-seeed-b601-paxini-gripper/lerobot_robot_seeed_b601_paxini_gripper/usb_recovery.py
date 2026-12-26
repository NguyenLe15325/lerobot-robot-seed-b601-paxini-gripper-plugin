"""Non-blocking background USB recovery for FE-URT-1 servos, PaXini tactile board, and cameras.

Design invariant (Single-Owner Hardware I/O):
  - All port discovery, serial open/close, EEPROM verification, and camera reconnect retries
    run on background daemon threads so the 6-DOF arm CAN loop (and RS-06 ~200 ms CAN watchdog)
    is never blocked.
  - While `_gripper_bus_lost` is True, the main thread skips all Feetech I/O, giving the servo
    recovery thread exclusive ownership until `_gripper_bus_lost` is cleared after live pose sync.
  - Tactile recovery only touches `gripper.sensor` (preserving free-air tare offsets) and sets
    `_pending_tactile_torque_restore = True` so the main thread performs any Feetech torque
    re-enable synchronously on the next tick (zero cross-thread servo I/O or state races).
  - Camera recovery only touches `cameras[key]` while `key in _camera_lost` (during which the
    main thread serves cached frames).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from paxini_gripper.drivers.feetech_bus import FeetechSTSBus, SafetyLimitError
from paxini_gripper.drivers.paxini_sensor import PaxiniHighSpeedSensor

if TYPE_CHECKING:
    from .seeed_b601_paxini_follower import SeeedB601PaxiniFollowerBase

logger = logging.getLogger(__name__)


def _looks_like_serial_port(port: str) -> bool:
    p = port.strip().lower()
    return p.startswith("com") or p.startswith("/dev/tty") or p.startswith("/dev/cu.")


class USBRecoveryManager:
    """Manages non-blocking background USB reconnection for robot peripherals."""

    def __init__(self, robot: SeeedB601PaxiniFollowerBase) -> None:
        self._robot = robot
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self._servo_thread: threading.Thread | None = None
        self._tactile_thread: threading.Thread | None = None
        self._camera_threads: dict[str, threading.Thread] = {}
        self.camera_lost: set[str] = set()
        self.last_camera_frames: dict[str, Any] = {}
        self.tactile_unhealthy_since: float | None = None
        self.pending_tactile_torque_restore: bool = False

    def reset_for_connect(self) -> None:
        self.stop_event.clear()
        self.camera_lost.clear()
        self.last_camera_frames.clear()
        self.tactile_unhealthy_since = None
        self.pending_tactile_torque_restore = False

    def stop_all(self, *, join: bool = True, timeout_s: float = 0.25) -> None:
        self.stop_event.set()
        if join:
            for t in (self._servo_thread, self._tactile_thread, *self._camera_threads.values()):
                if t is not None and t.is_alive():
                    t.join(timeout=timeout_s)
        self._servo_thread = None
        self._tactile_thread = None
        self._camera_threads.clear()
        self.camera_lost.clear()
        self.last_camera_frames.clear()
        self.tactile_unhealthy_since = None
        self.pending_tactile_torque_restore = False

    # ------------------------------------------------------------------
    # 1. Feetech FE-URT-1 Servo Bus Recovery
    # ------------------------------------------------------------------
    def start_servo_recovery(self) -> None:
        r = self._robot
        if not r.config.auto_reconnect_usb or self.stop_event.is_set():
            return
        with self.lock:
            if r.gripper is None:
                return
            if self._servo_thread is not None and self._servo_thread.is_alive():
                return
            t = threading.Thread(
                target=self._servo_recovery_loop,
                name="b601-paxini-servo-recovery",
                daemon=True,
            )
            self._servo_thread = t
            t.start()

    def _servo_recovery_loop(self) -> None:
        r = self._robot
        gripper = r.gripper
        if gripper is None:
            return
        # Close stale COM handle first so Windows allows replugging onto the same port.
        try:
            gripper.bus.close()
        except Exception:
            pass

        interval = max(0.05, float(r.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self.stop_event.is_set() and r._gripper_bus_lost:
            if self.stop_event.wait(timeout=wait_s):
                return
            wait_s = interval
            if self._try_reconnect_servo_once():
                return

    def _try_reconnect_servo_once(self) -> bool:
        r = self._robot
        gripper = r.gripper
        if gripper is None or self.stop_event.is_set():
            return False

        s_cfg = gripper.cfg.servos
        is_real_bus = isinstance(gripper.bus, FeetechSTSBus)
        cand_bus: Any = (
            FeetechSTSBus(
                port=r._gripper_servo_port_cfg,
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
            # Re-verify single-turn [0, 4095] EEPROM safety on ALL 3 servos before torque-on.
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

            with self.lock:
                if (
                    self.stop_event.is_set()
                    or r.gripper is not gripper
                    or r._emergency_disable_requested
                ):
                    if is_real_bus:
                        self._quiet_close(cand_bus)
                    return False

                want_torque = bool(
                    r._gripper_should_enable_torque
                    and not (
                        r._tactile_fault_active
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

                # Sync to live physical pose (never auto-open/drop a held object on reconnect).
                r._last_gripper_cmd_mm = cur_w
                r._last_left_finger_cmd_deg = cur_l
                r._last_right_finger_cmd_deg = cur_r
                r._clear_force_guard_latch()
                r._obs_fresh_for_action = False
                r._consecutive_gripper_errors = 0
                self.pending_tactile_torque_restore = False
                r._gripper_bus_lost = False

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
                self._quiet_close(cand_bus)
            return False
        except Exception as exc:
            logger.debug("Feetech FE-URT-1 reconnect attempt failed: %s", exc)
            if is_real_bus:
                self._quiet_close(cand_bus)
            return False

    # ------------------------------------------------------------------
    # 2. PaXini Tactile High-Speed Board Recovery
    # ------------------------------------------------------------------
    def note_tactile_health(self, tactile_healthy: bool) -> None:
        r = self._robot
        if not r.config.enable_tactile or r.gripper is None or r.gripper.sensor is None:
            return
        if tactile_healthy:
            self.tactile_unhealthy_since = None
            r._tactile_fault_active = False
            return

        r._tactile_fault_active = True
        now = time.monotonic()
        if self.tactile_unhealthy_since is None:
            self.tactile_unhealthy_since = now

        if not r.config.auto_reconnect_usb or self.stop_event.is_set():
            return

        sensor = r.gripper.sensor
        poll_thread = getattr(sensor, "_thread", None)
        stream_dead = isinstance(sensor, PaxiniHighSpeedSensor) and (
            poll_thread is None or not poll_thread.is_alive()
        )
        if stream_dead or (now - self.tactile_unhealthy_since) >= float(
            r.config.tactile_reconnect_stale_s
        ):
            self._start_tactile_recovery()

    def _start_tactile_recovery(self) -> None:
        r = self._robot
        with self.lock:
            if r.gripper is None or r.gripper.sensor is None or self.stop_event.is_set():
                return
            if self._tactile_thread is not None and self._tactile_thread.is_alive():
                return
            t = threading.Thread(
                target=self._tactile_recovery_loop,
                name="b601-paxini-tactile-recovery",
                daemon=True,
            )
            self._tactile_thread = t
            t.start()

    def _tactile_recovery_loop(self) -> None:
        r = self._robot
        gripper = r.gripper
        if gripper is None or gripper.sensor is None:
            return
        old_sensor = gripper.sensor
        is_real_sensor = isinstance(old_sensor, PaxiniHighSpeedSensor)

        # Preserve initial free-air tare offsets so reconnecting while holding an object
        # still measures true contact force instead of zeroing out the held load.
        saved_tare: tuple[np.ndarray | None, ...] = (None, None, None, None)
        if is_real_sensor:
            with old_sensor._lock:
                saved_tare = (
                    old_sensor._tare_left.copy(),
                    old_sensor._tare_right.copy(),
                    None if old_sensor._tare_taxels_left is None else old_sensor._tare_taxels_left.copy(),
                    None if old_sensor._tare_taxels_right is None else old_sensor._tare_taxels_right.copy(),
                )
            # Release stale COM handle immediately while keeping old_sensor attached so
            # get_latest() returns frozen frame and Layer-2 fail-safe stays active.
            self._quiet_close(old_sensor)

        logger.warning(
            "[TACTILE RECOVERY] Starting background PaXini USB recovery (Layer-2 closing fail-safe active)."
        )
        interval = max(0.05, float(r.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self.stop_event.is_set() and r.gripper is gripper:
            if self.stop_event.wait(timeout=wait_s):
                return
            wait_s = interval
            if self._try_reconnect_tactile_once(gripper, old_sensor, is_real_sensor, saved_tare):
                return

    def _try_reconnect_tactile_once(
        self,
        gripper: Any,
        old_sensor: Any,
        is_real_sensor: bool,
        saved_tare: tuple[np.ndarray | None, ...],
    ) -> bool:
        r = self._robot
        if self.stop_event.is_set() or r.gripper is not gripper:
            return False

        new_sensor: Any = old_sensor
        try:
            if is_real_sensor:
                exclude_ports: set[str] = set()
                if not r.config.mock_arm and _looks_like_serial_port(r.config.port):
                    exclude_ports.add(r.config.port)
                if isinstance(gripper.bus, FeetechSTSBus) and gripper.bus.is_connected:
                    exclude_ports.add(gripper.bus.port)

                new_sensor = PaxiniHighSpeedSensor(
                    port=r._gripper_tactile_port_cfg,
                    left_channel=old_sensor.left_channel,
                    right_channel=old_sensor.right_channel,
                    poll_hz=getattr(old_sensor, "poll_hz", 100.0),
                    exclude_ports=exclude_ports,
                )
                tl, tr, ttl, ttr = saved_tare
                if tl is not None:
                    new_sensor._tare_left = tl.copy()
                if tr is not None:
                    new_sensor._tare_right = tr.copy()
                if ttl is not None:
                    new_sensor._tare_taxels_left = ttl.copy()
                if ttr is not None:
                    new_sensor._tare_taxels_right = ttr.copy()

                new_sensor.connect(require_binding=True)

                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if self.stop_event.is_set():
                        self._quiet_close(new_sensor)
                        return False
                    if new_sensor.has_received_frame:
                        break
                    time.sleep(0.05)
                if not new_sensor.has_received_frame:
                    self._quiet_close(new_sensor)
                    return False
            else:
                if not getattr(old_sensor, "_connected", True):
                    old_sensor.connect()
                if not gripper.is_tactile_healthy():
                    return False

            with self.lock:
                if self.stop_event.is_set() or r.gripper is not gripper:
                    if is_real_sensor:
                        self._quiet_close(new_sensor)
                    return False

                gripper.sensor = new_sensor
                r._tactile_fault_active = False
                self.tactile_unhealthy_since = None
                # Defer any Feetech servo torque restore to the main thread (single-owner servo I/O).
                if r._gripper_should_enable_torque and not gripper.torque_enabled:
                    self.pending_tactile_torque_restore = True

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
                self._quiet_close(new_sensor)
            return False

    # ------------------------------------------------------------------
    # 3. USB Camera Recovery (RealSense D405 / OpenCV)
    # ------------------------------------------------------------------
    def fill_cached_camera_obs(
        self,
        obs_dict: dict[str, Any],
        cam_key: str,
        want_rgb: bool,
        want_depth: bool,
    ) -> None:
        r = self._robot
        if want_rgb:
            cached = self.last_camera_frames.get(cam_key)
            if cached is None:
                shape = r._cameras_ft.get(cam_key, (480, 640, 3))
                cached = np.zeros(shape, dtype=np.uint8)
            obs_dict[cam_key] = cached
        if want_depth:
            d_key = f"{cam_key}_depth"
            cached_d = self.last_camera_frames.get(d_key)
            if cached_d is None:
                shape_d = r._cameras_ft.get(d_key, (480, 640, 1))
                cached_d = np.zeros(shape_d, dtype=np.uint16)
            obs_dict[d_key] = cached_d

    def mark_camera_lost(self, cam_key: str) -> None:
        r = self._robot
        with self.lock:
            self.camera_lost.add(cam_key)
            if not r.config.auto_reconnect_usb or self.stop_event.is_set() or cam_key not in r.cameras:
                return
            t = self._camera_threads.get(cam_key)
            if t is not None and t.is_alive():
                return
            t = threading.Thread(
                target=self._camera_recovery_loop,
                args=(cam_key,),
                name=f"b601-camera-recovery-{cam_key}",
                daemon=True,
            )
            self._camera_threads[cam_key] = t
            t.start()

    def _camera_recovery_loop(self, cam_key: str) -> None:
        r = self._robot
        cam = r.cameras.get(cam_key)
        cfg = r.config.cameras.get(cam_key)
        if cam is None or cfg is None:
            return
        want_rgb = getattr(cam, "use_rgb", getattr(cfg, "use_rgb", True))
        want_depth = getattr(cam, "use_depth", getattr(cfg, "use_depth", False))

        self._quiet_disconnect(cam)
        interval = max(0.05, float(r.config.usb_reconnect_interval_s))
        wait_s = min(0.5, interval)
        while not self.stop_event.is_set() and cam_key in self.camera_lost:
            if self.stop_event.wait(timeout=wait_s):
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

                with self.lock:
                    if self.stop_event.is_set():
                        self._quiet_disconnect(cam)
                        return
                    if rgb_frame is not None:
                        self.last_camera_frames[cam_key] = rgb_frame
                    if depth_frame is not None:
                        self.last_camera_frames[f"{cam_key}_depth"] = depth_frame
                    self.camera_lost.discard(cam_key)

                logger.info("[CAMERA RECOVERED] Reconnected camera '%s'.", cam_key)
                return
            except Exception as exc:
                logger.debug("Camera '%s' reconnect attempt failed: %s", cam_key, exc)
                self._quiet_disconnect(cam)

    @staticmethod
    def _quiet_close(obj: Any) -> None:
        try:
            obj.close()
        except Exception:
            pass

    @staticmethod
    def _quiet_disconnect(cam: Any) -> None:
        try:
            cam.disconnect()
        except Exception:
            pass
