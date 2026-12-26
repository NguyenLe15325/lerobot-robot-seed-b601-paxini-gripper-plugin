"""Unit & integration tests for SeeedB601RSPaxiniFollower (offline mock mode)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from lerobot.robots.config import RobotConfig
from lerobot.robots.utils import make_robot_from_config

from lerobot_robot_seeed_b601_paxini_gripper import (
    SeeedB601RSPaxiniFollower,
    SeeedB601RSPaxiniFollowerConfig,
    TactileImageRenderer,
)
from lerobot_robot_seeed_b601_paxini_gripper.seeed_b601_paxini_follower import (
    ARM_JOINT_NAMES,
    TACTILE_COP_KEYS,
    TACTILE_WRENCH_KEYS,
)


def _make_mock_robot(**overrides) -> SeeedB601RSPaxiniFollower:
    defaults = dict(
        id="test_rs_paxini",
        mock_arm=True,
        gripper_mock=True,
        gripper_mock_object_width_mm=45.0,
        home_gripper_on_connect=True,
        startup_gripper_width_mm=102.0,
        startup_gripper_speed_ticks_s=2000,
    )
    defaults.update(overrides)
    cfg = SeeedB601RSPaxiniFollowerConfig(**defaults)
    return SeeedB601RSPaxiniFollower(cfg)


def test_lerobot_robot_registration_and_action_schema() -> None:
    assert RobotConfig.get_choice_name(SeeedB601RSPaxiniFollowerConfig) == "seeed_b601_rs_paxini_follower"
    cfg = SeeedB601RSPaxiniFollowerConfig(id="reg_test", mock_arm=True, gripper_mock=True)
    robot = make_robot_from_config(cfg)
    assert isinstance(robot, SeeedB601RSPaxiniFollower)
    # 6 RS arm motors only (stock Motor 7 removed) + 3 PaXini gripper DOFs = 9-DOF action space.
    assert set(robot.motor_names) == set(ARM_JOINT_NAMES)
    assert "gripper" not in robot.motor_names
    assert set(robot.action_features.keys()) == {
        *(f"{m}.pos" for m in ARM_JOINT_NAMES),
        "gripper.pos",
        "left_finger.pos",
        "right_finger.pos",
    }


def test_switchable_observation_features_match_get_observation() -> None:
    # Default: 9-DOF state + 18 tactile wrench floats.
    robot_default = _make_mock_robot()
    robot_default.connect()
    try:
        obs = robot_default.get_observation()
        assert set(obs.keys()) == set(robot_default.observation_features.keys())
        assert len(obs) == 9 + 18
        for k in TACTILE_WRENCH_KEYS:
            assert isinstance(obs[k], float)
        assert robot_default.last_gripper_state is not None
        assert robot_default.last_gripper_state.tactile.left.taxels_n.shape == (239, 3)
    finally:
        robot_default.disconnect()

    # Full switchable mode: wrenches (base frame) + CoP + (64,32,3) tactile images + arm vel/torque.
    robot_full = _make_mock_robot(
        tactile_wrench_frame="base",
        include_tactile_cop=True,
        include_tactile_images=True,
        tactile_image_encoding="heatmap",
        include_arm_vel_torque=True,
    )
    robot_full.connect()
    try:
        obs = robot_full.get_observation()
        assert set(obs.keys()) == set(robot_full.observation_features.keys())
        for k in TACTILE_COP_KEYS:
            assert k in obs
        assert obs["tactile_healthy"] == 1.0
        assert obs["tactile_left_img"].shape == (128, 64, 3)
        assert obs["tactile_left_img"].dtype == np.uint8
        assert obs["tactile_right_img"].shape == (128, 64, 3)
        assert "shoulder_pan.vel" in obs and "shoulder_pan.torque" in obs
    finally:
        robot_full.disconnect()


def test_startup_auto_home_and_zero_baseline_tare() -> None:
    robot = _make_mock_robot(
        startup_gripper_width_mm=102.0,
        home_gripper_on_connect=True,
        tare_tactile_on_connect=True,
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        assert abs(obs["gripper.pos"] - 102.0) <= 1.5
        assert abs(obs["left_finger.pos"]) <= 1.5
        assert abs(obs["right_finger.pos"]) <= 1.5
        # Pads are wide open in free air during startup tare -> zero normal force.
        assert abs(obs["tactile_left_fz"]) < 0.05
        assert abs(obs["tactile_right_fz"]) < 0.05
    finally:
        robot.disconnect()


def test_force_guard_stops_closing_on_virtual_object_and_allows_reopen() -> None:
    robot = _make_mock_robot(
        gripper_mock_object_width_mm=45.0,
        max_grasp_force_n=2.0,
        max_gripper_step_mm=None,
        gripper_speed_ticks_s=3000,
    )
    robot.connect()
    try:
        # Close smoothly onto the 45 mm virtual object (0.8 N/mm stiffness -> 2.0 N at ~42.5 mm).
        # At 3000 ticks/s (~115 mm/s), closing 102 -> 42 mm takes ~0.52 s.
        for _ in range(18):
            applied = robot.send_action({"gripper.pos": 10.0})
            time.sleep(0.05)
            obs = robot.get_observation()

        # Force guard must have halted closing near the virtual object (~42 mm), never crushing to 10 mm!
        assert robot.force_guard_active is True
        assert obs["gripper.pos"] > 38.0
        assert applied["gripper.pos"] > 38.0
        assert max(obs["tactile_left_fz"], obs["tactile_right_fz"]) >= 1.5

        # Opening wider MUST always be allowed immediately even while force is at limit!
        reopen = robot.send_action({"gripper.pos": 90.0})
        assert reopen["gripper.pos"] > 85.0
        assert robot.force_guard_active is False
    finally:
        robot.disconnect()


def test_elastic_object_latched_force_guard_prevents_pumping_oscillation() -> None:
    """Regression test: elastic bottle / hot-glue stick must not pump when stale req_w < object width."""
    robot = _make_mock_robot(
        gripper_mock_object_width_mm=45.0,
        max_grasp_force_n=2.0,
        max_gripper_step_mm=8.0,
        contact_slowdown_force_n=0.3,
        contact_min_step_mm=0.5,
        contact_max_step_mm=1.5,
        contact_speed_ticks_s=1500,
        gripper_speed_ticks_s=3000,
    )
    robot.connect()
    try:
        # 1. Close onto the 45 mm elastic object with a wound-up static teleop target (10 mm).
        for _ in range(30):
            robot.send_action({"gripper.pos": 10.0})
            time.sleep(0.03)
            obs = robot.get_observation()
            if robot.force_guard_active:
                break

        assert robot.force_guard_active is True
        assert robot._force_guard_latched is True
        latched_width = obs["gripper.pos"]
        assert 39.0 <= latched_width <= 45.0

        # 2. Simulate elastic relaxation: force drops below threshold (e.g. 2.0 -> 0.8 N)
        #    while upstream lerobot-teleoperate keeps sending the same stale req_w = 10.0 mm!
        assert robot.gripper is not None and robot.gripper.sensor is not None
        robot.gripper.sensor.inject_forces(left_n=(0.0, 0.0, 0.8), right_n=(0.0, 0.0, 0.8))  # type: ignore[union-attr]

        widths_during_hold = []
        for _ in range(15):
            robot.send_action({"gripper.pos": 10.0})
            time.sleep(0.02)
            obs_hold = robot.get_observation()
            widths_during_hold.append(obs_hold["gripper.pos"])

        # ZERO pumping: latch holds rock-steady without closing deeper!
        assert robot._force_guard_latched is True
        assert max(widths_during_hold) - min(widths_during_hold) < 0.5
        assert min(widths_during_hold) >= latched_width - 0.5

        # 3. Operator commands open (> latched width) -> immediately unlatches and opens!
        robot.gripper.sensor.inject_forces(None, None)  # type: ignore[union-attr]
        reopen = robot.send_action({"gripper.pos": 80.0})
        assert robot._force_guard_latched is False
        assert robot.force_guard_active is False
        assert reopen["gripper.pos"] > latched_width + 3.0
    finally:
        robot.disconnect()


def test_tactile_fault_fail_safe_disables_or_holds() -> None:
    robot = _make_mock_robot(
        on_tactile_fault="disable",
        max_gripper_step_mm=None,
    )
    robot.connect()
    try:
        assert robot.gripper is not None
        assert robot.gripper.torque_enabled is True
        # Simulate tactile sensor unplugging / going stale.
        robot.gripper.sensor.set_stale(True)  # type: ignore[union-attr]
        robot.send_action({"gripper.pos": 40.0})
        # Layer-2 fail-safe must disable Feetech torque instead of blindly squeezing!
        assert robot.gripper.torque_enabled is False
    finally:
        robot.disconnect()


def test_safety_validation_and_slew_limits() -> None:
    # Speed=0 or acc=0 must be rejected (unrestricted max on Feetech STS).
    bad_robot = _make_mock_robot(startup_gripper_speed_ticks_s=0)
    with pytest.raises(ValueError, match="startup_gripper_speed_ticks_s"):
        bad_robot.connect()

    # Slew caps + hardware force ceiling clamp (<= 8.0 N).
    robot = _make_mock_robot(
        max_grasp_force_n=99.0,
        max_gripper_step_mm=5.0,
        max_finger_step_deg=10.0,
    )
    robot.connect()
    try:
        assert robot.gripper is not None
        assert robot._effective_max_grasp_force_n() == pytest.approx(
            robot.gripper.cfg.control.max_safe_force_n
        )
        applied = robot.send_action(
            {"gripper.pos": 0.0, "left_finger.pos": 80.0, "right_finger.pos": -80.0}
        )
        # Must be capped within 1 slew step of startup (102 mm, 0 deg).
        assert applied["gripper.pos"] >= 95.0
        assert abs(applied["left_finger.pos"]) <= 11.0
        assert abs(applied["right_finger.pos"]) <= 11.0
    finally:
        robot.disconnect()


def test_gravity_compensation_pairs_6_arm_joints_on_10dof_urdf() -> None:
    robot = _make_mock_robot(gravity_compensation=True)
    robot.connect()
    try:
        assert robot._gravity_arm_pairing is not None
        assert len(robot._gravity_arm_pairing) == 6
        assert len(robot._gravity_gripper_qidx) == 4

        # Move arm to a lifted horizontal configuration and verify gravity feedforward is non-zero & finite.
        robot.motors["shoulder_lift"].state.pos = math.radians(60.0)
        robot.motors["elbow_flex"].state.pos = math.radians(45.0)
        tau = robot._gravity_feedforward()
        assert set(tau.keys()) == set(ARM_JOINT_NAMES)
        assert all(math.isfinite(v) for v in tau.values())
        assert abs(tau["shoulder_lift"]) > 0.5
        assert abs(tau["elbow_flex"]) > 0.1
    finally:
        robot.disconnect()


def test_overheat_protection_and_tactile_renderer() -> None:
    renderer_rgb = TactileImageRenderer(height=64, width=32, encoding="rgb_force")
    renderer_heat = TactileImageRenderer(height=64, width=32, encoding="heatmap")
    taxels = np.zeros((239, 3), dtype=np.float32)
    taxels[115:125, 2] = 0.4
    img_rgb = renderer_rgb.render(taxels)
    img_heat = renderer_heat.render(taxels)
    assert img_rgb.shape == (64, 32, 3) and img_rgb.dtype == np.uint8
    assert img_heat.shape == (64, 32, 3) and img_heat.dtype == np.uint8
    assert int(img_rgb[:, :, 2].max()) > 100
    assert int(img_heat.max()) > 100

    robot = _make_mock_robot()
    robot.connect()
    try:
        robot.motors["shoulder_lift"].state.t_mos = 130.0  # Exceeds RS 125C overheat threshold
        with pytest.raises(KeyboardInterrupt, match="Overheat"):
            robot.send_action({"shoulder_lift.pos": 10.0})
    finally:
        robot._emergency_disable_requested = True
        robot.disconnect()


def test_connect_homes_gripper_before_enabling_arm_motors() -> None:
    """Regression test: gripper connect/homing must finish BEFORE arm motors are enabled
    so RS-06 CAN watchdogs (e.g. can_timeout=4000 -> ~200 ms) never expire during connect()."""
    robot = _make_mock_robot()
    events: list[str] = []

    orig_connect_gripper = robot._connect_gripper
    orig_configure = robot.configure

    def tracked_connect_gripper(*args, **kwargs):
        # Arm motors must still be disabled while the blocking gripper homing runs.
        assert all(not m.enabled for m in robot.motors.values())
        events.append("connect_gripper_start")
        res = orig_connect_gripper(*args, **kwargs)
        assert all(not m.enabled for m in robot.motors.values())
        events.append("connect_gripper_done")
        return res

    def tracked_configure(*args, **kwargs):
        events.append("configure_start")
        res = orig_configure(*args, **kwargs)
        events.append("configure_done")
        return res

    robot._connect_gripper = tracked_connect_gripper  # type: ignore[method-assign]
    robot.configure = tracked_configure  # type: ignore[method-assign]

    robot.connect()
    try:
        assert events == [
            "connect_gripper_start",
            "connect_gripper_done",
            "configure_start",
            "configure_done",
        ]
        # Every RS arm motor must be enabled and have received an immediate zero-kp keepalive.
        for motor in robot.motors.values():
            assert motor.enabled is True
            assert motor.last_cmd.get("kp") == 0.0
            assert motor.last_cmd.get("kd", 0.0) > 0.0
    finally:
        robot.disconnect()


def test_gripper_glitch_retry_and_usb_drop_keeps_arm_alive() -> None:
    """Transient FeetechBusError retries once and recovers; hard USB drop isolates gripper
    and keeps the 6-DOF arm controllable instead of crashing mid-air."""
    from paxini_gripper.drivers.feetech_bus import FeetechBusError

    robot = _make_mock_robot()
    robot.connect()
    try:
        assert robot.gripper is not None
        orig_set_width = robot.gripper.set_width
        calls = {"n": 0}

        def flaky_once(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise FeetechBusError("No response from servo ID 1 on COM12.")
            return orig_set_width(*args, **kwargs)

        robot.gripper.set_width = flaky_once  # type: ignore[method-assign]
        # 1. Single missed packet -> automatically retried and succeeds!
        applied = robot.send_action({"shoulder_pan.pos": 10.0, "gripper.pos": 80.0})
        assert calls["n"] == 2
        assert robot._gripper_bus_lost is False
        assert applied["gripper.pos"] < 100.0

        # 2. Hard USB drop (OSError / SerialException) -> gripper freezes, arm stays alive!
        def usb_dead(*args, **kwargs):
            raise OSError("WriteFile failed (Access is denied)")

        robot.gripper.get_state = usb_dead  # type: ignore[method-assign]
        robot.gripper.set_width = usb_dead  # type: ignore[method-assign]
        obs = robot.get_observation()
        assert robot._gripper_bus_lost is True
        assert "shoulder_pan.pos" in obs and "gripper.pos" in obs

        # Arm continues tracking normally despite dead gripper USB!
        arm_applied = robot.send_action({"shoulder_pan.pos": 25.0, "gripper.pos": 50.0})
        assert abs(arm_applied["shoulder_pan.pos"] - 25.0) < 1e-6
    finally:
        # Disconnect must also succeed cleanly with dead gripper USB.
        robot.disconnect()


def test_idle_gripper_writes_skipped_and_nan_actions_rejected() -> None:
    """Redundant gripper UART writes are skipped when idle, and NaN commands never reach motors."""
    robot = _make_mock_robot()
    robot.connect()
    try:
        assert robot.gripper is not None
        counts = {"width": 0, "fingers": 0}
        orig_w = robot.gripper.set_width
        orig_f = robot.gripper.set_finger_angles

        def count_w(*a, **kw):
            counts["width"] += 1
            return orig_w(*a, **kw)

        def count_f(*a, **kw):
            counts["fingers"] += 1
            return orig_f(*a, **kw)

        robot.gripper.set_width = count_w  # type: ignore[method-assign]
        robot.gripper.set_finger_angles = count_f  # type: ignore[method-assign]

        # Holding exact startup neutral (102 mm, 0 deg, 0 deg) should emit ZERO redundant writes,
        # and gripper-only actions must NOT inject or reset wrist_yaw to 0 deg.
        robot.motors["wrist_yaw"].state.pos = math.radians(-25.0)
        robot.motors["wrist_yaw"].last_cmd["pos"] = math.radians(-25.0)
        for _ in range(5):
            robot.get_observation()
            applied = robot.send_action({"gripper.pos": 102.0, "left_finger.pos": 0.0, "right_finger.pos": 0.0})
            assert "wrist_yaw.pos" not in applied
        assert counts["width"] == 0
        assert counts["fingers"] == 0
        assert abs(math.degrees(robot.motors["wrist_yaw"].last_cmd["pos"]) - (-25.0)) < 1e-6

        # NaN commands must be ignored cleanly without touching motors.
        prev_pan_cmd = robot.motors["shoulder_pan"].last_cmd["pos"]
        robot.send_action({"shoulder_pan.pos": float("nan"), "gripper.pos": float("nan")})
        assert math.isfinite(robot.motors["shoulder_pan"].last_cmd["pos"])
        assert robot.motors["shoulder_pan"].last_cmd["pos"] == prev_pan_cmd
    finally:
        robot.disconnect()


def test_safe_zero_bypasses_max_relative_target() -> None:
    """safe_zero already interpolates smoothly and must not be frozen by max_relative_target."""
    robot = _make_mock_robot(max_relative_target=0.5)
    robot.connect()
    try:
        robot.motors["shoulder_lift"].state.pos = math.radians(60.0)
        robot.motors["elbow_flex"].state.pos = math.radians(60.0)
        robot.safe_zero(step_interval_s=0.0, exit_on_complete=False)
        assert abs(math.degrees(robot.motors["shoulder_lift"].state.pos)) < 2.0
        assert abs(math.degrees(robot.motors["elbow_flex"].state.pos)) < 2.0
    finally:
        robot._skip_safe_zero_on_disconnect = True
        robot.disconnect()


def test_disconnect_always_disables_torque_even_on_second_ctrl_c() -> None:
    """If a second Ctrl+C interrupts safe_zero during disconnect, skip gripper motion & disable torque immediately."""
    robot = _make_mock_robot()
    robot.connect()
    motors_snapshot = list(robot.motors.values())
    gripper_snapshot = robot.gripper
    assert gripper_snapshot is not None

    gripper_motion_called = {"fingers": 0, "width": 0}
    orig_f = gripper_snapshot.set_finger_angles
    orig_w = gripper_snapshot.set_width

    def track_f(*args, **kwargs):
        gripper_motion_called["fingers"] += 1
        return orig_f(*args, **kwargs)

    def track_w(*args, **kwargs):
        gripper_motion_called["width"] += 1
        return orig_w(*args, **kwargs)

    gripper_snapshot.set_finger_angles = track_f  # type: ignore[method-assign]
    gripper_snapshot.set_width = track_w  # type: ignore[method-assign]

    def interrupted_safe_zero(*args, **kwargs):
        raise KeyboardInterrupt("second Ctrl+C")

    robot.safe_zero = interrupted_safe_zero  # type: ignore[method-assign]
    robot.disconnect()

    assert gripper_motion_called["fingers"] == 0
    assert gripper_motion_called["width"] == 0
    assert all(not m.enabled for m in motors_snapshot)
    assert gripper_snapshot._connected is False
    assert robot.bus is None
    assert robot.gripper is None


def test_downstream_lerobot_record_replay_and_rollout_hold_compatibility() -> None:
    """Verify public/action sign round-trip, hold idempotency, and LeRobot dataset framing."""
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    try:
        from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    except ImportError:
        ThreadSafeRobot = None  # Optional lerobot[dataset] extra not installed in minimal env

    robot = _make_mock_robot(
        include_tactile_wrench=False,
        include_tactile_images=True,
    )
    assert robot.supports_position_hold is True

    # Dataset feature schema matches lerobot-record and lerobot-rollout (9-D state + 128x64 tactile video).
    act_ft = hw_to_dataset_features(robot.action_features, "action", use_video=True)
    obs_ft = hw_to_dataset_features(robot.observation_features, "observation", use_video=True)
    ds_features = {**act_ft, **obs_ft}
    assert ds_features["action"]["shape"] == (9,)
    assert ds_features["observation.state"]["shape"] == (9,)
    assert ds_features["observation.images.tactile_left_img"]["shape"] == (128, 64, 3)
    assert ds_features["observation.images.tactile_right_img"]["shape"] == (128, 64, 3)

    robot.connect()
    try:
        wrapper = ThreadSafeRobot(robot) if ThreadSafeRobot is not None else None
        if wrapper is not None:
            wrapper.configure_hold()

        # Command joints with negative joint_directions (elbow_flex=-1, wrist_flex=-1, wrist_yaw=-1).
        cmd = {
            "shoulder_pan.pos": 15.0,
            "shoulder_lift.pos": 40.0,
            "elbow_flex.pos": -50.0,   # motor raw = +50.0 deg
            "wrist_flex.pos": -20.0,   # motor raw = +20.0 deg
            "wrist_yaw.pos": -10.0,    # motor raw = +10.0 deg
            "wrist_roll.pos": 25.0,
            "gripper.pos": 90.0,
            "left_finger.pos": 15.0,
            "right_finger.pos": 15.0,
        }
        for _ in range(15):
            applied = wrapper.send_action(cmd) if wrapper is not None else robot.send_action(cmd)

        # send_action() must return public action frame (NOT inverted motor frame!).
        assert abs(applied["elbow_flex.pos"] - (-50.0)) < 1e-3
        assert abs(applied["wrist_flex.pos"] - (-20.0)) < 1e-3
        assert abs(applied["wrist_yaw.pos"] - (-10.0)) < 1e-3

        # get_observation() must match the exact same public action sign convention!
        obs = wrapper.get_observation() if wrapper is not None else robot.get_observation()
        assert abs(obs["elbow_flex.pos"] - (-50.0)) < 1.0
        assert abs(obs["wrist_flex.pos"] - (-20.0)) < 1.0
        assert abs(obs["wrist_yaw.pos"] - (-10.0)) < 1.0

        # Hold (re-sending applied action or measured observation) must NOT flip elbow/wrist sign!
        if wrapper is not None:
            wrapper.hold()
        else:
            robot.send_action(applied)
            robot.send_action({k: obs[k] for k in robot.action_features})
        obs_after_hold = robot.get_observation()
        assert abs(obs_after_hold["elbow_flex.pos"] - (-50.0)) < 1.0
        assert abs(obs_after_hold["wrist_flex.pos"] - (-20.0)) < 1.0
        assert abs(obs_after_hold["wrist_yaw.pos"] - (-10.0)) < 1.0

        # build_dataset_frame() succeeds cleanly for both obs and action.
        obs_frame = build_dataset_frame(ds_features, obs, prefix="observation")
        act_frame = build_dataset_frame(ds_features, applied, prefix="action")
        assert obs_frame["observation.state"].shape == (9,)
        assert act_frame["action"].shape == (9,)
        assert obs_frame["observation.images.tactile_left_img"].shape == (128, 64, 3)
    finally:
        robot.disconnect()


def test_gripper_usb_background_recovery_verifies_eeprom_and_resumes_without_jump() -> None:
    """FE-URT-1 USB drop freezes gripper, retries in background, re-verifies EEPROM safety, and resumes."""
    robot = _make_mock_robot(
        auto_reconnect_usb=True,
        usb_reconnect_interval_s=0.05,
        max_gripper_step_mm=None,
        gripper_speed_ticks_s=3000,
    )
    robot.connect()
    try:
        assert robot.gripper is not None
        # Move jaws partially closed (70 mm) and let them settle so we verify recovery holds
        # the physical pose instead of snapping/opening back to 102 mm!
        robot.send_action({"gripper.pos": 70.0})
        time.sleep(0.35)
        pre_drop_obs = robot.get_observation()
        assert abs(pre_drop_obs["gripper.pos"] - 70.0) < 2.0

        # Simulate USB unplug: bus read_telemetry & connect fail until cable is "replugged".
        bus = robot.gripper.bus
        orig_read = bus.read_telemetry
        orig_connect = bus.connect
        orig_verify = bus.verify_single_turn_safety
        state = {"unplugged": True, "verify_calls": 0}

        def flaky_read(sid):
            if state["unplugged"]:
                raise OSError("Device unplugged (COM port disappeared)")
            return orig_read(sid)

        def flaky_connect():
            if state["unplugged"]:
                raise OSError("Port not found")
            return orig_connect()

        def tracked_verify(*args, **kwargs):
            state["verify_calls"] += 1
            return orig_verify(*args, **kwargs)

        bus.read_telemetry = flaky_read  # type: ignore[method-assign]
        bus.connect = flaky_connect  # type: ignore[method-assign]
        bus.verify_single_turn_safety = tracked_verify  # type: ignore[method-assign]

        # Trigger disconnect detection -> arm remains alive, gripper frozen.
        obs_lost = robot.get_observation()
        assert robot.gripper_bus_lost is True
        assert "shoulder_pan.pos" in obs_lost

        # Replug USB -> background thread must verify all 3 servos' EEPROM safety and recover!
        state["unplugged"] = False
        deadline = time.monotonic() + 2.0
        while robot.gripper_bus_lost and time.monotonic() < deadline:
            time.sleep(0.02)

        assert robot.gripper_bus_lost is False
        assert state["verify_calls"] >= 3
        assert robot.gripper.torque_enabled is True
        # Recovered at physical width (did not snap/open back to 102 mm).
        assert abs(robot._last_gripper_cmd_mm - pre_drop_obs["gripper.pos"]) < 3.0

        # Normal gripper control works again after recovery!
        applied = robot.send_action({"gripper.pos": 55.0})
        assert applied["gripper.pos"] < pre_drop_obs["gripper.pos"]
    finally:
        robot.disconnect()


def test_tactile_usb_background_recovery_restores_health_and_torque() -> None:
    """PaXini tactile disconnect triggers Layer-2 fail-safe and auto-recovers once stream returns."""
    robot = _make_mock_robot(
        on_tactile_fault="disable",
        auto_reconnect_usb=True,
        usb_reconnect_interval_s=0.05,
        tactile_reconnect_stale_s=0.05,
        max_gripper_step_mm=None,
    )
    robot.connect()
    try:
        assert robot.gripper is not None and robot.gripper.sensor is not None
        # Simulate PaXini USB unplug (stream goes stale).
        robot.gripper.sensor.set_stale(True)  # type: ignore[union-attr]
        robot.get_observation()
        robot.send_action({"gripper.pos": 40.0})
        assert robot.tactile_fault_active is True
        assert robot.gripper.torque_enabled is False

        # Wait past stale threshold so background tactile recovery thread starts, then "replug" sensor.
        time.sleep(0.08)
        robot.get_observation()
        robot.gripper.sensor.set_stale(False)  # type: ignore[union-attr]

        deadline = time.monotonic() + 2.0
        while (robot.tactile_fault_active or not robot.gripper.torque_enabled) and time.monotonic() < deadline:
            robot.get_observation()
            time.sleep(0.02)

        assert robot.tactile_fault_active is False
        assert robot.gripper.torque_enabled is True
        obs = robot.get_observation()
        assert "tactile_left_fz" in obs
    finally:
        robot.disconnect()


def test_send_action_avoids_duplicate_can_poll_after_get_observation() -> None:
    """When get_observation() already polled CAN this tick, send_action() reuses fresh motor state."""
    robot = _make_mock_robot()
    robot.connect()
    try:
        polls = {"n": 0}
        orig_poll = robot.bus.poll_feedback_once

        def counted_poll():
            polls["n"] += 1
            return orig_poll()

        robot.bus.poll_feedback_once = counted_poll  # type: ignore[method-assign]

        # Normal 1-tick cycle: get_observation() polls ONCE, send_action() reuses it (total = 1 poll!).
        robot.get_observation()
        robot.send_action({"shoulder_pan.pos": 5.0})
        assert polls["n"] == 1

        # Standalone send_action() without prior get_observation() MUST still poll CAN (total = 2).
        robot.send_action({"shoulder_pan.pos": 10.0})
        assert polls["n"] == 2
    finally:
        robot.disconnect()


def test_camera_usb_drop_holds_last_frame_and_recovers_in_background() -> None:
    """USB camera disconnect serves cached frame (arm stays alive) and auto-recovers on replug."""
    from types import SimpleNamespace

    class _FlakyCamera:
        def __init__(self) -> None:
            self.is_connected = True
            self.use_rgb = True
            self.use_depth = False
            self.height = 16
            self.width = 24
            self.unplugged = False
            self.frame_val = 10

        def connect(self) -> None:
            if self.unplugged:
                raise RuntimeError("USB camera disconnected")
            self.is_connected = True

        def disconnect(self) -> None:
            self.is_connected = False

        def read_latest(self) -> np.ndarray:
            if self.unplugged or not self.is_connected:
                raise RuntimeError("RealSense frame didn't arrive within 5000ms")
            self.frame_val += 1
            return np.full((16, 24, 3), self.frame_val, dtype=np.uint8)

    robot = _make_mock_robot(
        auto_reconnect_usb=True,
        usb_reconnect_interval_s=0.05,
    )
    cam = _FlakyCamera()
    robot.cameras = {"wrist": cam}
    robot.config.cameras = {"wrist": SimpleNamespace(height=16, width=24, use_rgb=True, use_depth=False)}  # type: ignore[dict-item]

    robot.connect()
    try:
        obs1 = robot.get_observation()
        cached_val = int(obs1["wrist"][0, 0, 0])
        assert cached_val > 10

        # Unplug camera USB -> get_observation() MUST NOT crash; returns cached frame & keeps robot connected!
        cam.unplugged = True
        obs_lost = robot.get_observation()
        assert "wrist" in robot.lost_cameras
        assert robot.is_connected is True
        assert int(obs_lost["wrist"][0, 0, 0]) == cached_val

        # Arm continues operating normally while camera is disconnected.
        arm_applied = robot.send_action({"shoulder_pan.pos": 15.0})
        assert abs(arm_applied["shoulder_pan.pos"] - 15.0) < 1e-6

        # Replug camera -> background thread reconnects and live frames resume!
        cam.unplugged = False
        deadline = time.monotonic() + 2.0
        while "wrist" in robot.lost_cameras and time.monotonic() < deadline:
            time.sleep(0.02)

        assert "wrist" not in robot.lost_cameras
        obs_recovered = robot.get_observation()
        assert int(obs_recovered["wrist"][0, 0, 0]) > cached_val
    finally:
        robot.disconnect()
