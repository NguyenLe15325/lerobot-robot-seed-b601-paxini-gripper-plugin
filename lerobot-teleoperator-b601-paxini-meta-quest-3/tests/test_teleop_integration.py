"""Integration tests for B601PaxiniMetaQuest3Teleop, closed-loop Robot pairing, and WebXR WSS."""

from __future__ import annotations

import asyncio
import json
import math
import ssl
import time
import urllib.request

import numpy as np
import websockets
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.utils import make_teleoperator_from_config

from lerobot_robot_seeed_b601_paxini_gripper import (
    SeeedB601RSPaxiniFollower,
    SeeedB601RSPaxiniFollowerConfig,
)
from lerobot_teleoperator_b601_paxini_meta_quest_3 import (
    B601PaxiniMetaQuest3Teleop,
    B601PaxiniMetaQuest3TeleopConfig,
)
from lerobot_teleoperator_b601_paxini_meta_quest_3.kinematics import (
    ARM_JOINT_NAMES,
    VARIANT_SPECS,
    ControllerState,
)
from lerobot_teleoperator_b601_paxini_meta_quest_3.webxr import WebXRServer


def test_lerobot_teleop_registration_and_zero_jump_startup() -> None:
    assert (
        TeleoperatorConfig.get_choice_name(B601PaxiniMetaQuest3TeleopConfig)
        == "b601_paxini_meta_quest_3"
    )
    cfg = B601PaxiniMetaQuest3TeleopConfig(
        id="test_reg",
        enable_visualizer=False,
        start_server=False,
    )
    teleop = make_teleoperator_from_config(cfg)
    assert isinstance(teleop, B601PaxiniMetaQuest3Teleop)
    assert set(teleop.action_features.keys()) == {
        *(f"{j}.pos" for j in ARM_JOINT_NAMES),
        "gripper.pos",
        "left_finger.pos",
        "right_finger.pos",
    }

    teleop.connect()
    try:
        # Tick 1 must match Robot.connect() auto-home state: arm=0, jaws=102 mm open, fingers=0 deg!
        action = teleop.get_action()
        for j in ARM_JOINT_NAMES:
            assert np.isclose(action[f"{j}.pos"], 0.0, atol=1e-9)
        assert np.isclose(action["gripper.pos"], 102.0, atol=1e-6)
        assert np.isclose(action["left_finger.pos"], 0.0, atol=1e-9)
        assert np.isclose(action["right_finger.pos"], 0.0, atol=1e-9)
    finally:
        teleop.disconnect()


def test_closed_loop_teleop_and_mock_robot_with_force_guard_anti_windup() -> None:
    teleop = B601PaxiniMetaQuest3Teleop(
        B601PaxiniMetaQuest3TeleopConfig(
            id="loop_teleop",
            enable_visualizer=False,
            start_server=False,
            smoothing_alpha=1.0,
            gripper_speed_mm_s=400.0,
            gripper_max_step_mm=25.0,
            finger_speed_deg_s=180.0,
            finger_max_step_deg=20.0,
        )
    )
    robot = SeeedB601RSPaxiniFollower(
        SeeedB601RSPaxiniFollowerConfig(
            id="loop_robot",
            mock_arm=True,
            gripper_mock=True,
            gripper_mock_object_width_mm=45.0,
            max_grasp_force_n=2.0,
            max_gripper_step_mm=20.0,
            startup_gripper_speed_ticks_s=3000,
            gripper_speed_ticks_s=3000,
            gravity_compensation=True,
        )
    )

    robot.connect()
    teleop.connect()
    try:
        # 1. Verify Tick 1 zero-jump compatibility.
        obs0 = robot.get_observation()
        act0 = teleop.get_action()
        assert abs(act0["gripper.pos"] - obs0["gripper.pos"]) < 1.5
        assert abs(act0["left_finger.pos"] - obs0["left_finger.pos"]) < 1.5

        # 2. Engage clutch, lift arm +4 cm, and push right-hand stick LEFT (-1.0) to grip the 45 mm object.
        spec = VARIANT_SPECS["rs"]
        for step in range(25):
            now = time.monotonic()
            lift = min(0.04, step * 0.004)
            teleop.inject_controller_state(
                ControllerState(
                    connected=True,
                    timestamp=now,
                    handedness="right",
                    pos=(0.0, lift, -0.01 * min(1.0, step / 10.0)),
                    grip=1.0,
                    thumbstick=(-1.0, 0.0),  # Right hand: Left = grip/close jaws
                )
            )
            action = teleop.get_action()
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
            time.sleep(0.025)

        tel = teleop.last_telemetry
        assert tel is not None
        assert tel.clutch_engaged
        # Arm action matches RS follower direction convention & limits.
        for idx, name in enumerate(ARM_JOINT_NAMES):
            expected_deg = math.degrees(float(tel.q_arm_rad[idx]))
            reconstructed = tel.action[f"{name}.pos"] * spec.follower_action_directions[name]
            assert np.isclose(reconstructed, expected_deg, atol=1e-4)

        # Force guard halted near 45 mm AND anti-windup kept teleop command near physical width!
        assert obs["gripper.pos"] > 38.0
        assert tel.gripper_width_mm > 38.0

        # 3. Pitch fingers DOWN/Forward (stick UP: ty = -1.0 -> positive deg) while holding object!
        for _ in range(10):
            now = time.monotonic()
            teleop.inject_controller_state(
                ControllerState(
                    connected=True,
                    timestamp=now,
                    handedness="right",
                    pos=(0.0, 0.04, -0.01),
                    grip=0.0,
                    thumbstick=(0.0, -1.0),  # Stick UP/Forward -> pitch fingers DOWN (+deg)
                )
            )
            action = teleop.get_action()
            robot.send_action(action)
            time.sleep(0.025)

        obs_rolled = robot.get_observation()
        assert obs_rolled["left_finger.pos"] > 10.0
        assert abs(obs_rolled["left_finger.pos"] - obs_rolled["right_finger.pos"]) < 3.0
    finally:
        teleop.disconnect()
        robot.disconnect()


def test_arm_home_button_and_thumbstick_click_finger_home_are_independent() -> None:
    teleop = B601PaxiniMetaQuest3Teleop(
        B601PaxiniMetaQuest3TeleopConfig(
            id="home_test",
            enable_visualizer=False,
            start_server=False,
            home_duration_s=0.1,
            finger_center_duration_s=0.1,
            home_opens_gripper=False,
            finger_speed_deg_s=300.0,
            finger_max_step_deg=40.0,
            gripper_speed_mm_s=300.0,
            gripper_max_step_mm=40.0,
        )
    )
    teleop.connect()
    try:
        # Move arm away from home, close jaws partially, and pitch fingers DOWN.
        t = time.monotonic()
        teleop.inject_controller_state(
            ControllerState(connected=True, timestamp=t, handedness="right", pos=(0.0, 0.0, 0.0), grip=1.0)
        )
        teleop.get_action()
        for step in range(1, 5):
            time.sleep(0.02)
            t = time.monotonic()
            teleop.inject_controller_state(
                ControllerState(
                    connected=True,
                    timestamp=t,
                    handedness="right",
                    pos=(0.0, 0.015 * step, 0.0),
                    grip=1.0,
                )
            )
            teleop.get_action()

        for _ in range(4):
            t = time.monotonic()
            teleop.inject_controller_state(
                ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(-1.0, 0.0))
            )
            teleop.get_action()
            time.sleep(0.03)
        for _ in range(4):
            t = time.monotonic()
            teleop.inject_controller_state(
                ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(0.0, -1.0))
            )
            act = teleop.get_action()
            time.sleep(0.03)

        saved_w = act["gripper.pos"]
        saved_l = act["left_finger.pos"]
        saved_r = act["right_finger.pos"]
        assert saved_w < 95.0
        assert saved_l > 5.0
        assert np.linalg.norm(teleop._q_arm) > 0.02

        # 1. Press Button A/X -> homes ARM ONLY (keeps both jaw width AND finger angles)!
        t = time.monotonic()
        teleop.inject_controller_state(ControllerState(connected=True, timestamp=t, button_a=True))
        teleop.get_action()
        time.sleep(0.14)
        t = time.monotonic()
        teleop.inject_controller_state(ControllerState(connected=True, timestamp=t, button_a=False))
        act_arm_homed = teleop.get_action()
        assert np.allclose(teleop._q_arm, 0.0, atol=1e-4)
        assert np.isclose(act_arm_homed["left_finger.pos"], saved_l, atol=1e-4)
        assert np.isclose(act_arm_homed["right_finger.pos"], saved_r, atol=1e-4)
        assert np.isclose(act_arm_homed["gripper.pos"], saved_w, atol=1e-4)

        # 2. Click Thumbstick -> homes FINGERS ONLY to 0 deg (keeps jaw width untouched)!
        t = time.monotonic()
        teleop.inject_controller_state(ControllerState(connected=True, timestamp=t, button_stick=True))
        teleop.get_action()
        time.sleep(0.14)
        t = time.monotonic()
        teleop.inject_controller_state(ControllerState(connected=True, timestamp=t, button_stick=False))
        act_fingers_homed = teleop.get_action()
        assert np.isclose(act_fingers_homed["left_finger.pos"], 0.0, atol=1e-4)
        assert np.isclose(act_fingers_homed["right_finger.pos"], 0.0, atol=1e-4)
        assert np.isclose(act_fingers_homed["gripper.pos"], saved_w, atol=1e-4)
    finally:
        teleop.disconnect()


def test_clutch_free_gripper_precision_mode_publishes_status_and_scales_speed() -> None:
    teleop = B601PaxiniMetaQuest3Teleop(
        B601PaxiniMetaQuest3TeleopConfig(
            id="grip_prec_test",
            enable_visualizer=False,
            start_server=False,
            precision_scale=0.35,
            gripper_precision_scale=0.2,
            gripper_speed_mm_s=100.0,
            gripper_max_step_mm=20.0,
            finger_speed_deg_s=100.0,
            finger_max_step_deg=20.0,
        )
    )
    teleop.connect()
    try:
        t = time.monotonic()
        teleop.inject_controller_state(
            ControllerState(connected=True, timestamp=t, handedness="right", grip=0.0, trigger=0.8)
        )
        act0 = teleop.get_action()
        assert teleop.last_telemetry is not None
        assert teleop.last_telemetry.clutch_engaged is False
        assert teleop.last_telemetry.precision_mode is True
        assert teleop._server is not None
        assert teleop._server._status_payload["precision_mode"] is True
        assert np.isclose(teleop._server._status_payload["precision_scale"], 0.35)
        assert np.isclose(teleop._server._status_payload["gripper_precision_scale"], 0.2)

        # Close jaws for 0.05 s with Trigger held (0.2x) vs 0.05 s without Trigger (1.0x).
        time.sleep(0.05)
        t = time.monotonic()
        teleop.inject_controller_state(
            ControllerState(
                connected=True,
                timestamp=t,
                handedness="right",
                grip=0.0,
                trigger=0.8,
                thumbstick=(-1.0, 0.0),
            )
        )
        act_prec = teleop.get_action()
        delta_prec = act0["gripper.pos"] - act_prec["gripper.pos"]
        assert delta_prec > 0.0

        time.sleep(0.05)
        t = time.monotonic()
        teleop.inject_controller_state(
            ControllerState(
                connected=True,
                timestamp=t,
                handedness="right",
                grip=0.0,
                trigger=0.0,
                thumbstick=(-1.0, 0.0),
            )
        )
        act_full = teleop.get_action()
        delta_full = act_prec["gripper.pos"] - act_full["gripper.pos"]
        assert delta_full > 2.5 * delta_prec
    finally:
        teleop.disconnect()


def test_webxr_https_and_wss_loopback(tmp_path) -> None:
    server = WebXRServer(host="127.0.0.1", port=0, use_ssl=True, cert_dir=tmp_path, handedness="right")
    server.start()
    try:
        port = server.bound_port
        assert port > 0

        ssl_unverified = ssl._create_unverified_context()
        with urllib.request.urlopen(f"https://127.0.0.1:{port}/", context=ssl_unverified, timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "PaXini" in html and "immersive-ar" in html

        with urllib.request.urlopen(
            f"https://127.0.0.1:{port}/health", context=ssl_unverified, timeout=3
        ) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        async def _send_frame() -> None:
            async with websockets.connect(f"wss://127.0.0.1:{port}/ws", ssl=ssl_unverified) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "controller",
                            "hand": "right",
                            "pos": [0.1, 1.2, -0.3],
                            "quat": [0.0, 0.0, 0.0, 1.0],
                            "grip": 0.9,
                            "trigger": 0.5,
                            "thumbstick": [0.4, -0.2],
                            "button_a": False,
                            "button_b": True,
                        }
                    )
                )
                await asyncio.sleep(0.05)

        asyncio.run(_send_frame())
        state = server.get_state()
        assert np.allclose(state.pos, [0.1, 1.2, -0.3])
        assert np.isclose(state.grip, 0.9)
        assert np.isclose(state.trigger, 0.5)
        assert np.allclose(state.thumbstick, [0.4, -0.2])
        assert state.button_b is True
        deadline = time.monotonic() + 0.5
        while server.has_ws_client and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.has_ws_client is False
        urls = server.connection_urls()
        assert urls[-1].startswith("https://localhost:")
    finally:
        server.stop()


def test_wait_for_client_blocks_until_headset_streams(tmp_path) -> None:
    import threading

    teleop = B601PaxiniMetaQuest3Teleop(
        B601PaxiniMetaQuest3TeleopConfig(
            id="wait_test",
            host="127.0.0.1",
            port=0,
            use_ssl=False,
            cert_dir=str(tmp_path),
            start_server=True,
            wait_for_client=True,
            enable_visualizer=False,
        )
    )
    connect_done = threading.Event()
    connect_err: list[BaseException] = []

    def _run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:
            connect_err.append(exc)
        finally:
            connect_done.set()

    t = threading.Thread(target=_run_connect, daemon=True)
    t.start()

    # Wait for server to bind and verify connect() is still blocking before headset connects.
    deadline = time.monotonic() + 5.0
    while (teleop._server is None or teleop._server.bound_port == 0) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert teleop._server is not None and teleop._server.bound_port > 0
    time.sleep(0.15)
    assert not connect_done.is_set(), "connect() should wait until Quest 3 headset streams!"

    # Simulate Quest 3 connecting over WS and streaming a controller frame -> connect() unblocks!
    port = teleop._server.bound_port

    async def _stream_once() -> None:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "controller",
                        "hand": "right",
                        "pos": [0.0, 1.0, 0.0],
                        "quat": [0.0, 0.0, 0.0, 1.0],
                        "grip": 0.0,
                        "trigger": 0.0,
                        "thumbstick": [0.0, 0.0],
                    }
                )
            )
            await asyncio.sleep(0.2)

    asyncio.run(_stream_once())
    assert connect_done.wait(timeout=3.0), "connect() did not unblock after Quest 3 connected!"
    assert not connect_err
    assert teleop.is_connected
    teleop.disconnect()


def test_webxr_server_ignores_malformed_and_nan_packets(tmp_path) -> None:
    server = WebXRServer(host="127.0.0.1", port=0, use_ssl=False, cert_dir=tmp_path, handedness="right")
    server.start()
    try:
        port = server.bound_port

        async def _send_mixed() -> None:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
                # Good frame first
                await ws.send(
                    json.dumps(
                        {
                            "type": "controller",
                            "hand": "right",
                            "pos": [0.2, 1.1, -0.4],
                            "quat": [0.0, 0.0, 0.0, 1.0],
                            "grip": 0.8,
                            "trigger": 0.1,
                            "thumbstick": [0.0, 0.0],
                        }
                    )
                )
                # Malformed short array + NaN string should be ignored without closing WS
                await ws.send(json.dumps({"type": "controller", "pos": [0.1]}))
                await ws.send('{"type":"controller","pos":[NaN,0,0],"quat":[0,0,0,1]}')
                await ws.send(
                    json.dumps(
                        {
                            "type": "controller",
                            "hand": "right",
                            "pos": [0.3, 1.1, -0.4],
                            "quat": [0.0, 0.0, 0.0, 1.0],
                            "grip": 0.9,
                            "trigger": 0.2,
                            "thumbstick": [0.0, 0.0],
                        }
                    )
                )
                await asyncio.sleep(0.05)

        asyncio.run(_send_mixed())
        st = server.get_state()
        assert np.allclose(st.pos, [0.3, 1.1, -0.4])
        assert np.isclose(st.grip, 0.9)
    finally:
        server.stop()
