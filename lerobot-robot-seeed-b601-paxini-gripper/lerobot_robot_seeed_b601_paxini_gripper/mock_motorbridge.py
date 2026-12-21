"""In-memory mock motorbridge CAN bus & RobStride motor simulator for offline testing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class MockMotorState:
    pos: float = 0.0   # rad
    vel: float = 0.0   # rad/s
    torq: float = 0.0  # N*m
    t_mos: float = 32.0  # deg C
    status_code: int = 2
    fault_code: int = 0


class MockRobStrideMotor:
    """Simulates a motorbridge RobStride motor handle (MIT mode, enable/disable, telemetry)."""

    def __init__(self, send_id: int, recv_id: int, model_str: str) -> None:
        self.send_id = send_id
        self.recv_id = recv_id
        self.model_str = model_str
        self.enabled = False
        self.mode: Any = None
        self.state = MockMotorState()
        self.last_cmd: dict[str, float] = {}
        self._last_t = time.monotonic()

    def ensure_mode(self, mode: Any) -> None:
        self.mode = mode

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self.state.vel = 0.0
        self.state.torq = 0.0

    def clear_error(self) -> None:
        pass

    def close(self) -> None:
        self.enabled = False

    def set_zero_position(self) -> None:
        self.state.pos = 0.0
        self.state.vel = 0.0

    def request_feedback(self) -> None:
        pass

    def get_state(self) -> MockMotorState:
        return self.state

    def send_mit(self, pos: float, vel: float, kp: float, kd: float, tau: float) -> None:
        now = time.monotonic()
        dt = max(1e-3, min(now - self._last_t, 0.1))
        self._last_t = now
        self.last_cmd = {"pos": pos, "vel": vel, "kp": kp, "kd": kd, "tau": tau}
        if not self.enabled:
            return
        prev_pos = self.state.pos
        # Smooth critically-damped tracking in mock mode
        alpha = 0.65 if kp > 0.0 else 0.0
        new_pos = prev_pos + alpha * (pos - prev_pos)
        self.state.vel = (new_pos - prev_pos) / dt
        self.state.pos = new_pos
        self.state.torq = tau + kp * (pos - new_pos) * 0.05

    def send_pos_vel(self, pos: float, vel: float) -> None:
        self.send_mit(pos, vel, kp=50.0, kd=3.0, tau=0.0)


class MockMotorBridgeController:
    """Drop-in offline simulator for motorbridge.Controller (6-DOF B601-RS arm)."""

    def __init__(self, channel: str = "mock_can0") -> None:
        self.channel = channel
        self.motors: list[MockRobStrideMotor] = []
        self.is_open = True

    def add_robstride_motor(self, send_id: int, recv_id: int, model_str: str) -> MockRobStrideMotor:
        m = MockRobStrideMotor(send_id, recv_id, model_str)
        self.motors.append(m)
        return m

    def add_damiao_motor(self, send_id: int, recv_id: int, model_str: str) -> MockRobStrideMotor:
        m = MockRobStrideMotor(send_id, recv_id, model_str)
        self.motors.append(m)
        return m

    def enable_all(self) -> None:
        for m in self.motors:
            m.enable()

    def disable_all(self) -> None:
        for m in self.motors:
            m.disable()

    def poll_feedback_once(self) -> None:
        pass

    def close(self) -> None:
        self.disable_all()
        self.is_open = False
