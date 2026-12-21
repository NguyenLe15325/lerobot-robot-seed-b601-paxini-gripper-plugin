"""Concrete LeRobot Robot class for Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0."""

from __future__ import annotations

from .config_seeed_b601_rs_paxini_follower import SeeedB601RSPaxiniFollowerConfig
from .seeed_b601_paxini_follower import SeeedB601PaxiniFollowerBase


class SeeedB601RSPaxiniFollower(SeeedB601PaxiniFollowerBase):
    """Seeed reBot Arm B601-RS (6× RobStride CAN) + PaXini Tactile Gripper v2.0.0 (3-DOF tactile)."""

    config_class = SeeedB601RSPaxiniFollowerConfig
    name = "seeed_b601_rs_paxini_follower"
    motor_type = "rs"

    motor_model_mapping: dict[str, str] = {
        "shoulder_pan": "rs-06",
        "shoulder_lift": "rs-06",
        "elbow_flex": "rs-06",
        "wrist_flex": "rs-00",
        "wrist_yaw": "rs-00",
        "wrist_roll": "rs-00",
    }

    def _add_motors_to_bus(self) -> None:
        for motor_name, (send_id, recv_id) in self.config.motor_can_ids.items():
            motor_type_str = self.motor_model_mapping[motor_name]
            self.motors[motor_name] = self.bus.add_robstride_motor(send_id, recv_id, motor_type_str)
