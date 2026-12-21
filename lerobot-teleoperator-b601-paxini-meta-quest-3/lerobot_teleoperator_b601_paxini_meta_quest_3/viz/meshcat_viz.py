"""MeshCat 3D real-time visual simulation for reBot B601-RS + PaXini Tactile Gripper v2.0.0.

Displays all 10 articulated joints (6 RS arm joints + 2 opposing jaw sliders + 2 rotating
tactile fingers) along with target/achieved TCP triads, state-colored reachability indicators
(green=tracking, violet=precision, yellow=idle, red=limit/unreachable, cyan=homing), and a trail.
"""

from __future__ import annotations

import logging
import time
import webbrowser
from collections import deque
from typing import Literal

import meshcat
import meshcat.geometry as mcg
import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

from ..kinematics.b601_paxini_ik import B601PaxiniKinematics

logger = logging.getLogger(__name__)

StatusColorName = Literal["tracking", "precision", "idle", "limit", "homing"]

STATUS_COLORS: dict[StatusColorName, int] = {
    "tracking": 0x22CC66,
    "precision": 0xAA66FF,
    "idle": 0xFFCC00,
    "limit": 0xFF3333,
    "homing": 0x00BBFF,
}


def _se3_matrix(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    H = np.eye(4, dtype=float)
    H[:3, :3] = rot
    H[:3, 3] = pos
    return H


class B601PaxiniMeshcatVisualizer:
    """Pinocchio + MeshCat real-time visual preview of B601-RS + PaXini v2.0.0 motion."""

    def __init__(
        self,
        kinematics: B601PaxiniKinematics,
        *,
        zmq_url: str | None = None,
        open_browser: bool = True,
        max_fps: float = 30.0,
        trail_length: int = 80,
    ) -> None:
        self._kin = kinematics
        self._min_dt = 1.0 / max_fps if max_fps > 0 else 0.0
        self._last_update_t = 0.0
        self._last_color_state: StatusColorName | None = None
        self._trail: deque[np.ndarray] = deque(maxlen=max(2, trail_length))

        self._visual_model = pin.buildGeomFromUrdf(
            kinematics.model,
            kinematics.urdf_path,
            pin.GeometryType.VISUAL,
            package_dirs=kinematics.package_dirs,
        )
        self._visual_data = self._visual_model.createData()
        self._data = kinematics.model.createData()

        self._meshcat = meshcat.Visualizer(zmq_url=zmq_url)
        self._viz = MeshcatVisualizer(
            kinematics.model,
            collision_model=None,
            visual_model=self._visual_model,
            data=self._data,
            visual_data=self._visual_data,
        )
        self._viz.initViewer(self._meshcat, loadModel=False)
        self._viz.loadViewerModel(rootNodeName="rebot_b601_paxini")

        self._meshcat["teleop/base_frame"].set_object(mcg.triad(0.15))
        self._meshcat["teleop/target_frame"].set_object(mcg.triad(0.08))
        self._meshcat["teleop/ee_frame"].set_object(mcg.triad(0.05))
        self._set_target_ball_color("idle")
        self._set_operator_pov_camera()

        self.url: str = self._meshcat.url()
        logger.info("MeshCat visualizer ready at %s", self.url)
        if open_browser:
            try:
                webbrowser.open(self.url)
            except Exception:
                logger.debug("Could not auto-open browser for MeshCat URL %s", self.url)

    def _set_operator_pov_camera(self) -> None:
        """Position MeshCat camera behind the robot base looking along +X (operator POV)."""
        try:
            cam_pivot = np.eye(4, dtype=float)
            cam_pivot[0, 0] = -1.0
            cam_pivot[1, 1] = -1.0
            cam_pivot[:3, 3] = [0.25, 0.0, 0.25]
            self._meshcat["/Cameras/default"].set_transform(cam_pivot)
            self._meshcat["/Cameras/default/rotated/<object>"].set_property(
                "position", [0.95, 0.40, 0.0]
            )
        except Exception:
            logger.debug("Could not apply operator POV camera transform in MeshCat.")

    def _set_target_ball_color(self, status: StatusColorName) -> None:
        if status == self._last_color_state:
            return
        color = STATUS_COLORS[status]
        self._meshcat["teleop/target_ball"].set_object(
            mcg.Sphere(0.014),
            mcg.MeshLambertMaterial(color=color, opacity=0.75, transparent=True),
        )
        self._last_color_state = status

    def update(
        self,
        q_full: np.ndarray,
        target_pos: np.ndarray | None = None,
        target_rot: np.ndarray | None = None,
        ee_pos: np.ndarray | None = None,
        ee_rot: np.ndarray | None = None,
        *,
        status: StatusColorName = "idle",
        record_trail: bool = False,
        force: bool = False,
    ) -> None:
        now = time.perf_counter()
        if not force and self._min_dt > 0.0 and (now - self._last_update_t) < self._min_dt:
            return
        self._last_update_t = now

        self._viz.display(np.asarray(q_full, dtype=float))

        if target_pos is not None:
            rot = np.eye(3) if target_rot is None else target_rot
            H_target = _se3_matrix(target_pos, rot)
            self._meshcat["teleop/target_frame"].set_transform(H_target)
            self._meshcat["teleop/target_ball"].set_transform(H_target)
            self._set_target_ball_color(status)

        if ee_pos is not None:
            rot = np.eye(3) if ee_rot is None else ee_rot
            self._meshcat["teleop/ee_frame"].set_transform(_se3_matrix(ee_pos, rot))
            if record_trail:
                if not self._trail or float(np.linalg.norm(ee_pos - self._trail[-1])) > 0.004:
                    self._trail.append(ee_pos.copy())
                    if len(self._trail) >= 2:
                        pts = np.asarray(self._trail, dtype=np.float32).T
                        trail_color = 0xAA66FF if status == "precision" else 0x22CC66
                        self._meshcat["teleop/trail"].set_object(
                            mcg.Line(
                                mcg.PointsGeometry(pts),
                                mcg.LineBasicMaterial(color=trail_color, linewidth=2),
                            )
                        )

    def clear_trail(self) -> None:
        self._trail.clear()
        try:
            del self._meshcat["teleop/trail"]
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._meshcat.close()
        except Exception:
            pass
        try:
            window = getattr(self._meshcat, "window", None)
            proc = getattr(window, "server_proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
        except Exception:
            pass
