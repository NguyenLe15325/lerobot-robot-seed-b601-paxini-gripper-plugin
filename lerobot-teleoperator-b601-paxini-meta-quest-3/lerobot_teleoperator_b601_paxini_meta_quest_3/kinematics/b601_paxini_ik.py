"""Pinocchio FK/IK kinematics engine for Seeed reBot Arm B601 RS + PaXini Tactile Gripper v2.0.0.

Implements warm-started damped least-squares CLIK targeting `gripper_tcp_link`
(centered between the two CP-L5325-Omega tactile pads at Z = 152.95 mm from 2-M7-STATOR),
with active-set joint-limit handling, slew-rate capping, and full 10-joint configuration
generation (6 arm + 2 prismatic sliders + 2 rotating fingers) for MeshCat visualization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pinocchio as pin

ArmVariant = Literal["rs"]

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)

GRIPPER_ACTION_JOINT_NAMES: tuple[str, ...] = (
    "gripper",
    "left_finger",
    "right_finger",
)

ALL_ACTION_JOINT_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, *GRIPPER_ACTION_JOINT_NAMES)

PAXINI_MAX_WIDTH_MM = 103.05
PAXINI_HALF_STROKE_M = (PAXINI_MAX_WIDTH_MM / 2.0) / 1000.0
PAXINI_FINGER_LIMIT_DEG = 160.0


@dataclass(frozen=True)
class VariantSpec:
    """Kinematics & LeRobot follower mapping specification for B601 + PaXini v2."""

    variant: ArmVariant
    urdf_relpath: str
    ee_frame_name: str
    default_home_q_rad: tuple[float, float, float, float, float, float]
    default_ready_q_rad: tuple[float, float, float, float, float, float]
    follower_limits_deg: dict[str, tuple[float, float]]
    follower_action_directions: dict[str, float]


VARIANT_SPECS: dict[ArmVariant, VariantSpec] = {
    "rs": VariantSpec(
        variant="rs",
        urdf_relpath="b601_rs_paxini/urdf/rebot_b601_rs_paxini.urdf",
        ee_frame_name="gripper_tcp_link",
        default_home_q_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        default_ready_q_rad=(0.0, 0.55, 0.45, 0.10, 0.0, 0.0),
        follower_limits_deg={
            "shoulder_pan": (-145.0, 145.0),
            "shoulder_lift": (0.0, 170.0),
            "elbow_flex": (0.0, 200.0),
            "wrist_flex": (-80.0, 90.0),
            "wrist_yaw": (-90.0, 90.0),
            "wrist_roll": (-130.0, 130.0),
        },
        follower_action_directions={
            "shoulder_pan": 1.0,
            "shoulder_lift": 1.0,
            "elbow_flex": -1.0,
            "wrist_flex": -1.0,
            "wrist_yaw": -1.0,
            "wrist_roll": 1.0,
        },
    ),
}


@dataclass
class IKParams:
    """Parameters for the damped least-squares CLIK solver."""

    max_iter: int = 120
    tolerance: float = 1e-4
    step_size: float = 0.5
    damping: float = 1e-4
    max_joint_step_rad: float = 0.12
    position_tol_m: float = 5e-3
    orientation_tol_rad: float = 0.05


@dataclass
class IKStepResult:
    """Result of a single teleoperation IK solve step."""

    q_arm: np.ndarray          # (6,) solved arm joint angles in URDF radians
    q_full: np.ndarray         # (10,) full model configuration including sliders & fingers
    fk_pos: np.ndarray         # (3,) achieved TCP position in robot base frame (m)
    fk_rot: np.ndarray         # (3, 3) achieved TCP rotation matrix
    pos_error: float           # Euclidean position error (m)
    rot_error: float           # Geodesic orientation error (rad)
    converged: bool
    step_clamped: bool
    limit_hit: bool
    iterations: int


def assets_root() -> Path:
    return Path(__file__).resolve().parent.parent / "assets"


def resolve_urdf_for_variant(
    arm_variant: ArmVariant = "rs",
    urdf_path: str | Path | None = None,
) -> tuple[str, list[str]]:
    if arm_variant not in VARIANT_SPECS:
        raise ValueError(
            f"Unsupported arm_variant={arm_variant!r}. Supported: {list(VARIANT_SPECS)}."
        )

    if urdf_path is None:
        resolved = assets_root() / VARIANT_SPECS[arm_variant].urdf_relpath
    else:
        resolved = Path(urdf_path).expanduser().resolve()

    if not resolved.is_file():
        raise FileNotFoundError(f"Combined B601+PaXini URDF file not found: {resolved}")

    urdf_dir = resolved.parent
    package_dirs = [str(urdf_dir), str(urdf_dir.parent)]
    return str(resolved), package_dirs


class B601PaxiniKinematics:
    """Pinocchio kinematics & real-time teleop IK solver for B601-RS + PaXini Gripper v2."""

    def __init__(
        self,
        arm_variant: ArmVariant = "rs",
        urdf_path: str | Path | None = None,
        ee_frame_name: str | None = None,
        params: IKParams | None = None,
        use_follower_limits: bool = True,
    ) -> None:
        self.variant: ArmVariant = arm_variant
        self.spec: VariantSpec = VARIANT_SPECS[arm_variant]
        self.urdf_path, self.package_dirs = resolve_urdf_for_variant(arm_variant, urdf_path)
        self.ee_frame_name = ee_frame_name or self.spec.ee_frame_name
        self.params = params or IKParams()

        self.model: pin.Model = pin.buildModelFromUrdf(self.urdf_path)
        self.data: pin.Data = self.model.createData()

        if not self.model.existFrame(self.ee_frame_name):
            available = [f.name for f in self.model.frames]
            raise ValueError(
                f"End-effector frame {self.ee_frame_name!r} not found in {self.urdf_path}. "
                f"Available frames: {available}"
            )
        self.ee_frame_id: int = self.model.getFrameId(self.ee_frame_name)
        self.n_arm: int = self._count_arm_joints()
        if self.n_arm != 6:
            raise ValueError(
                f"Expected 6 arm joints before {self.ee_frame_name!r}, got {self.n_arm}."
            )

        # Look up the 4 PaXini URDF gripper joints by exact name (order-independent).
        self._qidx_left_slider = self._find_joint_qidx("left_slider_joint")
        self._qidx_right_slider = self._find_joint_qidx("right_slider_joint")
        self._qidx_left_finger = self._find_joint_qidx("left_finger_joint")
        self._qidx_right_finger = self._find_joint_qidx("right_finger_joint")

        self.lower_limits = np.where(
            np.isfinite(self.model.lowerPositionLimit),
            self.model.lowerPositionLimit,
            -np.inf,
        ).astype(float)
        self.upper_limits = np.where(
            np.isfinite(self.model.upperPositionLimit),
            self.model.upperPositionLimit,
            np.inf,
        ).astype(float)

        if use_follower_limits:
            for idx, name in enumerate(ARM_JOINT_NAMES):
                if name in self.spec.follower_limits_deg:
                    lo_deg, hi_deg = self.spec.follower_limits_deg[name]
                    self.lower_limits[idx] = max(self.lower_limits[idx], math.radians(lo_deg))
                    self.upper_limits[idx] = min(self.upper_limits[idx], math.radians(hi_deg))

    def _find_joint_qidx(self, joint_name: str) -> int | None:
        if not self.model.existJointName(joint_name):
            return None
        jid = self.model.getJointId(joint_name)
        return int(self.model.joints[jid].idx_q)

    def _count_arm_joints(self) -> int:
        chain = []
        jid = self.model.frames[self.ee_frame_id].parentJoint
        while jid:
            chain.append(self.model.joints[jid])
            jid = self.model.parents[jid]
        chain.reverse()
        if not chain or any(
            j.nq != 1 or j.nv != 1 or j.idx_q != i or j.idx_v != i for i, j in enumerate(chain)
        ):
            raise ValueError("Arm joint chain must be a contiguous prefix of scalar 1-DOF joints.")
        return len(chain)

    def default_home_q(self) -> np.ndarray:
        q = np.array(self.spec.default_home_q_rad, dtype=float)
        return np.clip(q, self.lower_limits[: self.n_arm], self.upper_limits[: self.n_arm])

    def default_ready_q(self) -> np.ndarray:
        q = np.array(self.spec.default_ready_q_rad, dtype=float)
        return np.clip(q, self.lower_limits[: self.n_arm], self.upper_limits[: self.n_arm])

    def build_full_q(
        self,
        q_arm: np.ndarray,
        gripper_width_mm: float = 102.0,
        left_finger_deg: float = 0.0,
        right_finger_deg: float = 0.0,
    ) -> np.ndarray:
        """Assemble full 10-DOF model configuration (6 arm + 2 jaw sliders + 2 rotating fingers)."""
        q_full = np.zeros(self.model.nq, dtype=float)
        q_full[: self.n_arm] = q_arm[: self.n_arm]

        slide_m = float(np.clip(0.5 * (float(gripper_width_mm) / 1000.0), 0.0, PAXINI_HALF_STROKE_M))
        l_rad = math.radians(float(np.clip(left_finger_deg, -PAXINI_FINGER_LIMIT_DEG, PAXINI_FINGER_LIMIT_DEG)))
        r_rad = math.radians(float(np.clip(right_finger_deg, -PAXINI_FINGER_LIMIT_DEG, PAXINI_FINGER_LIMIT_DEG)))

        if self._qidx_left_slider is not None:
            q_full[self._qidx_left_slider] = slide_m
        if self._qidx_right_slider is not None:
            q_full[self._qidx_right_slider] = slide_m
        if self._qidx_left_finger is not None:
            q_full[self._qidx_left_finger] = l_rad
        if self._qidx_right_finger is not None:
            q_full[self._qidx_right_finger] = r_rad

        return q_full

    def compute_fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute TCP (position, rotation_matrix) in robot base frame."""
        q_full = self.build_full_q(q) if q.shape[0] < self.model.nq else np.asarray(q, dtype=float)
        pin.forwardKinematics(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.ee_frame_id]
        return oMf.translation.copy(), oMf.rotation.copy()

    def _clamp_full(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.lower_limits, self.upper_limits)

    def _compute_error(
        self,
        q: np.ndarray,
        target: pin.SE3,
        position_only: bool = False,
    ) -> tuple[float, np.ndarray]:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_cur = self.data.oMf[self.ee_frame_id]
        if position_only:
            err = T_cur.rotation.T @ (target.translation - T_cur.translation)
        else:
            err = pin.log6(T_cur.inverse() * target).vector
        return float(np.linalg.norm(err)), err

    def _damped_step_with_active_limits(
        self,
        q: np.ndarray,
        J: np.ndarray,
        err: np.ndarray,
        damping: float,
        step_size: float,
    ) -> np.ndarray:
        free = np.zeros(self.model.nv, dtype=bool)
        free[: self.n_arm] = True  # Only the 6 arm joints are solved by IK.
        limit_eps = 1e-9
        dq = np.zeros(self.model.nv, dtype=float)

        for _ in range(self.n_arm + 1):
            J_free = J[:, free]
            dq.fill(0.0)
            if J_free.shape[1] == 0:
                return dq

            system = J_free @ J_free.T
            system.flat[:: system.shape[0] + 1] += damping
            try:
                step_vec = step_size * J_free.T @ np.linalg.solve(system, err)
            except np.linalg.LinAlgError:
                return np.zeros(self.model.nv, dtype=float)
            if not np.all(np.isfinite(step_vec)):
                return np.zeros(self.model.nv, dtype=float)
            dq[free] = step_vec

            newly_blocked = np.zeros(self.model.nv, dtype=bool)
            for i in range(self.n_arm):
                lo = self.lower_limits[i]
                hi = self.upper_limits[i]
                at_lo = np.isfinite(lo) and q[i] <= lo + limit_eps
                at_hi = np.isfinite(hi) and q[i] >= hi - limit_eps
                if (at_lo and dq[i] < 0.0) or (at_hi and dq[i] > 0.0):
                    newly_blocked[i] = True

            newly_blocked &= free
            if not np.any(newly_blocked):
                return dq
            free[newly_blocked] = False

        return dq

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        q_seed: np.ndarray,
        *,
        position_only: bool = False,
        gripper_width_mm: float = 102.0,
        left_finger_deg: float = 0.0,
        right_finger_deg: float = 0.0,
        apply_step_limit: bool = True,
    ) -> IKStepResult:
        """Solve warm-started damped least-squares IK targeting gripper_tcp_link."""
        target_pos = np.asarray(target_pos, dtype=float).reshape(3)
        if target_rot is None:
            position_only = True
            rot_mat = np.eye(3)
        else:
            rot_mat = np.asarray(target_rot, dtype=float).reshape(3, 3)

        target = pin.SE3(rot_mat, target_pos)
        q_init_arm = np.asarray(q_seed[: self.n_arm], dtype=float).copy()
        q = self._clamp_full(
            self.build_full_q(q_init_arm, gripper_width_mm, left_finger_deg, right_finger_deg)
        )

        prev_err, err = self._compute_error(q, target, position_only=position_only)
        iterations = 0

        if prev_err >= self.params.tolerance:
            for it in range(self.params.max_iter):
                iterations = it + 1
                pin.computeJointJacobians(self.model, self.data, q)
                J = pin.getFrameJacobian(self.model, self.data, self.ee_frame_id, pin.LOCAL)
                if position_only:
                    J = J[:3, :]

                lam = self.params.damping * max(1.0, prev_err * 10.0)
                dq = self._damped_step_with_active_limits(q, J, err, lam, self.params.step_size)
                if float(np.linalg.norm(dq[: self.n_arm])) < 1e-12:
                    break

                alpha = 1.0
                improved = False
                for _ in range(8):
                    q_try = self._clamp_full(pin.integrate(self.model, q, alpha * dq))
                    new_err, err_new = self._compute_error(
                        q_try, target, position_only=position_only
                    )
                    if new_err < prev_err:
                        q = q_try
                        err = err_new
                        prev_err = new_err
                        improved = True
                        break
                    alpha *= 0.5

                if not improved or prev_err < self.params.tolerance:
                    break

        q_arm = q[: self.n_arm].copy()

        step_clamped = False
        if apply_step_limit and self.params.max_joint_step_rad > 0.0:
            delta = q_arm - q_init_arm
            max_abs = float(np.max(np.abs(delta)))
            if max_abs > self.params.max_joint_step_rad:
                scale = self.params.max_joint_step_rad / max_abs
                q_arm = q_init_arm + delta * scale
                step_clamped = True

        q_arm = np.clip(q_arm, self.lower_limits[: self.n_arm], self.upper_limits[: self.n_arm])
        q_full = self.build_full_q(q_arm, gripper_width_mm, left_finger_deg, right_finger_deg)

        fk_pos, fk_rot = self.compute_fk(q_full)
        pos_error = float(np.linalg.norm(target_pos - fk_pos))
        rot_error = 0.0 if position_only else float(np.linalg.norm(pin.log3(fk_rot.T @ rot_mat)))

        limit_eps = 1e-4
        limit_hit = bool(
            np.any(q_arm <= self.lower_limits[: self.n_arm] + limit_eps)
            or np.any(q_arm >= self.upper_limits[: self.n_arm] - limit_eps)
        )
        converged = (pos_error <= self.params.position_tol_m) and (
            position_only or rot_error <= self.params.orientation_tol_rad
        )

        return IKStepResult(
            q_arm=q_arm,
            q_full=q_full,
            fk_pos=fk_pos,
            fk_rot=fk_rot,
            pos_error=pos_error,
            rot_error=rot_error,
            converged=converged,
            step_clamped=step_clamped,
            limit_hit=limit_hit,
            iterations=iterations,
        )
