"""Unit tests for 10-DOF B601-RS + PaXini v2 Pinocchio kinematics and Quest 3 pose/gripper mapping."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot_teleoperator_b601_paxini_meta_quest_3.kinematics import (
    B601PaxiniKinematics,
    ControllerState,
    MapperConfig,
    QuestPoseMapper,
)


def test_combined_urdf_frame_alignment_and_tcp_geometry() -> None:
    kin = B601PaxiniKinematics(arm_variant="rs")
    assert kin.n_arm == 6
    assert kin.model.nq == 10
    assert kin.ee_frame_name == "gripper_tcp_link"

    q0 = kin.default_home_q()
    q_full = kin.build_full_q(q0, gripper_width_mm=102.0, left_finger_deg=15.0, right_finger_deg=-15.0)
    assert q_full.shape == (10,)

    # Verify gripper_base_link orientation at q=0:
    # +X_gripper = +Y_base (left claw), +Y_gripper = +Z_base (camera up), +Z_gripper = +X_base (forward).
    import pinocchio as pin

    pin.forwardKinematics(kin.model, kin.data, q_full)
    pin.updateFramePlacements(kin.model, kin.data)
    base_fid = kin.model.getFrameId("gripper_base_link")
    link6_fid = kin.model.getFrameId("link6")
    tcp_fid = kin.model.getFrameId("gripper_tcp_link")

    R_bg = kin.data.oMf[base_fid].rotation
    assert np.allclose(R_bg[:, 0], [0.0, 1.0, 0.0], atol=1e-4)  # +X_gripper -> +Y_base (left)
    assert np.allclose(R_bg[:, 1], [0.0, 0.0, 1.0], atol=1e-4)  # +Y_gripper -> +Z_base (up)
    assert np.allclose(R_bg[:, 2], [1.0, 0.0, 0.0], atol=1e-4)  # +Z_gripper -> +X_base (forward)

    # TCP must sit exactly +0.15295 m ahead of link6 along +X_base at q=0!
    delta_tcp = kin.data.oMf[tcp_fid].translation - kin.data.oMf[link6_fid].translation
    assert np.allclose(delta_tcp, [0.15295, 0.0, 0.0], atol=1e-4)


def test_pinocchio_ik_converges_and_respects_step_and_joint_limits() -> None:
    kin = B601PaxiniKinematics(arm_variant="rs")
    q_ready = kin.default_ready_q()
    p0, R0 = kin.compute_fk(q_ready)

    target_pos = p0 + np.array([0.025, 0.02, 0.02])
    target_rot = Rotation.from_euler("xyz", [0.08, -0.06, 0.10]).as_matrix() @ R0

    res = kin.solve_ik(
        target_pos,
        target_rot,
        q_ready,
        gripper_width_mm=60.0,
        left_finger_deg=20.0,
        right_finger_deg=20.0,
        apply_step_limit=False,
    )
    assert res.converged
    assert res.pos_error < 1e-3
    assert res.rot_error < 1e-2
    assert np.all(res.q_arm >= kin.lower_limits[:6] - 1e-6)
    assert np.all(res.q_arm <= kin.upper_limits[:6] + 1e-6)
    # Full q must carry live gripper sliders (30 mm each) & finger angles (+20 deg).
    assert np.isclose(res.q_full[kin._qidx_left_slider], 0.030, atol=1e-6)
    assert np.isclose(res.q_full[kin._qidx_right_slider], 0.030, atol=1e-6)
    assert np.isclose(res.q_full[kin._qidx_left_finger], math.radians(20.0), atol=1e-6)
    assert np.isclose(res.q_full[kin._qidx_right_finger], math.radians(20.0), atol=1e-6)


def test_anti_crosstalk_thumbstick_separates_jaws_and_fingers() -> None:
    cfg = MapperConfig(
        control_profile="joystick_precision",
        smoothing_alpha=1.0,
        stick_deadzone=0.14,
        stick_axis_dominance_ratio=2.0,
        gripper_speed_mm_s=100.0,
        finger_speed_deg_s=100.0,
        gripper_max_step_mm=50.0,
        finger_max_step_deg=50.0,
    )
    mapper = QuestPoseMapper(
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
        cfg,
        initial_gripper_width_mm=80.0,
        initial_left_finger_deg=0.0,
        initial_right_finger_deg=0.0,
    )

    t = 1.0
    mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="right"),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )

    # Right hand: push stick strongly LEFT (-0.90 = grip) with slight accidental Y drift (+0.22):
    # Jaws must close cleanly while fingers stay untouched at 0.0 deg!
    t += 0.1
    out = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(-0.90, 0.22)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out.gripper_width_mm < 75.0
    assert np.isclose(out.left_finger_deg, 0.0, atol=1e-6)
    assert np.isclose(out.right_finger_deg, 0.0, atol=1e-6)

    # Right hand: push stick RIGHT (+0.90 = open) -> jaws open back up!
    closed_w = out.gripper_width_mm
    t += 0.1
    out_open_r = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(0.90, 0.0)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out_open_r.gripper_width_mm > closed_w + 5.0

    # Left hand mirror symmetry: stick RIGHT (+0.90 = grip/close), stick LEFT (-0.90 = open)!
    w_before_l = out_open_r.gripper_width_mm
    t += 0.1
    out_grip_l = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="left", thumbstick=(0.90, 0.0)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out_grip_l.gripper_width_mm < w_before_l - 5.0
    t += 0.1
    out_open_l = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="left", thumbstick=(-0.90, 0.0)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out_open_l.gripper_width_mm > out_grip_l.gripper_width_mm + 5.0

    # Push stick strongly UP/Forward (WebXR ty = -0.90) with slight accidental X drift (+0.22):
    # Fingers must pitch DOWN (+deg, flight-stick/wrist-tilt convention) while jaw width stays locked!
    prev_w = out_open_l.gripper_width_mm
    t += 0.1
    out_up = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(0.22, -0.90)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert np.isclose(out_up.gripper_width_mm, prev_w, atol=1e-6)
    assert out_up.left_finger_deg > 5.0
    assert np.isclose(out_up.left_finger_deg, out_up.right_finger_deg, atol=1e-6)

    # Pull stick DOWN/Back (WebXR ty = +0.90) -> fingers pitch UP (negative direction)!
    t += 0.1
    out_down = mapper.update(
        ControllerState(connected=True, timestamp=t, handedness="right", thumbstick=(0.0, 0.90)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out_down.left_finger_deg < out_up.left_finger_deg - 5.0


def test_precision_mode_reanchors_without_position_jump() -> None:
    cfg = MapperConfig(
        control_profile="joystick_precision",
        frame_alignment="fixed",
        smoothing_alpha=1.0,
        pos_scale=1.0,
        precision_scale=0.35,
        trigger_precision_threshold=0.35,
    )
    p0 = np.array([0.3, 0.0, 0.25])
    mapper = QuestPoseMapper(p0, np.eye(3), cfg)

    t = 1.0
    # Engage clutch at XR (0, 0, 0).
    out0 = mapper.update(
        ControllerState(connected=True, timestamp=t, pos=(0.0, 0.0, 0.0), grip=1.0, trigger=0.0),
        t,
        p0,
        np.eye(3),
    )
    assert out0.clutch_engaged and not out0.precision_mode

    # Move +10 cm up in XR (+Y_xr -> +Z_robot) at 1.0x speed.
    t += 0.05
    out1 = mapper.update(
        ControllerState(connected=True, timestamp=t, pos=(0.0, 0.10, 0.0), grip=1.0, trigger=0.0),
        t,
        out0.target_pos,
        np.eye(3),
    )
    assert np.allclose(out1.target_pos, p0 + np.array([0.0, 0.0, 0.10]), atol=1e-6)

    # Pull Index Trigger MID-CLUTCH at the SAME controller pose:
    # Target position MUST NOT jump backward!
    t += 0.05
    out2 = mapper.update(
        ControllerState(connected=True, timestamp=t, pos=(0.0, 0.10, 0.0), grip=1.0, trigger=0.8),
        t,
        out1.target_pos,
        np.eye(3),
    )
    assert out2.precision_mode is True
    assert np.allclose(out2.target_pos, out1.target_pos, atol=1e-6)

    # Move another +10 cm in XR while holding Trigger -> robot moves +3.5 cm (0.35x)!
    t += 0.05
    out3 = mapper.update(
        ControllerState(connected=True, timestamp=t, pos=(0.0, 0.20, 0.0), grip=1.0, trigger=0.8),
        t,
        out2.target_pos,
        np.eye(3),
    )
    assert np.allclose(out3.target_pos, out2.target_pos + np.array([0.0, 0.0, 0.035]), atol=1e-6)


def test_gripper_precision_scale_applies_to_jaws_fingers_and_step_caps() -> None:
    cfg = MapperConfig(
        control_profile="joystick_precision",
        smoothing_alpha=1.0,
        stick_deadzone=0.0,
        precision_scale=0.35,
        gripper_precision_scale=0.2,
        trigger_precision_threshold=0.35,
        gripper_speed_mm_s=100.0,
        gripper_max_step_mm=5.0,
        finger_speed_deg_s=100.0,
        finger_max_step_deg=6.0,
    )
    p0 = np.array([0.3, 0.0, 0.25])
    mapper = QuestPoseMapper(
        p0,
        np.eye(3),
        cfg,
        initial_gripper_width_mm=80.0,
        initial_left_finger_deg=0.0,
        initial_right_finger_deg=0.0,
    )

    t = 1.0
    mapper.update(ControllerState(connected=True, timestamp=t, handedness="right"), t, p0, np.eye(3))

    # 1. Clutch RELEASED + Index Trigger held -> precision_mode active for jaws at 0.2x (step cap also scaled!).
    #    Unclamped delta = 100 * 0.2 * 0.04 = 0.8 mm (< 5.0 * 0.2 = 1.0 mm).
    t += 0.04
    out_jaw_prec = mapper.update(
        ControllerState(
            connected=True,
            timestamp=t,
            handedness="right",
            grip=0.0,
            trigger=0.8,
            thumbstick=(-1.0, 0.0),
        ),
        t,
        p0,
        np.eye(3),
    )
    assert out_jaw_prec.clutch_engaged is False
    assert out_jaw_prec.precision_mode is True
    assert np.isclose(out_jaw_prec.gripper_width_mm, 80.0 - 0.8, atol=1e-6)

    # 2. Large dt (0.1 s): unclamped delta = 100 * 0.2 * 0.1 = 2.0 mm, must be capped to 5.0 * 0.2 = 1.0 mm!
    t += 0.1
    out_jaw_capped = mapper.update(
        ControllerState(
            connected=True,
            timestamp=t,
            handedness="right",
            grip=0.0,
            trigger=0.8,
            thumbstick=(-1.0, 0.0),
        ),
        t,
        p0,
        np.eye(3),
    )
    assert np.isclose(out_jaw_capped.gripper_width_mm, out_jaw_prec.gripper_width_mm - 1.0, atol=1e-6)

    # 3. Clutch RELEASED + Index Trigger held -> rotating fingers also scale by 0.2x and respect scaled step cap!
    #    Unclamped delta = 100 * 0.2 * 0.05 = 1.0 deg (< 6.0 * 0.2 = 1.2 deg).
    t += 0.05
    out_finger_prec = mapper.update(
        ControllerState(
            connected=True,
            timestamp=t,
            handedness="right",
            grip=0.0,
            trigger=0.8,
            thumbstick=(0.0, -1.0),
        ),
        t,
        p0,
        np.eye(3),
    )
    assert out_finger_prec.precision_mode is True
    assert np.isclose(out_finger_prec.left_finger_deg, 1.0, atol=1e-6)
    assert np.isclose(out_finger_prec.right_finger_deg, 1.0, atol=1e-6)

    # Large dt (0.1 s): unclamped delta = 100 * 0.2 * 0.1 = 2.0 deg, capped to 6.0 * 0.2 = 1.2 deg!
    t += 0.1
    out_finger_capped = mapper.update(
        ControllerState(
            connected=True,
            timestamp=t,
            handedness="right",
            grip=1.0,
            trigger=0.8,
            thumbstick=(0.0, -1.0),
        ),
        t,
        p0,
        np.eye(3),
    )
    assert out_finger_capped.clutch_engaged is True
    assert out_finger_capped.precision_mode is True
    assert np.isclose(out_finger_capped.left_finger_deg, out_finger_prec.left_finger_deg + 1.2, atol=1e-6)
    assert np.isclose(out_finger_capped.right_finger_deg, out_finger_prec.right_finger_deg + 1.2, atol=1e-6)

    # 4. Trigger released -> full 1.0x speed resumes (100 * 1.0 * 0.04 = 4.0 mm).
    w_before_full = out_finger_capped.gripper_width_mm
    t += 0.04
    out_full = mapper.update(
        ControllerState(
            connected=True,
            timestamp=t,
            handedness="right",
            grip=0.0,
            trigger=0.0,
            thumbstick=(-1.0, 0.0),
        ),
        t,
        p0,
        np.eye(3),
    )
    assert out_full.precision_mode is False
    assert np.isclose(out_full.gripper_width_mm, w_before_full - 4.0, atol=1e-6)


def test_thumbstick_click_homes_fingers_and_double_tap_b_aligns_forward() -> None:
    cfg = MapperConfig(double_tap_window_s=0.35)
    mapper = QuestPoseMapper(np.array([0.3, 0.0, 0.25]), np.eye(3), cfg)

    t = 1.0
    # Thumbstick click -> finger-only home trigger (edge-triggered).
    out_click = mapper.update(
        ControllerState(connected=True, timestamp=t, button_stick=True),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out_click.finger_center_requested is True
    assert out_click.home_requested is False
    assert out_click.forward_aligned is False

    t += 0.1
    out1 = mapper.update(
        ControllerState(connected=True, timestamp=t, button_b=True),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out1.position_only is True
    assert out1.forward_aligned is False

    # Release and press again within 0.2s -> double-tap B/Y aligns forward without flipping lock!
    t += 0.1
    mapper.update(
        ControllerState(connected=True, timestamp=t, button_b=False),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    t += 0.1
    out2 = mapper.update(
        ControllerState(connected=True, timestamp=t, button_b=True),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert out2.forward_aligned is True
    assert out2.finger_center_requested is False
    assert out2.position_only is False  # Restored back to pre-tap state!


def test_position_only_toggle_mid_clutch_reanchors_without_wrist_snap() -> None:
    cfg = MapperConfig(frame_alignment="fixed", smoothing_alpha=1.0, double_tap_window_s=0.35)
    p0 = np.array([0.3, 0.0, 0.25])
    mapper = QuestPoseMapper(p0, np.eye(3), cfg)

    # 1. Engage clutch and rotate controller 45 deg around XR Y (+Z robot yaw).
    t = 1.0
    out0 = mapper.update(
        ControllerState(connected=True, timestamp=t, quat_xyzw=(0.0, 0.0, 0.0, 1.0), grip=1.0),
        t,
        p0,
        np.eye(3),
    )
    q45 = tuple(Rotation.from_euler("y", math.radians(45.0)).as_quat())
    t += 0.05
    out_rot = mapper.update(
        ControllerState(connected=True, timestamp=t, quat_xyzw=q45, grip=1.0),
        t,
        out0.target_pos,
        out0.target_rot,
    )
    rot_before_lock = out_rot.target_rot.copy()
    assert not np.allclose(rot_before_lock, np.eye(3), atol=1e-2)

    # 2. Tap Button B/Y MID-CLUTCH to enable position-only lock -> MUST hold current 45 deg rotation,
    #    NOT snap back to initial identity orientation!
    t += 0.05
    out_locked = mapper.update(
        ControllerState(connected=True, timestamp=t, quat_xyzw=q45, grip=1.0, button_b=True),
        t,
        out_rot.target_pos,
        rot_before_lock,
    )
    assert out_locked.position_only is True
    assert np.allclose(out_locked.target_rot, rot_before_lock, atol=1e-6)

    # 3. Rotate hand further to 90 deg while locked -> target_rot stays locked at 45 deg.
    q90 = tuple(Rotation.from_euler("y", math.radians(90.0)).as_quat())
    t += 0.5  # Outside double-tap window
    mapper.update(
        ControllerState(connected=True, timestamp=t, quat_xyzw=q90, grip=1.0, button_b=False),
        t,
        out_locked.target_pos,
        rot_before_lock,
    )
    # 4. Tap Button B/Y again MID-CLUTCH to unlock -> MUST NOT snap by the accumulated 45 deg twist!
    t += 0.05
    out_unlocked = mapper.update(
        ControllerState(connected=True, timestamp=t, quat_xyzw=q90, grip=1.0, button_b=True),
        t,
        out_locked.target_pos,
        rot_before_lock,
    )
    assert out_unlocked.position_only is False
    assert np.allclose(out_unlocked.target_rot, rot_before_lock, atol=1e-6)


def test_trigger_jaws_profile_supports_analog_jaws_and_differential_fingers() -> None:
    cfg = MapperConfig(
        control_profile="trigger_jaws",
        trigger_smoothing_alpha=1.0,
        gripper_max_step_mm=200.0,
        finger_speed_deg_s=100.0,
        finger_max_step_deg=50.0,
        stick_axis_dominance_ratio=1.0,
    )
    mapper = QuestPoseMapper(np.array([0.3, 0.0, 0.25]), np.eye(3), cfg, initial_gripper_width_mm=102.0)

    t = 1.0
    mapper.update(ControllerState(connected=True, timestamp=t), t, np.array([0.3, 0.0, 0.25]), np.eye(3))
    t += 0.1
    out = mapper.update(
        ControllerState(connected=True, timestamp=t, trigger=0.5, thumbstick=(1.0, 0.0)),
        t,
        np.array([0.3, 0.0, 0.25]),
        np.eye(3),
    )
    assert np.isclose(out.gripper_width_mm, 51.0, atol=2.0)
    assert out.left_finger_deg > 5.0
    assert np.isclose(out.right_finger_deg, -out.left_finger_deg, atol=1e-6)
