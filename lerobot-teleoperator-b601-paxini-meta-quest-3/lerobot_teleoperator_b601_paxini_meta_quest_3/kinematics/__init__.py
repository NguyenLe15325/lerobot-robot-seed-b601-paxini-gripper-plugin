"""Pinocchio FK/IK kinematics and Quest 3 controller mapping for B601-RS + PaXini Gripper v2."""

from .b601_paxini_ik import (
    ALL_ACTION_JOINT_NAMES,
    ARM_JOINT_NAMES,
    GRIPPER_ACTION_JOINT_NAMES,
    VARIANT_SPECS,
    ArmVariant,
    B601PaxiniKinematics,
    IKParams,
    IKStepResult,
    VariantSpec,
)
from .mapping import (
    R_XR_TO_ROBOT,
    ControllerState,
    ControlProfile,
    FrameAlignment,
    MapperConfig,
    MapperOutput,
    QuestPoseMapper,
)

__all__ = [
    "ALL_ACTION_JOINT_NAMES",
    "ARM_JOINT_NAMES",
    "GRIPPER_ACTION_JOINT_NAMES",
    "VARIANT_SPECS",
    "ArmVariant",
    "B601PaxiniKinematics",
    "IKParams",
    "IKStepResult",
    "VariantSpec",
    "R_XR_TO_ROBOT",
    "ControllerState",
    "ControlProfile",
    "FrameAlignment",
    "MapperConfig",
    "MapperOutput",
    "QuestPoseMapper",
]
