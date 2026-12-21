"""Pure-Python vectorized gravity-compensation model for B601-RS + PaXini Tactile Gripper v2.

Computes generalized gravity torques g(q) directly from the combined URDF (~0.3 ms/call)
with zero Pinocchio dependency, suitable for 100-500 Hz MIT-mode feedforward on RobStride motors.
Supports explicit joint-name lookup so extra gripper revolute/prismatic joints (left/right sliders
and rotating tactile fingers) are included in the inertial subtree without breaking 6-DOF arm pairing.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

EARTH_GRAVITY: tuple[float, float, float] = (0.0, 0.0, -9.81)
DEFAULT_GRAVITY_URDF = Path(__file__).resolve().parent / "assets" / "rebot_b601_rs_paxini.urdf"
_MODEL_CACHE: dict[str, "PurePyModel"] = {}


def _rx(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _ry(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rz(a: float) -> np.ndarray:
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis RPY -> rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


def _axis_angle_R(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for a unit axis and scalar angle (rad)."""
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3, dtype=float)
    a = a / n
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    C = 1.0 - c
    x, y, z = a
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


@dataclass
class _LinkInfo:
    name: str
    mass: float
    com: np.ndarray


@dataclass
class _JointInfo:
    name: str
    jtype: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    parent: str
    child: str
    axis: np.ndarray
    q_idx: int = -1


@dataclass
class PurePyModel:
    """Lightweight pure-Python rigid-body kinematic & inertial tree."""

    nq: int
    nv: int
    links: dict[str, _LinkInfo] = field(default_factory=dict)
    joints: list[_JointInfo] = field(default_factory=list)
    root: str = ""
    children: dict[str, list[int]] = field(default_factory=dict)
    joint_q_idx: dict[str, int] = field(default_factory=dict)


def _parse_floats(text: str, n: int) -> np.ndarray:
    vals = [float(v) for v in text.replace(",", " ").split()]
    if len(vals) != n:
        raise ValueError(f"Expected {n} floats, got {len(vals)} from {text!r}")
    return np.array(vals, dtype=float)


def _parse_urdf(path: str) -> PurePyModel:
    tree = ET.parse(path)
    root_el = tree.getroot()

    links: dict[str, _LinkInfo] = {}
    for link_el in root_el.findall("link"):
        name = link_el.get("name", "")
        mass = 0.0
        com = np.zeros(3, dtype=float)
        inertial = link_el.find("inertial")
        if inertial is not None:
            m_el = inertial.find("mass")
            if m_el is not None:
                mass = float(m_el.get("value", "0"))
            o_el = inertial.find("origin")
            if o_el is not None and o_el.get("xyz"):
                com = _parse_floats(o_el.get("xyz", "0 0 0"), 3)
        links[name] = _LinkInfo(name=name, mass=mass, com=com)

    joints: list[_JointInfo] = []
    for j_el in root_el.findall("joint"):
        o_el = j_el.find("origin")
        xyz = _parse_floats(o_el.get("xyz", "0 0 0"), 3) if o_el is not None else np.zeros(3)
        rpy = _parse_floats(o_el.get("rpy", "0 0 0"), 3) if o_el is not None else np.zeros(3)
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.get("link", "")
        child = child_el.get("link", "")
        a_el = j_el.find("axis")
        axis = _parse_floats(a_el.get("xyz", "0 0 1"), 3) if a_el is not None else np.array([0.0, 0.0, 1.0])
        nrm = float(np.linalg.norm(axis))
        axis = axis / nrm if nrm > 1e-12 else np.array([0.0, 0.0, 1.0])
        joints.append(
            _JointInfo(
                name=j_el.get("name", ""),
                jtype=j_el.get("type", "fixed"),
                origin_xyz=xyz,
                origin_rpy=rpy,
                parent=parent,
                child=child,
                axis=axis,
            )
        )

    child_links = {j.child for j in joints}
    root_candidates = [name for name in links if name not in child_links]
    if not root_candidates:
        raise ValueError(f"Could not find root link in URDF: {path}")
    root_link = root_candidates[0]

    children_traverse: dict[str, list[int]] = {name: [] for name in links}
    for i, j in enumerate(joints):
        children_traverse.setdefault(j.parent, []).append(i)

    ordered: list[_JointInfo] = []

    def _dfs(link_name: str) -> None:
        for ji in children_traverse.get(link_name, []):
            j = joints[ji]
            ordered.append(j)
            _dfs(j.child)

    _dfs(root_link)

    movable = [j for j in ordered if j.jtype in ("revolute", "prismatic", "continuous")]
    joint_q_idx: dict[str, int] = {}
    for idx, j in enumerate(movable):
        j.q_idx = idx
        joint_q_idx[j.name] = idx

    children: dict[str, list[int]] = {name: [] for name in links}
    for idx, j in enumerate(ordered):
        children[j.parent].append(idx)

    return PurePyModel(
        nq=len(movable),
        nv=len(movable),
        links=links,
        joints=ordered,
        root=root_link,
        children=children,
        joint_q_idx=joint_q_idx,
    )


def _build_fast_cache(model: PurePyModel) -> dict:
    names = list(model.links.keys())
    idx = {n: i for i, n in enumerate(names)}
    N = len(names)
    mass = np.array([model.links[n].mass for n in names], dtype=float)
    com = np.array([model.links[n].com for n in names], dtype=float)
    J = len(model.joints)

    parent_link = np.zeros(J, dtype=int)
    child_link = np.zeros(J, dtype=int)
    R_origin = np.zeros((J, 3, 3), dtype=float)
    origin_xyz = np.zeros((J, 3), dtype=float)
    axis = np.zeros((J, 3), dtype=float)
    q_idx = np.full(J, -1, dtype=int)
    is_rev = np.zeros(J, dtype=bool)
    is_pris = np.zeros(J, dtype=bool)

    for j, ji in enumerate(model.joints):
        parent_link[j] = idx[ji.parent]
        child_link[j] = idx[ji.child]
        R_origin[j] = _rpy_to_R(*ji.origin_rpy)
        origin_xyz[j] = ji.origin_xyz
        axis[j] = ji.axis
        q_idx[j] = ji.q_idx
        is_rev[j] = ji.jtype in ("revolute", "continuous")
        is_pris[j] = ji.jtype == "prismatic"

    children_of_link: dict[str, list[int]] = {n: [] for n in names}
    for ji in model.joints:
        children_of_link[ji.parent].append(idx[ji.child])

    def _subtree_idx(root_i: int) -> np.ndarray:
        out: list[int] = []
        stack = [root_i]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(children_of_link[names[x]])
        return np.array(out, dtype=int)

    sub_idx = [_subtree_idx(int(child_link[j])) for j in range(J)]
    nq = int((q_idx >= 0).sum())
    return {
        "N": N,
        "J": J,
        "nq": nq,
        "mass": mass,
        "com": com,
        "parent_link": parent_link,
        "child_link": child_link,
        "R_origin": R_origin,
        "origin_xyz": origin_xyz,
        "axis": axis,
        "q_idx": q_idx,
        "is_rev": is_rev,
        "is_pris": is_pris,
        "sub_idx": sub_idx,
        "root_idx": idx[model.root],
    }


def _get_fast_cache(model: PurePyModel) -> dict:
    fc = getattr(model, "_fast", None)
    if fc is None:
        fc = _build_fast_cache(model)
        object.__setattr__(model, "_fast", fc)
    return fc


def _pad_q(model: PurePyModel, q: Optional[np.ndarray]) -> np.ndarray:
    if q is None:
        return np.zeros(model.nq, dtype=float)
    arr = np.asarray(q, dtype=float).reshape(-1)
    if arr.shape[0] == model.nq:
        return arr
    padded = np.zeros(model.nq, dtype=float)
    n = min(arr.shape[0], model.nq)
    padded[:n] = arr[:n]
    return padded


def load_dynamics_model(urdf_path: Optional[str | Path] = None) -> PurePyModel:
    """Load and cache the parsed URDF dynamics model with warmed vectorized tables."""
    resolved = str(Path(urdf_path).expanduser().resolve()) if urdf_path else str(DEFAULT_GRAVITY_URDF)
    cached = _MODEL_CACHE.get(resolved)
    if cached is not None:
        return cached
    model = _parse_urdf(resolved)
    compute_generalized_gravity(model=model, q=np.zeros(model.nq, dtype=float))
    _MODEL_CACHE[resolved] = model
    return model


def get_default_gravity() -> np.ndarray:
    return np.array(EARTH_GRAVITY, dtype=float)


def compute_generalized_gravity(
    model: Optional[PurePyModel] = None,
    q: Optional[np.ndarray] = None,
    gravity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute generalized gravity torques g(q) (N*m for revolute, N for prismatic)."""
    if model is None:
        model = load_dynamics_model()
    q_arr = _pad_q(model, q)
    g_vec = np.asarray(gravity, dtype=float) if gravity is not None else get_default_gravity()

    fc = _get_fast_cache(model)
    N, J = fc["N"], fc["J"]
    parent_link = fc["parent_link"]
    child_link = fc["child_link"]
    R_origin = fc["R_origin"]
    origin_xyz = fc["origin_xyz"]
    axis = fc["axis"]
    q_idx = fc["q_idx"]
    is_rev = fc["is_rev"]
    is_pris = fc["is_pris"]

    R_world = np.zeros((N, 3, 3), dtype=float)
    R_world[fc["root_idx"]] = np.eye(3, dtype=float)
    t_world = np.zeros((N, 3), dtype=float)
    for j in range(J):
        p = parent_link[j]
        Rp = R_world[p]
        tp = t_world[p]
        R_fixed = Rp @ R_origin[j]
        t_fixed = tp + Rp @ origin_xyz[j]
        qi = q_idx[j]
        if is_rev[j]:
            R_child = R_fixed @ _axis_angle_R(axis[j], q_arr[qi])
            t_child = t_fixed
        elif is_pris[j]:
            R_child = R_fixed
            t_child = t_fixed + R_fixed @ (axis[j] * q_arr[qi])
        else:
            R_child = R_fixed
            t_child = t_fixed
        cl = child_link[j]
        R_world[cl] = R_child
        t_world[cl] = t_child

    com_world = np.einsum("nij,nj->ni", R_world, fc["com"]) + t_world
    mass = fc["mass"]
    sub_idx = fc["sub_idx"]

    tau = np.zeros(fc["nq"], dtype=float)
    for j in range(J):
        qi = q_idx[j]
        if qi < 0:
            continue
        p = parent_link[j]
        Rp = R_world[p]
        tp = t_world[p]
        R_fixed = Rp @ R_origin[j]
        axis_world = R_fixed @ axis[j]
        p_i = tp + Rp @ origin_xyz[j]
        s = sub_idx[j]
        if is_rev[j]:
            rel = com_world[s] - p_i
            fm = mass[s][:, None] * g_vec
            moment = np.cross(rel, fm).sum(axis=0)
            tau[qi] = -float(axis_world @ moment)
        else:
            force = (mass[s][:, None] * g_vec).sum(axis=0)
            tau[qi] = -float(axis_world @ force)
    return tau
