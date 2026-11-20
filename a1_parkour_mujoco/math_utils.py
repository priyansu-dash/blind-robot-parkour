"""
math_utils.py
─────────────
Pure-NumPy / pure-PyTorch math helpers used throughout the project.
Mirrors legged_gym/utils/math.py but without isaacgym dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

# PyTorch is imported inside the torch_* helpers only, so that simulation worker processes,
# which use the NumPy helpers, do not load it.
if TYPE_CHECKING:
    from torch import Tensor


# ---------------------------------------------------------------------------
# Quaternion conventions
# All quaternions in this project use  (w, x, y, z)  order to match MuJoCo.
# ---------------------------------------------------------------------------

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions (w,x,y,z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of a unit quaternion (w,x,y,z)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3-vector v by quaternion q (w,x,y,z)."""
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_multiply(quat_multiply(q, qv), quat_conjugate(q))[1:]


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by the *inverse* of q — brings world frame → body frame."""
    return quat_rotate_vec(quat_conjugate(q), v)


def euler_from_quat_wxyz(q: np.ndarray):
    """
    Convert (w,x,y,z) quaternion to (roll, pitch, yaw) Euler angles.
    Returns roll, pitch, yaw in radians.
    """
    w, x, y, z = q
    # roll (x)
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(t0, t1)
    # pitch (y)
    t2 = 2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch = np.arcsin(t2)
    # yaw (z)
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(t3, t4)
    return roll, pitch, yaw


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi]."""
    angles = angles % (2 * np.pi)
    angles -= 2 * np.pi * (angles > np.pi)
    return angles


# ---------------------------------------------------------------------------
# Batch versions for PyTorch tensors (for use inside PPO / neural net code)
# ---------------------------------------------------------------------------

def torch_euler_from_quat_wxyz(q: Tensor) -> tuple:
    """
    Batch conversion: q has shape (..., 4) in (w,x,y,z) order.
    Returns (roll, pitch, yaw) each of shape (...,).
    """
    import torch
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(t0, t1)
    t2 = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = torch.asin(t2)
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(t3, t4)
    return roll, pitch, yaw


def torch_quat_rotate_inverse(q: Tensor, v: Tensor) -> Tensor:
    """
    Rotate batch of vectors v by the inverse of each quaternion q.
    q: (N, 4) in (w,x,y,z) order.
    v: (N, 3)
    Returns (N, 3) in the body frame.
    """
    q_conj = q.clone()
    q_conj[..., 1:] = -q_conj[..., 1:]
    return _torch_quat_apply(q_conj, v)


def _torch_quat_apply(q: Tensor, v: Tensor) -> Tensor:
    """q ⊗ [0,v] ⊗ q*  (batch, efficient formula)."""
    import torch
    qw = q[..., 0:1]
    qxyz = q[..., 1:]
    # Rodrigues-style formula: v' = v + 2*qw*(qxyz × v) + 2*(qxyz × (qxyz × v))
    cross1 = torch.cross(qxyz, v, dim=-1)
    cross2 = torch.cross(qxyz, cross1, dim=-1)
    return v + 2.0 * qw * cross1 + 2.0 * cross2


def torch_wrap_to_pi(x: Tensor) -> Tensor:
    return (x + np.pi) % (2 * np.pi) - np.pi
