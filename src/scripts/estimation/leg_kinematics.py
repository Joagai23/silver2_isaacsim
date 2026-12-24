"""Analytical 3-DOF leg kinematics, Jacobians, and free-water dynamics for SILVER2."""

from typing import Tuple
import numpy as np

from src.scripts.silver2_constants.isaac_constants import (
    SILVER2_LINKS,
    SILVER2_MOUNTS,
)

def quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """Converts unit quaternion(s) [w, x, y, z] -> rotation matrix R_wb (..., 3, 3)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R

def tilt_rotmat_from_gravity(g_body: np.ndarray) -> np.ndarray:
    """
    Builds a yaw-free rotation matrix R_tilt mapping Body frame -> Control frame C
    whose +Z axis aligns with gravity-up.
    """
    u = np.asarray(g_body, dtype=np.float64).reshape(3)
    n = np.linalg.norm(u)
    if n < 1e-6:
        return np.eye(3, dtype=np.float64)
    z_c = u / n  # body-frame representation of world +Z
    # Body +X projected onto horizontal plane as control +X (yaw-free)
    x_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_c = x_ref - np.dot(x_ref, z_c) * z_c
    xn = np.linalg.norm(x_c)
    if xn < 1e-6:
        x_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_c = x_ref - np.dot(x_ref, z_c) * z_c
        xn = np.linalg.norm(x_c)
    x_c /= xn
    y_c = np.cross(z_c, x_c)
    return np.vstack([x_c, y_c, z_c])

class Silver2Kinematics:
    """
    Vectorized analytical FK, Jacobian, foot velocity, and GRF estimator
    in SILVER2's USD Body frame (verified 0 deg aligned with SILVER2_MOUNTS).
    """

    def __init__(
        self,
        links: Tuple[float, float, float] = SILVER2_LINKS,
        mounts: dict = SILVER2_MOUNTS,
    ):
        self.L1, self.L2, self.L3 = (float(links[0]), float(links[1]), float(links[2]))
        self.num_legs = 6
        self.mount_pos = np.array(
            [mounts[f"L{i}"]["pos"] for i in range(self.num_legs)], dtype=np.float64
        )
        self.mount_yaw = np.array(
            [mounts[f"L{i}"]["yaw"] for i in range(self.num_legs)], dtype=np.float64
        )
        self.Rz_mount = np.zeros((self.num_legs, 3, 3), dtype=np.float64)
        for i, yaw in enumerate(self.mount_yaw):
            c, s = np.cos(yaw), np.sin(yaw)
            self.Rz_mount[i] = np.array(
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )

    def fk_and_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes distal foot-tip positions and analytical Jacobians in Body frame.

        Args:
            q: Joint angles in canonical order, shape (6, 3) or (N, 6, 3).

        Returns:
            p_b: Foot tip positions in Body frame, shape (..., 6, 3).
            J_b: Body-frame linear Jacobians dp_b/dq, shape (..., 6, 3, 3).
        """
        q_arr = np.asarray(q, dtype=np.float64)
        single = q_arr.ndim == 2
        if single:
            q_arr = q_arr[None, :, :]

        q1, q2, q3 = q_arr[..., 0], q_arr[..., 1], q_arr[..., 2]
        c1, s1 = np.cos(q1), np.sin(q1)
        c2, s2 = np.cos(q2), np.sin(q2)
        c23, s23 = np.cos(q2 + q3), np.sin(q2 + q3)

        r = self.L1 + self.L2 * c2 + self.L3 * c23
        p_loc = np.stack([r * c1, r * s1, -(self.L2 * s2 + self.L3 * s23)], axis=-1)

        dr2 = -(self.L2 * s2 + self.L3 * s23)
        dr3 = -self.L3 * s23
        dz2 = -(self.L2 * c2 + self.L3 * c23)
        dz3 = -self.L3 * c23

        J_loc = np.zeros(q_arr.shape[:-1] + (3, 3), dtype=np.float64)
        J_loc[..., 0, 0] = -r * s1
        J_loc[..., 0, 1] = dr2 * c1
        J_loc[..., 0, 2] = dr3 * c1
        J_loc[..., 1, 0] = r * c1
        J_loc[..., 1, 1] = dr2 * s1
        J_loc[..., 1, 2] = dr3 * s1
        J_loc[..., 2, 1] = dz2
        J_loc[..., 2, 2] = dz3

        p_b = np.einsum("lij,nlj->nli", self.Rz_mount, p_loc) + self.mount_pos[None, :, :]
        J_b = np.einsum("lij,nljk->nlik", self.Rz_mount, J_loc)

        if single:
            return p_b[0], J_b[0]
        return p_b, J_b

    @staticmethod
    def free_water_features(q: np.ndarray, q_dot: np.ndarray) -> np.ndarray:
        """
        Builds per-leg basis features for free-water torque compensation
        (submerged gravity/buoyancy + viscous/quadratic drag + constant bias).

        Args:
            q, q_dot: shape (..., 6, 3)

        Returns:
            Phi: shape (..., 6, 3, 6) basis matrix per joint.
        """
        q_arr = np.asarray(q, dtype=np.float64)
        qd_arr = np.asarray(q_dot, dtype=np.float64)
        c2 = np.cos(q_arr[..., 1])
        s2 = np.sin(q_arr[..., 1])
        c23 = np.cos(q_arr[..., 1] + q_arr[..., 2])
        s23 = np.sin(q_arr[..., 1] + q_arr[..., 2])

        # Features: [1, cos(q2), cos(q2+q3), sin(q2+q3), q_dot_j, |q_dot_j|*q_dot_j]
        Phi = np.zeros(q_arr.shape + (6,), dtype=np.float64)
        Phi[..., :, 0] = 1.0
        Phi[..., 1, 1] = c2
        Phi[..., 1, 2] = c23
        Phi[..., 1, 3] = s23
        Phi[..., 2, 1] = c2
        Phi[..., 2, 2] = c23
        Phi[..., 2, 3] = s23
        # Allow minor coupling on coxa from leg extension
        Phi[..., 0, 1] = s2
        Phi[..., :, 4] = qd_arr
        Phi[..., :, 5] = np.abs(qd_arr) * qd_arr
        return Phi

    def estimate_grf(
        self,
        J_b: np.ndarray,
        tau: np.ndarray,
        tau_free: np.ndarray,
        damping: float = 1e-4,
    ) -> np.ndarray:
        """
        Estimates 3D body-frame GRF f_hat = -(J_b^T)^-1 * (tau - tau_free)
        using Tikhonov-damped inversion for singularity safety.
        """
        tau_net = np.asarray(tau, dtype=np.float64) - np.asarray(tau_free, dtype=np.float64)
        JT = np.swapaxes(J_b, -1, -2)
        if damping > 0.0:
            # Damped least-squares inverse: -(JT^T JT + lam I)^-1 JT^T tau_net
            A = np.matmul(np.swapaxes(JT, -1, -2), JT) + damping * np.eye(3)
            rhs = np.matmul(np.swapaxes(JT, -1, -2), tau_net[..., None])
            return -np.linalg.solve(A, rhs)[..., 0]
        return -np.linalg.solve(JT, tau_net[..., None])[..., 0]