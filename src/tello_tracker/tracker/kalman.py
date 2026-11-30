"""Direct [xc, yc, w, h, vx, vy, vw, vh] 8D Kalman Filter with dynamic dt and CMC warp.

Improvements over vanilla ByteTrack/SORT KF:
1. Direct (w, h) state avoids non-linear coupling of aspect-ratio state (BoT-SORT).
2. Accepts dynamic `dt_frames` so skipped/dropped Wi-Fi frames propagate velocity accurately.
3. Clamps scale velocities (vw, vh = 0) and damps linear velocity on coasting frames.
4. Supports exact BoT-SORT `multi_gmc` affine warp of mean and covariance.
"""

from __future__ import annotations

import numpy as np


def xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    cx, cy, w, h = float(xywh[0]), float(xywh[1]), max(1.0, float(xywh[2])), max(1.0, float(xywh[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class DynamicDtKalmanFilter:
    """8D constant-velocity Kalman Filter tailored for agile tiny aerial targets."""

    def __init__(
        self,
        std_weight_position: float = 1.0 / 20.0,
        std_weight_velocity: float = 1.0 / 160.0,
    ) -> None:
        self._std_weight_position = std_weight_position
        self._std_weight_velocity = std_weight_velocity
        self._update_mat = np.eye(4, 8, dtype=np.float64)

    def initiate(self, measurement_xywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_pos = np.asarray(measurement_xywh, dtype=np.float64)
        mean_vel = np.zeros(4, dtype=np.float64)
        mean = np.r_[mean_pos, mean_vel]

        w, h = max(mean_pos[2], 8.0), max(mean_pos[3], 8.0)
        std = np.array(
            [
                2.0 * self._std_weight_position * w,
                2.0 * self._std_weight_position * h,
                2.0 * self._std_weight_position * w,
                2.0 * self._std_weight_position * h,
                10.0 * self._std_weight_velocity * w,
                10.0 * self._std_weight_velocity * h,
                10.0 * self._std_weight_velocity * w,
                10.0 * self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )
        cov = np.diag(np.square(std))
        return mean, cov

    def predict(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        dt_frames: float = 1.0,
        is_lost: bool = False,
        lost_vel_damping: float = 0.90,
    ) -> tuple[np.ndarray, np.ndarray]:
        dt = float(np.clip(dt_frames, 0.1, 10.0))
        m = mean.copy()
        if is_lost:
            # Prevent coasting bounding box from shrinking to 0 or exploding
            m[6] = 0.0
            m[7] = 0.0
            m[4] *= lost_vel_damping ** dt
            m[5] *= lost_vel_damping ** dt

        motion_mat = np.eye(8, dtype=np.float64)
        motion_mat[0, 4] = dt
        motion_mat[1, 5] = dt
        motion_mat[2, 6] = dt
        motion_mat[3, 7] = dt

        w, h = max(m[2], 8.0), max(m[3], 8.0)
        scale_dt = np.sqrt(dt)
        std_pos = np.array(
            [
                self._std_weight_position * w,
                self._std_weight_position * h,
                self._std_weight_position * w,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        ) * scale_dt
        std_vel = np.array(
            [
                self._std_weight_velocity * w,
                self._std_weight_velocity * h,
                self._std_weight_velocity * w,
                self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        ) * scale_dt
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        new_mean = motion_mat @ m
        new_mean[2] = max(2.0, new_mean[2])
        new_mean[3] = max(2.0, new_mean[3])
        new_cov = motion_mat @ cov @ motion_mat.T + motion_cov
        return new_mean, new_cov

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement_xywh: np.ndarray,
        score: float = 1.0,
        use_nsa: bool = False,
        nsa_scale: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        w, h = max(mean[2], 8.0), max(mean[3], 8.0)
        # ISS-002 NSA-Kalman: inflate measurement noise R on low-conf / motion-blurred boxes
        r_mult = 1.0
        if use_nsa:
            c_eff = float(np.clip(score, 0.05, 1.0))
            r_mult = float(np.sqrt(1.0 + max(0.0, float(nsa_scale)) * (1.0 - c_eff)))
        std = (
            np.array(
                [
                    self._std_weight_position * w,
                    self._std_weight_position * h,
                    self._std_weight_position * w,
                    self._std_weight_position * h,
                ],
                dtype=np.float64,
            )
            * r_mult
        )
        innovation_cov = np.diag(np.square(std))
        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ cov @ self._update_mat.T + innovation_cov

        # Solve S * K^T = H * P cleanly without explicit matrix inversion
        kalman_gain = np.linalg.solve(projected_cov, self._update_mat @ cov).T
        innovation = np.asarray(measurement_xywh, dtype=np.float64) - projected_mean

        new_mean = mean + kalman_gain @ innovation
        new_mean[2] = max(2.0, new_mean[2])
        new_mean[3] = max(2.0, new_mean[3])
        new_cov = cov - kalman_gain @ projected_cov @ kalman_gain.T
        # Ensure symmetry for numerical stability
        new_cov = 0.5 * (new_cov + new_cov.T)
        return new_mean, new_cov

    @staticmethod
    def apply_affine_cmc(
        mean: np.ndarray, cov: np.ndarray, affine_2x3: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Warps KF mean & covariance by estimated 2x3 partial-affine camera motion."""
        R = affine_2x3[:2, :2]
        t = affine_2x3[:2, 2]

        # Build 8x8 block diagonal M = diag(R, R_scale, R, R_scale)
        # Use uniform scale factor on (w, h) to avoid shear/rotation coupling
        scale = float(np.sqrt(max(1e-6, abs(np.linalg.det(R)))))
        S = np.eye(2, dtype=np.float64) * scale
        M = np.zeros((8, 8), dtype=np.float64)
        M[0:2, 0:2] = R
        M[2:4, 2:4] = S
        M[4:6, 4:6] = R
        M[6:8, 6:8] = S

        new_mean = M @ mean
        new_mean[0:2] += t
        new_mean[2] = max(2.0, new_mean[2])
        new_mean[3] = max(2.0, new_mean[3])
        new_cov = M @ cov @ M.T
        new_cov = 0.5 * (new_cov + new_cov.T)
        return new_mean, new_cov
