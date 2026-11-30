"""Sky-Safe Gated Camera Motion Compensation (Sparse Pyramidal LK + Partial Affine).

Designed explicitly for Drone-to-Drone tracking where the camera may point at
textured buildings/trees (CMC helps dramatically) OR plain sky / huge close-up
targets (CMC must automatically gate OFF and return Identity).
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from tello_tracker.config import CMCConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import CMCResult, Detection

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


IDENTITY_2X3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


class SkySafeGatedCMC:
    """Computes masked downscaled sparse LK + RANSAC 4-DOF partial-affine CMC with 4 gates."""

    def __init__(self, cfg: CMCConfig, downscale: int = 2) -> None:
        self.cfg = cfg
        self.downscale = max(1, int(downscale))
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def estimate(
        self,
        curr_gray: Optional[np.ndarray],
        detections: tuple[Detection, ...],
        orig_w: int,
        orig_h: int,
    ) -> CMCResult:
        t0 = now_ns()
        if not self.cfg.enabled:
            return CMCResult(IDENTITY_2X3.copy(), False, "disabled", elapsed_ms=0.0)
        if cv2 is None or curr_gray is None:
            return CMCResult(IDENTITY_2X3.copy(), False, "no_cv2_or_frame", elapsed_ms=0.0)

        gh, gw = curr_gray.shape[:2]
        frame_area = float(max(1, orig_w * orig_h))

        # Gate 1: Target dominates frame (>40%) -> skip CMC to prevent locking onto target motion
        det_area = sum(d.area for d in detections)
        if (det_area / frame_area) > self.cfg.max_target_area_ratio:
            self._update_state(curr_gray, detections)
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "gate_target_area_exceeded",
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) < self.cfg.min_inliers:
            self._update_state(curr_gray, detections)
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "init_or_low_prev_corners",
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            self._prev_pts,
            None,
            winSize=(15, 15),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            self._update_state(curr_gray, detections)
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "lk_failed",
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        valid = status.reshape(-1) == 1
        p0 = self._prev_pts[valid].reshape(-1, 2)
        p1 = next_pts[valid].reshape(-1, 2)

        # Gate 2: Plain sky / low-texture guard
        if len(p0) < self.cfg.min_inliers:
            self._update_state(curr_gray, detections)
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "gate_sky_or_low_texture",
                num_inliers=len(p0),
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        M_small, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=500,
            confidence=0.99,
        )
        self._update_state(curr_gray, detections)

        if M_small is None or inliers is None:
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "ransac_failed",
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        num_inliers = int(inliers.sum())
        inlier_ratio = float(num_inliers) / float(max(1, len(p0)))
        if num_inliers < self.cfg.min_inliers or inlier_ratio < self.cfg.min_inlier_ratio:
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                "gate_low_inliers",
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        # Scale translation back to original 960x720 pixel coordinates
        M = M_small.astype(np.float64, copy=True)
        M[0, 2] *= self.downscale
        M[1, 2] *= self.downscale

        # Gate 4: Physical sanity bounds (scale, rotation, translation)
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        rot_deg = float(abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
        trans_px = float(np.hypot(M[0, 2], M[1, 2]))
        max_trans_px = self.cfg.max_translation_ratio * float(orig_w)

        if not (self.cfg.min_scale <= scale <= self.cfg.max_scale):
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                f"gate_scale_oob({scale:.3f})",
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                elapsed_ms=(now_ns() - t0) / 1e6,
            )
        if rot_deg > self.cfg.max_rotation_deg or trans_px > max_trans_px:
            return CMCResult(
                IDENTITY_2X3.copy(),
                False,
                f"gate_motion_oob(rot={rot_deg:.1f},t={trans_px:.1f})",
                num_inliers=num_inliers,
                inlier_ratio=inlier_ratio,
                elapsed_ms=(now_ns() - t0) / 1e6,
            )

        return CMCResult(
            matrix=M,
            applied=True,
            reason="ok",
            num_inliers=num_inliers,
            inlier_ratio=inlier_ratio,
            elapsed_ms=(now_ns() - t0) / 1e6,
        )

    def _update_state(self, gray: np.ndarray, detections: tuple[Detection, ...]) -> None:
        gh, gw = gray.shape[:2]
        mask = np.full((gh, gw), 255, dtype=np.uint8)
        for d in detections:
            # Dilate foreground exclusion mask by 15% around each drone box
            mx = 0.15 * d.width
            my = 0.15 * d.height
            x1 = max(0, int((d.x1 - mx) / self.downscale))
            y1 = max(0, int((d.y1 - my) / self.downscale))
            x2 = min(gw, int((d.x2 + mx) / self.downscale))
            y2 = min(gh, int((d.y2 + my) / self.downscale))
            mask[y1:y2, x1:x2] = 0

        self._prev_pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.cfg.max_corners,
            qualityLevel=self.cfg.quality_level,
            minDistance=self.cfg.min_distance,
            mask=mask,
        )
        self._prev_gray = gray.copy()
