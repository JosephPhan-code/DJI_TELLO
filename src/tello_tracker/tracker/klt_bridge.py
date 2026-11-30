"""Hybrid KLT Sparse Optical-Flow Bridge for COASTING motion-blur frames (ISS-002).

Design constraints for Pi 5 real-time budget:
- 0.0 ms cost on normal LOCKED frames (only stores a zero-copy reference to `prev_rgb`).
- Only executes on short `COASTING` frames (when YOLO misses due to rapid motion blur).
- Operates strictly on a local expanded ROI crop around the coasting track (<0.5 ms CPU)
  with forward-backward consistency check and inlier median gating.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class KLTCoastingBridge:
    """Estimates local target displacement `(dx, dy)` during brief detector dropouts."""

    def __init__(self, min_inliers: int = 4, max_shift_ratio: float = 0.18) -> None:
        self.min_inliers = max(2, int(min_inliers))
        self.max_shift_ratio = float(max_shift_ratio)

    def estimate_shift(
        self,
        prev_rgb: Optional[np.ndarray],
        curr_rgb: Optional[np.ndarray],
        bbox_xyxy: np.ndarray,
    ) -> Optional[tuple[float, float, int]]:
        """Returns `(dx_px, dy_px, num_inliers)` if reliable KLT flow is found, else None."""
        if cv2 is None or prev_rgb is None or curr_rgb is None:
            return None
        if prev_rgb.shape != curr_rgb.shape or prev_rgb.ndim != 3:
            return None

        h_img, w_img = int(prev_rgb.shape[0]), int(prev_rgb.shape[1])
        x1, y1, x2, y2 = float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3])
        bw, bh = x2 - x1, y2 - y1
        if bw < 12.0 or bh < 12.0:
            return None

        # Local ROI expanded around bbox to catch fast motion without scanning full 960x720
        pad_x = max(28.0, 0.65 * bw)
        pad_y = max(28.0, 0.65 * bh)
        rx1 = max(0, int(round(x1 - pad_x)))
        ry1 = max(0, int(round(y1 - pad_y)))
        rx2 = min(w_img, int(round(x2 + pad_x)))
        ry2 = min(h_img, int(round(y2 + pad_y)))
        if (rx2 - rx1) < 24 or (ry2 - ry1) < 24:
            return None

        prev_crop = prev_rgb[ry1:ry2, rx1:rx2]
        curr_crop = curr_rgb[ry1:ry2, rx1:rx2]

        # Cap KLT working resolution to <=160px on longest side so close-up boxes stay <1.2 ms on Pi 5
        roi_h, roi_w = int(prev_crop.shape[0]), int(prev_crop.shape[1])
        max_dim = max(roi_w, roi_h)
        klt_scale = min(1.0, 160.0 / float(max_dim)) if max_dim > 160 else 1.0
        if klt_scale < 1.0:
            sw = max(24, int(round(roi_w * klt_scale)))
            sh = max(24, int(round(roi_h * klt_scale)))
            prev_crop = cv2.resize(prev_crop, (sw, sh), interpolation=cv2.INTER_AREA)
            curr_crop = cv2.resize(curr_crop, (sw, sh), interpolation=cv2.INTER_AREA)

        prev_gray = cv2.cvtColor(prev_crop, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(curr_crop, cv2.COLOR_RGB2GRAY)

        # Restrict seed keypoints strictly inside the target bbox inside the ROI
        mask = np.zeros_like(prev_gray)
        bx1 = max(0, int(round((x1 - rx1) * klt_scale)))
        by1 = max(0, int(round((y1 - ry1) * klt_scale)))
        bx2 = min(prev_gray.shape[1], int(round((x2 - rx1) * klt_scale)))
        by2 = min(prev_gray.shape[0], int(round((y2 - ry1) * klt_scale)))
        if bx2 <= bx1 + 4 or by2 <= by1 + 4:
            return None
        mask[by1:by2, bx1:bx2] = 255

        pts0 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=24, qualityLevel=0.02, minDistance=4, mask=mask
        )
        if pts0 is None or len(pts0) < self.min_inliers:
            return None

        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None, **lk_params)
        if pts1 is None or st1 is None:
            return None
        pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts1, None, **lk_params)
        if pts0_back is None or st2 is None:
            return None

        fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
        good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 2.5)
        n_good = int(np.sum(good))
        if n_good < self.min_inliers:
            return None

        inv_scale = 1.0 / max(1e-6, klt_scale)
        flows = (pts1[good] - pts0[good]).reshape(-1, 2) * inv_scale
        dx = float(np.median(flows[:, 0]))
        dy = float(np.median(flows[:, 1]))

        # Reject incoherent / wild outlier shifts
        mad = float(np.median(np.hypot(flows[:, 0] - dx, flows[:, 1] - dy)))
        max_shift = self.max_shift_ratio * float(np.hypot(w_img, h_img))
        if mad > max(8.0, 0.35 * max(bw, bh)) or float(np.hypot(dx, dy)) > max_shift:
            return None

        return dx, dy, n_good
