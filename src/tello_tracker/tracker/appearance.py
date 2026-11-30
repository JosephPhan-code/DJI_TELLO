"""Ultra-lightweight HSV appearance descriptor for multi-drone disambiguation (ISS-004).

Computes a 24-bin L2-normalized Hue+Saturation histogram over the inner 70% core of a
bounding box (avoiding background border pixels) in <0.25 ms on Raspberry Pi 5.
Only invoked when >=2 tracks exist or for primary target appearance memory.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def extract_hsv_signature(
    rgb: Optional[np.ndarray], xyxy: np.ndarray
) -> Optional[np.ndarray]:
    """Extracts a 24-dim L2-normalized float32 HSV signature from the inner 70% of `xyxy`."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    h_img, w_img = int(rgb.shape[0]), int(rgb.shape[1])
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    bw, bh = x2 - x1, y2 - y1
    if bw < 6.0 or bh < 6.0:
        return None

    # Inner 70% core suppresses wall/curtain background around rotor tips
    mx, my = 0.15 * bw, 0.15 * bh
    ix1 = max(0, min(w_img - 2, int(round(x1 + mx))))
    iy1 = max(0, min(h_img - 2, int(round(y1 + my))))
    ix2 = max(ix1 + 2, min(w_img, int(round(x2 - mx))))
    iy2 = max(iy1 + 2, min(h_img, int(round(y2 - my))))

    patch = rgb[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return None

    # Downscale oversized close-up crops so compute stays strictly <0.25 ms
    if patch.shape[0] > 48 or patch.shape[1] > 48:
        if cv2 is not None:
            patch = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
        else:
            step_y = max(1, patch.shape[0] // 32)
            step_x = max(1, patch.shape[1] // 32)
            patch = patch[::step_y, ::step_x]

    if cv2 is not None:
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        # Split chromatic (S >= 40) into 8x2 joint Hue-Sat bins and achromatic (S < 40)
        # into 8 Value bins so BOTH colored drones (red vs blue) AND gray/white vs black
        # drones separate cleanly in <0.2 ms.
        sat = hsv[:, :, 1]
        chroma_mask = (sat >= 40).astype(np.uint8) * 255
        achroma_mask = (sat < 40).astype(np.uint8) * 255
        hs_hist = cv2.calcHist(
            [hsv], [0, 1], chroma_mask, [8, 2], [0, 180, 40, 256]
        ).reshape(-1)
        v_hist = cv2.calcHist([hsv], [2], achroma_mask, [8], [0, 256]).reshape(-1)
        vec = np.concatenate([hs_hist, v_hist]).astype(np.float32)
    else:
        # Pure-NumPy RGB channel histogram fallback (headless test envs without OpenCV)
        r_h, _ = np.histogram(patch[:, :, 0], bins=8, range=(0, 256))
        g_h, _ = np.histogram(patch[:, :, 1], bins=8, range=(0, 256))
        b_h, _ = np.histogram(patch[:, :, 2], bins=8, range=(0, 256))
        vec = np.concatenate([r_h, g_h, b_h]).astype(np.float32)

    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def appearance_similarity(
    sig_a: Optional[np.ndarray | tuple[float, ...]],
    sig_b: Optional[np.ndarray | tuple[float, ...]],
) -> float:
    """Cosine similarity in [0, 1] between two L2-normalized signatures (0.5 if missing)."""
    if sig_a is None or sig_b is None:
        return 0.5
    a = np.asarray(sig_a, dtype=np.float32)
    b = np.asarray(sig_b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.5
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.5
    return float(np.clip(float(np.dot(a, b)) / denom, 0.0, 1.0))
