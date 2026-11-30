"""Zero-reallocation RGB UINT8 letterboxer & downscaled grayscale generator.

Key Pi 5 + Hailo-8 optimizations:
1. Normalization (/255.0) is compiled into the Hailo HEF -> keep uint8 [0..255] to avoid
   4x PCIe bloat and float32 CPU conversion overhead.
2. Pre-allocates two C-contiguous uint8 canvases (ping-pong slots 0 & 1) filled once with
   `pad_value=114`, then resizes directly into the active ROI slice via `dst=...`.
3. Uses `cv2.INTER_AREA` for anti-aliased downscaling of tiny airborne drones.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from tello_tracker.config import PreprocessConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import FramePacket, LetterboxMeta

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when opencv not installed
    cv2 = None


def compute_letterbox_meta(
    orig_w: int, orig_h: int, input_w: int, input_h: int
) -> LetterboxMeta:
    scale = min(input_w / float(orig_w), input_h / float(orig_h))
    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))
    pad_x = (input_w - resized_w) // 2
    pad_y = (input_h - resized_h) // 2
    return LetterboxMeta(
        orig_w=orig_w,
        orig_h=orig_h,
        input_w=input_w,
        input_h=input_h,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def unpad_xyxy(boxes_xyxy: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Maps (N, 4) xyxy boxes from model input space back to original frame pixels."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy.reshape(0, 4).astype(np.float32)
    out = boxes_xyxy.astype(np.float32, copy=True)
    out[:, [0, 2]] = (out[:, [0, 2]] - meta.pad_x) / meta.scale
    out[:, [1, 3]] = (out[:, [1, 3]] - meta.pad_y) / meta.scale
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(meta.orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(meta.orig_h))
    return out


class LetterboxPreprocessor:
    """Maintains ring-buffered pre-allocated UINT8 RGB tensors for Hailo async inference."""

    def __init__(self, cfg: PreprocessConfig, ring_size: int = 4) -> None:
        self.cfg = cfg
        n_slots = max(2, int(ring_size))
        self.in_bufs = [
            np.full((cfg.input_height, cfg.input_width, 3), cfg.pad_value, dtype=np.uint8)
            for _ in range(n_slots)
        ]
        self._ring_idx = 0
        self._last_shape: Optional[tuple[int, int]] = None
        self._meta: Optional[LetterboxMeta] = None

        if cv2 is not None:
            cv2.setNumThreads(2)
            interp_map = {
                "area": cv2.INTER_AREA,
                "linear": cv2.INTER_LINEAR,
                "cubic": cv2.INTER_CUBIC,
            }
            self._interp = interp_map.get(cfg.interpolation.lower(), cv2.INTER_AREA)
        else:
            self._interp = 0

    def letterbox_array(
        self, rgb: np.ndarray, slot: Optional[int] = None
    ) -> tuple[np.ndarray, LetterboxMeta, float]:
        """Writes letterboxed UINT8 RGB into a pre-allocated ring slot with zero allocation."""
        t0 = now_ns()
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        shape = (w, h)
        if self._last_shape != shape or self._meta is None:
            self._meta = compute_letterbox_meta(
                w, h, self.cfg.input_width, self.cfg.input_height
            )
            self._last_shape = shape
            for buf in self.in_bufs:
                buf.fill(self.cfg.pad_value)

        meta = self._meta
        rw = int(round(w * meta.scale))
        rh = int(round(h * meta.scale))
        if slot is None:
            idx = self._ring_idx
            self._ring_idx = (self._ring_idx + 1) % len(self.in_bufs)
        else:
            idx = int(slot) % len(self.in_bufs)
        canvas = self.in_bufs[idx]
        roi = canvas[meta.pad_y : meta.pad_y + rh, meta.pad_x : meta.pad_x + rw]

        if cv2 is not None:
            cv2.resize(rgb, (rw, rh), dst=roi, interpolation=self._interp)
        else:
            # Lightweight nearest fallback for headless NumPy-only test environments
            y_idx = (np.arange(rh) * (h / rh)).astype(np.int32)
            x_idx = (np.arange(rw) * (w / rw)).astype(np.int32)
            roi[:] = rgb[np.ix_(y_idx, x_idx)]

        elapsed_ms = (now_ns() - t0) / 1e6
        return canvas, meta, elapsed_ms

    def process(
        self, packet: FramePacket, slot: int, need_cmc_gray: bool = False
    ) -> tuple[np.ndarray, LetterboxMeta, Optional[np.ndarray], float]:
        """Reuses receiver-offloaded letterbox when present, else resizes into `in_bufs[slot]`."""
        t0 = now_ns()
        if (
            packet.letterbox_rgb is not None
            and packet.letterbox_meta is not None
            and packet.letterbox_meta.input_w == self.cfg.input_width
            and packet.letterbox_meta.input_h == self.cfg.input_height
        ):
            canvas = packet.letterbox_rgb
            meta = packet.letterbox_meta
        else:
            canvas, meta, _ = self.letterbox_array(packet.rgb, slot=slot)

        gray_cmc: Optional[np.ndarray] = None
        if need_cmc_gray:
            gray_cmc = self.make_cmc_gray(packet)

        elapsed_ms = (now_ns() - t0) / 1e6
        return canvas, meta, gray_cmc, elapsed_ms

    def make_cmc_gray(self, packet: FramePacket) -> np.ndarray:
        """Builds downscaled grayscale image for SkySafeGatedCMC (run overlapped with NPU!)."""
        ds = max(1, int(self.cfg.cmc_downscale))
        gw, gh = packet.width // ds, packet.height // ds
        if cv2 is not None:
            small_rgb = cv2.resize(packet.rgb, (gw, gh), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
        small = packet.rgb[::ds, ::ds]
        return (
            0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        ).astype(np.uint8)
