"""Abstract detector interface, Phase-3 cached replay detector, and synthetic detector."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Optional
import numpy as np

from tello_tracker.timing import now_ns
from tello_tracker.types import Detection, DetectionBatch, LetterboxMeta


class BaseDetector(ABC):
    """Common interface for Hailo-8 live inference and offline deterministic replay."""

    @abstractmethod
    def detect(
        self,
        input_rgb_uint8: np.ndarray,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        """Runs detection and returns boxes mapped to original frame xyxy pixels."""

    def start_async(self, input_rgb_uint8: np.ndarray):
        """Optional non-blocking NPU submit allowing CPU CMC overlap during inference."""
        return input_rgb_uint8

    def finish_async(
        self,
        handle,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        """Waits for async inference handle and decodes detections."""
        return self.detect(handle, meta, frame_id, rx_ns)

    def close(self) -> None:
        """Optional cleanup hook for Hailo VDevice resources."""


class CachedDetectionReplayDetector(BaseDetector):
    """Replays pre-recorded Hailo-8 detections (Golden Dataset `seq_id` or Blackbox `frame_id`)."""

    def __init__(self, jsonl_path: str | Path) -> None:
        self._by_frame: dict[int, tuple[Detection, ...]] = {}
        self.rx_ns_by_frame: dict[int, int] = {}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("seq_id", row.get("frame_id", 0)))
                dets = tuple(Detection(**d) for d in row["detections"])
                self._by_frame[fid] = dets
                if "rx_ns" in row:
                    self.rx_ns_by_frame[fid] = int(row["rx_ns"])

    def has_frame(self, frame_id: int) -> bool:
        return frame_id in self._by_frame

    @property
    def frame_ids(self) -> list[int]:
        return sorted(self._by_frame.keys())

    def detect(
        self,
        input_rgb_uint8: np.ndarray,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        dets = self._by_frame.get(frame_id, ())
        return DetectionBatch(
            frame_id=frame_id,
            rx_ns=rx_ns,
            detections=dets,
            infer_ms=0.0,
            postproc_ms=0.0,
        )


class SyntheticDroneDetector(BaseDetector):
    """Simulates realistic YOLO26s-P2 INT8 drone detections for offline testing.

    Injects:
    - Sub-pixel/2px bounding-box INT8 quantization jitter
    - Periodic low-confidence blur frames (conf ~ 0.20) to verify Stage-2 recovery
    - Optional distractor false positive to verify primary target lock stability
    """

    def __init__(
        self,
        gt_provider,
        jitter_px: float = 1.8,
        blur_frames: Optional[set[int]] = None,
        seed: int = 7,
    ) -> None:
        self._gt_provider = gt_provider
        self._jitter_px = jitter_px
        self._blur_frames = blur_frames or {25, 26, 27, 80, 81}
        self._rng = np.random.default_rng(seed)

    def detect(
        self,
        input_rgb_uint8: np.ndarray,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        t0 = now_ns()
        gt: Optional[Detection] = self._gt_provider(frame_id - 1)
        dets: list[Detection] = []
        if gt is not None:
            noise = self._rng.normal(0.0, self._jitter_px, size=4)
            x1 = float(np.clip(gt.x1 + noise[0], 0.0, meta.orig_w - 2.0))
            y1 = float(np.clip(gt.y1 + noise[1], 0.0, meta.orig_h - 2.0))
            x2 = float(np.clip(gt.x2 + noise[2], x1 + 2.0, meta.orig_w))
            y2 = float(np.clip(gt.y2 + noise[3], y1 + 2.0, meta.orig_h))
            score = 0.22 if frame_id in self._blur_frames else float(
                np.clip(0.84 + self._rng.normal(0.0, 0.05), 0.55, 0.98)
            )
            dets.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=0))

        # Occasional low-score background clutter false positive away from target
        if frame_id % 17 == 0:
            dets.append(Detection(x1=40.0, y1=40.0, x2=68.0, y2=62.0, score=0.28, class_id=0))

        elapsed_ms = (now_ns() - t0) / 1e6
        return DetectionBatch(
            frame_id=frame_id,
            rx_ns=rx_ns,
            detections=tuple(dets),
            infer_ms=0.0,
            postproc_ms=elapsed_ms,
        )
