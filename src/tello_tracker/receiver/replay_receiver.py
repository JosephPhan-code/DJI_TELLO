"""Deterministic Golden Dataset replay source and synthetic agile-drone generator.

Both sources implement the exact same `LatestFrameBuffer` producer contract as the
live Tello GStreamer receiver, allowing zero-rewrite transition between:
- Desktop verification (Windows / Linux without hardware)
- Phase 1-3 Golden Dataset replay & tracker benchmarks on Raspberry Pi 5
- Live Tello UDP 11111 flight testing
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Optional
import numpy as np

from tello_tracker.config import PreprocessConfig
from tello_tracker.preprocess.preprocessor import LetterboxPreprocessor
from tello_tracker.receiver.latest_buffer import LatestFrameBuffer
from tello_tracker.timing import LatencyStats, now_ns
from tello_tracker.types import Detection, FramePacket, TelemetrySnapshot


class ReplayVideoReceiver:
    """Replays a recorded MP4/MKV Golden Dataset or Flight Blackbox video + optional telemetry JSONL."""

    def __init__(
        self,
        video_path: str | Path,
        latest_buf: LatestFrameBuffer,
        telemetry_jsonl: Optional[str | Path] = None,
        realtime_fps: Optional[float] = 30.0,
        stats: Optional[LatencyStats] = None,
        preprocess_cfg: Optional[PreprocessConfig] = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.latest_buf = latest_buf
        self.telemetry_jsonl = Path(telemetry_jsonl) if telemetry_jsonl else None
        self.realtime_fps = realtime_fps
        self.stats = stats
        self._letterboxer: Optional[LetterboxPreprocessor] = (
            LetterboxPreprocessor(preprocess_cfg, ring_size=4)
            if (preprocess_cfg is not None and preprocess_cfg.offload_to_receiver)
            else None
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._telemetry_by_frame: dict[int, TelemetrySnapshot] = {}

    def _load_telemetry(self) -> None:
        if self.telemetry_jsonl is None or not self.telemetry_jsonl.exists():
            return
        valid_fields = set(TelemetrySnapshot.__dataclass_fields__.keys())
        with open(self.telemetry_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("frame_id", row.get("seq_id", row.get("orig_frame_id", 0))))
                if fid <= 0:
                    continue
                filtered = {k: v for k, v in row.items() if k in valid_fields}
                if "rx_ns" not in filtered:
                    filtered["rx_ns"] = 0
                self._telemetry_by_frame[fid] = TelemetrySnapshot(**filtered)

    def start(self) -> None:
        self._load_telemetry()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="replay-rx", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import cv2

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open replay video: {self.video_path}")

        frame_period_s = (1.0 / self.realtime_fps) if self.realtime_fps else 0.0
        fid = 0
        try:
            while not self._stop_event.is_set():
                t0 = now_ns()
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rx_ns = now_ns()
                fid += 1
                if self.stats is not None:
                    self.stats.update_arrival(rx_ns)
                h, w = rgb.shape[:2]
                snap = self._telemetry_by_frame.get(fid)
                if snap is not None:
                    snap = TelemetrySnapshot(**{**snap.__dict__, "rx_ns": rx_ns})
                lb_rgb = None
                lb_meta = None
                lb_ms = 0.0
                if self._letterboxer is not None:
                    lb_rgb, lb_meta, lb_ms = self._letterboxer.letterbox_array(rgb)
                self.latest_buf.push(
                    FramePacket(
                        frame_id=fid,
                        rx_ns=rx_ns,
                        rgb=rgb,
                        width=w,
                        height=h,
                        decode_ms=(now_ns() - t0) / 1e6,
                        telemetry=snap,
                        letterbox_rgb=lb_rgb,
                        letterbox_meta=lb_meta,
                        letterbox_ms=lb_ms,
                    )
                )
                if frame_period_s > 0.0:
                    elapsed_s = (now_ns() - t0) / 1e9
                    if elapsed_s < frame_period_s:
                        time.sleep(frame_period_s - elapsed_s)
        finally:
            cap.release()
            self.latest_buf.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


class SyntheticDroneScenario:
    """Generates a deterministic agile tiny-drone trajectory for offline testing.

    Simulates:
    - Textured background with camera yaw pan (tests SkySafeGatedCMC)
    - Agile non-linear sinusoidal + sudden-turn tiny drone (26x18 to 40x28 px)
    - Brief partial & full occlusion window (tests ByteTrack/OC-SORT recovery)
    - Plain-sky segment (tests CMC sky-safety gate falling back to Identity)
    """

    def __init__(
        self,
        num_frames: int = 120,
        width: int = 960,
        height: int = 720,
        plain_sky: bool = False,
        camera_pan_px_per_frame: float = 4.0,
        yaw_burst_frames: tuple[int, int] = (30, 42),
        yaw_burst_extra_px: float = 16.0,
        occlusion_range: tuple[int, int] = (65, 72),
        seed: int = 42,
    ) -> None:
        self.num_frames = num_frames
        self.width = width
        self.height = height
        self.plain_sky = plain_sky
        self.camera_pan_px_per_frame = camera_pan_px_per_frame
        self.yaw_burst_frames = yaw_burst_frames
        self.yaw_burst_extra_px = yaw_burst_extra_px
        self.occlusion_range = occlusion_range
        rng = np.random.default_rng(seed)

        # Precompute cumulative horizontal camera pan (includes abrupt Tello yaw burst)
        self._cam_x = np.zeros(num_frames, dtype=np.float64)
        for i in range(1, num_frames):
            step = camera_pan_px_per_frame
            if yaw_burst_frames[0] <= i <= yaw_burst_frames[1]:
                step += yaw_burst_extra_px
            self._cam_x[i] = self._cam_x[i - 1] + step

        canvas_w = width + int(np.ceil(self._cam_x[-1])) + 64
        if plain_sky:
            self._bg = np.full((height, canvas_w, 3), (175, 205, 235), dtype=np.uint8)
        else:
            self._bg = np.full((height, canvas_w, 3), (70, 85, 95), dtype=np.uint8)
            for _ in range(320):
                rx = int(rng.integers(10, canvas_w - 40))
                ry = int(rng.integers(10, height - 40))
                rw = int(rng.integers(12, 36))
                rh = int(rng.integers(12, 36))
                color = rng.integers(30, 230, size=3, dtype=np.uint8)
                self._bg[ry : ry + rh, rx : rx + rw] = color

    def ground_truth_box(self, frame_idx: int) -> Optional[Detection]:
        """Returns ground-truth tiny drone bounding box projected into panning camera view."""
        t = frame_idx / 30.0
        # True world trajectory projected into the panning camera frame (both bg & drone shift by -_cam_x)
        world_cx = 560.0 + 165.0 * t + 85.0 * np.sin(2.4 * t)
        cx = world_cx - float(self._cam_x[frame_idx])
        cy = 340.0 + 90.0 * np.cos(1.8 * t) + 30.0 * np.sin(4.1 * t)
        bw = 28.0 + 10.0 * np.sin(1.2 * t)
        bh = 20.0 + 7.0 * np.sin(1.2 * t)

        if self.occlusion_range[0] <= frame_idx <= self.occlusion_range[1]:
            return None

        x1 = float(np.clip(cx - bw / 2.0, 0.0, self.width - 2.0))
        y1 = float(np.clip(cy - bh / 2.0, 0.0, self.height - 2.0))
        x2 = float(np.clip(cx + bw / 2.0, x1 + 2.0, self.width))
        y2 = float(np.clip(cy + bh / 2.0, y1 + 2.0, self.height))
        return Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=0.88, class_id=0)

    def render_frame(self, frame_idx: int) -> tuple[np.ndarray, Optional[Detection]]:
        shift_x = int(round(self._cam_x[frame_idx]))
        shift_x = max(0, min(shift_x, self._bg.shape[1] - self.width))
        frame = self._bg[:, shift_x : shift_x + self.width].copy()
        gt = self.ground_truth_box(frame_idx)
        if gt is not None:
            ix1, iy1, ix2, iy2 = int(gt.x1), int(gt.y1), int(gt.x2), int(gt.y2)
            frame[iy1:iy2, ix1:ix2] = (230, 60, 40)
        return frame, gt
