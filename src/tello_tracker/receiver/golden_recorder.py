"""Non-blocking Golden Dataset Recorder for Phase-3 deterministic tracker benchmarking.

Records frame-aligned:
    data/golden_YYYYMMDD_HHMMSS/
        ├── video.mp4          # Original 960x720 RGB frames encoded on a background thread
        ├── detections.jsonl   # Exact raw Hailo-8 detections (conf >= 0.10) + real rx_ns timestamps
        ├── telemetry.jsonl    # Synchronized Tello UDP 8890 telemetry per recorded frame
        └── meta.json          # Resolution, frame count, HEF path, drops, duration

Background thread encoding guarantees recording does NOT stall Hailo-8 inference.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
from typing import Any, Optional
import numpy as np

from tello_tracker.types import DetectionBatch, FramePacket

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger(__name__)


class GoldenDatasetRecorder:
    """Writes synchronized video + raw Hailo detections + telemetry asynchronously."""

    def __init__(
        self,
        base_dir: str | Path = "data",
        tag: str = "",
        fps: float = 30.0,
        hef_path: str = "",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        self.dataset_id = f"golden_{ts}{suffix}"
        self.dataset_dir = self.base_dir / self.dataset_id
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

        self.video_path = self.dataset_dir / "video.mp4"
        self.detections_path = self.dataset_dir / "detections.jsonl"
        self.telemetry_path = self.dataset_dir / "telemetry.jsonl"
        self.meta_path = self.dataset_dir / "meta.json"

        self.fps = float(fps)
        self.hef_path = hef_path
        self._started_at = datetime.now().isoformat(timespec="seconds")
        self._width: Optional[int] = None
        self._height: Optional[int] = None

        self._queue: Queue[Optional[tuple[int, np.ndarray, dict[str, Any], Optional[dict[str, Any]]]]] = Queue(
            maxsize=120
        )
        self._seq_id = 0
        self._written_frames = 0
        self._dropped_rec_frames = 0
        self._closed = False

        self._update_latest_pointer()
        self._thread = threading.Thread(
            target=self._writer_loop, name="golden-recorder", daemon=True
        )
        self._thread.start()
        logger.info("Golden Dataset recording active -> %s", self.dataset_dir)

    def _update_latest_pointer(self) -> None:
        try:
            (self.base_dir / "latest_golden.txt").write_text(
                str(self.dataset_dir.resolve()) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
        if os.name != "nt":
            link = self.base_dir / "latest_golden"
            try:
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(self.dataset_dir.name)
            except OSError:
                pass

    def record(self, packet: FramePacket, det_batch: DetectionBatch) -> None:
        """Enqueues one frame + raw Hailo detections + telemetry (non-blocking)."""
        if self._closed:
            return
        self._seq_id += 1
        seq = self._seq_id
        self._width = packet.width
        self._height = packet.height

        det_row = {
            "seq_id": seq,
            "orig_frame_id": packet.frame_id,
            "rx_ns": packet.rx_ns,
            "infer_ms": round(det_batch.infer_ms, 3),
            "postproc_ms": round(det_batch.postproc_ms, 3),
            "detections": [
                {
                    "x1": round(d.x1, 3),
                    "y1": round(d.y1, 3),
                    "x2": round(d.x2, 3),
                    "y2": round(d.y2, 3),
                    "score": round(d.score, 4),
                    "class_id": int(d.class_id),
                }
                for d in det_batch.detections
            ],
        }
        tel_row = None
        if packet.telemetry is not None:
            tel_row = {"seq_id": seq, "orig_frame_id": packet.frame_id, **asdict(packet.telemetry)}

        try:
            # FramePacket.rgb is an immutable copy from GStreamer/Replay; safe to enqueue reference
            self._queue.put_nowait((seq, packet.rgb, det_row, tel_row))
        except Full:
            self._dropped_rec_frames += 1

    def _writer_loop(self) -> None:
        writer = None
        with (
            open(self.detections_path, "w", encoding="utf-8", buffering=65536) as dfp,
            open(self.telemetry_path, "w", encoding="utf-8", buffering=65536) as tfp,
        ):
            try:
                while True:
                    try:
                        item = self._queue.get(timeout=0.5)
                    except Empty:
                        continue
                    if item is None:
                        break
                    _seq, rgb, det_row, tel_row = item
                    h, w = rgb.shape[:2]
                    if writer is None and cv2 is not None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (w, h))
                    if writer is not None and cv2 is not None:
                        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    dfp.write(json.dumps(det_row, separators=(",", ":")) + "\n")
                    if tel_row is not None:
                        tfp.write(json.dumps(tel_row, separators=(",", ":")) + "\n")
                    self._written_frames += 1
            finally:
                if writer is not None:
                    writer.release()

    def close(self) -> dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        try:
            self._queue.put(None, timeout=5.0)
        except Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=15.0)

        meta = {
            "dataset_id": self.dataset_id,
            "dataset_dir": str(self.dataset_dir.resolve()),
            "started_at": self._started_at,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "width": self._width,
            "height": self._height,
            "nominal_fps": self.fps,
            "hef_path": self.hef_path,
            "written_frames": self._written_frames,
            "dropped_recorder_frames": self._dropped_rec_frames,
            "video_exists": self.video_path.exists(),
        }
        with open(self.meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, ensure_ascii=False)
        logger.info(
            "Saved Golden Dataset (%d frames, %d rec drops) -> %s",
            self._written_frames,
            self._dropped_rec_frames,
            self.dataset_dir,
        )
        return meta
