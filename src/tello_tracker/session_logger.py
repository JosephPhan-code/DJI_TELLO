"""Non-blocking per-session telemetry & diagnostics logger for post-test analysis.

Creates a self-contained directory for every test run:
    logs/session_YYYYMMDD_HHMMSS/
        ├── session.log     # Full console + system/SDK/Hailo/safety log + final report
        ├── frames.jsonl    # Per-frame latencies, dets, tracks, CMC, Tello telemetry, Pi5 health, sim
        └── summary.json    # Structured aggregate KPIs for immediate post-test diagnosis

Disk writes for `frames.jsonl` run on a dedicated daemon thread with buffered I/O
so Raspberry Pi SD card flushes NEVER block the real-time tracking loop.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
from typing import Any, Optional

from tello_tracker.timing import LatencyStats, now_ns
from tello_tracker.types import (
    DetectionBatch,
    FramePacket,
    SafetyDecision,
    SafetyMode,
    SimControlOutput,
    StageTimings,
    TargetStatus,
    TrackList,
)


class SessionLogger:
    """Manages session.log, async frames.jsonl, and aggregate summary.json."""

    def __init__(
        self,
        base_dir: str | Path = "logs",
        tag: str = "",
        config_snapshot: Optional[dict[str, Any]] = None,
        enable_blackbox_sidecar: bool = False,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        self.session_id = f"session_{ts}{suffix}"
        self.session_dir = self.base_dir / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.log_path = self.session_dir / "session.log"
        self.frames_path = self.session_dir / "frames.jsonl"
        self.summary_path = self.session_dir / "summary.json"
        self.enable_blackbox_sidecar = bool(enable_blackbox_sidecar)
        self.detections_path = self.session_dir / "detections.jsonl"
        self.telemetry_path = self.session_dir / "telemetry.jsonl"
        self.raw_video_path = self.session_dir / "raw.mkv"

        self._update_latest_pointer()

        # Attach file handler to root logger so all module logs go into session.log
        self._file_handler = logging.FileHandler(self.log_path, encoding="utf-8")
        self._file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logging.getLogger().addHandler(self._file_handler)

        self._started_at_iso = datetime.now().isoformat(timespec="seconds")
        self._start_ns = now_ns()
        self._config_snapshot = config_snapshot or {}
        self._extra_meta: dict[str, Any] = {}

        # Single background async writer for frames.jsonl (+ optional blackbox detections/telemetry)
        self._queue: Queue[Optional[tuple[str, Optional[str], Optional[str]]]] = Queue(maxsize=2048)
        self._dropped_log_lines = 0
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="session-jsonl-writer", daemon=True
        )
        self._writer_thread.start()

        # Online aggregate counters for summary.json
        self._processed_frames = 0
        self._frames_with_dets = 0
        self._status_counts: Counter[str] = Counter()
        self._safety_counts: Counter[str] = Counter()
        self._safety_reasons: Counter[str] = Counter()
        self._cmc_reasons: Counter[str] = Counter()
        self._cmc_applied_frames = 0
        self._primary_ids: set[int] = set()
        self._prev_primary_id: Optional[int] = None
        self._primary_id_switches = 0
        self._tello_max_temph_c: Optional[int] = None
        self._tello_min_bat_pct: Optional[int] = None
        self._pi_max_temp_c: Optional[float] = None
        self._pi_throttled_flags: set[str] = set()
        self._closed = False

    def _update_latest_pointer(self) -> None:
        """Maintains `logs/latest` symlink (Linux) and `logs/latest_session.txt` (all OS)."""
        try:
            (self.base_dir / "latest_session.txt").write_text(
                str(self.session_dir.resolve()) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
        if os.name != "nt":
            latest_link = self.base_dir / "latest"
            try:
                if latest_link.is_symlink() or latest_link.exists():
                    latest_link.unlink()
                latest_link.symlink_to(self.session_dir.name)
            except OSError:
                pass

    def set_metadata(self, key: str, value: Any) -> None:
        self._extra_meta[key] = value

    def _writer_loop(self) -> None:
        dfp = (
            open(self.detections_path, "w", encoding="utf-8", buffering=65536)
            if self.enable_blackbox_sidecar
            else None
        )
        tfp = (
            open(self.telemetry_path, "w", encoding="utf-8", buffering=65536)
            if self.enable_blackbox_sidecar
            else None
        )
        try:
            with open(self.frames_path, "w", encoding="utf-8", buffering=65536) as fp:
                lines_since_flush = 0
                while True:
                    try:
                        item = self._queue.get(timeout=0.5)
                    except Empty:
                        if lines_since_flush > 0:
                            fp.flush()
                            if dfp is not None:
                                dfp.flush()
                            if tfp is not None:
                                tfp.flush()
                            lines_since_flush = 0
                        continue
                    if item is None:
                        fp.flush()
                        if dfp is not None:
                            dfp.flush()
                        if tfp is not None:
                            tfp.flush()
                        break
                    frame_line, det_line, tel_line = item
                    fp.write(frame_line)
                    if dfp is not None and det_line is not None:
                        dfp.write(det_line)
                    if tfp is not None and tel_line is not None:
                        tfp.write(tel_line)
                    lines_since_flush += 1
                    if lines_since_flush >= 30:
                        fp.flush()
                        if dfp is not None:
                            dfp.flush()
                        if tfp is not None:
                            tfp.flush()
                        lines_since_flush = 0
        finally:
            if dfp is not None:
                dfp.close()
            if tfp is not None:
                tfp.close()

    def record_frame(
        self,
        packet: FramePacket,
        det_batch: DetectionBatch,
        track_list: TrackList,
        decision: SafetyDecision,
        sim_out: SimControlOutput,
        timings: StageTimings,
        pi_health: tuple[Optional[float], Optional[int]] = (None, None),
        app_drops: int = 0,
        flight: Optional[dict[str, Any]] = None,
    ) -> None:
        self._processed_frames += 1
        st = decision.validated_state
        if det_batch.detections:
            self._frames_with_dets += 1

        self._status_counts[st.status.value] += 1
        self._safety_counts[decision.mode.value] += 1
        for r in decision.reasons:
            # Strip numeric detail in parens so aggregate reason counts group cleanly
            base_r = r.split("(", 1)[0]
            self._safety_reasons[base_r] += 1

        if track_list.cmc.applied:
            self._cmc_applied_frames += 1
        self._cmc_reasons[track_list.cmc.reason.split("(", 1)[0]] += 1

        if st.status == TargetStatus.LOCKED and st.track_id is not None:
            self._primary_ids.add(st.track_id)
            if self._prev_primary_id is not None and st.track_id != self._prev_primary_id:
                self._primary_id_switches += 1
            self._prev_primary_id = st.track_id

        tel = packet.telemetry
        if tel is not None:
            if self._tello_max_temph_c is None or tel.temph_c > self._tello_max_temph_c:
                self._tello_max_temph_c = tel.temph_c
            if self._tello_min_bat_pct is None or tel.battery_pct < self._tello_min_bat_pct:
                self._tello_min_bat_pct = tel.battery_pct

        pi_temp, pi_throttled = pi_health
        if pi_temp is not None:
            if self._pi_max_temp_c is None or pi_temp > self._pi_max_temp_c:
                self._pi_max_temp_c = pi_temp
        if pi_throttled is not None and pi_throttled != 0:
            self._pi_throttled_flags.add(f"0x{pi_throttled:x}")

        top_dets = [
            [
                round(d.x1, 1),
                round(d.y1, 1),
                round(d.x2, 1),
                round(d.y2, 1),
                round(d.score, 3),
                int(d.class_id),
            ]
            for d in det_batch.detections[:5]
        ]

        row = {
            "frame_id": packet.frame_id,
            "t_rel_s": round((packet.rx_ns - self._start_ns) / 1e9, 4),
            "rx_ns": packet.rx_ns,
            "timings_ms": {
                "decode": round(timings.decode_ms, 3),
                "rx_letterbox": round(packet.letterbox_ms, 3),
                "preprocess": round(timings.preprocess_ms, 3),
                "infer": round(timings.infer_ms, 3),
                "postproc": round(timings.postproc_ms, 3),
                "cmc": round(timings.cmc_ms, 3),
                "track": round(timings.track_ms, 3),
                "estimate": round(timings.estimate_ms, 3),
                "safety": round(timings.safety_ms, 3),
                "sim": round(timings.sim_ms, 3),
                "local_e2e": round(timings.local_e2e_ms, 3),
            },
            "num_dets": len(det_batch.detections),
            "top_conf": round(det_batch.detections[0].score, 3) if det_batch.detections else 0.0,
            "top_dets": top_dets,
            "num_tracks": len(track_list.tracks),
            "dt_frames": round(track_list.dt_frames, 3),
            "cmc": {
                "applied": track_list.cmc.applied,
                "reason": track_list.cmc.reason,
                "inliers": track_list.cmc.num_inliers,
                "inlier_ratio": round(track_list.cmc.inlier_ratio, 3),
            },
            "target": {
                "status": st.status.value,
                "track_id": st.track_id,
                "conf": round(st.confidence, 3),
                "bbox_raw": [round(v, 1) for v in st.bbox_raw_xyxy] if st.bbox_raw_xyxy else None,
                "bbox_smooth": (
                    [round(v, 1) for v in st.bbox_smooth_xyxy] if st.bbox_smooth_xyxy else None
                ),
                "center_norm_xy": (
                    [round(v, 4) for v in st.center_norm_xy] if st.center_norm_xy else None
                ),
                "vel_px_s": [round(st.velocity_px_s[0], 1), round(st.velocity_px_s[1], 1)],
                "est_dist_m": round(st.est_distance_m, 2) if st.est_distance_m is not None else None,
                "dist_reliable": st.distance_reliable,
            },
            "safety": {
                "mode": decision.mode.value,
                "allow_sim": decision.allow_sim_control,
                "frame_age_ms": round(decision.frame_age_ms, 2),
                "reasons": list(decision.reasons),
            },
            "sim": {
                "yaw": round(sim_out.yaw_cmd_virtual, 2),
                "alt": round(sim_out.alt_cmd_virtual, 2),
                "fwd": round(sim_out.fwd_cmd_virtual, 2),
                "physical_tx": False,
            },
            "tello_tel": (
                {
                    "bat": tel.battery_pct,
                    "temph": tel.temph_c,
                    "templ": tel.templ_c,
                    "tof_cm": tel.tof_cm,
                    "h_cm": tel.height_cm,
                    "pitch": tel.pitch_deg,
                    "roll": tel.roll_deg,
                    "yaw": tel.yaw_deg,
                }
                if tel is not None
                else None
            ),
            "pi5": {"temp_c": pi_temp, "throttled": f"0x{pi_throttled:x}" if pi_throttled is not None else None},
            "app_drops": app_drops,
        }
        if flight is not None:
            row["flight"] = flight
        det_line: Optional[str] = None
        tel_line: Optional[str] = None
        if self.enable_blackbox_sidecar:
            det_row = {
                "frame_id": packet.frame_id,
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
            det_line = json.dumps(det_row, separators=(",", ":")) + "\n"
            if tel is not None:
                tel_row = {"frame_id": packet.frame_id, **asdict(tel)}
                tel_line = json.dumps(tel_row, separators=(",", ":")) + "\n"
        try:
            self._queue.put_nowait(
                (json.dumps(row, separators=(",", ":")) + "\n", det_line, tel_line)
            )
        except Full:
            self._dropped_log_lines += 1

    def finalize(self, stats: LatencyStats) -> dict[str, Any]:
        """Flushes async JSONL writer, writes summary.json, and closes session.log."""
        if self._closed:
            return {}
        self._closed = True

        # Drain background JSONL writer cleanly
        try:
            self._queue.put(None, timeout=2.0)
        except Full:
            pass
        if self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5.0)

        duration_s = max(0.0, (now_ns() - self._start_ns) / 1e9)
        n = max(1, self._processed_frames)
        summary: dict[str, Any] = {
            "session_id": self.session_id,
            "session_dir": str(self.session_dir.resolve()),
            "started_at": self._started_at_iso,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "duration_s": round(duration_s, 3),
            "metadata": self._extra_meta,
            "config": self._config_snapshot,
            "throughput": {
                "decoded_frames": stats.decoded_frames,
                "processed_frames": self._processed_frames,
                "effective_fps": round(stats.effective_fps(), 2),
                "rfc3550_jitter_ms": round(stats.jitter_ms, 2),
                "app_drops": stats.app_drops,
                "est_upstream_drop_pct": round(stats.estimated_upstream_drop_pct(), 2),
                "dropped_log_lines": self._dropped_log_lines,
            },
            "latency_ms": {
                stage: {k: round(v, 3) for k, v in vals.items()}
                for stage, vals in stats.summary().items()
            },
            "detection_and_tracking": {
                "frames_with_detections": self._frames_with_dets,
                "detection_rate_pct": round(100.0 * self._frames_with_dets / n, 2),
                "status_counts": dict(self._status_counts),
                "locked_pct": round(100.0 * self._status_counts.get(TargetStatus.LOCKED.value, 0) / n, 2),
                "unique_primary_track_ids": sorted(self._primary_ids),
                "primary_id_switches": self._primary_id_switches,
                "cmc_applied_pct": round(100.0 * self._cmc_applied_frames / n, 2),
                "cmc_reasons": dict(self._cmc_reasons),
            },
            "safety_and_hardware": {
                "mode_counts": dict(self._safety_counts),
                "halt_pct": round(100.0 * self._safety_counts.get(SafetyMode.SAFE_HALT.value, 0) / n, 2),
                "reasons": dict(self._safety_reasons),
                "tello_max_temph_c": self._tello_max_temph_c,
                "tello_min_bat_pct": self._tello_min_bat_pct,
                "pi5_max_temp_c": self._pi_max_temp_c,
                "pi5_throttled_flags": sorted(self._pi_throttled_flags),
            },
        }

        with open(self.summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2, ensure_ascii=False)

        logging.getLogger(__name__).info("\n%s", stats.format_report())
        logging.getLogger(__name__).info("Saved session logs to: %s", self.session_dir)

        logging.getLogger().removeHandler(self._file_handler)
        self._file_handler.flush()
        self._file_handler.close()
        return summary
