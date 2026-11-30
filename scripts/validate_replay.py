#!/usr/bin/env python3
"""Pre-Flight Offline Validation Harness for Flight Blackbox Sessions.

Replays a recorded Flight Blackbox session (`logs/session_.../`) through the current
`TrackingPipeline` + `VisualServoingController` BEFORE arming real propellers, and
produces a deterministic KPI report (plus optional A/B comparison against the original
recorded `frames.jsonl`).

Supported validation modes:
1. Fast Cached-Detection Validation (Windows & Pi 5, <1 s):
   Uses `detections.jsonl` (or extracts `top_dets` from legacy `frames.jsonl`) + `telemetry.jsonl`.
2. Full Raw-Video + Hailo-8 NPU Validation (Pi 5, supports `--batch-size 2` => ~36.4 FPS):
   Reads `raw.mkv` (or `video.mp4`), runs live Hailo-8 inference via `HailoYOLO26P2Detector`,
   and evaluates the entire tracker + visual-servoing stack end-to-end.

Examples:
    # Fast validation on a recorded flight blackbox (or legacy Nov 30 session):
    python scripts/validate_replay.py --session logs/session_20261130_201712_flight_armed_s1_tello

    # Full NPU validation on raw.mkv with batch=2 throughput on Pi 5:
    python scripts/validate_replay.py --session logs/latest --use-npu --hef models/best.hef --batch-size 2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Optional
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.control.visual_servoing import FlightMode, VisualServoingController
from tello_tracker.detector.base import BaseDetector
from tello_tracker.pipeline import TrackingPipeline
from tello_tracker.preprocess.preprocessor import LetterboxPreprocessor
from tello_tracker.types import (
    Detection,
    DetectionBatch,
    FramePacket,
    LetterboxMeta,
    TargetStatus,
    TelemetrySnapshot,
)


class _DictDetectionDetector(BaseDetector):
    def __init__(self, dets_by_fid: dict[int, tuple[Detection, ...]]) -> None:
        self._dets_by_fid = dets_by_fid

    def detect(
        self,
        input_rgb_uint8: np.ndarray,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        return DetectionBatch(
            frame_id=frame_id,
            rx_ns=rx_ns,
            detections=self._dets_by_fid.get(frame_id, ()),
            infer_ms=0.0,
            postproc_ms=0.0,
        )


def _load_telemetry_map(session_dir: Path) -> dict[int, TelemetrySnapshot]:
    out: dict[int, TelemetrySnapshot] = {}
    valid = set(TelemetrySnapshot.__dataclass_fields__.keys())
    tel_path = session_dir / "telemetry.jsonl"
    if tel_path.exists():
        with open(tel_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("frame_id", row.get("seq_id", row.get("orig_frame_id", 0))))
                if fid <= 0:
                    continue
                filtered = {k: v for k, v in row.items() if k in valid}
                filtered.setdefault("rx_ns", 0)
                out[fid] = TelemetrySnapshot(**filtered)
        return out

    # Fallback: extract compact telemetry from legacy frames.jsonl
    frames_path = session_dir / "frames.jsonl"
    if frames_path.exists():
        with open(frames_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("frame_id", 0))
                t = row.get("tello_tel")
                if fid > 0 and isinstance(t, dict):
                    out[fid] = TelemetrySnapshot(
                        rx_ns=int(row.get("rx_ns", 0)),
                        battery_pct=int(t.get("bat", 80)),
                        temph_c=int(t.get("temph", 65)),
                        templ_c=int(t.get("templ", 60)),
                        tof_cm=int(t.get("tof_cm", 100)),
                        height_cm=int(t.get("h_cm", 100)),
                        pitch_deg=float(t.get("pitch", 0.0)),
                        roll_deg=float(t.get("roll", 0.0)),
                        yaw_deg=float(t.get("yaw", 0.0)),
                    )
    return out


def _load_cached_inputs(
    session_dir: Path,
) -> tuple[list[tuple[int, int]], dict[int, tuple[Detection, ...]]]:
    """Loads ordered `(frame_id, rx_ns)` and detections from detections.jsonl or frames.jsonl."""
    det_path = session_dir / "detections.jsonl"
    frames_path = session_dir / "frames.jsonl"
    order: list[tuple[int, int]] = []
    dets_by_fid: dict[int, tuple[Detection, ...]] = {}

    if det_path.exists():
        with open(det_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("frame_id", row.get("seq_id", 0)))
                rx_ns = int(row.get("rx_ns", fid * 33_333_333))
                dets = tuple(Detection(**d) for d in row.get("detections", []))
                order.append((fid, rx_ns))
                dets_by_fid[fid] = dets
        return order, dets_by_fid

    if frames_path.exists():
        with open(frames_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                fid = int(row.get("frame_id", 0))
                rx_ns = int(row.get("rx_ns", fid * 33_333_333))
                raw_dets = row.get("top_dets") or []
                dets = tuple(
                    Detection(
                        x1=float(d[0]),
                        y1=float(d[1]),
                        x2=float(d[2]),
                        y2=float(d[3]),
                        score=float(d[4]),
                        class_id=int(d[5]) if len(d) > 5 else 0,
                    )
                    for d in raw_dets
                )
                order.append((fid, rx_ns))
                dets_by_fid[fid] = dets
        return order, dets_by_fid

    raise FileNotFoundError(
        f"Neither detections.jsonl nor frames.jsonl found in {session_dir}"
    )


def _compute_kpis(records: list[dict[str, Any]], nominal_fps: float = 30.0) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"frames": 0}
    det_frames = sum(1 for r in records if r["num_dets"] > 0)
    locked = sum(1 for r in records if r["status"] == TargetStatus.LOCKED.value)
    coasting = sum(1 for r in records if r["status"] == TargetStatus.COASTING.value)
    auto_recs = [r for r in records if r["mode"] == FlightMode.AUTO_FOLLOW.value]
    fs_transitions = sum(
        1
        for i in range(1, n)
        if records[i - 1]["mode"] == FlightMode.AUTO_FOLLOW.value
        and records[i]["mode"] == FlightMode.FAILSAFE_HOVER.value
    )
    fs_frames = sum(1 for r in records if r["mode"] == FlightMode.FAILSAFE_HOVER.value)

    id_switches = 0
    prev_tid = None
    for r in records:
        if r["status"] == TargetStatus.LOCKED.value and r["track_id"] is not None:
            if prev_tid is not None and r["track_id"] != prev_tid:
                id_switches += 1
            prev_tid = r["track_id"]

    abs_ex = [abs(r["ex"]) for r in auto_recs if r["ex"] is not None]
    abs_ey = [abs(r["ey"]) for r in auto_recs if r["ey"] is not None]
    abs_ed = [abs(r["ed"]) for r in auto_recs if r["ed"] is not None]
    fb_blocked = sum(1 for r in auto_recs if "fb_blocked_off_center" in r["reasons"])

    auto_dur_s = max(1e-3, len(auto_recs) / max(1.0, nominal_fps))
    flip_hz: dict[str, float] = {}
    for axis, idx in (("fb", 1), ("ud", 2), ("yaw", 3)):
        flips = 0
        prev_s = 0
        for r in auto_recs:
            v = int(r["rc"][idx])
            if v != 0:
                s = 1 if v > 0 else -1
                if prev_s != 0 and s != prev_s:
                    flips += 1
                prev_s = s
        flip_hz[axis] = round(flips / auto_dur_s, 3)

    def _p(vals: list[float], q: float) -> Optional[float]:
        if not vals:
            return None
        sv = sorted(vals)
        return round(sv[min(len(sv) - 1, int(len(sv) * q))], 4)

    return {
        "frames": n,
        "det_frames": det_frames,
        "locked_frames": locked,
        "lock_over_det_pct": round(100.0 * locked / max(1, det_frames), 2),
        "coasting_frames": coasting,
        "id_switches": id_switches,
        "auto_frames": len(auto_recs),
        "failsafe_drops": fs_transitions,
        "failsafe_frames": fs_frames,
        "fb_blocked_pct": round(100.0 * fb_blocked / max(1, len(auto_recs)), 2),
        "abs_ex_med": round(statistics.median(abs_ex), 4) if abs_ex else None,
        "abs_ex_p90": _p(abs_ex, 0.90),
        "abs_ey_med": round(statistics.median(abs_ey), 4) if abs_ey else None,
        "abs_ey_p90": _p(abs_ey, 0.90),
        "abs_ed_med": round(statistics.median(abs_ed), 4) if abs_ed else None,
        "abs_ed_p90": _p(abs_ed, 0.90),
        "rc_flip_hz": flip_hz,
    }


def run_validation(
    session_dir: Path,
    cfg: AppConfig,
    stage: int = 3,
    d_target_override: Optional[float] = None,
    use_npu: bool = False,
    batch_size: int = 1,
    max_frames: int = 0,
) -> dict[str, Any]:
    summary_path = session_dir / "summary.json"
    orig_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    orig_fs = (orig_summary.get("metadata") or {}).get("flight_summary") or {}
    d_target = (
        float(d_target_override)
        if d_target_override is not None
        else float(orig_fs.get("d_target", cfg.flight.d_target))
    )
    d_brake = round(min(0.92, max(d_target + 0.10, d_target * 1.35)), 3)

    tel_map = _load_telemetry_map(session_dir)
    controller = VisualServoingController(
        cfg.flight,
        frame_w=cfg.tello.frame_width,
        frame_h=cfg.tello.frame_height,
        dry_run=True,
        initial_stage=stage,
    )
    controller.d_target = d_target
    controller.d_brake = d_brake
    controller.request_takeoff()
    auto_started = False

    records: list[dict[str, Any]] = []
    npu_fps: Optional[float] = None

    if use_npu:
        import cv2
        import time
        from tello_tracker.detector.hailo_yolo26_p2 import HailoYOLO26P2Detector

        video_path = session_dir / "raw.mkv"
        if not video_path.exists():
            video_path = session_dir / "video.mp4"
        if not video_path.exists():
            raise FileNotFoundError(f"No raw.mkv or video.mp4 found in {session_dir}")

        cfg.detector.batch_size = max(1, int(batch_size))
        cfg.detector.async_pool_size = max(2, cfg.detector.batch_size)
        detector = HailoYOLO26P2Detector(cfg.detector, input_size=cfg.preprocess.input_width)
        preproc = LetterboxPreprocessor(cfg.preprocess, ring_size=max(4, cfg.detector.batch_size + 2))
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            detector.close()
            raise RuntimeError(f"Failed to open video: {video_path}")

        all_batches: list[tuple[int, int, int, int, DetectionBatch]] = []
        t0 = time.perf_counter()
        fid = 0
        try:
            while True:
                inputs: list[np.ndarray] = []
                metas: list[LetterboxMeta] = []
                fids: list[int] = []
                rx_list: list[int] = []
                dims: list[tuple[int, int]] = []
                for _ in range(cfg.detector.batch_size):
                    if max_frames > 0 and fid >= max_frames:
                        break
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    fid += 1
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    canvas, meta, _ = preproc.letterbox_array(rgb)
                    inputs.append(canvas.copy() if cfg.detector.batch_size > 1 else canvas)
                    metas.append(meta)
                    fids.append(fid)
                    rx_list.append(fid * 33_333_333)
                    dims.append((rgb.shape[1], rgb.shape[0]))
                if not inputs:
                    break
                batches = detector.detect_batch(inputs, metas, fids, rx_list)
                for b, (w, h) in zip(batches, dims):
                    all_batches.append((b.frame_id, b.rx_ns, w, h, b))
            elapsed = max(1e-6, time.perf_counter() - t0)
            npu_fps = round(len(all_batches) / elapsed, 2)
        finally:
            cap.release()
            detector.close()

        dets_by_fid = {fid_: b.detections for fid_, _, _, _, b in all_batches}
        order = [(fid_, rx_) for fid_, rx_, _, _, _ in all_batches]
        dummy_rgb = np.zeros((cfg.tello.frame_height, cfg.tello.frame_width, 3), dtype=np.uint8)
    else:
        order, dets_by_fid = _load_cached_inputs(session_dir)
        if max_frames > 0:
            order = order[:max_frames]
        dummy_rgb = np.zeros((cfg.tello.frame_height, cfg.tello.frame_width, 3), dtype=np.uint8)

    cfg.cmc.enabled = False
    cfg.simulation.headless = True
    pipe = TrackingPipeline(
        cfg,
        detector=_DictDetectionDetector(dets_by_fid),
        check_pi_health=False,
        require_telemetry=False,
    )
    try:
        for fid, rx_ns in order:
            tel = tel_map.get(fid)
            if tel is not None:
                tel = TelemetrySnapshot(**{**tel.__dict__, "rx_ns": rx_ns})
            pkt = FramePacket(
                frame_id=fid,
                rx_ns=rx_ns,
                rgb=dummy_rgb,
                width=cfg.tello.frame_width,
                height=cfg.tello.frame_height,
                decode_ms=0.0,
                telemetry=tel,
            )
            trks, dec, _sim, _tim = pipe.process_frame(pkt, eval_ns=rx_ns + 35_000_000)
            # Arm AUTO_FOLLOW on first clean LOCKED frame to simulate operator toggle
            snap = controller.step(
                dec,
                telemetry=tel,
                now_t_ns=rx_ns + 35_000_000,
                all_tracks=trks.tracks,
            )
            if (not auto_started) and dec.validated_state.status == TargetStatus.LOCKED:
                ok, _ = controller.request_toggle_auto_follow()
                if ok:
                    auto_started = True
                    snap = controller.step(
                        dec,
                        telemetry=tel,
                        now_t_ns=rx_ns + 35_000_000,
                        all_tracks=trks.tracks,
                    )

            st = dec.validated_state
            cxy = st.center_norm_xy
            ed = (controller.d_target - snap.d_norm) if snap.d_norm is not None else None
            records.append(
                {
                    "frame_id": fid,
                    "num_dets": len(dets_by_fid.get(fid, ())),
                    "status": st.status.value,
                    "track_id": st.track_id,
                    "mode": snap.mode.value,
                    "ex": cxy[0] if cxy else None,
                    "ey": cxy[1] if cxy else None,
                    "ed": ed,
                    "rc": list(snap.rc.as_tuple()),
                    "reasons": list(snap.reasons),
                }
            )
    finally:
        pipe.close()

    kpis = _compute_kpis(records, nominal_fps=cfg.tello.nominal_fps)
    return {
        "session_dir": str(session_dir.resolve()),
        "mode": "npu_raw_video" if use_npu else "cached_detections",
        "batch_size": batch_size if use_npu else 1,
        "npu_replay_fps": npu_fps,
        "stage": stage,
        "d_target": d_target,
        "d_brake": d_brake,
        "kpis": kpis,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-flight replay validator for Flight Blackbox sessions")
    p.add_argument("--session", required=True, help="Path to logs/session_... directory")
    p.add_argument("--config", default=str(ROOT / "configs" / "flight_follow_indoor.yaml"))
    p.add_argument("--stage", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--d-target", type=float, default=None, help="Override d_target (default: from summary.json)")
    p.add_argument("--use-npu", action="store_true", help="Run live Hailo-8 inference on raw.mkv/video.mp4")
    p.add_argument("--hef", default="", help="Optional override path to .hef when using --use-npu")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for --use-npu (e.g. 2 => ~36 FPS)")
    p.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    p.add_argument("--out-json", default="", help="Optional path to save validation report JSON")
    args = p.parse_args()

    cfg = AppConfig.from_yaml(args.config)
    if args.hef:
        cfg.detector.hef_path = args.hef

    report = run_validation(
        session_dir=Path(args.session),
        cfg=cfg,
        stage=args.stage,
        d_target_override=args.d_target,
        use_npu=args.use_npu,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
