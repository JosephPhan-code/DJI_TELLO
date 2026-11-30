#!/usr/bin/env python3
"""Phase-3 Deterministic Tracker & CMC Ablation Benchmark Runner.

Supports TWO modes:
1. Real Tello Golden Dataset Mode (recommended — recorded via `./run_record_golden.sh`):
       python scripts/benchmark_trackers.py --golden data/latest_golden
   Replays the exact recorded `video.mp4` + exact raw Hailo-8 `detections.jsonl` +
   real `rx_ns` timestamps through 6 tracker/CMC variants on the SAME hardware, then
   saves `benchmark_results.json` and `benchmark_report.md` inside the dataset folder.

2. Synthetic Mode (offline verification without recorded video):
       python scripts/benchmark_trackers.py
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from typing import Any, Optional
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.detector.base import CachedDetectionReplayDetector, SyntheticDroneDetector
from tello_tracker.pipeline import TrackingPipeline
from tello_tracker.receiver.replay_receiver import SyntheticDroneScenario
from tello_tracker.timing import LatencyStats, now_ns
from tello_tracker.tracker.metrics import iou_batch
from tello_tracker.types import FramePacket, TargetStatus, TelemetrySnapshot


VARIANTS = [
    ("ByteTrack (IoU)", "bytetrack", False, False),
    ("ByteTrack (B-IoU)", "bytetrack", False, True),
    ("OC-SORT (B-IoU, CMC=OFF)", "ocsort", False, True),
    ("OC-SORT (B-IoU, Gated CMC)", "ocsort", True, True),
    ("BoT-SORT-noReID (B-IoU, CMC=OFF)", "botsort", False, True),
    ("BoT-SORT-noReID (B-IoU, Gated CMC)", "botsort", True, True),
]


def _load_golden_frames(golden_dir: Path) -> tuple[list[np.ndarray], dict[int, TelemetrySnapshot], dict]:
    import cv2

    video_path = golden_dir / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video.mp4 in Golden Dataset: {golden_dir}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames_rgb: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    telemetry_by_seq: dict[int, TelemetrySnapshot] = {}
    tel_path = golden_dir / "telemetry.jsonl"
    if tel_path.exists():
        for line in tel_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            seq_id = int(row.pop("seq_id", row.get("frame_id", 0)))
            row.pop("orig_frame_id", None)
            telemetry_by_seq[seq_id] = TelemetrySnapshot(**row)

    meta_path = golden_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return frames_rgb, telemetry_by_seq, meta


def evaluate_golden_variant(
    base_cfg: AppConfig,
    label: str,
    algo: str,
    cmc_enabled: bool,
    use_biou: bool,
    frames_rgb: list[np.ndarray],
    det_jsonl: Path,
    telemetry_by_seq: dict[int, TelemetrySnapshot],
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.tracker.algorithm = algo
    cfg.tracker.use_buffered_iou = use_biou
    cfg.cmc.enabled = cmc_enabled
    cfg.simulation.headless = True

    detector = CachedDetectionReplayDetector(det_jsonl)
    stats = LatencyStats(expected_fps=cfg.tello.nominal_fps, warmup_frames=10)
    pipe = TrackingPipeline(cfg, detector=detector, stats=stats)

    prev_locked_id: Optional[int] = None
    was_locked = False
    id_switches = 0
    fragmentations = 0
    unique_ids: set[int] = set()
    locked_frames = 0
    coasting_frames = 0
    det_frames = 0
    cmc_applied = 0
    cur_streak = 0
    longest_streak = 0
    raw_centers: list[tuple[float, float]] = []
    smooth_centers: list[tuple[float, float]] = []

    base_ns = now_ns()
    for idx, rgb in enumerate(frames_rgb):
        seq_id = idx + 1
        rx_ns = detector.rx_ns_by_frame.get(seq_id, base_ns + int(idx * (1e9 / 30.0)))
        stats.update_arrival(rx_ns)
        h, w = rgb.shape[:2]
        pkt = FramePacket(
            frame_id=seq_id,
            rx_ns=rx_ns,
            rgb=rgb,
            width=w,
            height=h,
            telemetry=telemetry_by_seq.get(seq_id),
        )
        if detector._by_frame.get(seq_id):
            det_frames += 1

        trks, dec, _, _ = pipe.process_frame(pkt)
        st = dec.validated_state
        if trks.cmc.applied:
            cmc_applied += 1

        if st.status == TargetStatus.LOCKED and st.track_id is not None:
            locked_frames += 1
            unique_ids.add(st.track_id)
            if not was_locked and prev_locked_id is not None:
                fragmentations += 1
            if prev_locked_id is not None and st.track_id != prev_locked_id:
                id_switches += 1
                cur_streak = 1
            else:
                cur_streak += 1
            longest_streak = max(longest_streak, cur_streak)
            prev_locked_id = st.track_id
            was_locked = True
            if st.bbox_raw_xyxy and st.bbox_smooth_xyxy:
                br, bs = st.bbox_raw_xyxy, st.bbox_smooth_xyxy
                raw_centers.append((0.5 * (br[0] + br[2]), 0.5 * (br[1] + br[3])))
                smooth_centers.append((0.5 * (bs[0] + bs[2]), 0.5 * (bs[1] + bs[3])))
        else:
            was_locked = False
            if st.status in (TargetStatus.COASTING, TargetStatus.OCCLUDED):
                coasting_frames += 1

    pipe.close()
    s = stats.summary()
    n = max(1, len(frames_rgb))

    jitter_raw = 0.0
    jitter_smooth = 0.0
    if len(raw_centers) > 5:
        rc = np.asarray(raw_centers, dtype=np.float64)
        sc = np.asarray(smooth_centers, dtype=np.float64)
        jitter_raw = float(np.linalg.norm(np.diff(rc, n=2, axis=0), axis=1).mean())
        jitter_smooth = float(np.linalg.norm(np.diff(sc, n=2, axis=0), axis=1).mean())

    return {
        "variant": label,
        "algorithm": algo,
        "cmc_enabled": cmc_enabled,
        "use_buffered_iou": use_biou,
        "frames": len(frames_rgb),
        "det_frames": det_frames,
        "locked_frames": locked_frames,
        "lock_pct_of_dets": round(100.0 * locked_frames / max(1, det_frames), 2),
        "coasting_frames": coasting_frames,
        "unique_ids": len(unique_ids),
        "idsw": id_switches,
        "frag": fragmentations,
        "longest_lock_frames": longest_streak,
        "cmc_applied_pct": round(100.0 * cmc_applied / n, 1),
        "jitter_raw_px": round(jitter_raw, 2),
        "jitter_smooth_px": round(jitter_smooth, 2),
        "track_p50_ms": round(s.get("track", {}).get("p50_ms", 0.0), 3),
        "track_p95_ms": round(s.get("track", {}).get("p95_ms", 0.0), 3),
        "cmc_p50_ms": round(s.get("cmc", {}).get("p50_ms", 0.0), 3),
        "cmc_p95_ms": round(s.get("cmc", {}).get("p95_ms", 0.0), 3),
    }


def evaluate_synthetic_variant(
    base_cfg: AppConfig,
    label: str,
    algo: str,
    cmc_enabled: bool,
    use_biou: bool,
    scenario: SyntheticDroneScenario,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.tracker.algorithm = algo
    cfg.tracker.use_buffered_iou = use_biou
    cfg.cmc.enabled = cmc_enabled
    cfg.simulation.headless = True

    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box, seed=7)
    stats = LatencyStats(expected_fps=30.0, warmup_frames=5)
    pipe = TrackingPipeline(cfg, detector=detector, stats=stats)

    prev_id = None
    id_switches = 0
    locked_frames = 0
    gt_visible = 0
    ious: list[float] = []
    cmc_applied_count = 0

    base_ns = now_ns()
    for idx in range(scenario.num_frames):
        rgb, gt = scenario.render_frame(idx)
        rx_ns = base_ns + int(idx * (1e9 / 30.0))
        stats.update_arrival(rx_ns)
        pkt = FramePacket(
            frame_id=idx + 1,
            rx_ns=rx_ns,
            rgb=rgb,
            width=scenario.width,
            height=scenario.height,
        )
        trks, dec, _, _ = pipe.process_frame(pkt)
        st = dec.validated_state
        if trks.cmc.applied:
            cmc_applied_count += 1
        if gt is not None:
            gt_visible += 1
            if st.status == TargetStatus.LOCKED and st.bbox_raw_xyxy is not None:
                locked_frames += 1
                if prev_id is not None and st.track_id != prev_id:
                    id_switches += 1
                prev_id = st.track_id
                iou = float(
                    iou_batch(
                        np.array([st.bbox_raw_xyxy], dtype=np.float32),
                        np.array([[gt.x1, gt.y1, gt.x2, gt.y2]], dtype=np.float32),
                    )[0, 0]
                )
                ious.append(iou)

    pipe.close()
    s = stats.summary()
    return {
        "variant": label,
        "lock_pct": round(100.0 * locked_frames / max(1, gt_visible), 1),
        "idsw": id_switches,
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 3),
        "cmc_pct": round(100.0 * cmc_applied_count / max(1, scenario.num_frames), 1),
        "track_p95_ms": round(s.get("track", {}).get("p95_ms", 0.0), 2),
        "cmc_p95_ms": round(s.get("cmc", {}).get("p95_ms", 0.0), 2),
    }


def run_golden_benchmark(cfg: AppConfig, golden_dir: Path) -> list[dict[str, Any]]:
    frames_rgb, telemetry_by_seq, meta = _load_golden_frames(golden_dir)
    det_jsonl = golden_dir / "detections.jsonl"
    if not det_jsonl.exists():
        raise FileNotFoundError(f"Missing detections.jsonl in Golden Dataset: {golden_dir}")

    print(
        f"=== Phase-3 Real-Video Tracker Benchmark ({golden_dir.name}, "
        f"{len(frames_rgb)} frames, {platform.machine()}) ==="
    )
    header = (
        f"{'Variant':36s} | {'Lock/Det':8s} | {'IDSW':4s} | {'IDs':3s} | {'Frag':4s} | "
        f"{'MaxRun':6s} | {'CMC%':5s} | {'TrkP95':7s} | {'CMCP95':7s}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, Any]] = []
    for label, algo, cmc_on, biou in VARIANTS:
        r = evaluate_golden_variant(
            cfg, label, algo, cmc_on, biou, frames_rgb, det_jsonl, telemetry_by_seq
        )
        results.append(r)
        print(
            f"{r['variant']:36s} | {r['lock_pct_of_dets']:7.1f}% | {r['idsw']:4d} | "
            f"{r['unique_ids']:3d} | {r['frag']:4d} | {r['longest_lock_frames']:6d} | "
            f"{r['cmc_applied_pct']:4.0f}% | {r['track_p95_ms']:5.2f}ms | {r['cmc_p95_ms']:5.2f}ms"
        )

    out_json = golden_dir / "benchmark_results.json"
    payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "golden_dir": str(golden_dir.resolve()),
        "dataset_meta": meta,
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Phase-3 Tracker & CMC Benchmark Report (`{golden_dir.name}`)",
        "",
        f"- **Evaluated at:** `{payload['evaluated_at']}`",
        f"- **Hardware:** `{payload['platform']}` (`{payload['machine']}`)",
        f"- **Total Frames:** `{len(frames_rgb)}` | **HEF:** `{meta.get('hef_path', 'N/A')}`",
        "",
        "| Variant | Lock / Det (%) | IDSW | Unique IDs | Frag | Longest Lock (f) | CMC Applied (%) | Track P95 (ms) | CMC P95 (ms) | Jitter Raw -> Smooth (px) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| {r['variant']} | {r['lock_pct_of_dets']:.1f}% | {r['idsw']} | {r['unique_ids']} | "
            f"{r['frag']} | {r['longest_lock_frames']} | {r['cmc_applied_pct']:.0f}% | "
            f"{r['track_p95_ms']:.2f} | {r['cmc_p95_ms']:.2f} | "
            f"{r['jitter_raw_px']:.2f} -> {r['jitter_smooth_px']:.2f} |"
        )
    out_md = golden_dir / "benchmark_report.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_md}")
    print(f"Saved benchmark JSON   -> {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-3 Fair Tracker & CMC Benchmark")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default_yolo26s_p2.yaml"))
    parser.add_argument(
        "--golden",
        default="",
        help="Path to recorded Golden Dataset folder (containing video.mp4 + detections.jsonl)",
    )
    args = parser.parse_args()
    cfg = AppConfig.from_yaml(args.config)

    if args.golden:
        run_golden_benchmark(cfg, Path(args.golden))
        return

    scenario = SyntheticDroneScenario(num_frames=120, camera_pan_px_per_frame=4.5)
    print("=== Synthetic Agile Tiny-Drone Benchmark (Identical Detections, 120 frames) ===")
    print(
        f"{'Variant':36s} | {'Lock%':6s} | {'IDSW':4s} | {'MeanIoU':7s} | "
        f"{'CMC%':5s} | {'Track P95':9s} | {'CMC P95':7s}"
    )
    print("-" * 92)
    for label, algo, cmc_on, biou in VARIANTS:
        r = evaluate_synthetic_variant(cfg, label, algo, cmc_on, biou, scenario)
        print(
            f"{str(r['variant']):36s} | {r['lock_pct']:5.1f}% | {int(r['idsw']):4d} | "
            f"{r['mean_iou']:7.3f} | {r['cmc_pct']:4.0f}% | "
            f"{r['track_p95_ms']:7.2f}ms | {r['cmc_p95_ms']:5.2f}ms"
        )


if __name__ == "__main__":
    main()
