#!/usr/bin/env python3
"""Automatic Hard-Negative & Failure-Frame Miner from Flight Blackbox Sessions (ISS-005).

Scans a recorded Flight Blackbox (`raw.mkv` + `frames.jsonl`) and automatically exports
high-value retraining & INT8 calibration samples into a YOLO-ready dataset folder:
- `giant_fp`: Frames with oversized low/mid-conf false positives (`area > 0.45 * frame`)
- `failsafe_loss`: Frames around `AUTO_FOLLOW -> FAILSAFE_HOVER` transitions (motion blur!)
- `low_conf_blur`: Locked frames where target confidence dipped into `[0.10, 0.26]`
- `calibration_uniform`: Evenly spaced frames across the flight for Hailo INT8 calibration

Example:
    python scripts/mine_hard_negatives.py --session logs/latest --out data/mined_215343
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


def mine_session(
    session_dir: Path,
    out_dir: Path,
    min_stride_frames: int = 8,
    max_per_category: int = 40,
    calib_samples: int = 60,
) -> dict[str, Any]:
    video_path = session_dir / "raw.mkv"
    if not video_path.exists():
        video_path = session_dir / "video.mp4"
    frames_path = session_dir / "frames.jsonl"
    if not video_path.exists() or not frames_path.exists():
        raise FileNotFoundError(f"Need raw.mkv/video.mp4 and frames.jsonl in {session_dir}")

    rows = [json.loads(l) for l in frames_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    targets: dict[int, set[str]] = {}
    last_cat_fid: dict[str, int] = {}
    cat_counts: dict[str, int] = {"giant_fp": 0, "failsafe_loss": 0, "low_conf_blur": 0, "calibration": 0}

    def _add(fid: int, cat: str) -> None:
        if cat_counts[cat] >= max_per_category and cat != "calibration":
            return
        if cat != "calibration" and (fid - last_cat_fid.get(cat, -9999)) < min_stride_frames:
            return
        targets.setdefault(fid, set()).add(cat)
        last_cat_fid[cat] = fid
        cat_counts[cat] += 1

    prev_mode = None
    for r in rows:
        fid = int(r.get("frame_id", 0))
        if fid <= 0:
            continue
        fl = r.get("flight") or {}
        mode = fl.get("mode")
        tgt = r.get("target") or {}
        dets = r.get("top_dets") or []

        # 1. Giant indoor FP box (area > 45% frame at conf < 0.40)
        for d in dets:
            ar = max(0.0, (d[2] - d[0]) * (d[3] - d[1])) / (960.0 * 720.0)
            if ar > 0.45 and float(d[4]) < 0.40:
                _add(fid, "giant_fp")
                break

        # 2. AUTO -> FAILSAFE transition (motion blur / dropout)
        if prev_mode == "AUTO_FOLLOW" and mode == "FAILSAFE_HOVER":
            _add(fid, "failsafe_loss")
        prev_mode = mode

        # 3. Low-conf blur frame while actively tracking
        if mode == "AUTO_FOLLOW" and tgt.get("status") == "LOCKED":
            c = float(tgt.get("conf", 1.0))
            if 0.10 <= c <= 0.26:
                _add(fid, "low_conf_blur")

    # 4. Uniform calibration samples across entire flight
    if rows and calib_samples > 0:
        step = max(1, len(rows) // calib_samples)
        for idx in range(0, len(rows), step):
            if cat_counts["calibration"] >= calib_samples:
                break
            _add(int(rows[idx]["frame_id"]), "calibration")

    img_out = out_dir / "images"
    lbl_out = out_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    fid = 0
    saved = 0
    manifest: list[dict[str, Any]] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            fid += 1
            cats = targets.get(fid)
            if not cats:
                continue
            tag = "_".join(sorted(cats))
            stem = f"{session_dir.name}_f{fid:05d}_{tag}"
            cv2.imwrite(str(img_out / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            # Empty YOLO label file template (ready for LabelImg/Roboflow/CVAT verification)
            (lbl_out / f"{stem}.txt").write_text("", encoding="utf-8")
            manifest.append({"frame_id": fid, "file": f"{stem}.jpg", "categories": sorted(cats)})
            saved += 1
    finally:
        cap.release()

    summary = {
        "session_dir": str(session_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "saved_frames": saved,
        "category_counts": cat_counts,
        "samples": manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mined {saved} frames -> {out_dir} | counts={cat_counts}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Mine hard-negative, blur & INT8 calibration frames from Flight Blackbox")
    p.add_argument("--session", required=True, help="Path to logs/session_... directory")
    p.add_argument("--out", required=True, help="Output directory for YOLO images/ & labels/")
    p.add_argument("--min-stride", type=int, default=8, help="Minimum frames between mined samples per category")
    p.add_argument("--max-per-cat", type=int, default=40, help="Cap per failure category")
    p.add_argument("--calib-samples", type=int, default=60, help="Uniformly sampled INT8 calibration frames")
    args = p.parse_args()

    mine_session(
        session_dir=Path(args.session),
        out_dir=Path(args.out),
        min_stride_frames=args.min_stride,
        max_per_category=args.max_per_cat,
        calib_samples=args.calib_samples,
    )


if __name__ == "__main__":
    main()
