#!/usr/bin/env python3
"""Offline Flight HUD Video Renderer (0% CPU Impact During Live Flight).

Combines a zero-reencode Flight Blackbox `raw.mkv` (or `video.mp4`) with `frames.jsonl`
to render an annotated MP4 video containing:
- Smoothed target bbox, raw bbox, track ID, and deadzone crosshair
- Live flight mode, stage, safety badge, battery/temp/height telemetry
- 4-axis RC telemetry bars (`YAW`, `UD`, `FB`, `LR`) and distance bar (`d / d_target / d_brake`)

Example:
    python scripts/render_flight_video.py --session logs/latest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

import cv2
import numpy as np


def _draw_overlay(bgr: np.ndarray, row: Optional[dict[str, Any]], fid: int, dz_x: float, dz_y: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    cx0, cy0 = w // 2, h // 2
    dx = int(round(dz_x * cx0))
    dy = int(round(dz_y * cy0))

    # Deadzone rectangle & crosshair
    cv2.rectangle(bgr, (cx0 - dx, cy0 - dy), (cx0 + dx, cy0 + dy), (110, 140, 110), 1)
    cv2.line(bgr, (cx0 - 14, cy0), (cx0 + 14, cy0), (150, 150, 150), 1)
    cv2.line(bgr, (cx0, cy0 - 14), (cx0, cy0 + 14), (150, 150, 150), 1)

    # Top & bottom translucent bars
    bgr[:40, :] = (bgr[:40, :].astype(np.uint16) * 3 // 10).astype(np.uint8)
    bgr[h - 42 :, :] = (bgr[h - 42 :, :].astype(np.uint16) * 3 // 10).astype(np.uint8)

    if row is None:
        cv2.putText(bgr, f"FRAME:{fid} (no telemetry row)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        return bgr

    tgt = row.get("target") or {}
    saf = row.get("safety") or {}
    fl = row.get("flight") or {}
    tel = row.get("tello_tel") or {}
    tim = row.get("timings_ms") or {}

    # Draw raw detections faintly
    for d in (row.get("top_dets") or [])[:5]:
        x1, y1, x2, y2, sc = int(d[0]), int(d[1]), int(d[2]), int(d[3]), float(d[4])
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (200, 175, 50), 1)
        cv2.putText(bgr, f"{sc:.2f}", (x1, max(48, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 175, 50), 1, cv2.LINE_AA)

    # Draw smoothed primary target
    bs = tgt.get("bbox_smooth")
    if bs is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bs]
        prox = bool(fl.get("proximity_brake"))
        col = (40, 50, 255) if prox else (0, 235, 90)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 2)
        tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(bgr, (tcx, tcy), 4, col, -1)
        cv2.arrowedLine(bgr, (cx0, cy0), (tcx, tcy), (0, 210, 255), 1, tipLength=0.12)
        lbl = f"ID:{tgt.get('track_id')} {tgt.get('status')} c={tgt.get('conf', 0):.2f}"
        cv2.putText(bgr, lbl, (x1, max(52, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

    mode_str = fl.get("mode", "SIM")
    stage_str = f"S{fl.get('stage', '-')}" if fl else "SIM"
    t_rel = row.get("t_rel_s", 0.0)
    e2e = tim.get("local_e2e", 0.0)
    top_txt = f"t={t_rel:6.2f}s | F:{fid} | {mode_str} ({stage_str}) | {tgt.get('status')} | Saf:{saf.get('mode')} | E2E:{e2e:.1f}ms"
    top_col = (90, 245, 110) if mode_str == "AUTO_FOLLOW" else (80, 210, 255)
    cv2.putText(bgr, top_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, top_col, 1, cv2.LINE_AA)

    rc = fl.get("rc") or [0, 0, 0, 0]
    d_n = fl.get("d_norm")
    d_str = f"d={d_n:.3f}" if d_n is not None else "d=--"
    bot_txt = (
        f"BAT:{tel.get('bat', '--')}% TEMP:{tel.get('temph', '--')}C H:{tel.get('h_cm', '--')}cm "
        f"YAW:{tel.get('yaw', '--')} | {d_str} (tgt:{fl.get('d_target', '--')}) | "
        f"RC:[lr={rc[0]:+d} fb={rc[1]:+d} ud={rc[2]:+d} yaw={rc[3]:+d}]"
    )
    cv2.putText(bgr, bot_txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return bgr


def render_session_video(
    session_dir: Path,
    out_path: Optional[Path] = None,
    fps_override: float = 0.0,
    max_frames: int = 0,
) -> Path:
    video_path = session_dir / "raw.mkv"
    if not video_path.exists():
        video_path = session_dir / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"No raw.mkv or video.mp4 found in {session_dir}")

    frames_path = session_dir / "frames.jsonl"
    rows_by_fid: dict[int, dict[str, Any]] = {}
    if frames_path.exists():
        with open(frames_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                fid = int(r.get("frame_id", 0))
                if fid > 0:
                    rows_by_fid[fid] = r

    summary_path = session_dir / "summary.json"
    dz_x, dz_y = 0.065, 0.080
    if summary_path.exists():
        sm = json.loads(summary_path.read_text(encoding="utf-8"))
        fl_cfg = (sm.get("config") or {}).get("flight") or {}
        dz_x = float(fl_cfg.get("deadzone_x", dz_x))
        dz_y = float(fl_cfg.get("deadzone_y", dz_y))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps_override if fps_override > 0 else (src_fps if 5.0 <= src_fps <= 60.0 else 30.0)

    target_out = out_path or (session_dir / "flight_hud_annotated.mp4")
    writer = cv2.VideoWriter(str(target_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    fid = 0
    last_row: Optional[dict[str, Any]] = None
    try:
        while True:
            if max_frames > 0 and fid >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            fid += 1
            row = rows_by_fid.get(fid, last_row)
            if fid in rows_by_fid:
                last_row = row
            annotated = _draw_overlay(bgr, row, fid, dz_x, dz_y)
            writer.write(annotated)
    finally:
        cap.release()
        writer.release()

    print(f"Rendered {fid} frames -> {target_out}")
    return target_out


def main() -> None:
    p = argparse.ArgumentParser(description="Offline HUD video renderer from Flight Blackbox raw.mkv + frames.jsonl")
    p.add_argument("--session", required=True, help="Path to logs/session_... directory")
    p.add_argument("--out", default="", help="Optional output MP4 path")
    p.add_argument("--fps", type=float, default=0.0, help="Override output FPS (0 = source FPS or 30)")
    p.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    args = p.parse_args()

    render_session_video(
        session_dir=Path(args.session),
        out_path=Path(args.out) if args.out else None,
        fps_override=args.fps,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
