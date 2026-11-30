#!/usr/bin/env python3
"""Offline Flight Blackbox HUD & Telemetry Video Renderer (0% Live CPU Overhead).

Combines a zero-reencode Flight Blackbox `raw.mkv` (or `video.mp4`) with `frames.jsonl`
and `flight_events.jsonl` to render a browser/GitHub-playable H.264 MP4 (`1240x720`):
- Left  `960x720`: Annotated Tello video (raw detections, smoothed primary target bbox,
  25-frame trajectory trail, deadzone rectangle, error vector, top/bottom status strips,
  and safety alert banners).
- Right `280x720`: Dedicated high-contrast Engineering Telemetry & Logging Panel:
  * Flight Mode & Stage badge + session timestamp
  * Target state (`status`, `track_id`, `conf`, `ex`, `ey`, `d / d_target / d_brake` bar)
  * 4-Axis RC bars (`YAW`, `UD`, `FB`, `LR`) with both commanded `rc` & `raw_auto_rc` markers
  * Live Pi 5 + Hailo-8 per-stage timings (`rx_lb`, `prep`, `infer`, `post`, `track`, `E2E`, `drops`)
  * Hardware telemetry (`Tello BAT/TEMP/H/ToF/YAW/PITCH`, `Pi 5 TEMP`)
  * Live event & safety reason ticker

Uses `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) when available for crisp, compact,
universally playable MP4s, with automatic OpenCV `mp4v` fallback.

Examples:
    python scripts/render_flight_video.py --session logs/latest
    python scripts/render_flight_video.py --session logs/session_20261130_215343_flight_armed_s1_tello --crf 25
    python scripts/render_flight_video.py --session logs/latest --start-s 55 --end-s 150 --out demo_auto.mp4
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

import cv2
import numpy as np

VIDEO_W = 960
VIDEO_H = 720
PANEL_W = 280
CANVAS_W = VIDEO_W + PANEL_W
CANVAS_H = VIDEO_H


def _draw_logged_frame(
    canvas: np.ndarray,
    bgr: np.ndarray,
    row: Optional[dict[str, Any]],
    fid: int,
    dz_x: float,
    dz_y: float,
    trail: deque[tuple[int, int]],
    last_tid_holder: list[Optional[int]],
    recent_events: deque[str],
    last_event_holder: list[str],
) -> None:
    if bgr.shape[1] != VIDEO_W or bgr.shape[0] != VIDEO_H:
        bgr = cv2.resize(bgr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
    else:
        bgr = bgr.copy()

    cx0, cy0 = VIDEO_W // 2, VIDEO_H // 2
    dx = int(round(dz_x * cx0))
    dy = int(round(dz_y * cy0))

    # 1. Deadzone rectangle & center crosshair
    cv2.rectangle(bgr, (cx0 - dx, cy0 - dy), (cx0 + dx, cy0 + dy), (110, 145, 110), 1)
    cv2.line(bgr, (cx0 - 16, cy0), (cx0 + 16, cy0), (150, 150, 150), 1)
    cv2.line(bgr, (cx0, cy0 - 16), (cx0, cy0 + 16), (150, 150, 150), 1)

    tgt = (row or {}).get("target") or {}
    saf = (row or {}).get("safety") or {}
    fl = (row or {}).get("flight") or {}
    tel = (row or {}).get("tello_tel") or {}
    pi5 = (row or {}).get("pi5") or {}
    tim = (row or {}).get("timings_ms") or {}

    # 2. Raw Hailo-8 detections (yellow thin boxes)
    if row is not None:
        for d in (row.get("top_dets") or [])[:5]:
            x1, y1, x2, y2, sc = int(d[0]), int(d[1]), int(d[2]), int(d[3]), float(d[4])
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (70, 195, 225), 1)
            cv2.putText(
                bgr,
                f"det {sc:.2f}",
                (x1, max(48, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (70, 195, 225),
                1,
                cv2.LINE_AA,
            )

    # 3. Smoothed primary tracked target + trajectory trail + error arrow
    cur_tid = tgt.get("track_id")
    if cur_tid != last_tid_holder[0]:
        trail.clear()
        last_tid_holder[0] = cur_tid

    bs = tgt.get("bbox_smooth")
    prox = bool(fl.get("proximity_brake"))
    if bs is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bs]
        st_str = str(tgt.get("status", ""))
        if prox:
            col = (50, 60, 255)
        elif st_str == "LOCKED":
            col = (70, 240, 95)
        elif st_str == "COASTING":
            col = (0, 200, 255)
        else:
            col = (80, 110, 245)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 2)
        tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
        trail.append((tcx, tcy))
        for i in range(1, len(trail)):
            cv2.line(bgr, trail[i - 1], trail[i], col, 2)
        cv2.circle(bgr, (tcx, tcy), 4, col, -1)
        cv2.arrowedLine(bgr, (cx0, cy0), (tcx, tcy), (0, 215, 255), 1, tipLength=0.12)
        lbl = f"ID:{cur_tid} {st_str} ({tgt.get('conf', 0):.2f})"
        cv2.putText(bgr, lbl, (x1, max(54, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)

    # 4. Top & bottom translucent bars on video pane
    bgr[:40, :] = (bgr[:40, :].astype(np.uint16) * 3 // 10).astype(np.uint8)
    bgr[VIDEO_H - 38 :, :] = (bgr[VIDEO_H - 38 :, :].astype(np.uint16) * 3 // 10).astype(np.uint8)

    mode_str = str(fl.get("mode", "SIM_ONLY"))
    stage_num = fl.get("stage")
    stage_lbl = {1: "S1:YAW", 2: "S2:Y+A", 3: "S3:3-DOF"}.get(stage_num, "SIM")
    t_rel = float((row or {}).get("t_rel_s", fid / 30.0))
    saf_mode = str(saf.get("mode", "N/A"))
    saf_col = (
        (80, 245, 110)
        if saf_mode == "NOMINAL"
        else ((0, 205, 255) if saf_mode == "DEGRADED" else (65, 75, 255))
    )
    top_txt = f"t={t_rel:6.2f}s | Frame #{fid:04d} | Target:{tgt.get('status', '--')} | Safety:{saf_mode} | {stage_lbl}"
    cv2.putText(bgr, top_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, saf_col, 1, cv2.LINE_AA)

    # Alert banner on video if FAILSAFE / PROX BRAKE / GEOFENCE / ESTOP
    alert_txt = ""
    alert_bg = (30, 35, 195)
    if mode_str == "EMERGENCY":
        alert_txt = "EMERGENCY MOTOR CUT"
    elif mode_str == "FAILSAFE_HOVER":
        alert_txt = "FAILSAFE HOVER (rc 0 0 0 0) - WAITING RELOCK"
        alert_bg = (25, 100, 215)
    elif prox:
        alert_txt = f"PROXIMITY STAND-OFF BRAKE (d={fl.get('d_norm', 0):.2f} >= {fl.get('d_brake', 0):.2f})"
    elif fl.get("geofence"):
        alert_txt = f"ALTITUDE GEOFENCE CLAMPED ({fl.get('geofence')})"
        alert_bg = (25, 125, 205)
    if alert_txt:
        cv2.rectangle(bgr, (150, 48), (810, 80), alert_bg, -1)
        cv2.putText(bgr, alert_txt, (168, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom video telemetry strip
    cxy = tgt.get("center_norm_xy")
    ex_s = f"{cxy[0]:+.3f}" if cxy else "  --  "
    ey_s = f"{cxy[1]:+.3f}" if cxy else "  --  "
    d_n = fl.get("d_norm")
    d_s = f"{d_n:.3f}" if d_n is not None else " -- "
    bot_txt = f"ex={ex_s}  ey={ey_s}  d={d_s}  dets={(row or {}).get('num_dets', 0)}  trks={(row or {}).get('num_tracks', 0)}  drops={(row or {}).get('app_drops', 0)}"
    cv2.putText(bgr, bot_txt, (12, VIDEO_H - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 230, 238), 1, cv2.LINE_AA)

    canvas[:, :VIDEO_W] = bgr

    # 5. Right-hand 280x720 Engineering Logging Panel
    cv2.rectangle(canvas, (VIDEO_W, 0), (CANVAS_W - 1, CANVAS_H - 1), (22, 26, 33), -1)
    cv2.line(canvas, (VIDEO_W, 0), (VIDEO_W, CANVAS_H - 1), (75, 86, 102), 2)

    # Header: Mode & Stage
    hdr_bg = (30, 130, 55) if mode_str == "AUTO_FOLLOW" else (
        (25, 95, 185) if mode_str == "FAILSAFE_HOVER" else (
            (35, 35, 175) if mode_str == "EMERGENCY" else (60, 72, 92)
        )
    )
    cv2.rectangle(canvas, (974, 10), (1226, 66), hdr_bg, -1)
    cv2.rectangle(canvas, (974, 10), (1226, 66), (200, 212, 226), 1)
    cv2.putText(canvas, "FLIGHT BLACKBOX LOG", (986, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 242, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{mode_str} [{stage_lbl}]", (986, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

    # Section A: Distance / Stand-off gauge (`y = 78..154`)
    cv2.putText(canvas, "STAND-OFF DISTANCE (d_norm)", (976, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 200), 1, cv2.LINE_AA)
    d_tgt = float(fl.get("d_target", 0.30))
    d_brk = float(fl.get("d_brake", 0.42))
    cv2.putText(
        canvas,
        f"now:{d_s}  tgt:{d_tgt:.2f}  brk:{d_brk:.2f}",
        (976, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 238, 246),
        1,
        cv2.LINE_AA,
    )
    gx0, gx1, gy0, gy1 = 976, 1224, 120, 138
    cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (42, 48, 58), -1)
    if d_n is not None:
        fill_x = gx0 + int(min(1.0, max(0.0, float(d_n))) * (gx1 - gx0))
        d_col = (50, 60, 255) if prox else (75, 230, 110)
        cv2.rectangle(canvas, (gx0, gy0 + 2), (fill_x, gy1 - 2), d_col, -1)
    tx = gx0 + int(min(1.0, max(0.0, d_tgt)) * (gx1 - gx0))
    bx = gx0 + int(min(1.0, max(0.0, d_brk)) * (gx1 - gx0))
    cv2.line(canvas, (tx, gy0 - 3), (tx, gy1 + 3), (80, 235, 255), 2)
    cv2.line(canvas, (bx, gy0 - 3), (bx, gy1 + 3), (60, 75, 255), 2)

    # Section B: 4-Axis RC Bars (`y = 166..278`)
    cv2.putText(canvas, "RC OUTPUT (cmd bar | raw tick)", (976, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 200), 1, cv2.LINE_AA)
    rc = fl.get("rc") or [0, 0, 0, 0]
    raw_rc = fl.get("raw_auto_rc") or [0, 0, 0, 0]
    axes = [
        ("YAW", int(rc[3]), int(raw_rc[3]), 85),
        ("UD ", int(rc[2]), int(raw_rc[2]), 70),
        ("FB ", int(rc[1]), int(raw_rc[1]), 40),
        ("LR ", int(rc[0]), int(raw_rc[0]), 30),
    ]
    bx0, bx1 = 1018, 1184
    bmid = (bx0 + bx1) // 2
    half_w = (bx1 - bx0) // 2
    for idx, (name, val, rval, smax) in enumerate(axes):
        yt = 186 + idx * 24
        yb = yt + 14
        cv2.putText(canvas, name, (976, yt + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 210, 220), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx0, yt), (bx1, yb), (42, 48, 58), -1)
        cv2.line(canvas, (bmid, yt), (bmid, yb), (110, 120, 130), 1)
        if rval != 0:
            rx = bmid + int(max(-1.0, min(1.0, rval / max(1, smax))) * half_w)
            cv2.line(canvas, (rx, yt), (rx, yb), (120, 195, 255), 2)
        if val != 0:
            vx = bmid + int(max(-1.0, min(1.0, val / max(1, smax))) * half_w)
            col = (80, 235, 110) if mode_str == "AUTO_FOLLOW" else (55, 200, 245)
            cv2.rectangle(canvas, (min(bmid, vx), yt + 2), (max(bmid, vx), yb - 2), col, -1)
        cv2.putText(canvas, f"{val:+3d}", (1190, yt + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 232, 240), 1, cv2.LINE_AA)

    # Section C: Pi 5 + Hailo-8 Pipeline Latency (`y = 296..430`)
    cv2.line(canvas, (974, 290), (1226, 290), (52, 60, 72), 1)
    cv2.putText(canvas, "PI 5 + HAILO-8 TIMINGS (ms)", (976, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 200), 1, cv2.LINE_AA)
    t_lines = [
        f"rx_letterbox : {tim.get('rx_letterbox', 0.0):5.2f} ms",
        f"main_preproc : {tim.get('preprocess', 0.0):5.3f} ms",
        f"hailo_infer  : {tim.get('infer', 0.0):5.2f} ms",
        f"post + track : {tim.get('postproc', 0.0) + tim.get('track', 0.0):5.2f} ms",
        f"local_e2e    : {tim.get('local_e2e', 0.0):5.1f} ms",
    ]
    for i, tl in enumerate(t_lines):
        col = (90, 240, 130) if i == 1 else ((255, 215, 95) if i == 4 else (220, 228, 236))
        cv2.putText(canvas, tl, (980, 332 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    # Section D: Hardware Telemetry (`y = 442..575`)
    cv2.line(canvas, (974, 434), (1226, 434), (52, 60, 72), 1)
    cv2.putText(canvas, "HARDWARE TELEMETRY", (976, 454), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 200), 1, cv2.LINE_AA)
    h_lines = [
        f"Tello BAT  : {tel.get('bat', '--')}%   TEMP: {tel.get('temph', '--')}C",
        f"Tello H    : {tel.get('h_cm', '--')}cm  ToF : {tel.get('tof_cm', '--')}cm",
        f"Attitude   : Y={tel.get('yaw', '--')}  P={tel.get('pitch', '--')}  R={tel.get('roll', '--')}",
        f"Pi 5 TEMP  : {pi5.get('temp_c', '--')}C  Throt: {pi5.get('throttled', '0x0')}",
    ]
    for i, hl in enumerate(h_lines):
        cv2.putText(canvas, hl, (980, 476 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 225, 235), 1, cv2.LINE_AA)

    # Section E: Live Event & Reason Log (`y = 574..708`)
    cv2.line(canvas, (974, 570), (1226, 570), (52, 60, 72), 1)
    cv2.putText(canvas, "LIVE EVENT / SAFETY LOG", (976, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 200), 1, cv2.LINE_AA)
    ev = str(fl.get("last_event", ""))
    if ev and ev != last_event_holder[0]:
        recent_events.append(f"{t_rel:5.1f}s {ev}")
        last_event_holder[0] = ev
    reasons = fl.get("reasons") or []
    y_ev = 610
    for item in list(recent_events)[-4:]:
        cv2.putText(canvas, item[:33], (978, y_ev), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 230, 205), 1, cv2.LINE_AA)
        y_ev += 19
    if reasons:
        r_str = ",".join(str(x) for x in reasons)[:33]
        cv2.putText(canvas, f"rsn:{r_str}", (978, 704), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 200, 255), 1, cv2.LINE_AA)


def render_session_video(
    session_dir: Path,
    out_path: Optional[Path] = None,
    fps_override: float = 0.0,
    max_frames: int = 0,
    start_s: float = 0.0,
    end_s: float = 0.0,
    crf: int = 25,
    preset: str = "fast",
    use_ffmpeg: bool = True,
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

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps_override if fps_override > 0 else (src_fps if 5.0 <= src_fps <= 60.0 else 30.0)

    target_out = out_path or (session_dir / "flight_hud_annotated.mp4")
    target_out.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg") if use_ffmpeg else None
    ff_proc: Optional[subprocess.Popen] = None
    cv_writer: Optional[cv2.VideoWriter] = None

    if ffmpeg_bin is not None:
        ff_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{CANVAS_W}x{CANVAS_H}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            str(preset),
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target_out),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    else:
        cv_writer = cv2.VideoWriter(
            str(target_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (CANVAS_W, CANVAS_H)
        )

    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    trail: deque[tuple[int, int]] = deque(maxlen=25)
    last_tid_holder: list[Optional[int]] = [None]
    recent_events: deque[str] = deque(maxlen=8)
    last_event_holder: list[str] = [""]

    fid = 0
    written = 0
    last_row: Optional[dict[str, Any]] = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            fid += 1
            row = rows_by_fid.get(fid, last_row)
            if fid in rows_by_fid:
                last_row = row

            t_s = float((row or {}).get("t_rel_s", fid / fps))
            if start_s > 0.0 and t_s < start_s:
                continue
            if end_s > 0.0 and t_s > end_s:
                break
            if max_frames > 0 and written >= max_frames:
                break

            _draw_logged_frame(
                canvas,
                bgr,
                row,
                fid,
                dz_x,
                dz_y,
                trail,
                last_tid_holder,
                recent_events,
                last_event_holder,
            )
            if ff_proc is not None and ff_proc.stdin is not None:
                ff_proc.stdin.write(canvas.tobytes())
            elif cv_writer is not None:
                cv_writer.write(canvas)
            written += 1
    finally:
        cap.release()
        if ff_proc is not None:
            if ff_proc.stdin is not None:
                ff_proc.stdin.close()
            ff_proc.wait(timeout=60)
        if cv_writer is not None:
            cv_writer.release()

    size_mb = target_out.stat().st_size / 1e6 if target_out.exists() else 0.0
    print(
        f"Rendered {written} frames ({CANVAS_W}x{CANVAS_H} @ {fps:.1f}fps, "
        f"{'H.264/ffmpeg' if ff_proc is not None else 'mp4v/cv2'}, {size_mb:.2f} MB) -> {target_out}"
    )
    return target_out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Offline 1240x720 Logged Flight HUD Video Renderer (raw.mkv + frames.jsonl -> H.264 MP4)"
    )
    p.add_argument("--session", required=True, help="Path to logs/session_... directory")
    p.add_argument("--out", default="", help="Optional output MP4 path")
    p.add_argument("--fps", type=float, default=0.0, help="Override output FPS (0 = source FPS or 30)")
    p.add_argument("--start-s", type=float, default=0.0, help="Optional trim start time (t_rel_s)")
    p.add_argument("--end-s", type=float, default=0.0, help="Optional trim end time (t_rel_s)")
    p.add_argument("--max-frames", type=int, default=0, help="Limit written frames (0 = all)")
    p.add_argument("--crf", type=int, default=25, help="H.264 CRF quality (lower=sharper, default=25)")
    p.add_argument("--preset", default="fast", help="x264 speed preset (ultrafast/veryfast/fast/medium)")
    p.add_argument("--no-ffmpeg", action="store_true", help="Force OpenCV mp4v fallback")
    args = p.parse_args()

    render_session_video(
        session_dir=Path(args.session),
        out_path=Path(args.out) if args.out else None,
        fps_override=args.fps,
        max_frames=args.max_frames,
        start_s=args.start_s,
        end_s=args.end_s,
        crf=args.crf,
        preset=args.preset,
        use_ffmpeg=not args.no_ffmpeg,
    )


if __name__ == "__main__":
    main()
