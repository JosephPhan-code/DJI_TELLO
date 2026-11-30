#!/usr/bin/env python3
"""Main CLI runner for the 7-module DJI Tello + Pi 5 + Hailo-8 Drone Tracking System.

Automatic Session Logging (ON by default):
    Every run writes a self-contained folder under `logs/session_YYYYMMDD_HHMMSS_.../`:
      - `session.log`  (full console/SDK/Hailo/safety text log + final report)
      - `frames.jsonl` (per-frame timings, detections, tracks, CMC, Tello telemetry, Pi 5 health, sim)
      - `summary.json` (structured KPI summary for immediate post-test diagnosis)
    And updates `logs/latest` (symlink on Linux) + `logs/latest_session.txt`.

Examples:
    # 1. Offline synthetic smoke test:
    python scripts/run_pipeline.py --source synthetic --tracker ocsort --frames 120 --headless

    # 2. Replay recorded Golden Dataset on Pi 5 with your custom YOLO26s-P2 .hef:
    python scripts/run_pipeline.py --source replay --video data/golden.mp4 --hef models/best.hef --headless

    # 3. Live passive Tello UDP 11111 + 8890 on Pi 5 (SIMULATION-ONLY, NO flight TX):
    ./run_tello_tracker.sh --source tello --hef models/best.hef --tracker ocsort --headless
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import signal
import sys
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.detector.base import CachedDetectionReplayDetector, SyntheticDroneDetector
from tello_tracker.detector.hailo_yolo26_p2 import HailoYOLO26P2Detector
from tello_tracker.pipeline import TrackingPipeline
from tello_tracker.receiver.golden_recorder import GoldenDatasetRecorder
from tello_tracker.receiver.gst_receiver import GStreamerTelloReceiver, PyAVTelloReceiver
from tello_tracker.receiver.latest_buffer import LatestFrameBuffer
from tello_tracker.receiver.replay_receiver import ReplayVideoReceiver, SyntheticDroneScenario
from tello_tracker.receiver.tello_sdk import SafeTelloSession, TelemetryListener
from tello_tracker.session_logger import SessionLogger
from tello_tracker.timing import JSONLMetricsLogger, LatencyStats, now_ns
from tello_tracker.types import FramePacket, TelemetrySnapshot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tello + Pi 5 + Hailo-8 Drone-to-Drone Tracker (SIM-ONLY)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default_yolo26s_p2.yaml"))
    p.add_argument("--source", choices=["synthetic", "replay", "tello"], default="synthetic")
    p.add_argument("--video", default="", help="Path to Golden Dataset video for --source replay")
    p.add_argument("--telemetry-jsonl", default="", help="Optional recorded telemetry JSONL")
    p.add_argument("--cached-dets", default="", help="Optional cached detection JSONL for replay")
    p.add_argument("--hef", default="", help="Override path to custom YOLO26s-P2 .hef")
    p.add_argument("--tracker", choices=["ocsort", "bytetrack", "botsort"], default="")
    p.add_argument("--cmc", choices=["on", "off"], default="")
    p.add_argument("--headless", action="store_true", help="Disable OpenCV preview window")
    p.add_argument("--show", action="store_true", help="Enable live OpenCV HUD preview window")
    p.add_argument("--frames", type=int, default=120, help="Frame count for --source synthetic")
    p.add_argument("--log-dir", default=str(ROOT / "logs"), help="Directory for automatic session logs")
    p.add_argument("--log-tag", default="", help="Optional tag appended to session folder name")
    p.add_argument("--no-log", action="store_true", help="Disable automatic session logging")
    p.add_argument("--log-jsonl", default="", help="Optional legacy extra JSONL path")
    p.add_argument("--save-dets", default="", help="Save raw detections JSONL for Phase-3 replay")
    p.add_argument(
        "--record-golden",
        action="store_true",
        help="Record synchronized Golden Dataset (video.mp4 + raw Hailo detections + telemetry) for Phase-3 benchmark",
    )
    p.add_argument("--golden-dir", default=str(ROOT / "data"), help="Directory for recorded Golden Datasets")
    p.add_argument("--golden-tag", default="", help="Optional tag for Golden Dataset folder name")
    return p.parse_args()


def _create_session_logger(cfg: AppConfig, args: argparse.Namespace) -> Optional[SessionLogger]:
    if args.no_log:
        return None
    tag_parts = [args.source, cfg.tracker.algorithm]
    if args.log_tag:
        tag_parts.append(args.log_tag.strip().replace(" ", "_"))
    s_logger = SessionLogger(
        base_dir=args.log_dir,
        tag="_".join(tag_parts),
        config_snapshot=asdict(cfg),
    )
    s_logger.set_metadata("source", args.source)
    s_logger.set_metadata("hef_path", cfg.detector.hef_path)
    s_logger.set_metadata("tracker", cfg.tracker.algorithm)
    s_logger.set_metadata("cmc_enabled", cfg.cmc.enabled)
    s_logger.set_metadata("headless", cfg.simulation.headless)
    logging.info("Session logging active -> %s", s_logger.session_dir)
    return s_logger


def run_synthetic(cfg: AppConfig, args: argparse.Namespace, s_logger: Optional[SessionLogger]) -> None:
    scenario = SyntheticDroneScenario(num_frames=args.frames)
    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    stats = LatencyStats(expected_fps=cfg.tello.nominal_fps, warmup_frames=10)
    m_logger = JSONLMetricsLogger(args.log_jsonl) if args.log_jsonl else None
    golden_rec = None
    if args.record_golden:
        golden_rec = GoldenDatasetRecorder(
            base_dir=args.golden_dir,
            tag=args.golden_tag or "synthetic",
            fps=cfg.tello.nominal_fps,
            hef_path=cfg.detector.hef_path,
        )
    pipe = TrackingPipeline(
        cfg,
        detector=detector,
        stats=stats,
        metrics_logger=m_logger,
        session_logger=s_logger,
        golden_recorder=golden_rec,
    )

    try:
        base_ns = now_ns()
        for idx in range(args.frames):
            rgb, _ = scenario.render_frame(idx)
            rx_ns = base_ns + int(idx * (1e9 / cfg.tello.nominal_fps))
            stats.update_arrival(rx_ns)
            tel = TelemetrySnapshot(rx_ns=rx_ns, battery_pct=85, temph_c=52, height_cm=150, tof_cm=150)
            pkt = FramePacket(
                frame_id=idx + 1,
                rx_ns=rx_ns,
                rgb=rgb,
                width=scenario.width,
                height=scenario.height,
                decode_ms=0.0,
                telemetry=tel,
            )
            trks, dec, sim_out, _ = pipe.process_frame(pkt)
            if not pipe.visualizer.render(
                rgb, trks, dec, sim_out, stats.effective_fps(), telemetry=tel
            ):
                break
    finally:
        pipe.close()

    print(stats.format_report())
    if s_logger is not None:
        print(f"Logs saved to: {s_logger.session_dir}")
    if golden_rec is not None:
        print(f"Golden Dataset saved to: {golden_rec.dataset_dir}")


def run_live_or_replay(
    cfg: AppConfig, args: argparse.Namespace, s_logger: Optional[SessionLogger]
) -> None:
    stats = LatencyStats(expected_fps=cfg.tello.nominal_fps)
    latest_buf = LatestFrameBuffer()
    m_logger = JSONLMetricsLogger(args.log_jsonl) if args.log_jsonl else None
    det_dump = open(args.save_dets, "w", encoding="utf-8") if args.save_dets else None

    if args.cached_dets:
        detector = CachedDetectionReplayDetector(args.cached_dets)
    else:
        detector = HailoYOLO26P2Detector(cfg.detector, input_size=cfg.preprocess.input_width)

    session = None
    tel_listener = None
    if args.source == "tello":
        tel_listener = TelemetryListener(port=cfg.tello.state_port)
        tel_listener.start()
        session = SafeTelloSession(cfg.tello)
        r_cmd, r_str = session.start_stream()
        logging.info("Tello passive SDK init: command=%s, streamon=%s", r_cmd, r_str)
        if r_cmd != "ok" or r_str != "ok":
            logging.warning(
                "Tello did not reply 'ok' (command=%s, streamon=%s). "
                "Verify Pi 5 Wi-Fi is connected to TELLO-XXXXXX (192.168.10.1) and Tello is powered on.",
                r_cmd,
                r_str,
            )
        if s_logger is not None:
            s_logger.set_metadata("tello_sdk_init", {"command": r_cmd, "streamon": r_str})
        rx_cls = PyAVTelloReceiver if cfg.tello.video_backend == "pyav" else GStreamerTelloReceiver
        receiver = rx_cls(
            cfg.tello,
            latest_buf,
            tel_listener.buffer,
            stats,
            preprocess_cfg=cfg.preprocess,
        )
    else:
        if s_logger is not None:
            s_logger.set_metadata("replay_video", args.video)
        receiver = ReplayVideoReceiver(
            video_path=args.video,
            latest_buf=latest_buf,
            telemetry_jsonl=args.telemetry_jsonl or None,
            realtime_fps=cfg.tello.nominal_fps,
            stats=stats,
            preprocess_cfg=cfg.preprocess,
        )

    golden_rec = None
    if args.record_golden:
        golden_rec = GoldenDatasetRecorder(
            base_dir=args.golden_dir,
            tag=args.golden_tag or args.source,
            fps=cfg.tello.nominal_fps,
            hef_path=cfg.detector.hef_path,
        )
        if s_logger is not None:
            s_logger.set_metadata("golden_dataset_dir", str(golden_rec.dataset_dir))

    pipe = TrackingPipeline(
        cfg,
        detector=detector,
        stats=stats,
        metrics_logger=m_logger,
        session_logger=s_logger,
        golden_recorder=golden_rec,
        check_pi_health=(args.source == "tello"),
        require_telemetry=(args.source == "tello"),
    )

    receiver.start()
    try:
        pipe.visualizer.show_waiting(
            f"Waiting for {args.source.upper()} video stream (UDP {cfg.tello.video_port})...",
            f"Model: {cfg.detector.hef_path} | Tracker: {cfg.tracker.algorithm.upper()}",
        )
        last_warn_ns = now_ns()
        while True:
            pkt = latest_buf.pop_latest(timeout_s=0.25)
            if pkt is None:
                if args.source == "replay":
                    break
                tel_latest = tel_listener.buffer.latest() if tel_listener is not None else None
                tel_info = (
                    f"Telemetry OK: BAT={tel_latest.battery_pct}% TEMP={tel_latest.temph_c}C H={tel_latest.height_cm}cm"
                    if tel_latest is not None
                    else "Waiting for Tello telemetry on UDP 8890..."
                )
                t_cur = now_ns()
                if (t_cur - last_warn_ns) >= 2_000_000_000:
                    logging.warning("Waiting for Tello video on UDP %d (%s)", cfg.tello.video_port, tel_info)
                    last_warn_ns = t_cur
                if not pipe.visualizer.show_waiting(
                    f"Waiting for Tello video on UDP {cfg.tello.video_port}...", tel_info
                ):
                    break
                continue
            stats.app_drops = latest_buf.app_drops
            trks, dec, sim_out, _ = pipe.process_frame(pkt)
            if det_dump is not None:
                det_dump.write(
                    json.dumps(
                        {
                            "frame_id": pkt.frame_id,
                            "detections": [
                                {
                                    "x1": t.x1,
                                    "y1": t.y1,
                                    "x2": t.x2,
                                    "y2": t.y2,
                                    "score": t.score,
                                    "class_id": t.class_id,
                                }
                                for t in trks.tracks
                                if t.time_since_update == 0
                            ],
                        }
                    )
                    + "\n"
                )
            if not pipe.visualizer.render(
                pkt.rgb,
                trks,
                dec,
                sim_out,
                stats.effective_fps(),
                telemetry=pkt.telemetry,
            ):
                break
    except KeyboardInterrupt:
        logging.info("Interrupted by user (Ctrl+C). Shutting down cleanly...")
    except Exception as exc:
        logging.exception("Unhandled error during pipeline loop: %s", exc)
        raise
    finally:
        receiver.stop()
        if session is not None:
            session.stop()
        if tel_listener is not None:
            tel_listener.stop()
        if det_dump is not None:
            det_dump.close()
        pipe.close()

    print(stats.format_report())
    if s_logger is not None:
        print(f"Logs saved to: {s_logger.session_dir}")
    if golden_rec is not None:
        print(f"Golden Dataset saved to: {golden_rec.dataset_dir}")


def _install_clean_signal_handlers() -> None:
    def _handle_term(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _handle_term)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _install_clean_signal_handlers()
    args = parse_args()
    cfg = AppConfig.from_yaml(args.config)
    if args.hef:
        cfg.detector.hef_path = args.hef
    if args.tracker:
        cfg.tracker.algorithm = args.tracker
    if args.cmc:
        cfg.cmc.enabled = args.cmc == "on"
    if args.headless:
        cfg.simulation.headless = True
    elif args.show:
        cfg.simulation.headless = False

    s_logger = _create_session_logger(cfg, args)
    if args.source == "synthetic":
        run_synthetic(cfg, args, s_logger)
    else:
        try:
            run_live_or_replay(cfg, args, s_logger)
        except Exception as exc:
            logging.exception("Fatal startup/runtime error: %s", exc)
            if s_logger is not None:
                s_logger.set_metadata("fatal_error", str(exc))
                s_logger.finalize(LatencyStats(expected_fps=cfg.tello.nominal_fps))
            raise


if __name__ == "__main__":
    main()
