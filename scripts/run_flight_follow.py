#!/usr/bin/env python3
"""Supervised Leader-Follower Visual Servoing Runner (DJI Tello + Pi 5 + Hailo-8).

SAFETY DEFAULTS:
- Defaults to `--dry-run` (Stage 0: live video + telemetry + Mouse Control Panel,
  ZERO physical flight commands sent to Tello motors).
- Physical actuation requires BOTH:
    1) `flight.enabled: true` in config (`configs/flight_follow_indoor.yaml`)
    2) Explicit CLI flag `--arm-flight` with `--source tello`
- Human-in-the-loop Mouse Control Panel (`1240x720`):
    * Right-Click anywhere = INSTANT HOVER (`rc 0 0 0 0`)
    * Single-Click [LAND]  = controlled landing
    * Hold Manual Pad      = deadman manual override (release/leave = 0)
    * 2x-Click [E-STOP]    = immediate motor cutoff (`emergency`)

Examples:
    # Stage 0 Dry-Run on live Tello (NO motors):
    ./run_flight_follow.sh

    # Offline UI & controller rehearsal on recorded Golden Dataset:
    ./run_flight_follow.sh --source replay --video data/golden_.../video.mp4 --hef models/best.hef --stage 3

    # Stage 1 Real Supervised Flight (Hover + Yaw-Only):
    ./run_flight_follow.sh --arm-flight --stage 1
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import logging
from pathlib import Path
import signal
import sys
import time
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.control.visual_servoing import VisualServoingController
from tello_tracker.detector.base import CachedDetectionReplayDetector, SyntheticDroneDetector
from tello_tracker.detector.hailo_yolo26_p2 import HailoYOLO26P2Detector
from tello_tracker.pipeline import TrackingPipeline
from tello_tracker.receiver.flight_session import SupervisedFlightSession
from tello_tracker.receiver.gst_receiver import GStreamerTelloReceiver, PyAVTelloReceiver
from tello_tracker.receiver.latest_buffer import LatestFrameBuffer
from tello_tracker.receiver.replay_receiver import ReplayVideoReceiver, SyntheticDroneScenario
from tello_tracker.receiver.tello_sdk import TelemetryListener
from tello_tracker.session_logger import SessionLogger
from tello_tracker.sim.flight_hud import FlightControlHUD, FlightHUDCallbacks
from tello_tracker.timing import LatencyStats, now_ns
from tello_tracker.types import FramePacket, TelemetrySnapshot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DJI Tello Supervised Visual Servoing Follower (Mouse Control Panel)"
    )
    p.add_argument("--config", default=str(ROOT / "configs" / "flight_follow_indoor.yaml"))
    p.add_argument("--source", choices=["tello", "replay", "synthetic"], default="tello")
    p.add_argument("--video", default="", help="Golden Dataset video path for --source replay")
    p.add_argument("--telemetry-jsonl", default="", help="Optional recorded telemetry JSONL")
    p.add_argument("--cached-dets", default="", help="Optional cached detection JSONL")
    p.add_argument("--hef", default="", help="Override path to custom YOLO26s-P2 .hef")
    p.add_argument("--tracker", choices=["ocsort", "bytetrack", "botsort"], default="")
    p.add_argument("--cmc", choices=["on", "off"], default="")
    p.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=0,
        help="Initial stage unlock: 1=YAW_ONLY, 2=YAW+ALT, 3=3-DOF (0=use config default)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Force Stage 0 Dry-Run (default unless --arm-flight is explicitly passed)",
    )
    p.add_argument(
        "--arm-flight",
        action="store_true",
        help="EXPLICITLY ARM physical Tello flight commands (takeoff/rc/land/emergency)",
    )
    p.add_argument("--headless", action="store_true", help="Disable GUI window (for smoke tests)")
    p.add_argument("--frames", type=int, default=120, help="Frame count for --source synthetic")
    p.add_argument("--log-dir", default=str(ROOT / "logs"), help="Directory for session logs")
    p.add_argument("--log-tag", default="", help="Optional tag appended to session folder name")
    p.add_argument("--no-log", action="store_true", help="Disable session logging")
    p.add_argument(
        "--record-video",
        action="store_true",
        help="Force zero-reencode GStreamer tee raw.mkv flight blackbox recording",
    )
    p.add_argument(
        "--no-record-video",
        action="store_true",
        help="Disable zero-reencode raw.mkv flight blackbox recording",
    )
    return p.parse_args()


def _install_clean_signal_handlers() -> None:
    def _handle_term(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _handle_term)


def _build_session_logger(
    cfg: AppConfig, args: argparse.Namespace, armed: bool, stage: int
) -> Optional[SessionLogger]:
    if args.no_log:
        return None
    mode_tag = "armed" if armed else "dryrun"
    parts = ["flight", mode_tag, f"s{stage}", args.source]
    if args.log_tag:
        parts.append(args.log_tag.strip().replace(" ", "_"))
    s_logger = SessionLogger(
        base_dir=args.log_dir,
        tag="_".join(parts),
        config_snapshot=asdict(cfg),
        enable_blackbox_sidecar=True,
    )
    s_logger.set_metadata("source", args.source)
    s_logger.set_metadata("flight_armed", armed)
    s_logger.set_metadata("flight_dry_run", not armed)
    s_logger.set_metadata("initial_stage", stage)
    s_logger.set_metadata("hef_path", cfg.detector.hef_path)
    s_logger.set_metadata("tracker", cfg.tracker.algorithm)
    logging.info("Flight session logging active -> %s", s_logger.session_dir)
    return s_logger


def run_flight(cfg: AppConfig, args: argparse.Namespace) -> None:
    if args.arm_flight and args.dry_run:
        raise ValueError("Cannot pass both --arm-flight and --dry-run simultaneously.")
    if args.arm_flight and args.source != "tello":
        raise ValueError("--arm-flight is only permitted with --source tello.")
    if args.arm_flight and not cfg.flight.enabled:
        raise PermissionError(
            "Flight control is disabled in config (`flight.enabled: false`). "
            "Pass `--config configs/flight_follow_indoor.yaml` to arm flight."
        )

    armed = bool(args.arm_flight and not args.dry_run and args.source == "tello")
    dry_run = not armed
    stage = args.stage if args.stage in (1, 2, 3) else cfg.flight.default_stage

    # Keep TrackingPipeline's built-in SIM visualizer disabled; we own FlightControlHUD
    cfg.simulation.headless = True
    s_logger = _build_session_logger(cfg, args, armed=armed, stage=stage)

    controller = VisualServoingController(
        cfg.flight,
        frame_w=cfg.tello.frame_width,
        frame_h=cfg.tello.frame_height,
        dry_run=dry_run,
        initial_stage=stage,
    )

    stats = LatencyStats(expected_fps=cfg.tello.nominal_fps)
    latest_buf = LatestFrameBuffer()
    tel_listener: Optional[TelemetryListener] = None
    session: Optional[SupervisedFlightSession] = None
    receiver = None
    scenario: Optional[SyntheticDroneScenario] = None

    events_path = (s_logger.session_dir / "flight_events.jsonl") if s_logger is not None else None

    if args.source == "synthetic":
        scenario = SyntheticDroneScenario(num_frames=args.frames)
        detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    elif args.cached_dets:
        detector = CachedDetectionReplayDetector(args.cached_dets)
    else:
        detector = HailoYOLO26P2Detector(cfg.detector, input_size=cfg.preprocess.input_width)

    record_video_enabled = bool(
        args.source == "tello"
        and s_logger is not None
        and not args.no_record_video
        and (args.record_video or cfg.tello.record_raw_video)
        and cfg.tello.video_backend == "gstreamer"
    )
    raw_video_path: Optional[Path] = s_logger.raw_video_path if record_video_enabled and s_logger is not None else None

    if args.source == "tello":
        tel_listener = TelemetryListener(port=cfg.tello.state_port)
        tel_listener.start()
        session = SupervisedFlightSession(
            tello_cfg=cfg.tello,
            flight_cfg=cfg.flight,
            controller=controller,
            telemetry_buf=tel_listener.buffer,
            arm_flight=armed,
            events_jsonl_path=events_path,
        )
        r_cmd, r_str = session.start_stream()
        logging.info(
            "Tello flight session init (%s, stage=%d, rec_mkv=%s): command=%s, streamon=%s",
            "ARMED" if armed else "DRY-RUN",
            stage,
            "ON" if raw_video_path is not None else "OFF",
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
            record_video_path=raw_video_path,
        )
    else:
        # Offline dry-run session for event logging & UI rehearsal without real UDP socket
        session = SupervisedFlightSession(
            tello_cfg=cfg.tello,
            flight_cfg=cfg.flight,
            controller=controller,
            telemetry_buf=None,
            arm_flight=False,
            events_jsonl_path=events_path,
        )
        if args.source == "replay":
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

    def _cb_takeoff() -> tuple[bool, str]:
        assert session is not None
        return session.trigger_takeoff_async()

    def _cb_toggle_auto() -> tuple[bool, str]:
        ok, msg = controller.request_toggle_auto_follow()
        if session is not None:
            session.notify_rc_updated()
            session.log_event("operator_toggle_auto", accepted=ok, detail=msg)
        return ok, msg

    def _cb_hover(reason: str) -> tuple[bool, str]:
        assert session is not None
        res = session.trigger_hover(reason)
        session.notify_rc_updated()
        return res

    def _cb_land(reason: str) -> tuple[bool, str]:
        assert session is not None
        return session.trigger_land_async(reason)

    def _cb_estop(reason: str) -> tuple[bool, str]:
        assert session is not None
        return session.trigger_emergency(reason)

    def _cb_stage(st: int) -> tuple[bool, str]:
        ok, msg = controller.set_stage(st)
        if session is not None:
            session.log_event("operator_stage", stage=st, accepted=ok, detail=msg)
        return ok, msg

    def _cb_set_dist() -> tuple[bool, str]:
        ok, msg = controller.calibrate_target_distance()
        if session is not None:
            session.log_event("operator_set_dist", accepted=ok, detail=msg)
        return ok, msg

    def _cb_manual(lr: int, fb: int, ud: int, yaw: int, src: str):
        rc = controller.set_manual_nudge(lr=lr, fb=fb, ud=ud, yaw=yaw, source=src)
        if session is not None:
            session.notify_rc_updated()
            session.log_event("operator_manual", rc=list(rc.as_tuple()), source=src)
        return rc

    pipe_holder: list[Optional[TrackingPipeline]] = [None]

    def _cb_select_target(x: int, y: int) -> tuple[bool, str]:
        p_inst = pipe_holder[0]
        if p_inst is None:
            return False, "pipeline_not_ready"
        ok, msg = p_inst.estimator.select_track_at_pixel(float(x), float(y))
        if ok and session is not None:
            session.log_event("operator_select_target", x=x, y=y, detail=msg)
        return ok, msg

    callbacks = FlightHUDCallbacks(
        on_takeoff=_cb_takeoff,
        on_toggle_auto=_cb_toggle_auto,
        on_hover=_cb_hover,
        on_land=_cb_land,
        on_emergency=_cb_estop,
        on_set_stage=_cb_stage,
        on_set_dist=_cb_set_dist,
        on_manual_nudge=_cb_manual,
        on_select_target=_cb_select_target,
    )

    hud = FlightControlHUD(
        callbacks=callbacks,
        snapshot_provider=lambda: controller.latest_snapshot,
        manual_rc_speed=cfg.flight.manual_rc_speed,
        manual_yaw_speed=cfg.flight.manual_yaw_speed,
        deadzone_x=cfg.flight.deadzone_x,
        deadzone_y=cfg.flight.deadzone_y,
        headless=args.headless,
        preview_hz=cfg.simulation.preview_hz,
        window_title=(
            "DJI Tello Supervised Follow [ARMED FLIGHT] - Mouse Control"
            if armed
            else "DJI Tello Supervised Follow [STAGE 0 DRY-RUN] - Mouse Control"
        ),
        recording_active=(raw_video_path is not None),
    )

    # Pass session_logger=None to TrackingPipeline so we enrich each frames.jsonl row with `flight`
    pipe = TrackingPipeline(
        cfg,
        detector=detector,
        stats=stats,
        session_logger=None,
        check_pi_health=(args.source == "tello"),
        require_telemetry=(args.source == "tello"),
    )
    pipe_holder[0] = pipe

    if receiver is not None:
        receiver.start()

    try:
        if args.source == "synthetic":
            assert scenario is not None
            base_ns = now_ns()
            for idx in range(args.frames):
                if hud.quit_requested:
                    break
                rgb, _ = scenario.render_frame(idx)
                rx_ns = base_ns + int(idx * (1e9 / cfg.tello.nominal_fps))
                stats.update_arrival(rx_ns)
                tel = TelemetrySnapshot(
                    rx_ns=now_ns(), battery_pct=88, temph_c=52, height_cm=120, tof_cm=120
                )
                pkt = FramePacket(
                    frame_id=idx + 1,
                    rx_ns=now_ns(),
                    rgb=rgb,
                    width=scenario.width,
                    height=scenario.height,
                    decode_ms=0.0,
                    telemetry=tel,
                )
                trks, dec, sim_out, timings = pipe.process_frame(pkt)
                f_snap = controller.step(dec, telemetry=tel, all_tracks=trks.tracks)
                if s_logger is not None and pipe.last_det_batch is not None:
                    s_logger.record_frame(
                        packet=pkt,
                        det_batch=pipe.last_det_batch,
                        track_list=trks,
                        decision=dec,
                        sim_out=sim_out,
                        timings=timings,
                        pi_health=pipe.supervisor.pi_health,
                        app_drops=stats.app_drops,
                        flight=f_snap.to_log_dict(),
                    )
                if not hud.render(
                    rgb,
                    trks,
                    dec,
                    f_snap,
                    stats.effective_fps(),
                    timings.local_e2e_ms,
                    telemetry=tel,
                    pi_health=pipe.supervisor.pi_health,
                ):
                    break
                if not args.headless:
                    time.sleep(0.025)
        else:
            hud.show_waiting(
                f"Waiting for {args.source.upper()} video (UDP {cfg.tello.video_port})...",
                f"Mode: {'ARMED' if armed else 'DRY-RUN'} | Stage {stage} | Model: {cfg.detector.hef_path}",
            )
            last_warn_ns = now_ns()
            last_live_log_ns = 0
            while not hud.quit_requested:
                pkt = latest_buf.pop_latest(timeout_s=0.20)
                if pkt is None:
                    if args.source == "replay":
                        break
                    tel_latest = tel_listener.buffer.latest() if tel_listener is not None else None
                    controller.watchdog_tick(telemetry=tel_latest)
                    pi_t, _pi_thr = pipe.supervisor.pi_health
                    pi_s = f" PI5={pi_t:.1f}C" if pi_t is not None else ""
                    tel_info = (
                        f"Telemetry OK: BAT={tel_latest.battery_pct}% TELLO={tel_latest.templ_c}-{tel_latest.temph_c}C{pi_s} H={tel_latest.height_cm}cm"
                        if tel_latest is not None
                        else f"Waiting for Tello telemetry on UDP 8890...{pi_s}"
                    )
                    t_cur = now_ns()
                    if (t_cur - last_warn_ns) >= 2_000_000_000:
                        logging.warning(
                            "Waiting for Tello video on UDP %d (%s)", cfg.tello.video_port, tel_info
                        )
                        last_warn_ns = t_cur
                    if not hud.show_waiting(
                        f"Waiting for Tello video on UDP {cfg.tello.video_port}...", tel_info
                    ):
                        break
                    continue

                stats.app_drops = latest_buf.app_drops
                trks, dec, sim_out, timings = pipe.process_frame(pkt)
                f_snap = controller.step(dec, telemetry=pkt.telemetry, all_tracks=trks.tracks)
                if session is not None:
                    session.notify_rc_updated()
                if s_logger is not None and pipe.last_det_batch is not None:
                    s_logger.record_frame(
                        packet=pkt,
                        det_batch=pipe.last_det_batch,
                        track_list=trks,
                        decision=dec,
                        sim_out=sim_out,
                        timings=timings,
                        pi_health=pipe.supervisor.pi_health,
                        app_drops=stats.app_drops,
                        flight=f_snap.to_log_dict(),
                    )
                t_log_now = now_ns()
                if (t_log_now - last_live_log_ns) >= 2_000_000_000:
                    last_live_log_ns = t_log_now
                    tel = pkt.telemetry
                    pi_t, pi_thr = pipe.supervisor.pi_health
                    bat_s = f"{tel.battery_pct}%" if tel is not None else "--%"
                    tello_t_s = f"{tel.templ_c}-{tel.temph_c}C" if tel is not None else "--C"
                    h_s = f"{tel.height_cm}cm" if tel is not None else "--cm"
                    pi_s = f"{pi_t:.1f}C" if pi_t is not None else "--C"
                    if pi_thr is not None and pi_thr != 0:
                        pi_s += f"(THR={hex(pi_thr)})"
                    logging.info(
                        "[LIVE] %s(%s) | BAT=%s | TELLO=%s | PI5=%s | H=%s | FPS=%.1f | TGT=%s | RC=%s",
                        f_snap.mode.value,
                        f_snap.stage.label,
                        bat_s,
                        tello_t_s,
                        pi_s,
                        h_s,
                        stats.effective_fps(),
                        dec.validated_state.status.value,
                        list(f_snap.rc.as_tuple()),
                    )
                if not hud.render(
                    pkt.rgb,
                    trks,
                    dec,
                    f_snap,
                    stats.effective_fps(),
                    timings.local_e2e_ms,
                    telemetry=pkt.telemetry,
                    pi_health=pipe.supervisor.pi_health,
                ):
                    break
    except KeyboardInterrupt:
        logging.info("Interrupted by operator (Ctrl+C). Executing safe shutdown...")
    finally:
        # Stop flight session FIRST so armed airborne Tello always brakes & lands safely!
        if session is not None:
            session.stop()
        if receiver is not None:
            receiver.stop()
        if tel_listener is not None:
            tel_listener.stop()
        hud.close()
        if s_logger is not None:
            if session is not None:
                s_logger.set_metadata("flight_summary", session.summary_dict())
            bb_meta = {
                "recording_mode": "gstreamer_tee_zero_reencode" if raw_video_path is not None else "disabled",
                "raw_video_path": str(raw_video_path) if raw_video_path is not None else None,
                "raw_video_exists": bool(raw_video_path is not None and raw_video_path.exists()),
                "raw_video_bytes": (
                    int(raw_video_path.stat().st_size)
                    if (raw_video_path is not None and raw_video_path.exists())
                    else 0
                ),
                "detections_jsonl": str(s_logger.detections_path) if s_logger.enable_blackbox_sidecar else None,
                "telemetry_jsonl": str(s_logger.telemetry_path) if s_logger.enable_blackbox_sidecar else None,
                "video_frame_alignment": "decoded_frame_id",
            }
            s_logger.set_metadata("blackbox", bb_meta)
            s_logger.finalize(stats)
        pipe.close()

    print(stats.format_report())
    if session is not None:
        print(f"Flight summary: {session.summary_dict()}")
    if s_logger is not None:
        print(f"Logs saved to : {s_logger.session_dir}")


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
    run_flight(cfg, args)


if __name__ == "__main__":
    main()
