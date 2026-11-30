#!/usr/bin/env python3
"""Phase 5: Closed-Loop Feedback Control Latency & Stability Simulation (AIR-GAPPED).

STRICT SAFETY INVARIANT:
This script has ZERO network, socket, or Tello SDK imports. It studies closed-loop
visual-servoing stability purely in software simulation using real tracked drone
coordinates and measured timestamps from a recorded Golden Dataset (or synthetic data).

Research questions answered empirically:
1. How does total E2E latency (50 / 120 / 175 / 250 / 400 ms) degrade yaw tracking
   error, overshoot, control chattering, and oscillation stability?
2. How much does the 1-Euro Filter reduce derivative chattering vs. raw tracker boxes?
3. What PD gain envelope stays stable under real DJI Tello Wi-Fi latency (~175 ms)?
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.detector.base import CachedDetectionReplayDetector, SyntheticDroneDetector
from tello_tracker.estimation.state_estimator import TargetStateEstimator
from tello_tracker.receiver.replay_receiver import SyntheticDroneScenario
from tello_tracker.timing import now_ns
from tello_tracker.tracker.trackers import create_tracker
from tello_tracker.types import FramePacket, TargetStatus


# DJI Tello approximate horizontal FOV for 960x720 (derived from 82.6 deg diagonal FOV, 4:3)
TELLO_HFOV_DEG = 69.0


def extract_target_azimuth_series(
    cfg: AppConfig, golden_dir: Path | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Extracts (t_s, target_raw_deg, target_smooth_deg, locked_mask) from Golden or synthetic."""
    cfg.tracker.algorithm = "ocsort"
    cfg.tracker.use_buffered_iou = True
    cfg.cmc.enabled = False

    tracker = create_tracker(cfg.tracker, cfg.cmc, downscale=cfg.preprocess.cmc_downscale)
    estimator = TargetStateEstimator(cfg.estimation, frame_w=960, frame_h=720)

    t_list: list[float] = []
    raw_deg: list[float] = []
    smooth_deg: list[float] = []
    locked_mask: list[bool] = []

    if golden_dir is not None and (golden_dir / "detections.jsonl").exists():
        det_path = golden_dir / "detections.jsonl"
        detector = CachedDetectionReplayDetector(det_path)
        seq_ids = sorted(detector._by_frame.keys())
        t0_ns = detector.rx_ns_by_frame.get(seq_ids[0], now_ns()) if seq_ids else now_ns()
        source_label = golden_dir.name
        for idx, seq_id in enumerate(seq_ids):
            rx_ns = detector.rx_ns_by_frame.get(seq_id, t0_ns + int(idx * (1e9 / 30.0)))
            det_batch = detector.detect(np.empty((0,), dtype=np.uint8), None, seq_id, rx_ns)  # type: ignore[arg-type]
            trks = tracker.update(det_batch, frame_gray=None, orig_w=960, orig_h=720)
            st = estimator.update(trks)
            t_list.append((rx_ns - t0_ns) / 1e9)
            is_ok = st.status in (TargetStatus.LOCKED, TargetStatus.COASTING) and st.bbox_raw_xyxy is not None and st.bbox_smooth_xyxy is not None
            locked_mask.append(is_ok)
            if is_ok and st.bbox_raw_xyxy and st.bbox_smooth_xyxy:
                r_cx = 0.5 * (st.bbox_raw_xyxy[0] + st.bbox_raw_xyxy[2])
                s_cx = 0.5 * (st.bbox_smooth_xyxy[0] + st.bbox_smooth_xyxy[2])
                raw_deg.append(((r_cx - 480.0) / 480.0) * (0.5 * TELLO_HFOV_DEG))
                smooth_deg.append(((s_cx - 480.0) / 480.0) * (0.5 * TELLO_HFOV_DEG))
            else:
                raw_deg.append(raw_deg[-1] if raw_deg else 0.0)
                smooth_deg.append(smooth_deg[-1] if smooth_deg else 0.0)
    else:
        source_label = "synthetic_180f"
        scenario = SyntheticDroneScenario(num_frames=180, camera_pan_px_per_frame=3.0)
        detector_syn = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
        base_ns = now_ns()
        for idx in range(180):
            rx_ns = base_ns + int(idx * (1e9 / 30.0))
            det_batch = detector_syn.detect(
                np.empty((0,), dtype=np.uint8),
                type("M", (), {"orig_w": 960, "orig_h": 720})(),  # type: ignore[arg-type]
                idx + 1,
                rx_ns,
            )
            trks = tracker.update(det_batch, frame_gray=None, orig_w=960, orig_h=720)
            st = estimator.update(trks)
            t_list.append(idx / 30.0)
            is_ok = st.status in (TargetStatus.LOCKED, TargetStatus.COASTING) and st.bbox_raw_xyxy is not None and st.bbox_smooth_xyxy is not None
            locked_mask.append(is_ok)
            if is_ok and st.bbox_raw_xyxy and st.bbox_smooth_xyxy:
                r_cx = 0.5 * (st.bbox_raw_xyxy[0] + st.bbox_raw_xyxy[2])
                s_cx = 0.5 * (st.bbox_smooth_xyxy[0] + st.bbox_smooth_xyxy[2])
                raw_deg.append(((r_cx - 480.0) / 480.0) * (0.5 * TELLO_HFOV_DEG))
                smooth_deg.append(((s_cx - 480.0) / 480.0) * (0.5 * TELLO_HFOV_DEG))
            else:
                raw_deg.append(raw_deg[-1] if raw_deg else 0.0)
                smooth_deg.append(smooth_deg[-1] if smooth_deg else 0.0)

    return (
        np.asarray(t_list, dtype=np.float64),
        np.asarray(raw_deg, dtype=np.float64),
        np.asarray(smooth_deg, dtype=np.float64),
        np.asarray(locked_mask, dtype=bool),
        source_label,
    )


def simulate_closed_loop_yaw(
    t_s: np.ndarray,
    target_world_deg: np.ndarray,
    locked: np.ndarray,
    e2e_latency_ms: float,
    kp: float,
    kd: float,
    tau_act_s: float = 0.14,
    max_yaw_rate_deg_s: float = 90.0,
) -> dict[str, Any]:
    """Simulates a 1st-order yaw actuator + pure transport delay `e2e_latency_ms`.

    Plant model (purely virtual, continuous-time discretized over real timestamps):
      d(yaw_rate)/dt = (cmd_yaw_rate - yaw_rate) / tau_act_s
      d(drone_yaw)/dt = yaw_rate
    Measurement seen by PD controller at time t is delayed by `e2e_latency_ms`:
      e_meas(t) = target_world_deg(t - delay) - drone_yaw(t - delay)
    """
    n = len(t_s)
    if n < 5:
        raise ValueError("Not enough frames for Phase-5 simulation.")

    delay_s = e2e_latency_ms / 1000.0
    drone_yaw = float(target_world_deg[0])
    yaw_rate = 0.0

    # History buffer of (t, error_deg, locked) for pure transport delay lookup
    err_hist: deque[tuple[float, float, bool]] = deque()
    prev_e_meas = 0.0
    prev_cmd = 0.0

    true_errors: list[float] = []
    cmds: list[float] = []
    delta_cmds: list[float] = []
    sign_reversals = 0

    for i in range(n):
        ti = float(t_s[i])
        dt = max(0.005, min(0.15, float(t_s[i] - t_s[i - 1]))) if i > 0 else (1.0 / 30.0)
        e_true = float(target_world_deg[i] - drone_yaw)
        err_hist.append((ti, e_true, bool(locked[i])))

        # Retrieve delayed measurement closest to (ti - delay_s)
        t_query = ti - delay_s
        while len(err_hist) > 1 and err_hist[1][0] <= t_query:
            err_hist.popleft()
        _, e_meas, is_locked = err_hist[0]

        if not is_locked:
            cmd = 0.0
            de_meas = 0.0
        else:
            de_meas = (e_meas - prev_e_meas) / dt
            # Apply Safety Supervisor DEGRADED 50% derating when delay >= 250 ms
            gain_scale = 0.5 if e2e_latency_ms >= 250.0 else 1.0
            cmd = gain_scale * (kp * e_meas + kd * de_meas)
            cmd = float(max(-max_yaw_rate_deg_s, min(max_yaw_rate_deg_s, cmd)))
        prev_e_meas = e_meas

        # First-order yaw actuator lag + kinematic integration
        yaw_rate += ((cmd - yaw_rate) / tau_act_s) * dt
        drone_yaw += yaw_rate * dt

        if is_locked:
            true_errors.append(e_true)
            cmds.append(cmd)
            delta_cmds.append(cmd - prev_cmd)
            if (cmd * prev_cmd) < -25.0:  # Meaningful sign flip (>5 deg/s swing)
                sign_reversals += 1
        prev_cmd = cmd

    err_arr = np.asarray(true_errors, dtype=np.float64)
    dcmd_arr = np.asarray(delta_cmds, dtype=np.float64)
    dur_s = max(1e-3, float(t_s[-1] - t_s[0]))

    rms_err = float(np.sqrt(np.mean(np.square(err_arr)))) if err_arr.size else 0.0
    p95_err = float(np.percentile(np.abs(err_arr), 95)) if err_arr.size else 0.0
    max_err = float(np.max(np.abs(err_arr))) if err_arr.size else 0.0
    chatter_rms = float(np.sqrt(np.mean(np.square(dcmd_arr)))) if dcmd_arr.size else 0.0
    rev_hz = float(sign_reversals) / dur_s

    # Step-response overshoot & settling check on a synthetic 20-deg step under same delay & gains
    step_overshoot_pct, step_stable = _step_response_check(
        delay_s=delay_s,
        kp=kp * (0.5 if e2e_latency_ms >= 250.0 else 1.0),
        kd=kd * (0.5 if e2e_latency_ms >= 250.0 else 1.0),
        tau_act_s=tau_act_s,
        max_yaw_rate_deg_s=max_yaw_rate_deg_s,
    )

    if not step_stable or max_err > 45.0:
        verdict = "UNSTABLE"
    elif step_overshoot_pct > 25.0 or rev_hz > 2.0:
        verdict = "OSCILLATORY"
    elif step_overshoot_pct > 10.0 or e2e_latency_ms >= 250.0:
        verdict = "MARGINAL"
    else:
        verdict = "STABLE"

    return {
        "latency_ms": e2e_latency_ms,
        "kp": kp,
        "kd": kd,
        "rms_err_deg": round(rms_err, 2),
        "p95_err_deg": round(p95_err, 2),
        "max_err_deg": round(max_err, 2),
        "chatter_rms_deg_s": round(chatter_rms, 2),
        "sign_rev_hz": round(rev_hz, 2),
        "step_overshoot_pct": round(step_overshoot_pct, 1),
        "verdict": verdict,
    }


def _step_response_check(
    delay_s: float, kp: float, kd: float, tau_act_s: float, max_yaw_rate_deg_s: float
) -> tuple[float, bool]:
    """Evaluates pure 20-deg step response over 5 seconds at 30 Hz to detect overshoot/divergence."""
    dt = 1.0 / 30.0
    delay_steps = max(1, int(round(delay_s / dt)))
    buf: deque[float] = deque([20.0] * delay_steps, maxlen=delay_steps)
    yaw = 0.0
    rate = 0.0
    prev_e = 20.0
    peak_yaw = 0.0
    for _ in range(150):
        e_meas = buf[0]
        de = (e_meas - prev_e) / dt
        prev_e = e_meas
        cmd = max(-max_yaw_rate_deg_s, min(max_yaw_rate_deg_s, kp * e_meas + kd * de))
        rate += ((cmd - rate) / tau_act_s) * dt
        yaw += rate * dt
        peak_yaw = max(peak_yaw, yaw)
        buf.append(20.0 - yaw)
    overshoot_pct = max(0.0, 100.0 * (peak_yaw - 20.0) / 20.0)
    stable = abs(20.0 - yaw) < 3.0 and abs(rate) < 10.0 and peak_yaw < 60.0
    return overshoot_pct, stable


def run_simulation_suite(cfg: AppConfig, golden_dir: Path | None) -> dict[str, Any]:
    t_s, raw_deg, smooth_deg, locked, source_label = extract_target_azimuth_series(cfg, golden_dir)

    latencies_ms = [50.0, 120.0, 175.0, 250.0, 400.0]
    profiles = [
        ("Conservative PD (Kp=2.2, Kd=0.25) + 1-Euro", smooth_deg, 2.2, 0.25),
        ("Conservative PD (Kp=2.2, Kd=0.25) + Raw Box", raw_deg, 2.2, 0.25),
        ("Aggressive PD (Kp=4.5, Kd=0.45) + 1-Euro", smooth_deg, 4.5, 0.45),
    ]

    rows: list[dict[str, Any]] = []
    for pname, series, kp, kd in profiles:
        for lat in latencies_ms:
            r = simulate_closed_loop_yaw(t_s, series, locked, e2e_latency_ms=lat, kp=kp, kd=kd)
            r["profile"] = pname
            rows.append(r)

    payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "source": source_label,
        "frames": int(len(t_s)),
        "duration_s": round(float(t_s[-1] - t_s[0]), 2) if len(t_s) > 1 else 0.0,
        "locked_frames": int(np.sum(locked)),
        "physical_tx": False,
        "results": rows,
    }

    out_dir = golden_dir if (golden_dir is not None and golden_dir.exists()) else (ROOT / "logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase5_simulation_results.json"
    out_md = out_dir / "phase5_simulation_report.md"

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# Phase-5 Closed-Loop Feedback Latency Simulation Report (`{source_label}`)",
        "",
        f"- **Evaluated at:** `{payload['evaluated_at']}` | **Frames:** `{payload['frames']}` (`{payload['duration_s']}s`) | **Physical TX:** `False (Air-Gapped)`",
        "",
        "| Profile | E2E Latency (ms) | RMS Err (deg) | P95 Err (deg) | Max Err (deg) | Chatter RMS (deg/s) | Step Overshoot (%) | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['profile']} | {r['latency_ms']:.0f} | {r['rms_err_deg']:.2f} | "
            f"{r['p95_err_deg']:.2f} | {r['max_err_deg']:.2f} | {r['chatter_rms_deg_s']:.2f} | "
            f"{r['step_overshoot_pct']:.1f}% | **{r['verdict']}** |"
        )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nSaved Phase-5 report -> {out_md}")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase-5 Air-Gapped Closed-Loop Feedback Latency Simulation")
    p.add_argument("--config", default=str(ROOT / "configs" / "default_yolo26s_p2.yaml"))
    p.add_argument("--golden", default="", help="Path to Golden Dataset folder")
    args = p.parse_args()
    cfg = AppConfig.from_yaml(args.config)
    gdir = Path(args.golden) if args.golden else None
    run_simulation_suite(cfg, gdir)


if __name__ == "__main__":
    main()
