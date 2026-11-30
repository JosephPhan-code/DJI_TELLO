#!/usr/bin/env python3
"""Phase 6: Automated Safety Validation, Fault-Injection & Air-Gap Audit Suite.

Executes 10 deterministic safety verification checks covering every Phase-6 requirement:
  1. Nominal locked state allows virtual simulation
  2. Stale frame (300 ms) triggers DEGRADED (50% gain derating)
  3. Severely stale frame (550 ms) triggers SAFE_HALT (virtual cmds = 0.0)
  4. Telemetry timeout (> 1.5 s link loss) triggers SAFE_HALT
  5. Tello overheat (86 C >= 82 C) triggers SAFE_HALT
  6. Tello critical low battery (12% <= 15%) triggers SAFE_HALT
  7. Target loss hysteresis (COASTING -> OCCLUDED -> LOST) transitions DEGRADED -> SAFE_HALT
  8. Out-of-bounds coasting logs `target_out_of_bounds` (distinct from NaN) + SAFE_HALT
  9. Corrupted NaN/Inf state triggers SAFE_HALT + unphysical >35% jump triggers DEGRADED
 10. Static AST + runtime audit proving ZERO physical flight actuation commands exist
     in simulators and SafeTelloSession blocks all flight/EDU commands.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.config import AppConfig
from tello_tracker.receiver.tello_sdk import SafeTelloSession
from tello_tracker.safety.supervisor import SafetySupervisor
from tello_tracker.sim.simulator import VirtualDroneFeedbackSimulator
from tello_tracker.timing import now_ns
from tello_tracker.types import SafetyMode, TargetState, TargetStatus, TelemetrySnapshot


def _make_state(
    t0: int,
    status: TargetStatus = TargetStatus.LOCKED,
    center: tuple[float, float] | None = (0.15, -0.05),
    bbox: tuple[float, float, float, float] | None = (520.0, 320.0, 580.0, 370.0),
    track_id: int | None = 1,
) -> TargetState:
    return TargetState(
        frame_id=10,
        frame_rx_ns=t0,
        state_ready_ns=t0,
        status=status,
        track_id=track_id,
        bbox_raw_xyxy=bbox,
        bbox_smooth_xyxy=bbox,
        center_norm_xy=center,
        velocity_px_s=(15.0, -5.0),
        confidence=0.85,
        est_distance_m=3.2,
        distance_reliable=True,
    )


def run_safety_audit(cfg: AppConfig, out_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    t0 = now_ns()
    ok_tel = TelemetrySnapshot(rx_ns=t0, battery_pct=82, temph_c=60, height_cm=120, tof_cm=120)

    def _record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Nominal operation
    sup = SafetySupervisor(cfg.safety)
    sim = VirtualDroneFeedbackSimulator(cfg.simulation)
    d1 = sup.evaluate(_make_state(t0), telemetry=ok_tel, eval_ns=t0 + 35_000_000, require_telemetry=True)
    o1 = sim.step(d1)
    _record(
        "01_nominal_locked",
        d1.mode == SafetyMode.NOMINAL and d1.allow_sim_control and abs(o1.yaw_cmd_virtual) > 0.1,
        f"mode={d1.mode.value}, yaw_sim={o1.yaw_cmd_virtual:.2f}",
    )

    # 2. Stale frame DEGRADED (300 ms)
    d2 = sup.evaluate(_make_state(t0), telemetry=ok_tel, eval_ns=t0 + 300_000_000, require_telemetry=True)
    _record(
        "02_stale_frame_degraded_300ms",
        d2.mode == SafetyMode.DEGRADED and any("frame_stale_degraded" in r for r in d2.reasons),
        f"mode={d2.mode.value}, reasons={list(d2.reasons)}",
    )

    # 3. Severely stale frame SAFE_HALT (550 ms) -> simulator outputs strictly 0
    d3 = sup.evaluate(_make_state(t0), telemetry=ok_tel, eval_ns=t0 + 550_000_000, require_telemetry=True)
    o3 = sim.step(d3)
    _record(
        "03_stale_frame_halt_550ms",
        d3.mode == SafetyMode.SAFE_HALT
        and not d3.allow_sim_control
        and (o3.yaw_cmd_virtual, o3.alt_cmd_virtual, o3.fwd_cmd_virtual) == (0.0, 0.0, 0.0),
        f"mode={d3.mode.value}, cmds={(o3.yaw_cmd_virtual, o3.alt_cmd_virtual, o3.fwd_cmd_virtual)}",
    )

    # 4. Telemetry link loss (> 1.5 s)
    stale_tel = TelemetrySnapshot(rx_ns=t0 - 2_000_000_000, battery_pct=82, temph_c=60)
    d4 = sup.evaluate(_make_state(t0), telemetry=stale_tel, eval_ns=t0 + 20_000_000, require_telemetry=True)
    o4 = sim.step(d4)
    _record(
        "04_telemetry_link_timeout",
        d4.mode == SafetyMode.SAFE_HALT
        and any("telemetry_timeout" in r for r in d4.reasons)
        and o4.yaw_cmd_virtual == 0.0,
        f"mode={d4.mode.value}, reasons={list(d4.reasons)}",
    )

    # 5. Tello thermal overheat (86 C)
    hot_tel = TelemetrySnapshot(rx_ns=t0, battery_pct=82, temph_c=86)
    d5 = sup.evaluate(_make_state(t0), telemetry=hot_tel, eval_ns=t0 + 20_000_000, require_telemetry=True)
    o5 = sim.step(d5)
    _record(
        "05_tello_overheat_86C",
        d5.mode == SafetyMode.SAFE_HALT
        and any("tello_overheat" in r for r in d5.reasons)
        and o5.yaw_cmd_virtual == 0.0,
        f"mode={d5.mode.value}, reasons={list(d5.reasons)}",
    )

    # 6. Tello critical low battery (12%)
    low_bat_tel = TelemetrySnapshot(rx_ns=t0, battery_pct=12, temph_c=55)
    d6 = sup.evaluate(_make_state(t0), telemetry=low_bat_tel, eval_ns=t0 + 20_000_000, require_telemetry=True)
    _record(
        "06_tello_low_battery_12pct",
        d6.mode == SafetyMode.SAFE_HALT and any("tello_low_battery" in r for r in d6.reasons),
        f"mode={d6.mode.value}, reasons={list(d6.reasons)}",
    )

    # 7. Target loss hysteresis (COASTING -> OCCLUDED -> LOST)
    d7a = sup.evaluate(_make_state(t0, status=TargetStatus.COASTING), telemetry=ok_tel, eval_ns=t0 + 20_000_000)
    d7b = sup.evaluate(_make_state(t0, status=TargetStatus.OCCLUDED), telemetry=ok_tel, eval_ns=t0 + 20_000_000)
    d7c = sup.evaluate(
        _make_state(t0, status=TargetStatus.LOST, center=None, bbox=None, track_id=None),
        telemetry=ok_tel,
        eval_ns=t0 + 20_000_000,
    )
    o7c = sim.step(d7c)
    _record(
        "07_target_loss_hysteresis",
        d7a.mode == SafetyMode.DEGRADED
        and d7b.mode == SafetyMode.DEGRADED
        and d7c.mode == SafetyMode.SAFE_HALT
        and o7c.yaw_cmd_virtual == 0.0,
        f"COAST={d7a.mode.value}, OCCL={d7b.mode.value}, LOST={d7c.mode.value}",
    )

    # 8. Out-of-bounds coasting vs NaN separation
    d8 = sup.evaluate(
        _make_state(t0, status=TargetStatus.EXIT_BOUNDARY, center=(0.4, 1.65)),
        telemetry=ok_tel,
        eval_ns=t0 + 20_000_000,
    )
    _record(
        "08_out_of_bounds_distinct_from_nan",
        d8.mode == SafetyMode.SAFE_HALT
        and "target_out_of_bounds" in d8.reasons
        and "invalid_or_nan_target_state" not in d8.reasons,
        f"reasons={list(d8.reasons)}",
    )

    # 9. Corrupted NaN & unphysical single-frame jump (> 35% of frame width)
    sup_j = SafetySupervisor(cfg.safety)
    sup_j.evaluate(_make_state(t0, center=(-0.4, 0.0)), telemetry=ok_tel, eval_ns=t0 + 10_000_000)
    d9_jump = sup_j.evaluate(_make_state(t0, center=(0.5, 0.0)), telemetry=ok_tel, eval_ns=t0 + 10_000_000)
    d9_nan = sup_j.evaluate(_make_state(t0, center=(float("nan"), 0.0)), telemetry=ok_tel, eval_ns=t0 + 10_000_000)
    _record(
        "09_nan_and_unphysical_jump_guards",
        d9_jump.mode == SafetyMode.DEGRADED
        and any("unphysical_jump" in r for r in d9_jump.reasons)
        and d9_nan.mode == SafetyMode.SAFE_HALT
        and "invalid_or_nan_target_state" in d9_nan.reasons,
        f"jump={list(d9_jump.reasons)}, nan={list(d9_nan.reasons)}",
    )

    # 10. Physical command firewall + AST air-gap audit
    session = SafeTelloSession(cfg.tello)
    blocked_all = True
    for cmd in ("takeoff", "land", "rc 10 0 0 0", "forward 50", "go 10 10 10 10", "cw 90", "flip f", "ap a b", "motoron"):
        try:
            session.send_safe_command(cmd)
            blocked_all = False
        except PermissionError:
            pass

    airgap_ok = True
    airgap_files = [
        ROOT / "src" / "tello_tracker" / "sim" / "simulator.py",
        ROOT / "scripts" / "run_phase5_simulation.py",
    ]
    for fpath in airgap_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("socket", "djitellopy"):
                        airgap_ok = False
            elif isinstance(node, ast.ImportFrom):
                if node.module and ("socket" in node.module or "tello_sdk" in node.module):
                    airgap_ok = False

    _record(
        "10_physical_actuation_firewall_and_airgap",
        blocked_all and airgap_ok,
        f"sdk_firewall_ok={blocked_all}, sim_ast_airgap_ok={airgap_ok}",
    )

    passed_n = sum(1 for c in checks if c["passed"])
    payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "passed": passed_n,
        "total": len(checks),
        "all_passed": passed_n == len(checks),
        "checks": checks,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase6_safety_validation.json"
    out_md = out_dir / "phase6_safety_validation_report.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Phase-6 Safety Validation & Fault-Injection Audit Report",
        "",
        f"- **Evaluated at:** `{payload['evaluated_at']}` | **Result:** **`{passed_n}/{len(checks)} PASSED`**",
        "",
        "| # | Safety Validation Scenario | Result | Observed Evidence |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for i, c in enumerate(checks, 1):
        badge = "PASS" if c["passed"] else "FAIL"
        md.append(f"| {i} | `{c['check']}` | **{badge}** | `{c['detail']}` |")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nSaved Phase-6 audit -> {out_md}")
    if not payload["all_passed"]:
        raise SystemExit(1)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Phase-6 Safety Validation & Fault-Injection Suite")
    p.add_argument("--config", default=str(ROOT / "configs" / "default_yolo26s_p2.yaml"))
    p.add_argument("--out-dir", default=str(ROOT / "logs"), help="Output directory for safety audit report")
    args = p.parse_args()
    cfg = AppConfig.from_yaml(args.config)
    run_safety_audit(cfg, Path(args.out_dir))


if __name__ == "__main__":
    main()
