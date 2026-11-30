"""Deterministic Safety Supervisor (NOMINAL -> DEGRADED -> SAFE_HALT).

Checks every cycle:
1. Stale frame age (`>250ms` DEGRADED, `>500ms` SAFE_HALT)
2. Telemetry / video link timeout
3. Tello mainboard thermal (`temph >= 82 C`) & low battery (`<= 15%`)
4. Raspberry Pi 5 throttling (`vcgencmd get_throttled != 0x0`, checked periodically)
5. Invalid numerical outputs (`NaN`/`Inf`, out-of-bounds, unphysical single-frame jump)
6. Target LOST / EXIT_BOUNDARY -> forces virtual simulator into SAFE_HALT / hover.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from typing import Optional

from tello_tracker.config import SafetyConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import SafetyDecision, SafetyMode, TargetState, TargetStatus, TelemetrySnapshot


def query_pi5_health() -> tuple[Optional[float], Optional[int]]:
    """Queries Raspberry Pi 5 temperature (C) and throttled bitmask via `vcgencmd`."""
    if shutil.which("vcgencmd") is None:
        return None, None
    temp_c: Optional[float] = None
    throttled: Optional[int] = None
    try:
        out_t = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=0.5)
        # Format: temp=58.4'C
        if "=" in out_t:
            temp_c = float(out_t.split("=", 1)[1].split("'", 1)[0])
    except Exception:
        pass
    try:
        out_th = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=0.5)
        # Format: throttled=0x0
        if "=" in out_th:
            throttled = int(out_th.split("=", 1)[1].strip(), 16)
    except Exception:
        pass
    return temp_c, throttled


class SafetySupervisor:
    """Enforces deterministic health & data-validity invariants before Module 7."""

    def __init__(self, cfg: SafetyConfig, check_pi_health: bool = False) -> None:
        self.cfg = cfg
        self.check_pi_health = check_pi_health
        self._prev_valid_center_norm: Optional[tuple[float, float]] = None
        self._prev_track_id: Optional[int] = None
        self._cached_pi_health: tuple[Optional[float], Optional[int]] = (None, None)
        self._health_stop = threading.Event()
        self._health_thread: Optional[threading.Thread] = None
        if check_pi_health:
            self._health_thread = threading.Thread(
                target=self._pi_health_loop, name="pi5-health", daemon=True
            )
            self._health_thread.start()

    def _pi_health_loop(self) -> None:
        while not self._health_stop.is_set():
            self._cached_pi_health = query_pi5_health()
            self._health_stop.wait(timeout=1.0)

    @property
    def pi_health(self) -> tuple[Optional[float], Optional[int]]:
        return self._cached_pi_health

    def close(self) -> None:
        self._health_stop.set()
        if self._health_thread is not None and self._health_thread.is_alive():
            self._health_thread.join(timeout=1.0)

    def _check_state_validity(self, state: TargetState) -> Optional[str]:
        """Returns None if valid, else specific reason ('nan_or_inf' vs 'target_out_of_bounds')."""
        if state.center_norm_xy is not None:
            cx, cy = state.center_norm_xy
            if not (math.isfinite(cx) and math.isfinite(cy)):
                return "invalid_or_nan_target_state"
            if abs(cx) > 1.5 or abs(cy) > 1.5:
                return "target_out_of_bounds"
        if state.bbox_smooth_xyxy is not None:
            if not all(math.isfinite(v) for v in state.bbox_smooth_xyxy):
                return "invalid_or_nan_target_state"
            x1, y1, x2, y2 = state.bbox_smooth_xyxy
            if x2 <= x1 or y2 <= y1:
                return "invalid_or_nan_target_state"
        if not (math.isfinite(state.velocity_px_s[0]) and math.isfinite(state.velocity_px_s[1])):
            return "invalid_or_nan_target_state"
        return None

    def evaluate(
        self,
        state: TargetState,
        telemetry: Optional[TelemetrySnapshot] = None,
        eval_ns: Optional[int] = None,
        require_telemetry: bool = False,
    ) -> SafetyDecision:
        t_now = eval_ns if eval_ns is not None else now_ns()
        reasons: list[str] = []
        mode = SafetyMode.NOMINAL

        # 1. Stale frame age check
        frame_age_ms = max(0.0, (t_now - state.frame_rx_ns) / 1e6)
        if frame_age_ms >= self.cfg.stale_halt_ms:
            mode = SafetyMode.SAFE_HALT
            reasons.append(f"frame_stale_halt({frame_age_ms:.1f}ms)")
        elif frame_age_ms >= self.cfg.stale_degraded_ms:
            mode = SafetyMode.DEGRADED
            reasons.append(f"frame_stale_degraded({frame_age_ms:.1f}ms)")

        # 2. Telemetry connectivity, thermal & battery checks
        if telemetry is None:
            if require_telemetry:
                mode = SafetyMode.SAFE_HALT
                reasons.append("telemetry_missing")
        else:
            tel_age_s = max(0.0, (t_now - telemetry.rx_ns) / 1e9)
            if tel_age_s > self.cfg.telemetry_timeout_s:
                mode = SafetyMode.SAFE_HALT
                reasons.append(f"telemetry_timeout({tel_age_s:.2f}s)")
            if telemetry.temph_c >= self.cfg.tello_max_temp_c:
                mode = SafetyMode.SAFE_HALT
                reasons.append(f"tello_overheat({telemetry.temph_c}C)")
            if telemetry.battery_pct <= self.cfg.tello_min_battery_pct:
                mode = SafetyMode.SAFE_HALT
                reasons.append(f"tello_low_battery({telemetry.battery_pct}%)")

        # 3. Raspberry Pi 5 thermal / under-voltage throttling (polled asynchronously at 1 Hz)
        if self.check_pi_health:
            pi_temp, pi_throttled = self._cached_pi_health
            if pi_temp is not None and pi_temp >= self.cfg.pi_max_temp_c:
                mode = SafetyMode.SAFE_HALT
                reasons.append(f"pi5_overheat({pi_temp:.1f}C)")
            if pi_throttled is not None and pi_throttled != 0:
                if mode != SafetyMode.SAFE_HALT:
                    mode = SafetyMode.DEGRADED
                reasons.append(f"pi5_throttled(0x{pi_throttled:x})")

        # 4. Data validity & unphysical jump detection
        validity_err = self._check_state_validity(state)
        if validity_err is not None:
            mode = SafetyMode.SAFE_HALT
            reasons.append(validity_err)
        elif (
            state.center_norm_xy is not None
            and self._prev_valid_center_norm is not None
            and state.track_id == self._prev_track_id
        ):
            # Center norm spans [-1, +1] (width = 2.0)
            jump_ratio = 0.5 * math.hypot(
                state.center_norm_xy[0] - self._prev_valid_center_norm[0],
                state.center_norm_xy[1] - self._prev_valid_center_norm[1],
            )
            if jump_ratio > self.cfg.max_single_frame_jump_ratio:
                if mode != SafetyMode.SAFE_HALT:
                    mode = SafetyMode.DEGRADED
                reasons.append(f"unphysical_jump({jump_ratio:.2f})")

        if state.center_norm_xy is not None and validity_err is None:
            self._prev_valid_center_norm = state.center_norm_xy
            self._prev_track_id = state.track_id

        # 5. Target lock status check
        if state.status in (TargetStatus.LOST, TargetStatus.EXIT_BOUNDARY):
            mode = SafetyMode.SAFE_HALT
            reasons.append(f"target_{state.status.value.lower()}")
        elif state.status in (TargetStatus.COASTING, TargetStatus.OCCLUDED):
            if mode == SafetyMode.NOMINAL:
                mode = SafetyMode.DEGRADED
            reasons.append(f"target_{state.status.value.lower()}")

        allow_sim = mode != SafetyMode.SAFE_HALT
        return SafetyDecision(
            mode=mode,
            allow_sim_control=allow_sim,
            reasons=tuple(reasons),
            frame_age_ms=frame_age_ms,
            validated_state=state,
        )
