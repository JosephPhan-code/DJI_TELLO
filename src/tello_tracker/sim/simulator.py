"""Virtual Drone Closed-Loop Feedback Simulator (Air-Gapped from Physical Drone).

STRICT SAFETY INVARIANT:
This module intentionally has ZERO socket, network, or Tello SDK imports.
It solely simulates virtual 4-DOF PD/PID feedback dynamics using real target
state estimates and measured frame timestamps/latencies for control research.
"""

from __future__ import annotations

import math
from typing import Optional

from tello_tracker.config import SimulationConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import SafetyDecision, SafetyMode, SimControlOutput


class VirtualDroneFeedbackSimulator:
    """Simulates closed-loop visual-servoing feedback response without commanding hardware."""

    def __init__(self, cfg: SimulationConfig, frame_w: int = 960, frame_h: int = 720) -> None:
        self.cfg = cfg
        self.frame_diag = math.hypot(float(frame_w), float(frame_h))
        self._prev_ex: float = 0.0
        self._prev_ey: float = 0.0
        self._prev_ts_ns: Optional[int] = None

        # Virtual kinematic state for research plots (overshoot / oscillation / settling)
        self.sim_yaw_deg: float = 0.0
        self.sim_alt_m: float = 1.5
        self.sim_dist_m: float = 3.0

    def step(self, decision: SafetyDecision) -> SimControlOutput:
        state = decision.validated_state
        t_now = now_ns()
        e2e_local_ms = max(0.0, (t_now - state.frame_rx_ns) / 1e6)

        if self._prev_ts_ns is None:
            dt_s = 1.0 / 30.0
        else:
            dt_s = max(1e-3, min(0.5, (state.frame_rx_ns - self._prev_ts_ns) / 1e9))
        self._prev_ts_ns = state.frame_rx_ns

        if (
            not decision.allow_sim_control
            or state.center_norm_xy is None
            or state.bbox_smooth_xyxy is None
        ):
            self._prev_ex = 0.0
            self._prev_ey = 0.0
            return SimControlOutput(
                frame_id=state.frame_id,
                safety_mode=decision.mode,
                yaw_cmd_virtual=0.0,
                alt_cmd_virtual=0.0,
                fwd_cmd_virtual=0.0,
                sim_drone_yaw_deg=self.sim_yaw_deg,
                sim_drone_alt_m=self.sim_alt_m,
                sim_drone_dist_m=self.sim_dist_m,
                e2e_local_ms=e2e_local_ms,
                metadata={"reasons": list(decision.reasons), "physical_tx": False},
            )

        ex, ey = state.center_norm_xy  # [-1, +1]
        dex = (ex - self._prev_ex) / dt_s
        dey = (ey - self._prev_ey) / dt_s
        self._prev_ex, self._prev_ey = ex, ey

        x1, y1, x2, y2 = state.bbox_smooth_xyxy
        diag_norm = math.hypot(x2 - x1, y2 - y1) / self.frame_diag
        e_dist = self.cfg.desired_box_diag_norm - diag_norm

        # Scale down gains automatically under DEGRADED safety mode
        gain_scale = 0.5 if decision.mode == SafetyMode.DEGRADED else 1.0
        lim = self.cfg.max_cmd

        yaw_cmd = float(
            max(-lim, min(lim, gain_scale * (self.cfg.kp_yaw * ex + self.cfg.kd_yaw * dex)))
        )
        alt_cmd = float(
            max(-lim, min(lim, gain_scale * (-self.cfg.kp_alt * ey - self.cfg.kd_alt * dey)))
        )
        fwd_cmd = float(max(-lim, min(lim, gain_scale * (self.cfg.kp_dist * e_dist))))

        # Simple 1st-order virtual drone kinematics update (research visualization only)
        self.sim_yaw_deg = (self.sim_yaw_deg + yaw_cmd * 1.2 * dt_s + 180.0) % 360.0 - 180.0
        self.sim_alt_m = max(0.3, min(10.0, self.sim_alt_m + (alt_cmd / 100.0) * dt_s))
        self.sim_dist_m = max(0.5, min(20.0, self.sim_dist_m - (fwd_cmd / 100.0) * dt_s))

        return SimControlOutput(
            frame_id=state.frame_id,
            safety_mode=decision.mode,
            yaw_cmd_virtual=yaw_cmd,
            alt_cmd_virtual=alt_cmd,
            fwd_cmd_virtual=fwd_cmd,
            sim_drone_yaw_deg=self.sim_yaw_deg,
            sim_drone_alt_m=self.sim_alt_m,
            sim_drone_dist_m=self.sim_dist_m,
            e2e_local_ms=e2e_local_ms,
            metadata={"reasons": list(decision.reasons), "physical_tx": False},
        )
