"""Supervised Leader-Follower Visual Servoing Controller & FlightMode FSM.

SAFETY ARCHITECTURE:
- Stand-Off Following ONLY (never collision/interception): maintains `d_target`
  and applies automatic Proximity Stand-Off Brake when `d_norm >= d_brake`.
- Human-in-the-Loop Priority:
  - Never triggers autonomous `takeoff`.
  - Operator HOVER (Right-Click / [HOVER] / SPACE) or any Manual Pad hold
    immediately preempts `AUTO_FOLLOW` and zeroes/overrides RC with ZERO slew lag.
- Progressive Staged Axis Unlock:
  - Stage 1 (`YAW_ONLY`):    `lr=0, fb=0, ud=0`, only `yaw` active.
  - Stage 2 (`YAW_ALT`):     `lr=0, fb=0`, `yaw` + same-altitude `ud` (inside geofence).
  - Stage 3 (`FOLLOW_3DOF`): `lr=0`, `yaw` + `ud` + stand-off `fb` (centering-gated + brake).
- Zero-Lag Failsafe Braking:
  - Any `SAFE_HALT` / `OCCLUDED` / `LOST` / `EXIT_BOUNDARY` / stale > 400 ms /
    link timeout immediately drops `AUTO_FOLLOW -> FAILSAFE_HOVER` with `rc(0,0,0,0)`.
  - Critical battery (<=15%), critical Tello temp (>=85C), or link loss >4.0s
    while airborne requests controlled `LANDING`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
from typing import Any, Optional

from tello_tracker.config import FlightControlConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import SafetyDecision, SafetyMode, TargetStatus, TelemetrySnapshot, Track


class FlightMode(str, Enum):
    DISARMED_GROUND = "DISARMED_GROUND"
    MANUAL_HOVER = "MANUAL_HOVER"
    AUTO_FOLLOW = "AUTO_FOLLOW"
    FAILSAFE_HOVER = "FAILSAFE_HOVER"
    LANDING = "LANDING"
    EMERGENCY = "EMERGENCY"


class FlightStage(int, Enum):
    YAW_ONLY = 1
    YAW_ALT = 2
    FOLLOW_3DOF = 3

    @property
    def label(self) -> str:
        if self == FlightStage.YAW_ONLY:
            return "S1:YAW"
        if self == FlightStage.YAW_ALT:
            return "S2:YAW+ALT"
        return "S3:3-DOF"


@dataclass(frozen=True)
class RCCommand:
    """DJI Tello SDK 1.3 non-blocking RC velocity command (`rc lr fb ud yaw`)."""

    lr: int = 0   # -100 left .. +100 right
    fb: int = 0   # -100 back .. +100 forward
    ud: int = 0   # -100 down .. +100 up
    yaw: int = 0  # -100 CCW  .. +100 CW

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.lr, self.fb, self.ud, self.yaw)

    def to_sdk_string(self) -> str:
        return f"rc {self.lr} {self.fb} {self.ud} {self.yaw}"

    def is_zero(self) -> bool:
        return self.lr == 0 and self.fb == 0 and self.ud == 0 and self.yaw == 0


ZERO_RC = RCCommand(0, 0, 0, 0)


@dataclass(frozen=True)
class FlightControlSnapshot:
    """Immutable snapshot of controller state for HUD, TX thread, and JSONL logs."""

    mode: FlightMode
    stage: FlightStage
    armed: bool
    dry_run: bool
    rc: RCCommand
    raw_auto_rc: RCCommand
    manual_override_active: bool
    d_norm: Optional[float]
    d_target: float
    d_brake: float
    proximity_brake_active: bool
    geofence_clamped: str
    auto_land_requested: bool
    reasons: tuple[str, ...]
    last_event: str

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "stage": int(self.stage),
            "armed": self.armed,
            "dry_run": self.dry_run,
            "rc": list(self.rc.as_tuple()),
            "raw_auto_rc": list(self.raw_auto_rc.as_tuple()),
            "manual_override": self.manual_override_active,
            "d_norm": round(self.d_norm, 4) if self.d_norm is not None else None,
            "d_target": round(self.d_target, 4),
            "d_brake": round(self.d_brake, 4),
            "proximity_brake": self.proximity_brake_active,
            "geofence": self.geofence_clamped or None,
            "auto_land": self.auto_land_requested,
            "reasons": list(self.reasons),
            "last_event": self.last_event,
        }


def _clamp_int(val: float, limit: int) -> int:
    lim = max(0, min(100, int(limit)))
    return max(-lim, min(lim, int(round(val))))


def _slew_int(prev: int, target: int, max_delta: int) -> int:
    delta = target - prev
    if delta > max_delta:
        return prev + max_delta
    if delta < -max_delta:
        return prev - max_delta
    return target


class VisualServoingController:
    """Conservative PD + Deadzone + Slew-Rate + Geofence + Stand-Off Brake controller."""

    def __init__(
        self,
        cfg: FlightControlConfig,
        frame_w: int = 960,
        frame_h: int = 720,
        dry_run: bool = True,
        initial_stage: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.frame_diag = math.hypot(float(frame_w), float(frame_h))
        self.dry_run = bool(dry_run)
        self.armed = not self.dry_run

        st_val = cfg.default_stage if initial_stage is None else int(initial_stage)
        st_val = max(1, min(3, st_val))
        self._stage = FlightStage(st_val)
        self._mode = FlightMode.DISARMED_GROUND

        self.d_target = float(cfg.d_target)
        self.d_brake = float(cfg.d_brake)

        self._lock = threading.RLock()
        self._last_rc = ZERO_RC
        self._manual_rc = ZERO_RC
        self._last_event = "initialized_dry_run" if self.dry_run else "initialized_armed"

        # Error derivative filter & Schmitt hysteresis / predictive-lead state
        self._prev_ex: Optional[float] = None
        self._prev_e_alt: Optional[float] = None
        self._prev_ed: Optional[float] = None
        self._dex_filt: float = 0.0
        self._de_alt_filt: float = 0.0
        self._ded_filt: float = 0.0
        self._prev_step_ns: Optional[int] = None
        self._prev_track_id: Optional[int] = None
        self._yaw_active: bool = False
        self._ud_active: bool = False
        self._fb_active: bool = False
        self._locked_streak: int = 0

        # Latest sensor / safety cache for operator validation & watchdog
        self._last_frame_ns: Optional[int] = None
        self._last_tel: Optional[TelemetrySnapshot] = None
        self._last_decision: Optional[SafetyDecision] = None
        self._last_d_norm: Optional[float] = None
        self._link_lost_since_ns: Optional[int] = None
        self._auto_land_requested = False
        # Brief-target-loss auto-resume & optional IMU-bounded exit-recovery state
        self._auto_resume_deadline_ns: Optional[int] = None
        self._resume_locked_streak: int = 0
        self._exit_rec_start_ns: Optional[int] = None
        self._exit_rec_start_yaw_deg: Optional[float] = None
        self._exit_rec_dir: int = 0

        self._latest_snapshot = FlightControlSnapshot(
            mode=self._mode,
            stage=self._stage,
            armed=self.armed,
            dry_run=self.dry_run,
            rc=ZERO_RC,
            raw_auto_rc=ZERO_RC,
            manual_override_active=False,
            d_norm=None,
            d_target=self.d_target,
            d_brake=self.d_brake,
            proximity_brake_active=False,
            geofence_clamped="",
            auto_land_requested=False,
            reasons=(),
            last_event=self._last_event,
        )

    @property
    def mode(self) -> FlightMode:
        with self._lock:
            return self._mode

    @property
    def stage(self) -> FlightStage:
        with self._lock:
            return self._stage

    @property
    def latest_snapshot(self) -> FlightControlSnapshot:
        with self._lock:
            return self._latest_snapshot

    def is_airborne(self) -> bool:
        with self._lock:
            return self._mode in (
                FlightMode.MANUAL_HOVER,
                FlightMode.AUTO_FOLLOW,
                FlightMode.FAILSAFE_HOVER,
            )

    def _reset_derivatives(self) -> None:
        self._prev_ex = None
        self._prev_e_alt = None
        self._prev_ed = None
        self._dex_filt = 0.0
        self._de_alt_filt = 0.0
        self._ded_filt = 0.0
        self._prev_step_ns = None
        self._yaw_active = False
        self._ud_active = False
        self._fb_active = False
        self._locked_streak = 0
        self._exit_rec_start_ns = None
        self._exit_rec_start_yaw_deg = None
        self._exit_rec_dir = 0

    @staticmethod
    def _schmitt_active(was_active: bool, abs_err: float, dz_enter: float, exit_ratio: float) -> bool:
        dz_exit = max(0.0, dz_enter * max(0.2, min(1.0, exit_ratio)))
        return (abs_err >= dz_exit) if was_active else (abs_err >= dz_enter)

    @staticmethod
    def _continuous_axis_cmd(
        err: float,
        d_err: float,
        dz_exit: float,
        deadband_offset: int,
        kp: float,
        kd: float,
        edge_boost: float,
        gain_scale: float,
        max_limit: int,
        lead_err: float = 0.0,
        anti_reversal: bool = True,
    ) -> int:
        """Smooth deadband-compensated nonlinear PD with anti-reversal clamp.

        Sign is derived strictly from true position error `err` (never from `err + lead`),
        and `anti_reversal=True` prevents D-term / feedforward from punching in the opposite
        direction while the target is still on the same side of center (`abs(err) > dz_exit`).
        """
        sign = 1.0 if err >= 0.0 else -1.0
        e_eff = max(0.0, abs(err) - dz_exit)
        p_mag = float(max(0, deadband_offset)) + kp * e_eff * (1.0 + max(0.0, edge_boost) * e_eff)
        raw_signed = sign * p_mag + kp * lead_err + kd * d_err
        if anti_reversal and abs(err) > dz_exit and (sign * raw_signed < 0.0):
            raw_signed = 0.0
        return _clamp_int(raw_signed * gain_scale, max_limit)

    def _publish_immediate(self, reasons: tuple[str, ...] = ()) -> FlightControlSnapshot:
        snap = FlightControlSnapshot(
            mode=self._mode,
            stage=self._stage,
            armed=self.armed,
            dry_run=self.dry_run,
            rc=self._last_rc,
            raw_auto_rc=self._latest_snapshot.raw_auto_rc,
            manual_override_active=not self._manual_rc.is_zero(),
            d_norm=self._last_d_norm,
            d_target=self.d_target,
            d_brake=self.d_brake,
            proximity_brake_active=self._latest_snapshot.proximity_brake_active,
            geofence_clamped=self._latest_snapshot.geofence_clamped,
            auto_land_requested=self._auto_land_requested,
            reasons=reasons,
            last_event=self._last_event,
        )
        self._latest_snapshot = snap
        return snap

    # ------------------------------------------------------------------
    # Human-in-the-Loop Operator Actions (Highest Priority)
    # ------------------------------------------------------------------

    def request_takeoff(self) -> tuple[bool, str]:
        with self._lock:
            if self._mode != FlightMode.DISARMED_GROUND:
                return False, f"Cannot takeoff from {self._mode.value}"
            if self.armed and self._last_tel is not None:
                if self._last_tel.battery_pct <= self.cfg.critical_battery_pct:
                    self._last_event = f"takeoff_blocked_low_bat({self._last_tel.battery_pct}%)"
                    self._publish_immediate(("critical_tello_battery",))
                    return False, self._last_event
                if self._last_tel.temph_c >= self.cfg.warn_temp_c:
                    self._last_event = f"takeoff_blocked_hot({self._last_tel.temph_c}C)"
                    self._publish_immediate(("tello_overheat",))
                    return False, self._last_event

            self._mode = FlightMode.MANUAL_HOVER
            self._last_rc = ZERO_RC
            self._manual_rc = ZERO_RC
            self._auto_land_requested = False
            self._link_lost_since_ns = None
            self._reset_derivatives()
            self._last_event = "sim_takeoff_hover" if self.dry_run else "takeoff_hover"
            self._publish_immediate()
            return True, self._last_event

    def request_hover(self, reason: str = "operator_hover") -> tuple[bool, str]:
        with self._lock:
            self._manual_rc = ZERO_RC
            self._last_rc = ZERO_RC
            self._auto_resume_deadline_ns = None
            self._resume_locked_streak = 0
            self._reset_derivatives()
            if self._mode in (FlightMode.AUTO_FOLLOW, FlightMode.FAILSAFE_HOVER):
                self._mode = FlightMode.MANUAL_HOVER
            self._last_event = reason
            self._publish_immediate((reason,))
            return True, reason

    def request_toggle_auto_follow(self) -> tuple[bool, str]:
        with self._lock:
            if self._mode == FlightMode.AUTO_FOLLOW:
                return self.request_hover("operator_auto_off")
            if self._mode not in (FlightMode.MANUAL_HOVER, FlightMode.FAILSAFE_HOVER):
                self._last_event = f"takeoff_first({self._mode.value})"
                self._publish_immediate()
                return False, self._last_event

            # Block re-enabling AUTO if battery/temperature warning is currently active
            if self._last_tel is not None:
                if self._last_tel.battery_pct <= self.cfg.warn_battery_pct:
                    self._last_event = f"auto_blocked_low_bat({self._last_tel.battery_pct}%)"
                    self._publish_immediate(("warn_tello_battery",))
                    return False, self._last_event
                if self._last_tel.temph_c >= self.cfg.warn_temp_c:
                    self._last_event = f"auto_blocked_hot({self._last_tel.temph_c}C)"
                    self._publish_immediate(("warn_tello_temp",))
                    return False, self._last_event

            dec = self._last_decision
            if dec is None or dec.mode != SafetyMode.NOMINAL:
                mode_str = dec.mode.value if dec is not None else "NO_FRAME"
                self._last_event = f"auto_blocked_safety({mode_str})"
                self._publish_immediate(("auto_blocked_not_nominal",))
                return False, self._last_event
            if dec.validated_state.status != TargetStatus.LOCKED:
                self._last_event = f"auto_blocked_target({dec.validated_state.status.value})"
                self._publish_immediate(("auto_blocked_target_not_locked",))
                return False, self._last_event

            self._manual_rc = ZERO_RC
            self._last_rc = ZERO_RC
            self._auto_resume_deadline_ns = None
            self._resume_locked_streak = 0
            self._reset_derivatives()
            self._mode = FlightMode.AUTO_FOLLOW
            self._last_event = f"auto_follow_on({self._stage.label})"
            self._publish_immediate()
            return True, self._last_event

    def request_land(self, reason: str = "operator_land") -> tuple[bool, str]:
        """Unconditionally requests controlled landing (NEVER ignored even if FSM thinks ground)."""
        with self._lock:
            self._manual_rc = ZERO_RC
            self._last_rc = ZERO_RC
            self._auto_resume_deadline_ns = None
            self._resume_locked_streak = 0
            self._reset_derivatives()
            if self._mode != FlightMode.EMERGENCY:
                self._mode = FlightMode.LANDING
            self._last_event = reason
            self._publish_immediate((reason,))
            return True, reason

    def mark_landed(self, reason: str = "landed_disarmed") -> None:
        with self._lock:
            self._manual_rc = ZERO_RC
            self._last_rc = ZERO_RC
            self._auto_land_requested = False
            self._link_lost_since_ns = None
            if self._mode != FlightMode.EMERGENCY:
                self._mode = FlightMode.DISARMED_GROUND
            self._last_event = reason
            self._publish_immediate()

    def request_emergency(self, reason: str = "operator_estop") -> tuple[bool, str]:
        with self._lock:
            self._manual_rc = ZERO_RC
            self._last_rc = ZERO_RC
            self._reset_derivatives()
            self._mode = FlightMode.EMERGENCY
            self._last_event = reason
            self._publish_immediate((reason,))
            return True, reason

    def set_stage(self, stage: int) -> tuple[bool, str]:
        with self._lock:
            if stage not in (1, 2, 3):
                return False, f"Invalid stage {stage}"
            new_stage = FlightStage(stage)
            old_stage = self._stage
            self._stage = new_stage
            # Upgrading to more degrees of freedom during AUTO drops safely to MANUAL_HOVER
            if new_stage.value > old_stage.value and self._mode == FlightMode.AUTO_FOLLOW:
                self._mode = FlightMode.MANUAL_HOVER
                self._last_rc = ZERO_RC
                self._reset_derivatives()
                self._last_event = f"stage_{new_stage.label}_hover_confirm"
            else:
                self._last_event = f"stage_set_{new_stage.label}"
            self._publish_immediate()
            return True, self._last_event

    def set_manual_nudge(
        self,
        lr: int = 0,
        fb: int = 0,
        ud: int = 0,
        yaw: int = 0,
        source: str = "mouse_pad",
    ) -> RCCommand:
        """Deadman manual override: non-zero immediately preempts AUTO; zero stops immediately."""
        with self._lock:
            clamped = RCCommand(
                lr=_clamp_int(lr, self.cfg.manual_rc_speed),
                fb=_clamp_int(fb, self.cfg.manual_rc_speed),
                ud=_clamp_int(ud, self.cfg.manual_rc_speed),
                yaw=_clamp_int(yaw, self.cfg.manual_yaw_speed),
            )
            self._manual_rc = clamped
            if not clamped.is_zero():
                if self._mode in (FlightMode.AUTO_FOLLOW, FlightMode.FAILSAFE_HOVER):
                    self._mode = FlightMode.MANUAL_HOVER
                    self._reset_derivatives()
                if self._mode == FlightMode.MANUAL_HOVER:
                    self._last_rc = clamped
                    self._last_event = f"manual_override({source})"
            else:
                if self._mode == FlightMode.MANUAL_HOVER:
                    self._last_rc = ZERO_RC
                    self._last_event = f"manual_release({source})"
            self._publish_immediate()
            return self._last_rc

    def calibrate_target_distance(self) -> tuple[bool, str]:
        """Captures current LOCKED target box diagonal as stand-off `d_target` (1-click)."""
        with self._lock:
            dec = self._last_decision
            d = self._last_d_norm
            if dec is None or dec.validated_state.status != TargetStatus.LOCKED or d is None:
                self._last_event = "set_dist_need_locked_target"
                self._publish_immediate()
                return False, self._last_event
            if d < self.cfg.d_min_valid:
                self._last_event = f"target_too_far(d={d:.3f}<{self.cfg.d_min_valid:.3f})"
                self._publish_immediate()
                return False, self._last_event

            self.d_target = round(max(self.cfg.d_min_valid, min(0.85, float(d))), 3)
            self.d_brake = round(min(0.92, max(self.d_target + 0.10, self.d_target * 1.35)), 3)
            self._last_event = f"dist_locked(t={self.d_target:.3f},b={self.d_brake:.3f})"
            self._publish_immediate()
            return True, self._last_event

    # ------------------------------------------------------------------
    # Control Law & Failsafe Watchdog
    # ------------------------------------------------------------------

    def _effective_height_cm(self, telemetry: Optional[TelemetrySnapshot]) -> Optional[int]:
        if telemetry is None:
            return None
        if telemetry.height_cm > 0:
            return int(telemetry.height_cm)
        if telemetry.tof_cm >= 20:
            return int(telemetry.tof_cm)
        return int(telemetry.height_cm)

    def _check_hardware_failsafes(
        self,
        telemetry: Optional[TelemetrySnapshot],
        t_ns: int,
        reasons: list[str],
    ) -> tuple[bool, bool]:
        """Returns `(trigger_failsafe_hover, trigger_auto_land)`."""
        if not self.is_airborne():
            self._link_lost_since_ns = None
            return False, False

        trigger_hover = False
        trigger_land = False
        link_bad = False

        if telemetry is not None:
            tel_age_s = max(0.0, (t_ns - telemetry.rx_ns) / 1e9)
            if tel_age_s > 1.5:
                reasons.append(f"telemetry_link_lost({tel_age_s:.1f}s)")
                trigger_hover = True
                link_bad = True
            if telemetry.temph_c >= self.cfg.critical_temp_c:
                reasons.append(f"critical_tello_temp({telemetry.temph_c}C)")
                trigger_land = True
            elif telemetry.temph_c >= self.cfg.warn_temp_c:
                reasons.append(f"warn_tello_temp({telemetry.temph_c}C)")
                trigger_hover = True

            if telemetry.battery_pct <= self.cfg.critical_battery_pct:
                reasons.append(f"critical_tello_battery({telemetry.battery_pct}%)")
                trigger_land = True
            elif telemetry.battery_pct <= self.cfg.warn_battery_pct:
                reasons.append(f"warn_tello_battery({telemetry.battery_pct}%)")
                trigger_hover = True

        if self._last_frame_ns is not None:
            vid_age_s = max(0.0, (t_ns - self._last_frame_ns) / 1e9)
            if vid_age_s > self.cfg.video_halt_s:
                reasons.append(f"video_timeout({vid_age_s:.1f}s)")
                trigger_hover = True
                link_bad = True

        if link_bad:
            if self._link_lost_since_ns is None:
                self._link_lost_since_ns = t_ns
            lost_dur_s = (t_ns - self._link_lost_since_ns) / 1e9
            if lost_dur_s >= self.cfg.link_autoland_s:
                reasons.append(f"link_loss_autoland({lost_dur_s:.1f}s)")
                trigger_land = True
        else:
            self._link_lost_since_ns = None

        return trigger_hover, trigger_land

    def _compute_raw_auto_rc(
        self,
        decision: SafetyDecision,
        telemetry: Optional[TelemetrySnapshot],
        t_ns: int,
        reasons: list[str],
        all_tracks: Optional[tuple[Track, ...]] = None,
    ) -> tuple[RCCommand, Optional[float], bool, str, bool]:
        """Computes stage-gated PD auto command.

        Returns `(raw_rc, d_norm, proximity_brake_active, geofence_clamped, flight_halt)`.
        """
        st = decision.validated_state
        d_norm: Optional[float] = None
        if st.bbox_smooth_xyxy is not None:
            x1, y1, x2, y2 = st.bbox_smooth_xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            d_norm = math.hypot(w, h) / max(1.0, self.frame_diag)

        # ISS-004: Multi-Object Proximity Shield — brake if ANY confirmed non-giant track enters d_brake
        shield_d = 0.0
        if self.cfg.multi_target_proximity_shield and all_tracks:
            min_c = max(0.45, float(self.cfg.multi_target_shield_min_conf))
            frame_area = float(max(1, self.frame_w * self.frame_h))
            for trk in all_tracks:
                if trk.track_id == st.track_id:
                    continue
                if trk.time_since_update != 0 or trk.hits < 3 or trk.score < min_c:
                    continue
                area_ratio = (trk.width * trk.height) / frame_area
                if area_ratio > 0.48:
                    # Reject giant indoor wall/person background FPs (e.g. 231152 f=1905)
                    continue
                td = trk.diag / max(1.0, self.frame_diag)
                if td > shield_d:
                    shield_d = td

        eff_prox_d = max(d_norm or 0.0, shield_d)
        proximity_brake = bool(
            (d_norm is not None and d_norm >= self.d_brake)
            or (shield_d >= self.d_brake)
        )
        if proximity_brake:
            if d_norm is not None and d_norm >= self.d_brake:
                reasons.append(f"proximity_brake(d={d_norm:.3f}>={self.d_brake:.2f})")
            else:
                reasons.append(f"multi_target_proximity_shield(d={shield_d:.3f}>={self.d_brake:.2f})")

        # ISS-002: Optional IMU-bounded exit-direction yaw recovery (strictly opt-in, yaw-only)
        if (
            self._mode == FlightMode.AUTO_FOLLOW
            and self.cfg.exit_recovery_enabled
            and st.status == TargetStatus.EXIT_BOUNDARY
            and decision.frame_age_ms <= self.cfg.stale_halt_ms
        ):
            if self._exit_rec_start_ns is None:
                vx_exit = st.exit_direction_xy[0] if st.exit_direction_xy is not None else 0.0
                if abs(vx_exit) >= self.cfg.exit_recovery_min_vel_px_s:
                    self._exit_rec_start_ns = t_ns
                    self._exit_rec_start_yaw_deg = (
                        float(telemetry.yaw_deg) if telemetry is not None else None
                    )
                    self._exit_rec_dir = 1 if vx_exit > 0.0 else -1
            if self._exit_rec_start_ns is not None and self._exit_rec_dir != 0:
                elapsed_s = (t_ns - self._exit_rec_start_ns) / 1e9
                dyaw_deg = 0.0
                if telemetry is not None and self._exit_rec_start_yaw_deg is not None:
                    dyaw_deg = abs(
                        ((float(telemetry.yaw_deg) - self._exit_rec_start_yaw_deg + 180.0) % 360.0)
                        - 180.0
                    )
                if (
                    elapsed_s <= self.cfg.exit_recovery_max_s
                    and dyaw_deg <= self.cfg.exit_recovery_max_yaw_deg
                ):
                    yaw_pan = _clamp_int(
                        self._exit_rec_dir * abs(self.cfg.exit_recovery_yaw_rc),
                        self.cfg.max_yaw,
                    )
                    reasons.append(f"exit_recovery_pan({elapsed_s:.2f}s,dyaw={dyaw_deg:.1f}deg)")
                    return RCCommand(lr=0, fb=0, ud=0, yaw=yaw_pan), d_norm, proximity_brake, "", False

        flight_halt = (
            decision.mode == SafetyMode.SAFE_HALT
            or st.status in (TargetStatus.OCCLUDED, TargetStatus.LOST, TargetStatus.EXIT_BOUNDARY)
            or st.center_norm_xy is None
            or decision.frame_age_ms > self.cfg.stale_halt_ms
        )
        if flight_halt:
            if decision.frame_age_ms > self.cfg.stale_halt_ms:
                reasons.append(f"flight_stale_halt({decision.frame_age_ms:.0f}ms)")
            if st.status in (TargetStatus.OCCLUDED, TargetStatus.LOST, TargetStatus.EXIT_BOUNDARY):
                reasons.append(f"target_{st.status.value.lower()}")
            self._reset_derivatives()
            return ZERO_RC, d_norm, proximity_brake, "", True

        # Active target visible again -> clear any exit-recovery state
        self._exit_rec_start_ns = None
        self._exit_rec_start_yaw_deg = None
        self._exit_rec_dir = 0

        # Brief-blur short-coasting continuity: for 1..short_coast_frames pure blur misses
        # (no stale frame, no Pi throttle, no jump), keep yaw/ud tracking authority while
        # still forbidding forward fb > 0!
        is_pure_short_coast = (
            st.status == TargetStatus.COASTING
            and self.cfg.short_coast_frames > 0
            and 1 <= int(st.missed_frames) <= int(self.cfg.short_coast_frames)
            and all(r == "target_coasting" for r in decision.reasons)
        )
        flight_degraded = (
            (decision.mode == SafetyMode.DEGRADED and not is_pure_short_coast)
            or (st.status == TargetStatus.COASTING and not is_pure_short_coast)
        )
        gain_scale = self.cfg.degraded_gain_scale if flight_degraded else 1.0
        if flight_degraded:
            reasons.append("degraded_gain_50pct")
        elif is_pure_short_coast:
            reasons.append("short_coast_hold_yaw_ud")

        assert st.center_norm_xy is not None
        ex = float(st.center_norm_xy[0])      # + right -> +yaw (CW)
        e_alt = -float(st.center_norm_xy[1])  # + target above center -> +ud (UP)
        use_log_d = bool(self.cfg.use_log_depth)
        if d_norm is not None:
            if use_log_d:
                ed = math.log(max(1e-3, self.d_target) / max(self.cfg.d_min_valid, d_norm))
            else:
                ed = self.d_target - d_norm
        else:
            ed = 0.0

        # Reset derivative history on track ID switch or large time gap
        if (
            self._prev_track_id is not None and st.track_id != self._prev_track_id
        ) or (
            self._prev_step_ns is not None and (t_ns - self._prev_step_ns) > 350_000_000
        ):
            self._reset_derivatives()
        self._prev_track_id = st.track_id

        if st.status == TargetStatus.LOCKED and not flight_degraded:
            self._locked_streak += 1
        else:
            self._locked_streak = 0

        if self._prev_step_ns is not None and self._prev_ex is not None:
            dt_s = max(0.01, min(0.25, (t_ns - self._prev_step_ns) / 1e9))
            a = max(0.05, min(1.0, self.cfg.deriv_alpha))
            raw_dex = (ex - self._prev_ex) / dt_s
            raw_de_alt = (e_alt - (self._prev_e_alt or 0.0)) / dt_s
            raw_ded = (ed - (self._prev_ed or 0.0)) / dt_s
            self._dex_filt = a * raw_dex + (1.0 - a) * self._dex_filt
            self._de_alt_filt = a * raw_de_alt + (1.0 - a) * self._de_alt_filt
            self._ded_filt = a * raw_ded + (1.0 - a) * self._ded_filt
        else:
            self._dex_filt = 0.0
            self._de_alt_filt = 0.0
            self._ded_filt = 0.0

        self._prev_ex = ex
        self._prev_e_alt = e_alt
        self._prev_ed = ed
        self._prev_step_ns = t_ns

        # Bounded predictive velocity feedforward (compensates Wi-Fi + vision transport lag)
        lead_x = 0.0
        lead_alt = 0.0
        if (
            self.cfg.lead_time_s > 0.0
            and not flight_degraded
            and st.status == TargetStatus.LOCKED
            and self._locked_streak >= max(1, int(self.cfg.lead_min_locked_frames))
        ):
            vx_norm = float(st.velocity_px_s[0]) / max(1.0, 0.5 * self.frame_w)
            vy_norm = float(st.velocity_px_s[1]) / max(1.0, 0.5 * self.frame_h)
            max_l = max(0.0, float(self.cfg.max_lead_norm))
            lead_x = max(-max_l, min(max_l, float(self.cfg.lead_time_s) * vx_norm))
            lead_alt = max(-max_l, min(max_l, -float(self.cfg.lead_time_s) * vy_norm))
        ex_ctrl = max(-1.2, min(1.2, ex + lead_x))
        e_alt_ctrl = max(-1.2, min(1.2, e_alt + lead_alt))

        use_cont = bool(self.cfg.use_continuous_deadband)
        anti_rev = bool(self.cfg.anti_reversal_clamp)
        exit_ratio = float(self.cfg.hysteresis_exit_ratio)

        # 1. Yaw axis (Stage 1, 2, 3)
        if use_cont:
            # Gate Schmitt deadzone strictly on real position error `ex` so velocity noise
            # never wakes a quiet hover; apply anti-reversal clamp so lead/D never kicks opposite!
            self._yaw_active = self._schmitt_active(
                self._yaw_active, abs(ex), self.cfg.deadzone_x, exit_ratio
            )
            if not self._yaw_active:
                yaw_cmd = 0
            else:
                dz_exit_x = self.cfg.deadzone_x * max(0.2, min(1.0, exit_ratio))
                yaw_cmd = self._continuous_axis_cmd(
                    err=ex,
                    d_err=self._dex_filt,
                    dz_exit=dz_exit_x,
                    deadband_offset=self.cfg.deadband_offset_yaw,
                    kp=self.cfg.kp_yaw,
                    kd=self.cfg.kd_yaw,
                    edge_boost=self.cfg.edge_boost_yaw,
                    gain_scale=gain_scale,
                    max_limit=self.cfg.max_yaw,
                    lead_err=lead_x,
                    anti_reversal=anti_rev,
                )
        else:
            if abs(ex) < self.cfg.deadzone_x:
                yaw_cmd = 0
            else:
                yaw_val = (self.cfg.kp_yaw * ex_ctrl + self.cfg.kd_yaw * self._dex_filt) * gain_scale
                yaw_cmd = _clamp_int(yaw_val, self.cfg.max_yaw)
                min_y = int(max(0, self.cfg.min_effective_yaw))
                if yaw_cmd != 0 and abs(yaw_cmd) < min_y and not flight_degraded:
                    yaw_cmd = min_y if yaw_cmd > 0 else -min_y

        # 2. Altitude `ud` axis (Stage 2, 3 — locked 0 in Stage 1)
        geofence_clamped = ""
        if self._stage.value >= FlightStage.YAW_ALT.value:
            if use_cont:
                self._ud_active = self._schmitt_active(
                    self._ud_active, abs(e_alt), self.cfg.deadzone_y, exit_ratio
                )
                if not self._ud_active:
                    ud_cmd = 0
                else:
                    dz_exit_y = self.cfg.deadzone_y * max(0.2, min(1.0, exit_ratio))
                    ud_cmd = self._continuous_axis_cmd(
                        err=e_alt,
                        d_err=self._de_alt_filt,
                        dz_exit=dz_exit_y,
                        deadband_offset=self.cfg.deadband_offset_ud,
                        kp=self.cfg.kp_alt,
                        kd=self.cfg.kd_alt,
                        edge_boost=self.cfg.edge_boost_alt,
                        gain_scale=gain_scale,
                        max_limit=self.cfg.max_ud,
                        lead_err=lead_alt,
                        anti_reversal=anti_rev,
                    )
            else:
                if abs(e_alt) < self.cfg.deadzone_y:
                    ud_cmd = 0
                else:
                    ud_val = (
                        self.cfg.kp_alt * e_alt_ctrl + self.cfg.kd_alt * self._de_alt_filt
                    ) * gain_scale
                    ud_cmd = _clamp_int(ud_val, self.cfg.max_ud)
                    min_u = int(max(0, self.cfg.min_effective_ud))
                    if ud_cmd != 0 and abs(ud_cmd) < min_u and not flight_degraded:
                        ud_cmd = min_u if ud_cmd > 0 else -min_u

            h_cm = self._effective_height_cm(telemetry)
            if h_cm is not None:
                if h_cm >= self.cfg.h_max_cm and ud_cmd > 0:
                    ud_cmd = 0
                    geofence_clamped = "h_max"
                    reasons.append(f"geofence_h_max({h_cm}cm)")
                elif 0 < h_cm <= self.cfg.h_min_cm and ud_cmd < 0:
                    ud_cmd = 0
                    geofence_clamped = "h_min"
                    reasons.append(f"geofence_h_min({h_cm}cm)")
        else:
            self._ud_active = False
            ud_cmd = 0

        # 3. Stand-off Forward/Back `fb` axis (Stage 3 ONLY — locked 0 in Stage 1 & 2)
        fb_cmd = 0
        if self._stage == FlightStage.FOLLOW_3DOF:
            if proximity_brake:
                # Active stand-off retreat: forbid forward, gently back away
                self._fb_active = True
                brake_err = self.d_target - eff_prox_d
                brake_val = min(-6.0, self.cfg.kp_dist * brake_err)
                fb_cmd = max(-abs(self.cfg.max_brake_fb), min(0, int(round(brake_val))))
            elif flight_degraded or st.status != TargetStatus.LOCKED:
                self._fb_active = False
                fb_cmd = 0
            elif d_norm is None or d_norm < self.cfg.d_min_valid:
                self._fb_active = False
                fb_cmd = 0
            else:
                dz_d = self.cfg.deadzone_log_depth if use_log_d else self.cfg.deadzone_diag
                kp_d = self.cfg.kp_log_dist if use_log_d else self.cfg.kp_dist
                kd_d = self.cfg.kd_log_dist if use_log_d else self.cfg.kd_dist
                if use_cont:
                    self._fb_active = self._schmitt_active(
                        self._fb_active, abs(ed), dz_d, exit_ratio
                    )
                    if not self._fb_active:
                        fb_val = 0.0
                    else:
                        dz_exit_d = dz_d * max(0.2, min(1.0, exit_ratio))
                        fb_val = float(
                            self._continuous_axis_cmd(
                                err=ed,
                                d_err=self._ded_filt,
                                dz_exit=dz_exit_d,
                                deadband_offset=self.cfg.deadband_offset_fb,
                                kp=kp_d,
                                kd=kd_d,
                                edge_boost=self.cfg.edge_boost_dist,
                                gain_scale=1.0,
                                max_limit=self.cfg.max_fb,
                                lead_err=0.0,
                                anti_reversal=anti_rev,
                            )
                        )
                else:
                    if abs(ed) < dz_d:
                        fb_val = 0.0
                    else:
                        fb_val = kp_d * ed + kd_d * self._ded_filt

                # Smooth centering taper for forward motion (never advances when far off center)
                if fb_val > 0.0:
                    off_ratio = max(
                        abs(ex) / max(1e-3, self.cfg.fb_center_gate_x),
                        abs(e_alt) / max(1e-3, self.cfg.fb_center_gate_y),
                    )
                    if off_ratio >= 1.0:
                        fb_val = 0.0
                        reasons.append("fb_blocked_off_center")
                    else:
                        taper_start = max(0.0, min(0.95, float(self.cfg.fb_center_taper_ratio)))
                        if off_ratio > taper_start:
                            taper_scale = (1.0 - off_ratio) / max(1e-3, 1.0 - taper_start)
                            fb_val *= taper_scale

                fb_cmd = _clamp_int(fb_val, self.cfg.max_fb)
                if not use_cont:
                    min_f = int(max(0, self.cfg.min_effective_fb))
                    if fb_cmd != 0 and abs(fb_cmd) < min_f:
                        fb_cmd = min_f if fb_cmd > 0 else -min_f
        else:
            self._fb_active = False

        # Lateral `lr` is strictly locked to 0 in autonomous visual servoing
        lr_cmd = 0
        return RCCommand(lr=lr_cmd, fb=fb_cmd, ud=ud_cmd, yaw=yaw_cmd), d_norm, proximity_brake, geofence_clamped, False

    def step(
        self,
        decision: SafetyDecision,
        telemetry: Optional[TelemetrySnapshot] = None,
        now_t_ns: Optional[int] = None,
        all_tracks: Optional[tuple[Track, ...]] = None,
    ) -> FlightControlSnapshot:
        """Evaluates one perception frame and produces the safe RC output."""
        t_ns = now_ns() if now_t_ns is None else int(now_t_ns)
        with self._lock:
            self._last_frame_ns = t_ns
            if telemetry is not None:
                self._last_tel = telemetry
            self._last_decision = decision

            reasons = list(decision.reasons)
            raw_auto_rc, d_norm, prox_brake, geofence, flight_halt = self._compute_raw_auto_rc(
                decision, telemetry or self._last_tel, t_ns, reasons, all_tracks=all_tracks
            )
            self._last_d_norm = d_norm

            hw_hover, hw_land = self._check_hardware_failsafes(
                telemetry or self._last_tel, t_ns, reasons
            )

            if hw_land and self.is_airborne():
                self._mode = FlightMode.LANDING
                self._manual_rc = ZERO_RC
                self._last_rc = ZERO_RC
                self._auto_resume_deadline_ns = None
                self._resume_locked_streak = 0
                self._auto_land_requested = True
                self._last_event = "failsafe_auto_land"
            elif hw_hover and self._mode in (FlightMode.AUTO_FOLLOW, FlightMode.FAILSAFE_HOVER):
                # Hardware/battery/temp/link failsafe ALWAYS latches (no auto-resume!)
                self._mode = FlightMode.FAILSAFE_HOVER
                self._last_rc = ZERO_RC
                self._auto_resume_deadline_ns = None
                self._resume_locked_streak = 0
                self._last_event = "failsafe_hover_hw_latched"
            elif flight_halt and self._mode == FlightMode.AUTO_FOLLOW:
                # Target briefly occluded/lost: brake immediately to rc(0,0,0,0), allow
                # automatic resume if target re-locks cleanly within auto_resume_max_lost_s.
                self._mode = FlightMode.FAILSAFE_HOVER
                self._last_rc = ZERO_RC  # Instant brake — bypass slew-rate!
                self._resume_locked_streak = 0
                target_only_loss = (
                    decision.validated_state.status
                    in (TargetStatus.OCCLUDED, TargetStatus.LOST, TargetStatus.EXIT_BOUNDARY)
                    and decision.frame_age_ms <= self.cfg.stale_halt_ms
                )
                if self.cfg.auto_resume_max_lost_s > 0.0 and target_only_loss:
                    self._auto_resume_deadline_ns = t_ns + int(
                        self.cfg.auto_resume_max_lost_s * 1e9
                    )
                    self._last_event = "failsafe_hover_waiting_relock"
                else:
                    self._auto_resume_deadline_ns = None
                    self._last_event = "failsafe_hover_halt"
            elif self._mode == FlightMode.FAILSAFE_HOVER and self._auto_resume_deadline_ns is not None:
                if t_ns > self._auto_resume_deadline_ns:
                    self._auto_resume_deadline_ns = None
                    self._resume_locked_streak = 0
                    self._last_event = "failsafe_hover_latched_timeout"
                elif (
                    not flight_halt
                    and decision.mode == SafetyMode.NOMINAL
                    and decision.validated_state.status == TargetStatus.LOCKED
                ):
                    self._resume_locked_streak += 1
                    if self._resume_locked_streak >= max(1, int(self.cfg.auto_resume_confirm_frames)):
                        self._mode = FlightMode.AUTO_FOLLOW
                        self._auto_resume_deadline_ns = None
                        self._resume_locked_streak = 0
                        self._last_rc = ZERO_RC
                        self._reset_derivatives()
                        self._last_event = f"auto_resumed({self._stage.label})"
                else:
                    self._resume_locked_streak = 0
                if self._mode != FlightMode.AUTO_FOLLOW:
                    self._last_rc = ZERO_RC

            if self._mode == FlightMode.AUTO_FOLLOW and not hw_land and not hw_hover and not flight_halt:
                # Apply smooth slew-rate limiting (except immediate forward brake on proximity)
                slew = max(1, int(self.cfg.slew_rate_per_tick))
                lr_out = 0
                if prox_brake and raw_auto_rc.fb <= 0 and self._last_rc.fb > 0:
                    fb_out = raw_auto_rc.fb
                else:
                    fb_out = _slew_int(self._last_rc.fb, raw_auto_rc.fb, slew)
                ud_out = _slew_int(self._last_rc.ud, raw_auto_rc.ud, slew)
                yaw_out = _slew_int(self._last_rc.yaw, raw_auto_rc.yaw, slew)
                self._last_rc = RCCommand(lr=lr_out, fb=fb_out, ud=ud_out, yaw=yaw_out)
            elif self._mode == FlightMode.MANUAL_HOVER:
                self._last_rc = self._manual_rc
            else:
                self._last_rc = ZERO_RC

            snap = FlightControlSnapshot(
                mode=self._mode,
                stage=self._stage,
                armed=self.armed,
                dry_run=self.dry_run,
                rc=self._last_rc,
                raw_auto_rc=raw_auto_rc,
                manual_override_active=not self._manual_rc.is_zero(),
                d_norm=d_norm,
                d_target=self.d_target,
                d_brake=self.d_brake,
                proximity_brake_active=prox_brake,
                geofence_clamped=geofence,
                auto_land_requested=self._auto_land_requested,
                reasons=tuple(reasons),
                last_event=self._last_event,
            )
            self._latest_snapshot = snap
            return snap

    def watchdog_tick(
        self,
        telemetry: Optional[TelemetrySnapshot] = None,
        now_t_ns: Optional[int] = None,
    ) -> FlightControlSnapshot:
        """Called periodically even when no video frames arrive (detects video/link loss)."""
        t_ns = now_ns() if now_t_ns is None else int(now_t_ns)
        with self._lock:
            if telemetry is not None:
                self._last_tel = telemetry
            reasons: list[str] = []
            hw_hover, hw_land = self._check_hardware_failsafes(self._last_tel, t_ns, reasons)
            if hw_land and self.is_airborne():
                self._mode = FlightMode.LANDING
                self._manual_rc = ZERO_RC
                self._last_rc = ZERO_RC
                self._auto_resume_deadline_ns = None
                self._resume_locked_streak = 0
                self._auto_land_requested = True
                self._last_event = "watchdog_auto_land"
            elif hw_hover and self._mode in (FlightMode.AUTO_FOLLOW, FlightMode.FAILSAFE_HOVER):
                self._mode = FlightMode.FAILSAFE_HOVER
                self._last_rc = ZERO_RC
                self._auto_resume_deadline_ns = None
                self._resume_locked_streak = 0
                self._last_event = "watchdog_failsafe_hover"
            elif self._mode == FlightMode.MANUAL_HOVER:
                self._last_rc = self._manual_rc
            elif self._mode != FlightMode.AUTO_FOLLOW:
                self._last_rc = ZERO_RC
            return self._publish_immediate(tuple(reasons))
