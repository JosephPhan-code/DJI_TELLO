"""One-Euro Filter (Casiez et al., CHI 2012) & Primary Airborne Drone State Estimator.

Key architecture rules:
1. Smooths output `(cx, cy, w, h)` with 1-Euro Filter AFTER tracking — never feeds
   smoothed boxes back into the tracker Kalman state (prevents phase-lag oscillation).
2. Uses airborne monocular pinhole diagonal proxy (`Z = f * D_drone / d_px`) rather than
   ground-plane intersection (invalid for airborne drones).
3. Implements strict hysteresis state machine: LOCKED -> COASTING -> OCCLUDED -> EXIT_BOUNDARY -> LOST.
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from tello_tracker.config import EstimationConfig
from tello_tracker.timing import now_ns
from tello_tracker.tracker.appearance import appearance_similarity
from tello_tracker.types import TargetState, TargetStatus, Track, TrackList


class OneEuroFilter:
    """Adaptive low-pass filter eliminating stationary jitter with minimal motion lag."""

    def __init__(
        self, min_cutoff_hz: float = 1.0, beta: float = 0.02, d_cutoff_hz: float = 1.0
    ) -> None:
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev_s: Optional[float] = None

    @staticmethod
    def _alpha(cutoff_hz: float, dt_s: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff_hz))
        return 1.0 / (1.0 + tau / max(1e-5, dt_s))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev_s = None

    def filter(self, value: float, timestamp_s: float) -> float:
        if self._x_prev is None or self._t_prev_s is None:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev_s = float(timestamp_s)
            return float(value)

        dt_s = max(1e-4, float(timestamp_s) - self._t_prev_s)
        dx = (float(value) - self._x_prev) / dt_s
        a_d = self._alpha(self.d_cutoff_hz, dt_s)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff_hz + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt_s)
        x_hat = a * float(value) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev_s = float(timestamp_s)
        return x_hat


class TargetStateEstimator:
    """Selects primary drone track, smooths coordinates, estimates velocity & distance."""

    def __init__(self, cfg: EstimationConfig, frame_w: int = 960, frame_h: int = 720) -> None:
        self.cfg = cfg
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.primary_track_id: Optional[int] = None
        self._manual_lock_active: bool = False
        self._last_vel_px_s: tuple[float, float] = (0.0, 0.0)
        self._last_center_xy: Optional[tuple[float, float]] = None
        self._last_rx_ns: Optional[int] = None
        self._missed_frames = 0
        self._last_tracks: tuple[Track, ...] = ()

        self._f_cx = OneEuroFilter(cfg.pos_min_cutoff_hz, cfg.pos_beta, cfg.d_cutoff_hz)
        self._f_cy = OneEuroFilter(cfg.pos_min_cutoff_hz, cfg.pos_beta, cfg.d_cutoff_hz)
        self._f_w = OneEuroFilter(cfg.size_min_cutoff_hz, cfg.size_beta, cfg.d_cutoff_hz)
        self._f_h = OneEuroFilter(cfg.size_min_cutoff_hz, cfg.size_beta, cfg.d_cutoff_hz)

    def _reset_filters(self) -> None:
        self._f_cx.reset()
        self._f_cy.reset()
        self._f_w.reset()
        self._f_h.reset()

    def lock_track_id(self, track_id: Optional[int]) -> tuple[bool, str]:
        """Operator Click-to-Lock / Switch primary target ID (ISS-004)."""
        if track_id is None:
            self._manual_lock_active = False
            return True, "target_auto_select"
        tid = int(track_id)
        if tid != self.primary_track_id:
            self.primary_track_id = tid
            self._reset_filters()
        self._manual_lock_active = True
        return True, f"target_locked(ID:{tid})"

    def select_track_at_pixel(
        self, x: float, y: float, tracks: Optional[tuple[Track, ...]] = None, max_dist_px: float = 65.0
    ) -> tuple[bool, str]:
        """Selects and locks the track whose bbox contains `(x, y)` or nearest center within `max_dist_px`."""
        pool = tracks if tracks is not None else self._last_tracks
        if not pool:
            return False, "no_tracks_to_lock"
        inside = [t for t in pool if t.x1 <= x <= t.x2 and t.y1 <= y <= t.y2]
        if inside:
            chosen = min(inside, key=lambda t: t.width * t.height)
            return self.lock_track_id(chosen.track_id)
        nearest = min(pool, key=lambda t: math.hypot(t.cx - x, t.cy - y))
        if math.hypot(nearest.cx - x, nearest.cy - y) <= max_dist_px:
            return self.lock_track_id(nearest.track_id)
        return False, "click_missed_target"

    def _select_primary_track(self, tracks: tuple[Track, ...]) -> Optional[Track]:
        if not tracks:
            return None
        cx0, cy0 = 0.5 * self.frame_w, 0.5 * self.frame_h
        if self.primary_track_id is not None:
            current = next((t for t in tracks if t.track_id == self.primary_track_id), None)
            if current is not None:
                # ISS-003 + ISS-004: Spatially & appearance-gated Zombie Primary Track Handover.
                miss_thresh = max(1, int(self.cfg.zombie_handover_miss_frames))
                is_zombie = (
                    current.time_since_update >= miss_thresh
                    or (current.time_since_update >= 1 and self._near_border(current.cx, current.cy))
                )
                if not is_zombie:
                    return current

                ref_x, ref_y = self._last_center_xy if self._last_center_xy is not None else (current.cx, current.cy)
                max_jump_px = float(self.cfg.zombie_handover_max_dist_ratio) * float(max(1, self.frame_w))
                multi_present = len(tracks) >= 2
                p_hits = max(1, int(self.cfg.zombie_handover_persistent_hits))
                p_conf = float(self.cfg.zombie_handover_persistent_conf)
                min_app = float(self.cfg.zombie_handover_min_appearance_sim)

                live_alts = []
                for t in tracks:
                    if t.track_id == current.track_id or t.time_since_update != 0:
                        continue
                    conf_ok = (t.score >= self.cfg.zombie_handover_min_conf) or (
                        t.hits >= p_hits and t.score >= p_conf
                    )
                    if not conf_ok:
                        continue
                    dist_px = math.hypot(t.cx - ref_x, t.cy - ref_y)
                    if multi_present or self._manual_lock_active:
                        if dist_px > max_jump_px:
                            continue
                        if current.appearance is not None and t.appearance is not None:
                            if appearance_similarity(current.appearance, t.appearance) < min_app:
                                continue
                    live_alts.append(t)

                if not live_alts:
                    return current
                best_alt = min(
                    live_alts,
                    key=lambda t: (
                        0 if t.hits >= 2 else 1,
                        math.hypot(t.cx - ref_x, t.cy - ref_y) / max(1.0, float(self.frame_w))
                        - 0.35 * t.score,
                    ),
                )
                self.primary_track_id = best_alt.track_id
                self._reset_filters()
                return best_alt

        # Prefer actively observed (time_since_update == 0) track closest to frame center
        active = [t for t in tracks if t.time_since_update == 0]
        pool = active if active else list(tracks)
        best = min(
            pool,
            key=lambda t: (
                math.hypot(t.cx - cx0, t.cy - cy0) / max(1.0, float(self.frame_w))
                - 0.25 * t.score
            ),
        )
        if best.track_id != self.primary_track_id:
            self.primary_track_id = best.track_id
            self._reset_filters()
        return best

    def _near_border(self, cx: float, cy: float) -> bool:
        m = self.cfg.exit_border_margin_ratio
        return (
            cx < m * self.frame_w
            or cx > (1.0 - m) * self.frame_w
            or cy < m * self.frame_h
            or cy > (1.0 - m) * self.frame_h
        )

    def update(self, track_list: TrackList) -> TargetState:
        t0 = now_ns()
        self._last_tracks = track_list.tracks
        primary = self._select_primary_track(track_list.tracks)
        ts_s = track_list.rx_ns / 1e9

        if primary is None:
            self._missed_frames += 1
            self.primary_track_id = None
            self._reset_filters()
            exit_dir = None
            status = TargetStatus.LOST
            if self._last_center_xy is not None and self._near_border(*self._last_center_xy):
                status = TargetStatus.EXIT_BOUNDARY
                exit_dir = self._last_vel_px_s
            return TargetState(
                frame_id=track_list.frame_id,
                frame_rx_ns=track_list.rx_ns,
                state_ready_ns=now_ns(),
                status=status,
                track_id=None,
                bbox_raw_xyxy=None,
                bbox_smooth_xyxy=None,
                center_norm_xy=None,
                velocity_px_s=(0.0, 0.0),
                confidence=0.0,
                est_distance_m=None,
                distance_reliable=False,
                exit_direction_xy=exit_dir,
                est_ms=(now_ns() - t0) / 1e6,
                missed_frames=self._missed_frames,
            )

        miss = primary.time_since_update
        self._missed_frames = miss
        if miss == 0:
            status = TargetStatus.LOCKED
        elif self._near_border(primary.cx, primary.cy):
            status = TargetStatus.EXIT_BOUNDARY
        elif miss <= self.cfg.coast_max_frames:
            status = TargetStatus.COASTING
        elif miss <= self.cfg.occluded_max_frames:
            status = TargetStatus.OCCLUDED
        else:
            status = TargetStatus.LOST

        scx = self._f_cx.filter(primary.cx, ts_s)
        scy = self._f_cy.filter(primary.cy, ts_s)
        sw = max(2.0, self._f_w.filter(primary.width, ts_s))
        sh = max(2.0, self._f_h.filter(primary.height, ts_s))

        # ISS-001: Use One-Euro low-pass filtered derivative (eliminates single-frame velocity spikes!)
        if self._last_center_xy is not None and self._last_rx_ns is not None:
            vel = (float(self._f_cx._dx_prev), float(self._f_cy._dx_prev))
        else:
            vel = (primary.vx * 30.0, primary.vy * 30.0)
        self._last_center_xy = (scx, scy)
        self._last_rx_ns = track_list.rx_ns
        self._last_vel_px_s = vel

        norm_x = (scx - 0.5 * self.frame_w) / (0.5 * self.frame_w)
        norm_y = (scy - 0.5 * self.frame_h) / (0.5 * self.frame_h)

        # Monocular pinhole airborne drone distance proxy
        diag_px = math.hypot(sw, sh)
        dist_m = (
            (self.cfg.focal_length_px * self.cfg.target_drone_diag_m) / diag_px
            if diag_px > 1.0
            else None
        )
        dist_reliable = bool(diag_px >= self.cfg.min_reliable_diag_px and miss == 0)

        smooth_xyxy = (scx - 0.5 * sw, scy - 0.5 * sh, scx + 0.5 * sw, scy + 0.5 * sh)
        raw_xyxy = (primary.x1, primary.y1, primary.x2, primary.y2)
        exit_dir = vel if status == TargetStatus.EXIT_BOUNDARY else None

        return TargetState(
            frame_id=track_list.frame_id,
            frame_rx_ns=track_list.rx_ns,
            state_ready_ns=now_ns(),
            status=status,
            track_id=primary.track_id,
            bbox_raw_xyxy=raw_xyxy,
            bbox_smooth_xyxy=smooth_xyxy,
            center_norm_xy=(float(norm_x), float(norm_y)),
            velocity_px_s=(float(vel[0]), float(vel[1])),
            confidence=float(primary.score if miss == 0 else primary.score * (0.9 ** miss)),
            est_distance_m=float(dist_m) if dist_m is not None else None,
            distance_reliable=dist_reliable,
            exit_direction_xy=exit_dir,
            est_ms=(now_ns() - t0) / 1e6,
            missed_frames=miss,
        )
