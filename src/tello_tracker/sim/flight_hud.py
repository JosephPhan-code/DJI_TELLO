"""Decoupled Asynchronous HDMI Flight HUD + Full Mouse Control Panel.

Layout (`1240 x 720`):
- Left  `960 x 720`: Live annotated Tello tracking video + deadzone crosshair + telemetry bars.
- Right `280 x 720`: Dedicated high-contrast Mouse Control Panel (zero overlap on video):
    * [TAKEOFF] / [SIM TAKEOFF]
    * [AUTO FOLLOW: OFF / ON]
    * [HOVER / STOP]  (+ Right-Click ANYWHERE on the window triggers instant HOVER!)
    * [LAND]
    * Stage unlock pills: [S1:YAW]  [S2:Y+A]  [S3:3D]
    * [SET DIST] 1-click stand-off calibration + live `d_norm / d_target`
    * Live 4-axis RC telemetry bars (`YAW`, `UD`, `FB`, `LR`)
    * Deadman Press-and-Hold Manual Pad (`CCW/FWD/CW/UP`, `LEFT/BACK/RIGHT/DOWN`):
      holding left mouse button preempts AUTO and sends gentle RC; releasing OR dragging
      cursor outside the button immediately zeroes RC to `(0, 0, 0, 0)`.
    * [E-STOP (2x CLICK)] (requires 2 clicks within 2.0s to prevent stray misclick)
    * [QUIT] (triggers clean shutdown + auto-land if airborne)

Keyboard shortcuts (`T`, `F`, `SPACE`, `L`, `1/2/3`, `X`, `Q`) remain active in parallel.
Main AI/Tracking thread only publishes a reference (`< 0.03 ms`, zero blocking on Hailo-8).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any, Callable, Optional
import numpy as np

from tello_tracker.control.visual_servoing import (
    FlightControlSnapshot,
    FlightMode,
    FlightStage,
)
from tello_tracker.timing import now_ns
from tello_tracker.types import SafetyDecision, SafetyMode, TelemetrySnapshot, TrackList

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger(__name__)

VIDEO_W = 960
VIDEO_H = 720
PANEL_W = 280
CANVAS_W = VIDEO_W + PANEL_W
CANVAS_H = VIDEO_H

# OpenCV-independent mouse event constants so unit tests work headless
MOUSE_MOVE = 0
MOUSE_LBUTTON_DOWN = 1
MOUSE_RBUTTON_DOWN = 2
MOUSE_LBUTTON_UP = 4


@dataclass(frozen=True)
class UIButton:
    btn_id: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    hold_rc: Optional[tuple[int, int, int, int]] = None  # unit direction (lr, fb, ud, yaw)

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


def build_control_panel_buttons() -> tuple[UIButton, ...]:
    """Static non-overlapping button layout in the right-hand 280x720 sidebar."""
    return (
        UIButton("takeoff", "TAKEOFF", 974, 66, 1226, 108),
        UIButton("auto_follow", "AUTO FOLLOW", 974, 116, 1226, 162),
        UIButton("hover", "HOVER / STOP (R-Click)", 974, 170, 1226, 224),
        UIButton("land", "LAND", 974, 232, 1226, 274),
        UIButton("stage_1", "S1:YAW", 974, 300, 1054, 334),
        UIButton("stage_2", "S2:Y+A", 1060, 300, 1140, 334),
        UIButton("stage_3", "S3:3D", 1146, 300, 1226, 334),
        UIButton("set_dist", "SET DIST", 974, 344, 1094, 378),
        # Row 1 of Deadman Manual Pad (hold=move, release/leave=stop)
        UIButton("pad_ccw", "CCW", 974, 504, 1033, 544, hold_rc=(0, 0, 0, -1)),
        UIButton("pad_fwd", "FWD", 1039, 504, 1098, 544, hold_rc=(0, 1, 0, 0)),
        UIButton("pad_cw", "CW", 1104, 504, 1163, 544, hold_rc=(0, 0, 0, 1)),
        UIButton("pad_up", "UP", 1169, 504, 1226, 544, hold_rc=(0, 0, 1, 0)),
        # Row 2 of Deadman Manual Pad
        UIButton("pad_left", "LEFT", 974, 550, 1033, 590, hold_rc=(-1, 0, 0, 0)),
        UIButton("pad_back", "BACK", 1039, 550, 1098, 590, hold_rc=(0, -1, 0, 0)),
        UIButton("pad_right", "RIGHT", 1104, 550, 1163, 590, hold_rc=(1, 0, 0, 0)),
        UIButton("pad_down", "DOWN", 1169, 550, 1226, 590, hold_rc=(0, 0, -1, 0)),
        # Bottom Emergency (2-click armed) + Safe Quit
        UIButton("estop", "E-STOP (2x)", 974, 638, 1144, 684),
        UIButton("quit", "QUIT", 1152, 638, 1226, 684),
    )


@dataclass
class FlightHUDCallbacks:
    on_takeoff: Callable[[], tuple[bool, str]]
    on_toggle_auto: Callable[[], tuple[bool, str]]
    on_hover: Callable[[str], tuple[bool, str]]
    on_land: Callable[[str], tuple[bool, str]]
    on_emergency: Callable[[str], tuple[bool, str]]
    on_set_stage: Callable[[int], tuple[bool, str]]
    on_set_dist: Callable[[], tuple[bool, str]]
    on_manual_nudge: Callable[[int, int, int, int, str], Any]
    on_select_target: Optional[Callable[[int, int], tuple[bool, str]]] = None


class MouseControlPanelLogic:
    """Pure UI hit-test, deadman-hold, right-click hover, and 2x-click E-STOP logic.

    Separated cleanly from OpenCV rendering so every mouse safety behavior is
    deterministically unit-tested without requiring an X11 display.
    """

    ESTOP_CONFIRM_WINDOW_S = 2.0

    def __init__(
        self,
        callbacks: FlightHUDCallbacks,
        manual_rc_speed: int = 22,
        manual_yaw_speed: int = 30,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.callbacks = callbacks
        self.manual_rc_speed = int(manual_rc_speed)
        self.manual_yaw_speed = int(manual_yaw_speed)
        self._clock = clock
        self.buttons = build_control_panel_buttons()
        self._btn_by_id = {b.btn_id: b for b in self.buttons}

        self.hovered_id: Optional[str] = None
        self.active_hold_id: Optional[str] = None
        self.estop_armed_until: float = 0.0
        self.status_banner: str = "Ready (Right-Click anywhere = HOVER)"
        self.quit_requested: bool = False

    def hit_test(self, x: int, y: int) -> Optional[UIButton]:
        for btn in self.buttons:
            if btn.contains(x, y):
                return btn
        return None

    def is_estop_armed(self) -> bool:
        return self._clock() < self.estop_armed_until

    def estop_remaining_s(self) -> float:
        return max(0.0, self.estop_armed_until - self._clock())

    def release_manual_hold(self, source: str = "mouse_release") -> None:
        if self.active_hold_id is not None:
            self.active_hold_id = None
            self.callbacks.on_manual_nudge(0, 0, 0, 0, source)

    def handle_mouse_event(self, event: int, x: int, y: int) -> Optional[str]:
        """Processes normalized mouse events (`MOUSE_MOVE`, `LBUTTON_DOWN`, `LBUTTON_UP`, `RBUTTON_DOWN`)."""
        hit = self.hit_test(x, y)
        self.hovered_id = hit.btn_id if hit is not None else None

        # 1. Right-Click ANYWHERE on the window -> INSTANT HOVER / STOP!
        if event == MOUSE_RBUTTON_DOWN:
            self.estop_armed_until = 0.0
            self.release_manual_hold("right_click_hover")
            _, msg = self.callbacks.on_hover("mouse_right_click_hover")
            self.status_banner = f"HOVER! ({msg})"
            return "hover"

        # 2. Left button UP anywhere -> ALWAYS release deadman manual pad immediately!
        if event == MOUSE_LBUTTON_UP:
            if self.active_hold_id is not None:
                self.release_manual_hold("mouse_button_up")
                self.status_banner = "Manual pad released -> HOVER"
                return "manual_release"
            return None

        # 3. Cursor moved outside held manual button -> deadman auto-release!
        if event == MOUSE_MOVE:
            if self.active_hold_id is not None and (hit is None or hit.btn_id != self.active_hold_id):
                self.release_manual_hold("mouse_left_button_rect")
                self.status_banner = "Cursor left pad -> HOVER"
                return "manual_release"
            return None

        # 4. Left button DOWN inside 960x720 video pane -> Click-to-Lock target (ISS-004)
        if (
            event == MOUSE_LBUTTON_DOWN
            and hit is None
            and 0 <= x < VIDEO_W
            and 0 <= y < VIDEO_H
            and self.callbacks.on_select_target is not None
        ):
            self.estop_armed_until = 0.0
            ok, msg = self.callbacks.on_select_target(int(x), int(y))
            if ok:
                self.status_banner = f"LOCKED: {msg}"
                return "select_target"
            return None

        # 5. Left button DOWN on a button
        if event == MOUSE_LBUTTON_DOWN and hit is not None:
            # Clicking any non-estop button cancels a pending E-STOP 2nd-click arm
            if hit.btn_id != "estop":
                self.estop_armed_until = 0.0

            if hit.hold_rc is not None:
                self.active_hold_id = hit.btn_id
                dlr, dfb, dud, dyaw = hit.hold_rc
                self.callbacks.on_manual_nudge(
                    dlr * self.manual_rc_speed,
                    dfb * self.manual_rc_speed,
                    dud * self.manual_rc_speed,
                    dyaw * self.manual_yaw_speed,
                    hit.btn_id,
                )
                self.status_banner = f"MANUAL HOLD: {hit.label}"
                return hit.btn_id

            if hit.btn_id == "takeoff":
                _, msg = self.callbacks.on_takeoff()
                self.status_banner = msg
                return "takeoff"
            if hit.btn_id == "auto_follow":
                _, msg = self.callbacks.on_toggle_auto()
                self.status_banner = msg
                return "auto_follow"
            if hit.btn_id == "hover":
                self.release_manual_hold("hover_btn")
                _, msg = self.callbacks.on_hover("mouse_hover_button")
                self.status_banner = f"HOVER ({msg})"
                return "hover"
            if hit.btn_id == "land":
                self.release_manual_hold("land_btn")
                _, msg = self.callbacks.on_land("mouse_land_button")
                self.status_banner = msg
                return "land"
            if hit.btn_id == "stage_1":
                _, msg = self.callbacks.on_set_stage(1)
                self.status_banner = msg
                return "stage_1"
            if hit.btn_id == "stage_2":
                _, msg = self.callbacks.on_set_stage(2)
                self.status_banner = msg
                return "stage_2"
            if hit.btn_id == "stage_3":
                _, msg = self.callbacks.on_set_stage(3)
                self.status_banner = msg
                return "stage_3"
            if hit.btn_id == "set_dist":
                _, msg = self.callbacks.on_set_dist()
                self.status_banner = msg
                return "set_dist"
            if hit.btn_id == "estop":
                now_s = self._clock()
                if now_s < self.estop_armed_until:
                    self.estop_armed_until = 0.0
                    self.release_manual_hold("estop")
                    _, msg = self.callbacks.on_emergency("mouse_estop_2x")
                    self.status_banner = f"E-STOP FIRED ({msg})"
                    return "estop_fired"
                self.estop_armed_until = now_s + self.ESTOP_CONFIRM_WINDOW_S
                self.status_banner = "CLICK E-STOP AGAIN within 2s!"
                return "estop_armed"
            if hit.btn_id == "quit":
                self.release_manual_hold("quit_btn")
                self.quit_requested = True
                self.status_banner = "Quitting safely..."
                return "quit"
        return None

    def handle_key(self, key: int) -> Optional[str]:
        """Backup keyboard shortcuts running alongside mouse control."""
        if key in (255, -1):
            return None
        ch = chr(key).lower() if 0 <= key <= 127 else ""
        if key == 32:  # SPACE -> instant HOVER
            self.estop_armed_until = 0.0
            self.release_manual_hold("key_space")
            _, msg = self.callbacks.on_hover("key_space_hover")
            self.status_banner = f"SPACE HOVER ({msg})"
            return "hover"
        if ch == "t":
            _, msg = self.callbacks.on_takeoff()
            self.status_banner = msg
            return "takeoff"
        if ch == "f":
            _, msg = self.callbacks.on_toggle_auto()
            self.status_banner = msg
            return "auto_follow"
        if ch == "l":
            self.release_manual_hold("key_l")
            _, msg = self.callbacks.on_land("key_land")
            self.status_banner = msg
            return "land"
        if ch == "1":
            _, msg = self.callbacks.on_set_stage(1)
            self.status_banner = msg
            return "stage_1"
        if ch == "2":
            _, msg = self.callbacks.on_set_stage(2)
            self.status_banner = msg
            return "stage_2"
        if ch == "3":
            _, msg = self.callbacks.on_set_stage(3)
            self.status_banner = msg
            return "stage_3"
        if ch == "c":
            _, msg = self.callbacks.on_set_dist()
            self.status_banner = msg
            return "set_dist"
        if ch == "x":
            self.release_manual_hold("key_x")
            _, msg = self.callbacks.on_emergency("key_x_estop")
            self.status_banner = f"KEY X E-STOP ({msg})"
            return "estop_fired"
        if ch == "q" or key == 27:  # Q or ESC -> clean safe quit (auto-land if airborne)
            self.release_manual_hold("key_quit")
            self.quit_requested = True
            self.status_banner = "Quitting safely..."
            return "quit"
        return None


class FlightControlHUD:
    """Decoupled background-thread HDMI Flight HUD + Mouse Control Panel."""

    def __init__(
        self,
        callbacks: FlightHUDCallbacks,
        snapshot_provider: Callable[[], FlightControlSnapshot],
        manual_rc_speed: int = 22,
        manual_yaw_speed: int = 30,
        deadzone_x: float = 0.06,
        deadzone_y: float = 0.08,
        headless: bool = False,
        preview_hz: float = 30.0,
        window_title: str = "DJI Tello Supervised Follow - Mouse Control Panel",
        recording_active: bool = False,
    ) -> None:
        no_linux_display = (
            os.name != "nt"
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")
        )
        if not headless and no_linux_display:
            logger.warning("No DISPLAY/WAYLAND_DISPLAY detected; falling back to headless mode.")
        self.headless = headless or (cv2 is None) or no_linux_display
        # OpenCV Qt5 window_QT.cpp requires strict ASCII window names for cvSetMouseCallback
        self.window_name = (
            window_title.encode("ascii", errors="ignore").decode("ascii").strip()
            or "DJI Tello Flight Control"
        )
        self._snapshot_provider = snapshot_provider
        self._deadzone_x = float(deadzone_x)
        self._deadzone_y = float(deadzone_y)
        self._min_period_ns = int(1e9 / max(1.0, preview_hz))
        self.recording_active = bool(recording_active)

        self.panel = MouseControlPanelLogic(
            callbacks=callbacks,
            manual_rc_speed=manual_rc_speed,
            manual_yaw_speed=manual_yaw_speed,
        )

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._dirty_ui = False

        self._last_kind: str = "waiting"
        self._last_waiting: tuple[str, str] = ("Starting DJI Tello Flight Control...", "")
        self._last_frame_payload: Any = None
        self._trail: deque[tuple[int, int]] = deque(maxlen=25)
        self._last_track_id: Optional[int] = None
        self._canvas = np.full((CANVAS_H, CANVAS_W, 3), (22, 26, 32), dtype=np.uint8)
        self._thread: Optional[threading.Thread] = None

        if not self.headless:
            self._thread = threading.Thread(
                target=self._display_loop, name="hdmi-flight-hud", daemon=True
            )
            self._thread.start()

    @property
    def quit_requested(self) -> bool:
        return self.panel.quit_requested

    def _on_cv_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if cv2 is None:
            return
        mapped = None
        if event == cv2.EVENT_MOUSEMOVE:
            mapped = MOUSE_MOVE
        elif event == cv2.EVENT_LBUTTONDOWN:
            mapped = MOUSE_LBUTTON_DOWN
        elif event == cv2.EVENT_LBUTTONUP:
            mapped = MOUSE_LBUTTON_UP
        elif event == cv2.EVENT_RBUTTONDOWN:
            mapped = MOUSE_RBUTTON_DOWN
        if mapped is not None:
            self.panel.handle_mouse_event(mapped, int(x), int(y))
            self._dirty_ui = True
            self._wake.set()

    def show_waiting(self, status_line: str, sub_line: str = "") -> bool:
        if self.headless:
            return not self.panel.quit_requested
        with self._lock:
            self._last_kind = "waiting"
            self._last_waiting = (status_line, sub_line)
            self._dirty_ui = True
            self._wake.set()
        return not self.panel.quit_requested

    def render(
        self,
        rgb_frame: np.ndarray,
        track_list: TrackList,
        decision: SafetyDecision,
        flight_snap: FlightControlSnapshot,
        fps: float,
        e2e_ms: float,
        telemetry: Optional[TelemetrySnapshot] = None,
        pi_health: tuple[Optional[float], Optional[int]] = (None, None),
    ) -> bool:
        """Publishes latest video frame + flight state (<0.03 ms on main thread)."""
        if self.headless:
            return not self.panel.quit_requested
        with self._lock:
            self._last_kind = "frame"
            self._last_frame_payload = (
                rgb_frame,
                track_list,
                decision,
                flight_snap,
                fps,
                e2e_ms,
                telemetry,
                pi_health,
            )
            self._dirty_ui = True
            self._wake.set()
        return not self.panel.quit_requested

    def _display_loop(self) -> None:
        assert cv2 is not None
        window_open = False
        last_draw_ns = 0
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, CANVAS_W, CANVAS_H)
            cv2.setMouseCallback(self.window_name, self._on_cv_mouse)
            window_open = True
        except Exception as exc:
            logger.warning("Failed to open Flight HUD window (%s); falling back to headless.", exc)
            self.headless = True
            return

        try:
            while not self._stop.is_set() and not self.panel.quit_requested:
                # Wake every 40ms even if video stalls so Mouse Control Panel stays 100% live!
                self._wake.wait(timeout=0.04)
                with self._lock:
                    kind = self._last_kind
                    waiting = self._last_waiting
                    payload = self._last_frame_payload
                    dirty = self._dirty_ui
                    self._dirty_ui = False
                    self._wake.clear()

                t_now = now_ns()
                # Redraw at least every 100ms while waiting / E-STOP armed / stalled
                periodic_refresh = (t_now - last_draw_ns) >= 100_000_000
                if (dirty and (t_now - last_draw_ns) >= self._min_period_ns) or periodic_refresh:
                    snap = self._snapshot_provider()
                    if kind == "frame" and payload is not None:
                        self._draw_video_pane(
                            payload[0],
                            payload[1],
                            payload[2],
                            snap,
                            payload[4],
                            payload[5],
                            payload[6],
                            pi_health=payload[7] if len(payload) > 7 else (None, None),
                        )
                    else:
                        self._draw_waiting_pane(*waiting, snap=snap)
                    self._draw_mouse_panel(snap)
                    cv2.imshow(self.window_name, self._canvas)
                    last_draw_ns = t_now

                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    self.panel.handle_key(key)
                    self._dirty_ui = True
                try:
                    if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        self.panel.quit_requested = True
                        break
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("Flight HUD worker error (%s); continuing headless.", exc)
            self.headless = True
        finally:
            self.panel.release_manual_hold("hud_close")
            if window_open:
                try:
                    cv2.destroyWindow(self.window_name)
                    cv2.waitKey(1)
                except Exception:
                    pass

    def _draw_waiting_pane(self, status_line: str, sub_line: str, snap: FlightControlSnapshot) -> None:
        assert cv2 is not None
        pane = self._canvas[:, :VIDEO_W]
        pane[:] = (22, 26, 32)
        mode_tag = "DRY-RUN (STAGE 0 - NO MOTORS)" if snap.dry_run else "ARMED FLIGHT MODE"
        tag_col = (240, 200, 60) if snap.dry_run else (60, 80, 255)
        cv2.putText(pane, "DJI TELLO SUPERVISED VISUAL SERVOING", (110, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(pane, mode_tag, (110, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.75, tag_col, 2, cv2.LINE_AA)
        cv2.putText(pane, status_line, (110, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 2, cv2.LINE_AA)
        if sub_line:
            cv2.putText(pane, sub_line, (110, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (170, 210, 170), 1, cv2.LINE_AA)
        cv2.putText(
            pane,
            "Use the right-hand Mouse Control Panel (Right-Click anywhere = instant HOVER)",
            (110, 475),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (160, 180, 200),
            1,
            cv2.LINE_AA,
        )

    def _draw_video_pane(
        self,
        rgb_frame: np.ndarray,
        track_list: TrackList,
        decision: SafetyDecision,
        snap: FlightControlSnapshot,
        fps: float,
        e2e_ms: float,
        telemetry: Optional[TelemetrySnapshot],
        pi_health: tuple[Optional[float], Optional[int]] = (None, None),
    ) -> None:
        assert cv2 is not None
        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        if bgr.shape[0] != VIDEO_H or bgr.shape[1] != VIDEO_W:
            bgr = cv2.resize(bgr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)

        cx0, cy0 = VIDEO_W // 2, VIDEO_H // 2
        dz_x = int(round(self._deadzone_x * cx0))
        dz_y = int(round(self._deadzone_y * cy0))

        # Center crosshair + deadzone rectangle (target inside = 0 yaw / 0 ud)
        cv2.rectangle(bgr, (cx0 - dz_x, cy0 - dz_y), (cx0 + dz_x, cy0 + dz_y), (110, 130, 110), 1)
        cv2.line(bgr, (cx0 - 16, cy0), (cx0 + 16, cy0), (140, 140, 140), 1)
        cv2.line(bgr, (cx0, cy0 - 16), (cx0, cy0 + 16), (140, 140, 140), 1)

        st = decision.validated_state
        for trk in track_list.tracks:
            is_primary = trk.track_id == st.track_id
            color = (0, 240, 80) if is_primary else (220, 190, 40)
            cv2.rectangle(bgr, (int(trk.x1), int(trk.y1)), (int(trk.x2), int(trk.y2)), color, 2 if is_primary else 1)
            lbl = f"{'PRI ' if is_primary else ''}ID:{trk.track_id} {trk.score:.2f}"
            if trk.time_since_update > 0:
                lbl += f" (c:{trk.time_since_update})"
            elif not is_primary and len(track_list.tracks) >= 2:
                lbl += " [Click]"
            cv2.putText(bgr, lbl, (int(trk.x1), max(48, int(trk.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2 if is_primary else 1, cv2.LINE_AA)

        if st.track_id != self._last_track_id:
            self._trail.clear()
            self._last_track_id = st.track_id

        if st.bbox_smooth_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in st.bbox_smooth_xyxy]
            tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
            self._trail.append((tcx, tcy))
            box_col = (50, 60, 255) if snap.proximity_brake_active else (0, 165, 255)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), box_col, 2)
            cv2.circle(bgr, (tcx, tcy), 4, box_col, -1)
            cv2.arrowedLine(bgr, (cx0, cy0), (tcx, tcy), (0, 210, 255), 1, tipLength=0.12)
            for i in range(1, len(self._trail)):
                cv2.line(bgr, self._trail[i - 1], self._trail[i], box_col, 2)

        # Slice-only darkening of top & bottom 42px HUD bars
        bgr[:42, :] = (bgr[:42, :].astype(np.uint16) * 3 // 10).astype(np.uint8)
        bgr[VIDEO_H - 42 :, :] = (bgr[VIDEO_H - 42 :, :].astype(np.uint16) * 3 // 10).astype(np.uint8)

        safety_col = (
            (80, 240, 100)
            if decision.mode == SafetyMode.NOMINAL
            else ((0, 200, 255) if decision.mode == SafetyMode.DEGRADED else (60, 70, 255))
        )
        top_txt = (
            f"FPS:{fps:4.1f} | E2E:{e2e_ms:4.1f}ms | "
            f"Target:{st.status.value} | Safety:{decision.mode.value} | {snap.stage.label}"
        )
        cv2.putText(bgr, top_txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, safety_col, 2, cv2.LINE_AA)
        if self.recording_active:
            cv2.rectangle(bgr, (VIDEO_W - 118, 7), (VIDEO_W - 10, 34), (35, 35, 195), -1)
            cv2.circle(bgr, (VIDEO_W - 104, 21), 5, (255, 255, 255), -1)
            cv2.putText(bgr, "REC MKV", (VIDEO_W - 92, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Alert banner inside top-center of video for critical warnings
        alert_txt = ""
        alert_bg = (30, 30, 190)
        if snap.mode == FlightMode.EMERGENCY:
            alert_txt = "EMERGENCY MOTOR CUT ACTIVE"
        elif snap.mode == FlightMode.FAILSAFE_HOVER:
            alert_txt = "FAILSAFE HOVER (rc 0 0 0 0) - Right-Click / [HOVER] to clear"
            alert_bg = (20, 90, 210)
        elif snap.proximity_brake_active:
            alert_txt = f"PROXIMITY STAND-OFF BRAKE (d={snap.d_norm:.2f} >= {snap.d_brake:.2f})"
        elif snap.geofence_clamped:
            alert_txt = f"ALTITUDE GEOFENCE CLAMPED ({snap.geofence_clamped})"
            alert_bg = (20, 120, 200)
        elif snap.last_event.startswith("takeoff_blocked") or snap.last_event.startswith("takeoff_failed"):
            alert_txt = f"TAKEOFF BLOCKED: {snap.last_event} (Cool Tello / Check Bat)"
            alert_bg = (30, 30, 195)
        elif snap.last_event.startswith("target_too_") or snap.last_event == "set_dist_need_locked_target":
            alert_txt = f"SET DIST REJECTED: {snap.last_event}"
            alert_bg = (25, 110, 200)
        if alert_txt:
            cv2.rectangle(bgr, (14, 48), (702, 82), alert_bg, -1)
            cv2.putText(bgr, alert_txt[:54], (24, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # High-visibility Battery & Thermal Telemetry Card (top-right, zero center overlap)
        self._draw_health_card(bgr, telemetry=telemetry, pi_health=pi_health)

        if telemetry is not None:
            tel_txt = (
                f"BAT:{telemetry.battery_pct}% TEMP:{telemetry.temph_c}C "
                f"H:{telemetry.height_cm}cm ToF:{telemetry.tof_cm}cm"
            )
            tel_col = (60, 70, 255) if (telemetry.temph_c >= 78 or telemetry.battery_pct <= 20) else (230, 230, 230)
        else:
            tel_txt = "TEL: N/A"
            tel_col = (160, 160, 160)

        d_str = f"d={snap.d_norm:.3f}" if snap.d_norm is not None else "d=--"
        bot_txt = (
            f"{tel_txt} | {d_str} (tgt:{snap.d_target:.2f} brk:{snap.d_brake:.2f}) | "
            f"RC:[{snap.rc.lr:+d},{snap.rc.fb:+d},{snap.rc.ud:+d},{snap.rc.yaw:+d}]"
        )
        cv2.putText(bgr, bot_txt, (12, VIDEO_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, tel_col, 1, cv2.LINE_AA)
        self._canvas[:, :VIDEO_W] = bgr

    @staticmethod
    def _draw_health_card(
        bgr: np.ndarray,
        telemetry: Optional[TelemetrySnapshot],
        pi_health: tuple[Optional[float], Optional[int]],
    ) -> None:
        """Draws a large, color-coded Battery + Tello/Pi5 Temperature card for live monitoring."""
        assert cv2 is not None
        x1, y1, x2, y2 = 714, 48, VIDEO_W - 10, 148
        bgr[y1:y2, x1:x2] = (bgr[y1:y2, x1:x2].astype(np.uint16) * 28 // 100).astype(np.uint8)

        pi_temp, pi_thr = pi_health
        hot_warn = (telemetry is not None and telemetry.temph_c >= 78) or (pi_temp is not None and pi_temp >= 75.0)
        bat_warn = telemetry is not None and telemetry.battery_pct <= 20
        border_col = (55, 65, 255) if (hot_warn or bat_warn) else (95, 110, 130)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), border_col, 2 if (hot_warn or bat_warn) else 1)

        # Row 1: Battery % + visual gauge bar
        if telemetry is not None:
            bat = max(0, min(100, int(telemetry.battery_pct)))
            bat_col = (75, 240, 100) if bat >= 40 else ((0, 210, 255) if bat > 20 else (55, 65, 255))
            cv2.putText(bgr, f"BAT {bat:3d}%", (x1 + 10, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, bat_col, 2, cv2.LINE_AA)
            bx1, by1, bx2, by2 = x1 + 126, y1 + 10, x2 - 14, y1 + 28
            cv2.rectangle(bgr, (bx1, by1), (bx2, by2), (170, 180, 190), 1)
            cv2.rectangle(bgr, (bx2, by1 + 4), (bx2 + 4, by2 - 4), (170, 180, 190), -1)
            fill_w = int(round((bx2 - bx1 - 4) * (bat / 100.0)))
            if fill_w > 0:
                cv2.rectangle(bgr, (bx1 + 2, by1 + 2), (bx1 + 2 + fill_w, by2 - 2), bat_col, -1)
        else:
            cv2.putText(bgr, "BAT  --%", (x1 + 10, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (150, 155, 165), 2, cv2.LINE_AA)

        # Row 2: Tello board temperature (templ - temph)
        if telemetry is not None:
            th = int(telemetry.temph_c)
            tl = int(telemetry.templ_c)
            t_col = (75, 240, 100) if th < 70 else ((0, 210, 255) if th < 78 else (55, 65, 255))
            t_str = f"TELLO {tl}-{th}C" if (tl > 0 and tl != th) else f"TELLO {th}C"
            cv2.putText(bgr, t_str, (x1 + 10, y1 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, t_col, 2, cv2.LINE_AA)
        else:
            cv2.putText(bgr, "TELLO --C", (x1 + 10, y1 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (150, 155, 165), 2, cv2.LINE_AA)

        # Row 3: Raspberry Pi 5 CPU/SoC temperature + throttle flag
        if pi_temp is not None:
            p_col = (75, 240, 100) if pi_temp < 65.0 else ((0, 210, 255) if pi_temp < 75.0 else (55, 65, 255))
            thr_tag = " THR!" if (pi_thr is not None and pi_thr != 0) else ""
            cv2.putText(bgr, f"PI 5  {pi_temp:4.1f}C{thr_tag}", (x1 + 10, y1 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.60, p_col, 2, cv2.LINE_AA)
        else:
            cv2.putText(bgr, "PI 5  --.-C", (x1 + 10, y1 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (150, 155, 165), 1, cv2.LINE_AA)

    def _draw_mouse_panel(self, snap: FlightControlSnapshot) -> None:
        assert cv2 is not None
        cv2.rectangle(self._canvas, (VIDEO_W, 0), (CANVAS_W - 1, CANVAS_H - 1), (26, 30, 37), -1)
        cv2.line(self._canvas, (VIDEO_W, 0), (VIDEO_W, CANVAS_H - 1), (70, 80, 95), 2)

        # 1. Header Banner: ARMED vs DRY-RUN + current FlightMode
        hdr_bg = (120, 75, 20) if snap.dry_run else (35, 40, 175)
        cv2.rectangle(self._canvas, (974, 8), (1226, 58), hdr_bg, -1)
        cv2.rectangle(self._canvas, (974, 8), (1226, 58), (210, 220, 235), 1)
        hdr1 = "DRY-RUN (NO MOTORS)" if snap.dry_run else "ARMED REAL FLIGHT"
        cv2.putText(self._canvas, hdr1, (986, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        mode_col = (
            (90, 255, 130)
            if snap.mode == FlightMode.AUTO_FOLLOW
            else ((80, 220, 255) if snap.mode == FlightMode.MANUAL_HOVER else (255, 220, 120))
        )
        cv2.putText(self._canvas, f"MODE: {snap.mode.value}", (986, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, mode_col, 1, cv2.LINE_AA)

        # Section labels
        cv2.putText(self._canvas, "STAGE (AXIS UNLOCK)", (976, 294), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(self._canvas, "MANUAL PAD (HOLD = MOVE)", (976, 496), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 185, 200), 1, cv2.LINE_AA)

        # Live distance readout next to [SET DIST]
        d_now = f"{snap.d_norm:.3f}" if snap.d_norm is not None else " -- "
        cv2.putText(self._canvas, f"d:{d_now}", (1102, 358), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (220, 235, 245), 1, cv2.LINE_AA)
        cv2.putText(self._canvas, f"t:{snap.d_target:.2f} b:{snap.d_brake:.2f}", (1102, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 210, 175), 1, cv2.LINE_AA)

        # 2. Draw all interactive buttons
        for btn in self.panel.buttons:
            hovered = self.panel.hovered_id == btn.btn_id
            held = self.panel.active_hold_id == btn.btn_id
            label = btn.label
            fill = (54, 62, 74)
            border = (120, 132, 148)
            txt_col = (240, 245, 250)

            if btn.btn_id == "takeoff":
                label = "SIM TAKEOFF" if snap.dry_run else "TAKEOFF"
                if snap.mode == FlightMode.DISARMED_GROUND:
                    fill = (40, 135, 55) if not hovered else (55, 165, 70)
                    border = (110, 235, 130)
                else:
                    fill = (42, 46, 52)
                    txt_col = (125, 130, 135)
            elif btn.btn_id == "auto_follow":
                if snap.mode == FlightMode.AUTO_FOLLOW:
                    label = f"AUTO FOLLOW: ON ({snap.stage.label})"
                    fill = (35, 165, 65) if not hovered else (50, 195, 85)
                    border = (140, 255, 160)
                elif snap.mode == FlightMode.MANUAL_HOVER:
                    label = f"AUTO FOLLOW: OFF ({snap.stage.label})"
                    fill = (135, 95, 35) if not hovered else (165, 115, 45)
                    border = (245, 200, 110)
                else:
                    label = "AUTO FOLLOW (LOCKED)"
                    fill = (42, 46, 52)
                    txt_col = (125, 130, 135)
            elif btn.btn_id == "hover":
                fill = (25, 155, 225) if not hovered else (45, 185, 250)
                border = (180, 235, 255)
                txt_col = (15, 18, 22)
            elif btn.btn_id == "land":
                fill = (35, 90, 205) if not hovered else (50, 115, 235)
                border = (140, 185, 255)
            elif btn.btn_id.startswith("stage_"):
                st_num = int(btn.btn_id.split("_")[1])
                if int(snap.stage) == st_num:
                    fill = (145, 115, 25)
                    border = (120, 240, 255)
                elif hovered:
                    fill = (75, 85, 100)
            elif btn.btn_id == "set_dist":
                fill = (85, 95, 45) if not hovered else (105, 120, 55)
                border = (165, 210, 135)
            elif btn.hold_rc is not None:
                if held:
                    fill = (35, 165, 220)
                    border = (200, 245, 255)
                    txt_col = (12, 16, 20)
                elif hovered:
                    fill = (78, 90, 108)
            elif btn.btn_id == "estop":
                if self.panel.is_estop_armed():
                    rem = self.panel.estop_remaining_s()
                    label = f"CONFIRM E-STOP! {rem:.1f}s"
                    fill = (35, 35, 245)
                    border = (255, 255, 255)
                else:
                    fill = (35, 35, 160) if not hovered else (45, 45, 200)
                    border = (130, 130, 255)
            elif btn.btn_id == "quit":
                fill = (65, 65, 78) if not hovered else (90, 90, 110)

            cv2.rectangle(self._canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), fill, -1)
            cv2.rectangle(self._canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), border, 2 if (hovered or held) else 1)

            font_scale = 0.44 if (btn.x2 - btn.x1) < 90 or len(label) > 20 else 0.52
            thick = 2 if btn.btn_id in ("takeoff", "auto_follow", "hover", "land", "estop") else 1
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            tx = btn.x1 + max(4, ((btn.x2 - btn.x1) - tw) // 2)
            ty = btn.y1 + ((btn.y2 - btn.y1) + th) // 2
            cv2.putText(self._canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_col, thick, cv2.LINE_AA)

        # 3. 4-Axis Live RC Bars (`y = 388..476`)
        axes = [
            ("YAW", snap.rc.yaw, snap.raw_auto_rc.yaw, 45),
            ("UD ", snap.rc.ud, snap.raw_auto_rc.ud, 35),
            ("FB ", snap.rc.fb, snap.raw_auto_rc.fb, 30),
            ("LR ", snap.rc.lr, snap.raw_auto_rc.lr, 30),
        ]
        bar_x0, bar_x1 = 1018, 1184
        bar_mid = (bar_x0 + bar_x1) // 2
        half_w = (bar_x1 - bar_x0) // 2
        for idx, (name, val, raw_val, scale_max) in enumerate(axes):
            y_top = 390 + idx * 22
            y_bot = y_top + 14
            cv2.putText(self._canvas, name, (976, y_top + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 205, 215), 1, cv2.LINE_AA)
            cv2.rectangle(self._canvas, (bar_x0, y_top), (bar_x1, y_bot), (42, 48, 56), -1)
            cv2.line(self._canvas, (bar_mid, y_top), (bar_mid, y_bot), (110, 120, 130), 1)
            # Faint marker showing raw_auto_rc (super helpful in Stage 0!)
            if raw_val != 0:
                rx = bar_mid + int(max(-1.0, min(1.0, raw_val / max(1, scale_max))) * half_w)
                cv2.line(self._canvas, (rx, y_top), (rx, y_bot), (130, 180, 220), 2)
            if val != 0:
                vx = bar_mid + int(max(-1.0, min(1.0, val / max(1, scale_max))) * half_w)
                col = (80, 235, 110) if snap.mode == FlightMode.AUTO_FOLLOW else (55, 200, 245)
                cv2.rectangle(self._canvas, (min(bar_mid, vx), y_top + 2), (max(bar_mid, vx), y_bot - 2), col, -1)
            cv2.putText(self._canvas, f"{val:+3d}", (1190, y_top + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 225, 235), 1, cv2.LINE_AA)

        # 4. Status / Event Strip (`y = 598..630`)
        cv2.rectangle(self._canvas, (974, 598), (1226, 630), (34, 40, 48), -1)
        msg = self.panel.status_banner[:34]
        cv2.putText(self._canvas, msg, (980, 619), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (195, 235, 210), 1, cv2.LINE_AA)

        # 5. Footer hint
        cv2.putText(
            self._canvas,
            "R-Click=HOVER | Keys: SPACE/T/F/L/X",
            (976, 706),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (145, 160, 175),
            1,
            cv2.LINE_AA,
        )

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None
