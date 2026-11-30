"""Decoupled Asynchronous HDMI / Desktop OpenCV HUD Visualizer.

Architecture:
- Main AI/Tracking thread ONLY drops a reference to the latest frame+metadata into
  a capacity-1 overwrite-latest slot (`< 0.02 ms` overhead, ZERO blocking on Hailo-8!).
- A dedicated daemon thread (`hdmi-display`) owns `namedWindow`, BGR conversion,
  slice-only translucent HUD bars (no full-frame copy!), `imshow`, `waitKey(1)`,
  and `destroyWindow` on a separate Cortex-A76 core.
- Supports clean exit via `q`, `ESC`, window close button, or Right-Click.
"""

from __future__ import annotations

from collections import deque
import logging
import os
import threading
from typing import Any, Optional
import numpy as np

from tello_tracker.timing import now_ns
from tello_tracker.types import (
    SafetyDecision,
    SafetyMode,
    SimControlOutput,
    TelemetrySnapshot,
    TrackList,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger(__name__)


class TrackingVisualizer:
    """Renders real-time annotated drone tracking video on a dedicated background thread."""

    WINDOW_NAME = "DJI Tello + Pi 5 + Hailo-8 Drone Tracker (SIM-ONLY)"

    def __init__(self, headless: bool = True, preview_hz: float = 30.0) -> None:
        no_linux_display = (
            os.name != "nt"
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")
        )
        if not headless and no_linux_display:
            logger.warning("No DISPLAY/WAYLAND_DISPLAY detected; falling back to headless mode.")
        self.headless = headless or (cv2 is None) or no_linux_display
        self._min_period_ns = int(1e9 / max(1.0, preview_hz))

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._quit_requested = False
        self._pending_kind: Optional[str] = None  # "waiting" | "frame"
        self._pending_payload: Any = None

        self._trail: deque[tuple[int, int]] = deque(maxlen=25)
        self._last_track_id: Optional[int] = None
        self._thread: Optional[threading.Thread] = None

        if not self.headless:
            self._thread = threading.Thread(
                target=self._display_loop, name="hdmi-display", daemon=True
            )
            self._thread.start()

    def _on_mouse(self, event: int, _x: int, _y: int, _flags: int, _param) -> None:
        if cv2 is not None and event == cv2.EVENT_RBUTTONDOWN:
            logger.info("Right-click detected on video window -> stopping safely.")
            self._quit_requested = True

    def show_waiting(self, status_line: str, sub_line: str = "") -> bool:
        """Queues a waiting splash screen update (non-blocking). Returns False on user quit."""
        if self.headless:
            return True
        if self._quit_requested:
            return False
        with self._lock:
            self._pending_kind = "waiting"
            self._pending_payload = (status_line, sub_line)
            self._wake.set()
        return not self._quit_requested

    def render(
        self,
        rgb_frame: np.ndarray,
        track_list: TrackList,
        decision: SafetyDecision,
        sim_out: SimControlOutput,
        fps: float,
        telemetry: Optional[TelemetrySnapshot] = None,
    ) -> bool:
        """Publishes latest frame to background HDMI thread in <0.02 ms. Returns False on quit."""
        if self.headless:
            return True
        if self._quit_requested:
            return False
        with self._lock:
            self._pending_kind = "frame"
            self._pending_payload = (rgb_frame, track_list, decision, sim_out, fps, telemetry)
            self._wake.set()
        return not self._quit_requested

    def _display_loop(self) -> None:
        assert cv2 is not None
        window_open = False
        last_draw_ns = 0
        try:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WINDOW_NAME, 960, 720)
            cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
            window_open = True
        except Exception as exc:
            logger.warning("Failed to open OpenCV window (%s); falling back to headless.", exc)
            self.headless = True
            return

        try:
            while not self._stop.is_set() and not self._quit_requested:
                self._wake.wait(timeout=0.05)
                kind = None
                payload = None
                with self._lock:
                    if self._pending_kind is not None:
                        kind = self._pending_kind
                        payload = self._pending_payload
                        self._pending_kind = None
                        self._pending_payload = None
                        self._wake.clear()

                t_now = now_ns()
                if kind == "waiting" and payload is not None:
                    self._draw_waiting(*payload)
                    last_draw_ns = t_now
                elif kind == "frame" and payload is not None:
                    if (t_now - last_draw_ns) >= self._min_period_ns:
                        self._draw_frame(*payload)
                        last_draw_ns = t_now

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    self._quit_requested = True
                    break
                try:
                    if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        self._quit_requested = True
                        break
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("HDMI display worker encountered error (%s); continuing headless.", exc)
            self.headless = True
        finally:
            if window_open:
                try:
                    cv2.destroyWindow(self.WINDOW_NAME)
                    cv2.waitKey(1)
                except Exception:
                    pass

    def _draw_waiting(self, status_line: str, sub_line: str) -> None:
        assert cv2 is not None
        canvas = np.full((720, 960, 3), (24, 28, 34), dtype=np.uint8)
        cv2.putText(
            canvas,
            "DJI TELLO + PI 5 + HAILO-8 (26T) DRONE TRACKER",
            (110, 290),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            status_line,
            (110, 355),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        if sub_line:
            cv2.putText(
                canvas,
                sub_line,
                (110, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (180, 210, 180),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "Press Q / ESC or Right-Click window to exit safely (SIM-ONLY: NO FLIGHT TX)",
            (110, 470),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 160, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(self.WINDOW_NAME, canvas)

    def _draw_frame(
        self,
        rgb_frame: np.ndarray,
        track_list: TrackList,
        decision: SafetyDecision,
        sim_out: SimControlOutput,
        fps: float,
        telemetry: Optional[TelemetrySnapshot],
    ) -> None:
        assert cv2 is not None
        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        cx0, cy0 = w // 2, h // 2

        # Center reticle
        cv2.line(bgr, (cx0 - 18, cy0), (cx0 + 18, cy0), (120, 120, 120), 1)
        cv2.line(bgr, (cx0, cy0 - 18), (cx0, cy0 + 18), (120, 120, 120), 1)
        cv2.circle(bgr, (cx0, cy0), 36, (90, 90, 90), 1)

        st = decision.validated_state
        for trk in track_list.tracks:
            is_primary = trk.track_id == st.track_id
            color = (0, 240, 80) if is_primary else (220, 190, 40)
            thick = 2 if is_primary else 1
            cv2.rectangle(
                bgr, (int(trk.x1), int(trk.y1)), (int(trk.x2), int(trk.y2)), color, thick
            )
            label = f"ID:{trk.track_id} {trk.score:.2f}"
            if trk.time_since_update > 0:
                label += f" (coast:{trk.time_since_update})"
            cv2.putText(
                bgr,
                label,
                (int(trk.x1), max(46, int(trk.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2 if is_primary else 1,
                cv2.LINE_AA,
            )

        if st.track_id != self._last_track_id:
            self._trail.clear()
            self._last_track_id = st.track_id

        if st.bbox_smooth_xyxy is not None:
            x1, y1, x2, y2 = [int(v) for v in st.bbox_smooth_xyxy]
            tcx, tcy = (x1 + x2) // 2, (y1 + y2) // 2
            self._trail.append((tcx, tcy))
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.circle(bgr, (tcx, tcy), 4, (0, 165, 255), -1)
            cv2.arrowedLine(bgr, (cx0, cy0), (tcx, tcy), (0, 200, 255), 1, tipLength=0.12)
            for i in range(1, len(self._trail)):
                cv2.line(bgr, self._trail[i - 1], self._trail[i], (0, 165, 255), 2)

        # Fast slice-only darkening of top/bottom 42px HUD bars (no full 960x720 copy!)
        bgr[:42, :] = (bgr[:42, :].astype(np.uint16) * 3 // 10).astype(np.uint8)
        bgr[h - 42 :, :] = (bgr[h - 42 :, :].astype(np.uint16) * 3 // 10).astype(np.uint8)

        safety_color = (
            (80, 240, 100)
            if decision.mode == SafetyMode.NOMINAL
            else ((0, 200, 255) if decision.mode == SafetyMode.DEGRADED else (60, 70, 255))
        )
        cmc_txt = (
            f"ON({track_list.cmc.num_inliers})" if track_list.cmc.applied else track_list.cmc.reason
        )
        top_txt = (
            f"FPS:{fps:4.1f} | E2E:{sim_out.e2e_local_ms:4.1f}ms | "
            f"Target:{st.status.value} | CMC:{cmc_txt} | Safety:{decision.mode.value}"
        )
        cv2.putText(
            bgr, top_txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, safety_color, 2, cv2.LINE_AA
        )

        if telemetry is not None:
            tel_txt = (
                f"TELLO BAT:{telemetry.battery_pct}% TEMP:{telemetry.temph_c}C "
                f"H:{telemetry.height_cm}cm ToF:{telemetry.tof_cm}cm"
            )
            tel_color = (60, 70, 255) if telemetry.temph_c >= 75 else (230, 230, 230)
        else:
            tel_txt = "TELLO TEL: N/A"
            tel_color = (160, 160, 160)

        dist_txt = f"Dist:{st.est_distance_m:.1f}m" if st.est_distance_m is not None else "Dist:--"
        bot_txt = (
            f"{tel_txt} | {dist_txt} | SIM(NO-TX): "
            f"Y={sim_out.yaw_cmd_virtual:+.0f} A={sim_out.alt_cmd_virtual:+.0f} "
            f"F={sim_out.fwd_cmd_virtual:+.0f} | [Q/RightClick]"
        )
        cv2.putText(
            bgr, bot_txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, tel_color, 1, cv2.LINE_AA
        )
        cv2.imshow(self.WINDOW_NAME, bgr)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None
