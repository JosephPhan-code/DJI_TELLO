"""Supervised DJI Tello (TLW004, SDK 1.3) UDP 8889 Flight Session Manager.

ISOLATION & SAFETY GUARANTEES:
1. Completely separate from `SafeTelloSession` (which stays 100% passive read-only).
2. Dual-lock activation:
   - Requires BOTH `flight_cfg.enabled == True` AND explicit `arm_flight=True`
     to transmit any physical motor/flight command (`takeoff`, `land`, `emergency`, `rc`).
   - Defaults to `dry_run=True`: still starts passive `command`/`streamon` for real
     video + telemetry, while keeping ALL flight commands strictly simulated & logged.
3. Strict SDK 1.3 Command Firewall:
   - Permits ONLY `command`, `streamon`, `streamoff`, `battery?`, `takeoff`, `land`,
     `emergency`, and validated 4-axis `rc <lr> <fb> <ud> <yaw>`.
   - Permanently blocks ALL blocking motion commands (`forward`, `back`, `left`, `right`,
     `up`, `down`, `cw`, `ccw`, `go`, `curve`, `flip`) and EDU commands (`ap`, `motoron`, etc.).
4. Non-blocking 15 Hz `rc` transmitter loop:
   - Sends `rc lr fb ud yaw` fire-and-forget at fixed `rc_hz` (default 15 Hz) while airborne.
   - `emergency` bypasses command locks and fires 3 rapid UDP bursts immediately.
   - Clean shutdown (`stop()`) automatically arrests velocity (`rc 0 0 0 0`) and sends `land`
     if armed and airborne.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Optional

from tello_tracker.config import FlightControlConfig, TelloConfig
from tello_tracker.control.visual_servoing import (
    FlightMode,
    RCCommand,
    VisualServoingController,
    ZERO_RC,
)
from tello_tracker.receiver.tello_sdk import TelemetryRingBuffer
from tello_tracker.timing import now_ns

logger = logging.getLogger(__name__)

PASSIVE_SESSION_COMMANDS = frozenset({"command", "streamon", "streamoff", "battery?"})
SUPERVISED_FLIGHT_COMMANDS = frozenset({"takeoff", "land", "emergency"})


def validate_supervised_command(cmd: str) -> tuple[str, bool]:
    """Validates command against strict supervised SDK 1.3 firewall.

    Returns `(normalized_cmd, is_flight_actuation)`. Raises `PermissionError` otherwise.
    """
    clean = " ".join(cmd.strip().lower().split())
    if not clean:
        raise PermissionError("Empty Tello command is disallowed.")
    if clean in PASSIVE_SESSION_COMMANDS:
        return clean, False
    if clean in SUPERVISED_FLIGHT_COMMANDS:
        return clean, True
    parts = clean.split(" ")
    if parts[0] == "rc" and len(parts) == 5:
        try:
            vals = [int(x) for x in parts[1:]]
        except ValueError as exc:
            raise PermissionError(f"Malformed rc command '{cmd}'") from exc
        if all(-100 <= v <= 100 for v in vals):
            return f"rc {vals[0]} {vals[1]} {vals[2]} {vals[3]}", True
    raise PermissionError(
        f"Blocked disallowed Tello command '{cmd}'. Blocking motion / EDU commands are forbidden; "
        f"only passive session commands, takeoff/land/emergency, and rc are permitted."
    )


class SupervisedFlightSession:
    """Manages UDP 8889 video init, 15 Hz RC streaming, and async takeoff/land/emergency."""

    MIN_CMD_GAP_S = 0.25

    def __init__(
        self,
        tello_cfg: TelloConfig,
        flight_cfg: FlightControlConfig,
        controller: VisualServoingController,
        telemetry_buf: Optional[TelemetryRingBuffer] = None,
        arm_flight: bool = False,
        events_jsonl_path: Optional[str | Path] = None,
        sock_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        if arm_flight and not flight_cfg.enabled:
            raise PermissionError(
                "Cannot arm flight when flight_cfg.enabled is False. "
                "Use configs/flight_follow_indoor.yaml with flight.enabled: true."
            )
        self.tello_cfg = tello_cfg
        self.flight_cfg = flight_cfg
        self.controller = controller
        self.telemetry_buf = telemetry_buf
        self.armed = bool(arm_flight and flight_cfg.enabled and not controller.dry_run)
        self.dry_run = not self.armed

        self._addr = (tello_cfg.ip, tello_cfg.command_port)
        self._sock_factory = sock_factory or self._default_socket
        self._sock: Optional[Any] = None
        self._cmd_lock = threading.Lock()
        self._last_cmd_ts = 0.0
        self._last_rc_tx_ts = 0.0
        self._last_tx_rc: RCCommand = ZERO_RC
        self._in_transition = threading.Event()  # pauses RC stream during takeoff/land
        self._stop_event = threading.Event()
        self._rc_wakeup = threading.Event()
        self._rc_thread: Optional[threading.Thread] = None
        self._action_lock = threading.Lock()
        self._last_keepalive_ts = 0.0

        self._events_lock = threading.Lock()
        self._events_fp = (
            open(events_jsonl_path, "w", encoding="utf-8", buffering=1)
            if events_jsonl_path is not None
            else None
        )

        # Counters for summary diagnostics
        self.rc_tx_count = 0
        self.dry_run_rc_count = 0
        self.takeoff_count = 0
        self.land_count = 0
        self.emergency_count = 0
        self.last_sdk_reply = ""
        self._auto_land_triggered = False

    def _default_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", self.tello_cfg.command_port))
        return sock

    def _ensure_socket(self) -> Any:
        if self._sock is None:
            self._sock = self._sock_factory()
        return self._sock

    def log_event(self, kind: str, **fields: Any) -> None:
        row = {"ts_ns": now_ns(), "kind": kind, "armed": self.armed, **fields}
        if self._events_fp is not None:
            with self._events_lock:
                try:
                    self._events_fp.write(json.dumps(row, separators=(",", ":")) + "\n")
                except OSError:
                    pass

    def send_command(self, cmd: str, timeout_s: float = 3.0) -> str:
        """Sends a validated command; blocks physical flight TX when in dry-run."""
        clean, is_flight = validate_supervised_command(cmd)
        if is_flight and not self.armed:
            self.log_event("dry_run_blocked_cmd", cmd=clean)
            logger.info("[DRY-RUN] Simulated SDK command (NOT transmitted): %s", clean)
            self.last_sdk_reply = f"dry_run:{clean}"
            return "dry_run_ok"

        with self._cmd_lock:
            sock = self._ensure_socket()
            elapsed = time.monotonic() - self._last_cmd_ts
            if elapsed < self.MIN_CMD_GAP_S:
                time.sleep(self.MIN_CMD_GAP_S - elapsed)

            # Drain any stale late replies sitting in UDP 8889 buffer before sending
            if not clean.startswith("rc "):
                try:
                    sock.settimeout(0.0)
                    for _ in range(16):
                        try:
                            sock.recvfrom(256)
                        except (BlockingIOError, socket.timeout, OSError):
                            break
                except Exception:
                    pass

            sock.sendto(clean.encode("ascii"), self._addr)
            if clean.startswith("rc "):
                self._last_cmd_ts = time.monotonic()
                self.rc_tx_count += 1
                return "sent"

            deadline = time.monotonic() + timeout_s
            reply = "timeout"
            while time.monotonic() < deadline and not self._stop_event.is_set():
                if clean == "takeoff" and self.controller.mode in (
                    FlightMode.LANDING,
                    FlightMode.EMERGENCY,
                ):
                    reply = "aborted_for_land"
                    break
                rem = min(0.25, max(0.05, deadline - time.monotonic()))
                sock.settimeout(rem)
                try:
                    resp, _ = sock.recvfrom(256)
                except socket.timeout:
                    continue
                if all(32 <= b <= 126 or b in (9, 10, 13) for b in resp):
                    text = resp.decode("ascii", errors="ignore").strip()
                    if text:
                        reply = text
                        break
            self._last_cmd_ts = time.monotonic()
            self.last_sdk_reply = f"{clean}->{reply}"
            self.log_event("sdk_cmd", cmd=clean, reply=reply)
            return reply

    def _send_rc_raw(self, rc: RCCommand) -> None:
        cmd_str = rc.to_sdk_string()
        validate_supervised_command(cmd_str)
        if not self.armed:
            self.dry_run_rc_count += 1
            return
        with self._cmd_lock:
            sock = self._ensure_socket()
            sock.sendto(cmd_str.encode("ascii"), self._addr)
            self.rc_tx_count += 1

    def start_stream(self) -> tuple[str, str]:
        """Initializes passive SDK 1.3 video stream (`command` + `streamon`) and RC loop."""
        r1 = self.send_command("command", timeout_s=3.0)
        r2 = self.send_command("streamon", timeout_s=3.0)
        self._last_keepalive_ts = time.monotonic()
        self._stop_event.clear()
        self._rc_thread = threading.Thread(
            target=self._rc_loop, name="tello-flight-rc", daemon=True
        )
        self._rc_thread.start()
        self.log_event("session_started", command=r1, streamon=r2, dry_run=self.dry_run)
        return r1, r2

    # ------------------------------------------------------------------
    # Async High-Level Flight Actions (Non-Blocking for UI Responsiveness)
    # ------------------------------------------------------------------

    def trigger_takeoff_async(self) -> tuple[bool, str]:
        ok, msg = self.controller.request_takeoff()
        self.log_event("operator_takeoff", accepted=ok, detail=msg)
        if not ok:
            logger.warning("Takeoff rejected: %s", msg)
            return False, msg

        self.takeoff_count += 1
        self._auto_land_triggered = False
        if not self.armed:
            logger.info("[DRY-RUN] Virtual takeoff -> MANUAL_HOVER (no motors spun).")
            return True, "dry_run_takeoff_ok"

        threading.Thread(target=self._do_takeoff, name="tello-takeoff", daemon=True).start()
        return True, "takeoff_initiated"

    def _telemetry_confirms_airborne(self) -> bool:
        if self.telemetry_buf is None:
            return False
        tel = self.telemetry_buf.latest()
        if tel is None:
            return False
        if abs(tel.roll_deg) > 45.0 or abs(tel.pitch_deg) > 45.0:
            return False
        return tel.height_cm >= 20 or tel.tof_cm >= 35

    def _do_takeoff(self) -> None:
        with self._action_lock:
            self._in_transition.set()
            try:
                # If telemetry already confirms Tello is hovering upright in mid-air,
                # resync cleanly to MANUAL_HOVER instead of sending a duplicate takeoff!
                if self._telemetry_confirms_airborne():
                    tel = self.telemetry_buf.latest() if self.telemetry_buf else None
                    logger.warning(
                        "[ARMED] Telemetry already confirms airborne (H=%scm, ToF=%scm) -> resynced to MANUAL_HOVER.",
                        tel.height_cm if tel else "?",
                        tel.tof_cm if tel else "?",
                    )
                    self.log_event("takeoff_resynced_airborne")
                    return

                logger.warning("[ARMED] Sending physical 'takeoff' to DJI Tello...")
                reply = self.send_command("takeoff", timeout_s=12.0)
                logger.warning("[ARMED] 'takeoff' reply: %s", reply)
                if reply.lower() != "ok":
                    # CRITICAL: Tello SDK 1.3 can take >8s or drop the 'ok' reply even after
                    # lifting off! Always check real telemetry before resetting to DISARMED_GROUND.
                    if self._telemetry_confirms_airborne():
                        tel = self.telemetry_buf.latest() if self.telemetry_buf else None
                        logger.warning(
                            "Takeoff reply was '%s', BUT telemetry confirms Tello IS AIRBORNE "
                            "(H=%scm, ToF=%scm) -> keeping MANUAL_HOVER!",
                            reply,
                            tel.height_cm if tel else "?",
                            tel.tof_cm if tel else "?",
                        )
                        self.log_event(
                            "takeoff_reply_non_ok_but_airborne",
                            reply=reply,
                            height_cm=tel.height_cm if tel else None,
                            tof_cm=tel.tof_cm if tel else None,
                        )
                        return
                    logger.error(
                        "Takeoff did not return 'ok' (%s) and not airborne -> returning to DISARMED_GROUND.",
                        reply,
                    )
                    self.controller.mark_landed("takeoff_failed_on_ground")
                    return
                # Verify Tello actually lifted off the ground (SDK 1.3 can reply 'ok'
                # even when internal motor-stall protection aborts takeoff on the floor!)
                if self.telemetry_buf is not None:
                    time.sleep(0.4)
                    tel = self.telemetry_buf.latest()
                    on_ground = tel is not None and tel.height_cm < 15 and tel.tof_cm < 25
                    flipped = tel is not None and (abs(tel.roll_deg) > 45.0 or abs(tel.pitch_deg) > 45.0)
                    if on_ground or flipped:
                        assert tel is not None
                        logger.error(
                            "Takeoff aborted (H=%dcm, ToF=%dcm, pitch=%.0f, roll=%.0f) — check propellers/motors! "
                            "Returning to DISARMED_GROUND.",
                            tel.height_cm,
                            tel.tof_cm,
                            tel.pitch_deg,
                            tel.roll_deg,
                        )
                        self.log_event(
                            "takeoff_failed_on_ground",
                            height_cm=tel.height_cm,
                            tof_cm=tel.tof_cm,
                            pitch=tel.pitch_deg,
                            roll=tel.roll_deg,
                        )
                        self.controller.mark_landed("takeoff_failed_on_ground")
            except Exception as exc:
                logger.exception("Takeoff error: %s", exc)
                if not self._telemetry_confirms_airborne():
                    self.controller.mark_landed()
            finally:
                self._in_transition.clear()

    def trigger_hover(self, reason: str = "operator_hover") -> tuple[bool, str]:
        ok, msg = self.controller.request_hover(reason)
        self.log_event("operator_hover", reason=reason)
        # Immediately send zero-RC brake burst if armed & airborne
        if self.armed and not self._in_transition.is_set() and self.controller.is_airborne():
            try:
                self._send_rc_raw(ZERO_RC)
            except OSError:
                pass
        return ok, msg

    def trigger_land_async(self, reason: str = "operator_land") -> tuple[bool, str]:
        ok, msg = self.controller.request_land(reason)
        self.log_event("operator_land", accepted=ok, reason=reason)
        if not ok:
            return False, msg
        self.land_count += 1
        if not self.armed:
            logger.info("[DRY-RUN] Virtual land -> DISARMED_GROUND.")
            self.controller.mark_landed()
            return True, "dry_run_land_ok"
        threading.Thread(target=self._do_land, args=(reason,), name="tello-land", daemon=True).start()
        return True, "land_initiated"

    def _do_land(self, reason: str) -> None:
        with self._action_lock:
            self._in_transition.set()
            try:
                logger.warning("[ARMED] Landing (%s): braking rc 0 0 0 0 then sending 'land'...", reason)
                for _ in range(3):
                    try:
                        self._send_rc_raw(ZERO_RC)
                    except OSError:
                        break
                    time.sleep(0.025)
                reply = self.send_command("land", timeout_s=8.0)
                if reply.lower() != "ok":
                    logger.warning("First 'land' reply was '%s', retrying once...", reply)
                    reply = self.send_command("land", timeout_s=6.0)
                logger.warning("[ARMED] 'land' completed: %s", reply)
            except Exception as exc:
                logger.exception("Land error: %s", exc)
            finally:
                self.controller.mark_landed()
                self._in_transition.clear()

    def trigger_emergency(self, reason: str = "operator_estop") -> tuple[bool, str]:
        """Immediate lock-free motor cutoff burst (`emergency`)."""
        ok, msg = self.controller.request_emergency(reason)
        self.emergency_count += 1
        self.log_event("operator_emergency", reason=reason)
        if not self.armed:
            logger.warning("[DRY-RUN] Simulated E-STOP (%s) — no motors active.", reason)
            return ok, "dry_run_emergency_ok"

        logger.critical("[ARMED] E-STOP (%s) -> firing immediate 'emergency' UDP bursts!", reason)
        try:
            sock = self._ensure_socket()
            for _ in range(3):
                sock.sendto(b"emergency", self._addr)
                time.sleep(0.03)
        except OSError as exc:
            logger.error("Failed to send emergency packet: %s", exc)
        return ok, "emergency_sent"

    def notify_rc_updated(self) -> None:
        """Wakes the RC TX thread immediately when a new frame or operator action updates RC."""
        self._rc_wakeup.set()

    # ------------------------------------------------------------------
    # Event-Driven + Periodic RC Transmitter & Failsafe Watchdog Thread
    # ------------------------------------------------------------------

    def _rc_loop(self) -> None:
        period_s = 1.0 / max(5.0, min(25.0, float(self.flight_cfg.rc_hz)))
        min_gap_s = max(0.030, min(period_s, float(self.flight_cfg.rc_event_driven_min_gap_s)))
        while not self._stop_event.is_set():
            tel = self.telemetry_buf.latest() if self.telemetry_buf is not None else None
            snap = self.controller.watchdog_tick(telemetry=tel)
            now_mono = time.monotonic()

            if snap.auto_land_requested and not self._auto_land_triggered:
                self._auto_land_triggered = True
                logger.error("Failsafe triggered AUTO-LAND! reasons=%s", snap.reasons)
                self.log_event("failsafe_autoland_triggered", reasons=list(snap.reasons))
                if self.armed:
                    threading.Thread(
                        target=self._do_land,
                        args=("failsafe_auto_land",),
                        name="tello-autoland",
                        daemon=True,
                    ).start()
                else:
                    self.controller.mark_landed()

            elif self.controller.is_airborne() and not self._in_transition.is_set():
                # Bypass min_gap_s ONLY on an active->zero braking transition (never spam 30Hz zero hover!)
                is_brake_edge = (not self._last_tx_rc.is_zero()) and snap.rc.is_zero()
                if (now_mono - self._last_rc_tx_ts) >= min_gap_s or is_brake_edge:
                    try:
                        self._send_rc_raw(snap.rc)
                        self._last_tx_rc = snap.rc
                        self._last_rc_tx_ts = time.monotonic()
                    except OSError as exc:
                        logger.warning("RC UDP send error: %s", exc)

            # Passive keepalive whenever we are NOT transmitting physical RC packets
            # (either on ground in ARMED mode, or at all times during DRY-RUN Stage 0!)
            need_keepalive = self.dry_run or (snap.mode == FlightMode.DISARMED_GROUND)
            if (
                need_keepalive
                and not self._in_transition.is_set()
                and (time.monotonic() - self._last_keepalive_ts) >= self.tello_cfg.keepalive_interval_s
            ):
                self._last_keepalive_ts = time.monotonic()
                try:
                    self.send_command("battery?", timeout_s=1.5)
                except Exception as exc:
                    logger.debug("Passive keepalive failed: %s", exc)

            self._rc_wakeup.clear()
            # Sleep until either a fresh frame/operator action wakes us OR periodic watchdog tick expires
            wait_s = max(0.005, period_s - (time.monotonic() - now_mono))
            woke = self._rc_wakeup.wait(timeout=wait_s)
            if woke and not self._stop_event.is_set():
                # Enforce minimum spacing to keep 2.4 GHz UDP clean (<= 25 Hz); allow instant brake edge
                latest_rc = self.controller.latest_snapshot.rc
                is_brake_edge = (not self._last_tx_rc.is_zero()) and latest_rc.is_zero()
                rem = min_gap_s - (time.monotonic() - self._last_rc_tx_ts)
                if rem > 0.002 and not is_brake_edge:
                    self._stop_event.wait(timeout=rem)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "armed": self.armed,
            "dry_run": self.dry_run,
            "rc_tx_count": self.rc_tx_count,
            "dry_run_rc_count": self.dry_run_rc_count,
            "takeoff_count": self.takeoff_count,
            "land_count": self.land_count,
            "emergency_count": self.emergency_count,
            "final_mode": self.controller.mode.value,
            "final_stage": int(self.controller.stage),
            "d_target": self.controller.d_target,
            "d_brake": self.controller.d_brake,
        }

    def stop(self) -> None:
        """Safe shutdown: auto-lands if armed & airborne (by FSM OR telemetry), sends streamoff."""
        if self.controller.is_airborne() or self._telemetry_confirms_airborne():
            if self.armed:
                logger.warning("Shutting down while airborne -> executing synchronous safe LAND!")
                self.controller.request_land("shutdown_autoland")
                self._do_land("shutdown_autoland")
            else:
                self.controller.mark_landed()

        self._stop_event.set()
        self._rc_wakeup.set()
        if self._rc_thread is not None and self._rc_thread.is_alive():
            self._rc_thread.join(timeout=2.0)

        if self._sock is not None:
            try:
                self.send_command("streamoff", timeout_s=1.0)
            except Exception:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

        if self._events_fp is not None:
            with self._events_lock:
                try:
                    self._events_fp.close()
                except OSError:
                    pass
                self._events_fp = None
