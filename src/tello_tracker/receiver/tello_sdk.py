"""Minimal safe DJI Tello (TLW004, SDK 1.3) UDP session & 10 Hz telemetry receiver.

SAFETY DESIGN:
- Strictly allowlists ONLY passive session/read commands on UDP 8889
  (`command`, `streamon`, `streamoff`, `battery?`, `temp?`, `height?`, `wifi?`, etc.).
- Explicitly rejects ALL autonomous flight commands (`takeoff`, `land`, `rc`,
  `go`, `forward`, `back`, `left`, `right`, `up`, `down`, `cw`, `ccw`, `flip`,
  `curve`) with PermissionError.
- Fixes DJITelloPy's known pacing bug (`time.sleep(diff)` -> `sleep(min_gap - diff)`).
"""

from __future__ import annotations

from collections import deque
import logging
import socket
import threading
import time
from typing import Optional

from tello_tracker.config import TelloConfig
from tello_tracker.timing import now_ns
from tello_tracker.types import TelemetrySnapshot

logger = logging.getLogger(__name__)

# Consumer TLW004 SDK 1.3 passive/read-only allowlist (NO flight actuation!)
SAFE_READ_ONLY_COMMANDS = frozenset(
    {
        "command",
        "streamon",
        "streamoff",
        "battery?",
        "time?",
        "height?",
        "temp?",
        "attitude?",
        "baro?",
        "acceleration?",
        "tof?",
        "wifi?",
        "speed?",
    }
)


def parse_tello_state_string(raw_text: str, rx_ns: int) -> Optional[TelemetrySnapshot]:
    """Parses Tello SDK 1.3 UDP 8890 ASCII telemetry string.

    Example consumer TLW004 packet:
    pitch:0;roll:0;yaw:0;vgx:0;vgy:0;vgz:0;templ:45;temph:48;tof:10;h:0;bat:92;baro:136.50;time:0;agx:0.00;agy:0.00;agz:-1000.00;\r\n
    """
    cleaned = raw_text.strip()
    if not cleaned or ":" not in cleaned:
        return None
    kv: dict[str, str] = {}
    for token in cleaned.split(";"):
        if ":" not in token:
            continue
        k, v = token.split(":", 1)
        kv[k.strip()] = v.strip()

    if "bat" not in kv and "pitch" not in kv:
        return None

    def _f(key: str, default: float = 0.0) -> float:
        try:
            return float(kv[key])
        except (KeyError, ValueError):
            return default

    def _i(key: str, default: int = 0) -> int:
        try:
            return int(float(kv[key]))
        except (KeyError, ValueError):
            return default

    return TelemetrySnapshot(
        rx_ns=rx_ns,
        pitch_deg=_f("pitch"),
        roll_deg=_f("roll"),
        yaw_deg=_f("yaw"),
        vgx=_f("vgx"),
        vgy=_f("vgy"),
        vgz=_f("vgz"),
        templ_c=_i("templ"),
        temph_c=_i("temph"),
        tof_cm=_i("tof"),
        height_cm=_i("h"),
        battery_pct=_i("bat", 100),
        baro_raw=_f("baro"),
        flight_time_s=_i("time"),
        agx=_f("agx"),
        agy=_f("agy"),
        agz=_f("agz"),
    )


class TelemetryRingBuffer:
    """Thread-safe ring buffer of 10 Hz UDP 8890 telemetry packets."""

    def __init__(self, maxlen: int = 64) -> None:
        self._lock = threading.Lock()
        self._buf: deque[TelemetrySnapshot] = deque(maxlen=maxlen)

    def push(self, snap: TelemetrySnapshot) -> None:
        with self._lock:
            self._buf.append(snap)

    def latest(self) -> Optional[TelemetrySnapshot]:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def nearest_to(self, target_ns: int) -> Optional[TelemetrySnapshot]:
        """Returns telemetry snapshot closest in time to `target_ns`."""
        with self._lock:
            if not self._buf:
                return None
            return min(self._buf, key=lambda s: abs(s.rx_ns - target_ns))


class TelemetryListener:
    """Listens asynchronously on UDP 0.0.0.0:8890 for Tello state packets."""

    def __init__(self, port: int = 8890) -> None:
        self.port = port
        self.buffer = TelemetryRingBuffer()
        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_event.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", self.port))
        self._sock.settimeout(0.25)
        self._thread = threading.Thread(target=self._loop, name="tello-telemetry", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                data, _ = self._sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            rx_ns = now_ns()
            snap = parse_tello_state_string(data.decode("utf-8", errors="ignore"), rx_ns)
            if snap is not None:
                self.buffer.push(snap)

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class SafeTelloSession:
    """Minimal passive-only SDK 1.3 UDP 8889 session manager (NO flight commands)."""

    MIN_CMD_GAP_S = 0.25

    def __init__(self, cfg: TelloConfig) -> None:
        if cfg.allow_flight_commands:
            raise ValueError("Flight commands are strictly prohibited in this research platform.")
        self.cfg = cfg
        self._addr = (cfg.ip, cfg.command_port)
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._last_cmd_ts = 0.0
        self._stop_event = threading.Event()
        self._keepalive_thread: Optional[threading.Thread] = None

    def send_safe_command(self, cmd: str, timeout_s: float = 3.0) -> str:
        cmd_clean = cmd.strip().lower()
        if cmd_clean not in SAFE_READ_ONLY_COMMANDS:
            raise PermissionError(
                f"Blocked disallowed Tello command '{cmd}'. "
                f"Only passive SDK 1.3 commands are permitted: {sorted(SAFE_READ_ONLY_COMMANDS)}"
            )

        with self._lock:
            if self._sock is None:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self._sock.bind(("0.0.0.0", self.cfg.command_port))

            # Corrected pacing delay (fixes DJITelloPy L445-448 sleep(diff) bug)
            elapsed = time.monotonic() - self._last_cmd_ts
            if elapsed < self.MIN_CMD_GAP_S:
                time.sleep(self.MIN_CMD_GAP_S - elapsed)

            self._sock.settimeout(timeout_s)
            self._sock.sendto(cmd_clean.encode("ascii"), self._addr)
            deadline = time.monotonic() + timeout_s
            reply = "timeout"
            while time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                self._sock.settimeout(rem)
                try:
                    resp, _ = self._sock.recvfrom(256)
                except socket.timeout:
                    break
                # Ignore stray non-ASCII binary packets left in UDP 8889 socket buffer
                if all(32 <= b <= 126 or b in (9, 10, 13) for b in resp):
                    text = resp.decode("ascii", errors="ignore").strip()
                    if text:
                        reply = text
                        break
            self._last_cmd_ts = time.monotonic()
            return reply

    def start_stream(self) -> tuple[str, str]:
        r1 = self.send_safe_command("command")
        r2 = self.send_safe_command("streamon")
        self._stop_event.clear()
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, name="tello-keepalive", daemon=True
        )
        self._keepalive_thread.start()
        return r1, r2

    def _keepalive_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.cfg.keepalive_interval_s):
            try:
                reply = self.send_safe_command("battery?", timeout_s=2.0)
                logger.debug("Tello passive keepalive battery?: %s", reply)
            except Exception as exc:  # pragma: no cover - hardware network error path
                logger.warning("Keepalive battery? failed: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            self._keepalive_thread.join(timeout=1.0)
        if self._sock is not None:
            try:
                self.send_safe_command("streamoff", timeout_s=1.0)
            except Exception:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
