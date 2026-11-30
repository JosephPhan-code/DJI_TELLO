"""Thread-safe capacity-1 overwrite-oldest buffer preventing queue lag."""

from __future__ import annotations

import threading
from typing import Optional

from tello_tracker.types import FramePacket


class LatestFrameBuffer:
    """Guarantees the downstream pipeline always consumes the freshest frame.

    When inference/tracking falls behind the 30 fps stream, unread frames are
    overwritten and counted as `app_drops` rather than accumulating FIFO latency.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest: Optional[FramePacket] = None
        self._app_drops: int = 0
        self._closed: bool = False

    @property
    def app_drops(self) -> int:
        with self._lock:
            return self._app_drops

    def push(self, packet: FramePacket) -> None:
        with self._lock:
            if self._closed:
                return
            if self._latest is not None:
                self._app_drops += 1
            self._latest = packet
            self._event.set()

    def pop_latest(self, timeout_s: float = 0.5) -> Optional[FramePacket]:
        if not self._event.wait(timeout=timeout_s):
            return None
        with self._lock:
            if self._closed and self._latest is None:
                return None
            packet = self._latest
            self._latest = None
            self._event.clear()
            return packet

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._event.set()
