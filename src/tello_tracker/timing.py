"""High-resolution monotonic clock utilities and RFC 3550 latency/jitter stats."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional
import numpy as np

from tello_tracker.types import StageTimings


_CLOCK_ID = getattr(time, "CLOCK_MONOTONIC_RAW", getattr(time, "CLOCK_MONOTONIC", None))


def now_ns() -> int:
    """Returns nanosecond monotonic ticks immune to NTP clock slew on Linux."""
    if _CLOCK_ID is not None and hasattr(time, "clock_gettime_ns"):
        return time.clock_gettime_ns(_CLOCK_ID)
    return time.perf_counter_ns()


class LatencyStats:
    """Collects per-stage percentile latencies, RFC 3550 jitter, and drop counts."""

    def __init__(self, expected_fps: float = 30.0, warmup_frames: int = 30) -> None:
        self.expected_fps = expected_fps
        self.nominal_ns = 1e9 / expected_fps
        self.warmup_frames = warmup_frames
        self._seen = 0
        self._stages: dict[str, list[float]] = {}
        self._prev_rx_ns: Optional[int] = None
        self._first_rx_ns: Optional[int] = None
        self._last_rx_ns: Optional[int] = None
        self.jitter_ms: float = 0.0
        self.app_drops: int = 0
        self.decoded_frames: int = 0

    def update_arrival(self, rx_ns: int) -> None:
        self.decoded_frames += 1
        if self._first_rx_ns is None:
            self._first_rx_ns = rx_ns
        self._last_rx_ns = rx_ns
        if self._prev_rx_ns is not None:
            d_ms = ((rx_ns - self._prev_rx_ns) - self.nominal_ns) / 1e6
            self.jitter_ms += (abs(d_ms) - self.jitter_ms) / 16.0
        self._prev_rx_ns = rx_ns

    def record_timings(self, timings: StageTimings) -> None:
        self._seen += 1
        if self._seen <= self.warmup_frames:
            return
        fields = {
            "decode": timings.decode_ms,
            "preprocess": timings.preprocess_ms,
            "infer": timings.infer_ms,
            "postproc": timings.postproc_ms,
            "cmc": timings.cmc_ms,
            "track": timings.track_ms,
            "estimate": timings.estimate_ms,
            "safety": timings.safety_ms,
            "sim": timings.sim_ms,
            "local_e2e": timings.local_e2e_ms,
        }
        for name, val in fields.items():
            self._stages.setdefault(name, []).append(val)

    def effective_fps(self) -> float:
        if self._first_rx_ns is None or self._last_rx_ns is None or self.decoded_frames < 2:
            return 0.0
        elapsed_s = (self._last_rx_ns - self._first_rx_ns) / 1e9
        if elapsed_s <= 0.0:
            return 0.0
        return (self.decoded_frames - 1) / elapsed_s

    def estimated_upstream_drop_pct(self) -> float:
        if self._first_rx_ns is None or self._last_rx_ns is None:
            return 0.0
        elapsed_s = (self._last_rx_ns - self._first_rx_ns) / 1e9
        expected = elapsed_s * self.expected_fps
        if expected <= 1.0:
            return 0.0
        dropped = max(0.0, expected - self.decoded_frames)
        return 100.0 * dropped / expected

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, vals in self._stages.items():
            arr = np.asarray(vals, dtype=np.float64)
            out[name] = {
                "n": float(len(arr)),
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
                "max_ms": float(arr.max()),
                "std_ms": float(arr.std()),
            }
        return out

    def format_report(self) -> str:
        lines = ["=== Latency & Throughput Report (Post-Warmup) ==="]
        for name, s in self.summary().items():
            lines.append(
                f"{name:11s} | n={int(s['n']):5d} | mean={s['mean_ms']:6.2f}ms | "
                f"p50={s['p50_ms']:6.2f}ms | p95={s['p95_ms']:6.2f}ms | "
                f"p99={s['p99_ms']:6.2f}ms | max={s['max_ms']:6.2f}ms"
            )
        lines.append(
            f"Effective FPS: {self.effective_fps():.2f} | "
            f"RFC3550 Jitter: {self.jitter_ms:.2f} ms | "
            f"App Drops: {self.app_drops} | "
            f"Est. Upstream Drop: {self.estimated_upstream_drop_pct():.1f}%"
        )
        return "\n".join(lines)


class JSONLMetricsLogger:
    """Lightweight append-only per-frame metrics logger."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "w", encoding="utf-8")

    def log(self, record: dict) -> None:
        self._fp.write(json.dumps(record) + "\n")

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
