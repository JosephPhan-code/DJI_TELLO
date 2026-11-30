"""Immutable data contracts shared across all 7 modules.

Freezing these schemas in Phase 1 ensures Modules 1-7 remain strictly decoupled
and swappable across live Tello, Golden Dataset replay, and tracker benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import numpy as np


class TargetStatus(str, Enum):
    LOCKED = "LOCKED"
    COASTING = "COASTING"
    OCCLUDED = "OCCLUDED"
    EXIT_BOUNDARY = "EXIT_BOUNDARY"
    LOST = "LOST"


class SafetyMode(str, Enum):
    NOMINAL = "NOMINAL"
    DEGRADED = "DEGRADED"
    SAFE_HALT = "SAFE_HALT"


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Single parsed DJI Tello SDK 1.3 UDP 8890 telemetry packet."""

    rx_ns: int
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    yaw_deg: float = 0.0
    vgx: float = 0.0
    vgy: float = 0.0
    vgz: float = 0.0
    templ_c: int = 0
    temph_c: int = 0
    tof_cm: int = 0
    height_cm: int = 0
    battery_pct: int = 100
    baro_raw: float = 0.0
    flight_time_s: int = 0
    agx: float = 0.0
    agy: float = 0.0
    agz: float = 0.0


@dataclass(frozen=True)
class LetterboxMeta:
    """Geometry needed to map model coordinates back to original 960x720 space."""

    orig_w: int
    orig_h: int
    input_w: int
    input_h: int
    scale: float
    pad_x: int
    pad_y: int


@dataclass(frozen=True)
class FramePacket:
    """Decoded video frame stamped with CLOCK_MONOTONIC_RAW on arrival."""

    frame_id: int
    rx_ns: int
    rgb: np.ndarray  # H x W x 3 uint8 RGB
    width: int
    height: int
    decode_ms: float = 0.0
    telemetry: Optional[TelemetrySnapshot] = None
    # Optional receiver-thread pre-letterboxed UINT8 tensor (removes resize from main NPU loop)
    letterbox_rgb: Optional[np.ndarray] = None
    letterbox_meta: Optional[LetterboxMeta] = None
    letterbox_ms: float = 0.0


@dataclass(frozen=True)
class Detection:
    """Single object detection in original frame pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)


@dataclass(frozen=True)
class DetectionBatch:
    """All detections produced by Module 3 for a single FramePacket."""

    frame_id: int
    rx_ns: int
    detections: tuple[Detection, ...]
    infer_ms: float
    postproc_ms: float

    def to_array(self) -> np.ndarray:
        """Returns (N, 6) float32 array [x1, y1, x2, y2, score, class_id]."""
        if not self.detections:
            return np.empty((0, 6), dtype=np.float32)
        return np.array(
            [[d.x1, d.y1, d.x2, d.y2, d.score, float(d.class_id)] for d in self.detections],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class CMCResult:
    """Output of Module 4 SkySafeGatedCMC."""

    matrix: np.ndarray  # 2x3 float64 partial affine matrix [M | T]
    applied: bool
    reason: str
    num_inliers: int = 0
    inlier_ratio: float = 0.0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class Track:
    """Single active or coasting object track produced by Module 4."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    vx: float
    vy: float
    score: float
    class_id: int
    age: int
    hits: int
    time_since_update: int
    appearance: Optional[tuple[float, ...]] = None

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def diag(self) -> float:
        return float(np.hypot(self.width, self.height))


@dataclass(frozen=True)
class TrackList:
    """Tracking output for one frame."""

    frame_id: int
    rx_ns: int
    tracks: tuple[Track, ...]
    cmc: CMCResult
    track_ms: float
    dt_frames: float


@dataclass(frozen=True)
class TargetState:
    """Primary tracked drone state produced by Module 5."""

    frame_id: int
    frame_rx_ns: int
    state_ready_ns: int
    status: TargetStatus
    track_id: Optional[int]
    bbox_raw_xyxy: Optional[tuple[float, float, float, float]]
    bbox_smooth_xyxy: Optional[tuple[float, float, float, float]]
    center_norm_xy: Optional[tuple[float, float]]  # [-1, +1] relative to frame center
    velocity_px_s: tuple[float, float]
    confidence: float
    est_distance_m: Optional[float]
    distance_reliable: bool
    exit_direction_xy: Optional[tuple[float, float]] = None
    est_ms: float = 0.0
    missed_frames: int = 0


@dataclass(frozen=True)
class SafetyDecision:
    """Output of Module 6 Safety Supervisor gating Module 7."""

    mode: SafetyMode
    allow_sim_control: bool
    reasons: tuple[str, ...]
    frame_age_ms: float
    validated_state: TargetState


@dataclass(frozen=True)
class SimControlOutput:
    """Virtual closed-loop simulator output (NEVER transmitted to physical drone)."""

    frame_id: int
    safety_mode: SafetyMode
    yaw_cmd_virtual: float
    alt_cmd_virtual: float
    fwd_cmd_virtual: float
    sim_drone_yaw_deg: float
    sim_drone_alt_m: float
    sim_drone_dist_m: float
    e2e_local_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageTimings:
    """Per-frame microsecond/millisecond telemetry for bottleneck analysis."""

    frame_id: int
    rx_ns: int
    decode_ms: float
    preprocess_ms: float
    infer_ms: float
    postproc_ms: float
    cmc_ms: float
    track_ms: float
    estimate_ms: float
    safety_ms: float
    sim_ms: float
    local_e2e_ms: float
