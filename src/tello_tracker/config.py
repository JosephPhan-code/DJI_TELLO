"""Typed configuration loader for the 7-module tracking architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class TelloConfig:
    ip: str = "192.168.10.1"
    command_port: int = 8889
    state_port: int = 8890
    video_port: int = 11111
    frame_width: int = 960
    frame_height: int = 720
    nominal_fps: float = 30.0
    udp_rcvbuf_bytes: int = 524288
    keepalive_interval_s: float = 8.0
    allow_flight_commands: bool = False  # Hard-locked False for research safety
    video_backend: str = "gstreamer"
    avdec_max_threads: int = 1
    videoconvert_threads: int = 2
    # Zero-reencode GStreamer tee Matroska (.mkv) flight blackbox recording (0 ms E2E impact)
    record_raw_video: bool = False


@dataclass
class PreprocessConfig:
    input_width: int = 640
    input_height: int = 640
    pad_value: int = 114
    interpolation: str = "area"
    cmc_downscale: int = 2
    # Run letterbox resize on receiver thread (4-slot ring buffer) to remove CPU stall from NPU loop
    offload_to_receiver: bool = True


@dataclass
class DetectorConfig:
    hef_path: str = "/path/to/yolo26s_p2.hef"
    architecture: str = "yolo26s_p2"
    strides: list[int] = field(default_factory=lambda: [4, 8, 16, 32])
    num_classes: int = 1
    class_names: list[str] = field(default_factory=lambda: ["drone"])
    conf_threshold: float = 0.10
    apply_nms: bool = False
    nms_iou_threshold: float = 0.45
    max_detections: int = 100
    batch_size: int = 1
    # Double-buffered ping-pong Hailo InferModel bindings pool (>=2 prevents buffer contention)
    async_pool_size: int = 2
    output_heads: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrackerConfig:
    algorithm: str = "ocsort"
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.50
    match_thresh: float = 0.70
    track_buffer_frames: int = 30
    use_buffered_iou: bool = True
    biou_expand_ratio: float = 0.40
    biou_min_pad_px: float = 14.0
    ocsort_delta_t: int = 3
    ocsort_inertia: float = 0.20
    lost_vel_damping: float = 0.90
    # Low-confidence false-positive background rejection (prevents giant-box hijack in Stage-3)
    low_det_sanity_conf: float = 0.28
    low_det_max_area_ratio: float = 0.45
    low_det_max_scale_ratio: float = 2.2
    # ISS-002 / ISS-003: Fast-motion DIoU rescue, NSA-Kalman & Hybrid KLT coasting bridge
    use_nsa_kalman: bool = True
    nsa_noise_scale: float = 3.0
    use_diou_fast_leap: bool = True
    fast_leap_max_dist_norm: float = 0.22
    fast_leap_max_scale_ratio: float = 2.5
    use_klt_coast_bridge: bool = True
    klt_min_inliers: int = 4
    klt_max_shift_ratio: float = 0.18
    # ISS-004: Lightweight HSV appearance disambiguation (active when >= 2 tracks)
    use_hsv_appearance: bool = True
    appearance_weight: float = 0.25
    # Zero-cost gyro/IMU yaw-rate horizontal prediction when optical-flow CMC is OFF
    use_imu_yaw_compensation: bool = True
    camera_hfov_deg: float = 69.0
    imu_yaw_min_step_deg: float = 0.3
    imu_yaw_max_step_deg: float = 25.0


@dataclass
class CMCConfig:
    enabled: bool = True
    method: str = "sparse_lk"
    max_corners: int = 250
    quality_level: float = 0.01
    min_distance: int = 10
    max_target_area_ratio: float = 0.40
    min_inliers: int = 15
    min_inlier_ratio: float = 0.50
    min_scale: float = 0.92
    max_scale: float = 1.08
    max_rotation_deg: float = 10.0
    max_translation_ratio: float = 0.15


@dataclass
class EstimationConfig:
    pos_min_cutoff_hz: float = 1.2
    pos_beta: float = 0.03
    size_min_cutoff_hz: float = 0.6
    size_beta: float = 0.01
    d_cutoff_hz: float = 1.0
    coast_max_frames: int = 5
    occluded_max_frames: int = 25
    exit_border_margin_ratio: float = 0.03
    focal_length_px: float = 700.0
    target_drone_diag_m: float = 0.25
    min_reliable_diag_px: float = 25.0
    # Zombie primary-track handover: switch immediately if current primary misses >= N frames
    # while another actively observed live track is clearly visible (spatially & appearance gated!).
    zombie_handover_miss_frames: int = 2
    zombie_handover_min_conf: float = 0.35
    zombie_handover_persistent_hits: int = 3
    zombie_handover_persistent_conf: float = 0.22
    zombie_handover_max_dist_ratio: float = 0.38
    zombie_handover_min_appearance_sim: float = 0.40


@dataclass
class SafetyConfig:
    stale_degraded_ms: float = 250.0
    stale_halt_ms: float = 500.0
    telemetry_timeout_s: float = 1.5
    video_timeout_s: float = 1.0
    tello_max_temp_c: int = 82
    tello_min_battery_pct: int = 15
    pi_max_temp_c: float = 78.0
    max_single_frame_jump_ratio: float = 0.35


@dataclass
class SimulationConfig:
    kp_yaw: float = 45.0
    kd_yaw: float = 8.0
    kp_alt: float = 35.0
    kd_alt: float = 6.0
    kp_dist: float = 30.0
    desired_box_diag_norm: float = 0.12
    max_cmd: float = 50.0
    headless: bool = True
    preview_hz: float = 10.0


@dataclass
class FlightControlConfig:
    """Supervised Leader-Follower Visual Servoing configuration (strictly opt-in)."""

    enabled: bool = False
    default_stage: int = 1  # 1=YAW_ONLY, 2=YAW_ALT, 3=FOLLOW_3DOF
    rc_hz: float = 15.0
    # Event-driven immediate RC wake-up rate limit (0.040s => up to 25 Hz on fresh frames)
    rc_event_driven_min_gap_s: float = 0.040

    # Empirically identified PD gains from real Tello TLW004 flights (012521..194154)
    kp_yaw: float = 95.0
    kd_yaw: float = 9.0
    kp_alt: float = 75.0
    kd_alt: float = 8.0
    kp_dist: float = 160.0
    kd_dist: float = 16.0

    # Deadzones (normalized coordinates) & empirically measured Tello firmware deadband
    deadzone_x: float = 0.06
    deadzone_y: float = 0.08
    deadzone_diag: float = 0.03
    # Schmitt hysteresis deadzone exit ratios (<1.0): exit at ratio*deadzone, enter at deadzone
    hysteresis_exit_ratio: float = 0.70
    # Smooth continuous deadband compensation + nonlinear edge boost + ISS-001 anti-reversal
    use_continuous_deadband: bool = False
    anti_reversal_clamp: bool = True
    deadband_offset_yaw: int = 14
    deadband_offset_ud: int = 15
    deadband_offset_fb: int = 10
    edge_boost_yaw: float = 0.70
    edge_boost_alt: float = 0.80
    edge_boost_dist: float = 0.0
    # ISS-001: Scale-invariant log-depth forward/back control: e_depth = ln(d_target / d_norm)
    use_log_depth: bool = False
    deadzone_log_depth: float = 0.085
    kp_log_dist: float = 55.0
    kd_log_dist: float = 6.0
    # Legacy floor fallback (used when use_continuous_deadband is False)
    min_effective_yaw: int = 20
    min_effective_ud: int = 18
    min_effective_fb: int = 12

    # Bounded predictive velocity feedforward (compensates Wi-Fi + vision loop latency)
    lead_time_s: float = 0.0
    max_lead_norm: float = 0.16
    lead_min_locked_frames: int = 3
    # ISS-002: Optional IMU-bounded yaw recovery pan on rapid EXIT_BOUNDARY (opt-in)
    exit_recovery_enabled: bool = False
    exit_recovery_max_s: float = 1.0
    exit_recovery_max_yaw_deg: float = 30.0
    exit_recovery_yaw_rc: int = 24
    exit_recovery_min_vel_px_s: float = 120.0
    # ISS-004: Multi-Object Proximity Shield (brake if ANY valid secondary drone enters d_brake)
    multi_target_proximity_shield: bool = True
    multi_target_shield_min_conf: float = 0.35

    # Per-axis RC caps ([-100, +100] Tello SDK 1.3 scale)
    max_yaw: int = 80
    max_ud: int = 60
    max_fb: int = 30
    max_lr: int = 0
    max_brake_fb: int = 28
    manual_rc_speed: int = 25
    manual_yaw_speed: int = 45

    # Stand-off distance proxy (box diagonal / frame diagonal) & smooth centering taper
    d_target: float = 0.14
    d_brake: float = 0.26
    d_min_valid: float = 0.025
    fb_center_gate_x: float = 0.35
    fb_center_gate_y: float = 0.35
    fb_center_taper_ratio: float = 0.55  # 100% fb inside 0.55*gate, linear taper to 0% at 1.0*gate

    # Indoor altitude safety cage (Tello takeoff hovers at h=60cm / tof=80cm, so h_min=40 allows descent)
    h_min_cm: int = 40
    h_max_cm: int = 220

    # Slew-rate limiter, short-coast continuity, DEGRADED derating, & target-loss auto-resume
    slew_rate_per_tick: int = 18
    degraded_gain_scale: float = 0.5
    short_coast_frames: int = 0  # Keep yaw/ud authority for 1..N brief blur frames (fb>0 still locked!)
    deriv_alpha: float = 0.35
    auto_resume_max_lost_s: float = 25.0
    auto_resume_confirm_frames: int = 3

    # Flight-specific failsafe thresholds
    stale_halt_ms: float = 400.0
    video_halt_s: float = 1.0
    link_autoland_s: float = 4.0
    warn_battery_pct: int = 20
    critical_battery_pct: int = 15
    warn_temp_c: int = 82
    critical_temp_c: int = 85


@dataclass
class AppConfig:
    tello: TelloConfig = field(default_factory=TelloConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    cmc: CMCConfig = field(default_factory=CMCConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    flight: FlightControlConfig = field(default_factory=FlightControlConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        cfg = cls(
            tello=TelloConfig(**raw.get("tello", {})),
            preprocess=PreprocessConfig(**raw.get("preprocess", {})),
            detector=DetectorConfig(**raw.get("detector", {})),
            tracker=TrackerConfig(**raw.get("tracker", {})),
            cmc=CMCConfig(**raw.get("cmc", {})),
            estimation=EstimationConfig(**raw.get("estimation", {})),
            safety=SafetyConfig(**raw.get("safety", {})),
            simulation=SimulationConfig(**raw.get("simulation", {})),
            flight=FlightControlConfig(**raw.get("flight", {})),
        )
        if cfg.tello.allow_flight_commands:
            raise ValueError(
                "Safety boundary violation: allow_flight_commands must remain False. "
                "Autonomous physical drone flight is strictly disabled in this research system."
            )
        return cfg
