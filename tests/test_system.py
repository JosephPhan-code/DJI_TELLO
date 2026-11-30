"""Unit, safety-boundary, and end-to-end verification tests for all 7 modules."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from tello_tracker.config import AppConfig, CMCConfig, EstimationConfig, PreprocessConfig, SafetyConfig, SimulationConfig, TelloConfig, TrackerConfig
from tello_tracker.detector.base import SyntheticDroneDetector
from tello_tracker.detector.hailo_yolo26_p2 import (
    HeadTensorSpec,
    QuantParams,
    decode_yolo26_p2_quant_outputs,
    decode_yolo26_p2_raw_outputs,
    infer_head_specs_from_shapes,
)
from tello_tracker.estimation.state_estimator import OneEuroFilter, TargetStateEstimator
from tello_tracker.pipeline import TrackingPipeline
from tello_tracker.preprocess.preprocessor import (
    LetterboxPreprocessor,
    compute_letterbox_meta,
    unpad_xyxy,
)
from tello_tracker.receiver.gst_receiver import build_tello_gst_pipeline_str
from tello_tracker.receiver.latest_buffer import LatestFrameBuffer
from tello_tracker.receiver.replay_receiver import SyntheticDroneScenario
from tello_tracker.receiver.tello_sdk import SafeTelloSession, parse_tello_state_string
from tello_tracker.safety.supervisor import SafetySupervisor
from tello_tracker.sim.simulator import VirtualDroneFeedbackSimulator
from tello_tracker.timing import now_ns
from tello_tracker.tracker.cmc import IDENTITY_2X3, SkySafeGatedCMC
from tello_tracker.tracker.kalman import DynamicDtKalmanFilter
from tello_tracker.tracker.metrics import buffered_iou_batch, iou_batch
from tello_tracker.tracker.trackers import create_tracker
from tello_tracker.types import (
    Detection,
    FramePacket,
    SafetyMode,
    TargetState,
    TargetStatus,
    TelemetrySnapshot,
)

ROOT = Path(__file__).resolve().parents[1]


# --- 1. Safety & Air-Gap Invariants ---

def test_safe_tello_session_blocks_all_flight_and_edu_commands() -> None:
    session = SafeTelloSession(TelloConfig())
    forbidden = [
        "takeoff",
        "land",
        "rc 10 0 0 0",
        "forward 50",
        "go 20 20 20 20",
        "cw 90",
        "flip f",
        "ap myssid mypass",
        "motoron",
        "setfps high",
    ]
    for cmd in forbidden:
        with pytest.raises(PermissionError):
            session.send_safe_command(cmd)


def test_simulator_is_air_gapped_from_network_and_drone_commands() -> None:
    sim_src = (ROOT / "src" / "tello_tracker" / "sim" / "simulator.py").read_text(encoding="utf-8")
    for banned_token in ("import socket", "tello_sdk", "8889", "sendto", "send_rc"):
        assert banned_token not in sim_src, f"Banned token '{banned_token}' found in simulator.py!"


def test_config_loads_and_locks_flight_commands_off() -> None:
    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_yolo26s_p2.yaml")
    assert cfg.tello.allow_flight_commands is False
    assert cfg.tello.frame_width == 960
    assert cfg.tello.frame_height == 720
    assert cfg.detector.strides == [4, 8, 16, 32]


# --- 2. Module 1: Receiver, Buffer, Telemetry, GStreamer String ---

def test_latest_frame_buffer_overwrites_stale_frames() -> None:
    buf = LatestFrameBuffer()
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    for fid in (1, 2, 3):
        buf.push(FramePacket(frame_id=fid, rx_ns=fid * 1000, rgb=dummy, width=10, height=10))
    assert buf.app_drops == 2
    latest = buf.pop_latest(timeout_s=0.1)
    assert latest is not None and latest.frame_id == 3


def test_parse_consumer_tlw004_telemetry() -> None:
    raw = "pitch:-1;roll:2;yaw:45;vgx:5;vgy:0;vgz:-1;templ:62;temph:68;tof:120;h:110;bat:78;baro:136.50;time:42;agx:12.00;agy:-4.00;agz:-998.00;\r\n"
    snap = parse_tello_state_string(raw, rx_ns=123456)
    assert snap is not None
    assert snap.pitch_deg == -1.0
    assert snap.temph_c == 68
    assert snap.battery_pct == 78
    assert snap.tof_cm == 120


def test_gstreamer_pipeline_matches_raw_annex_b_contract() -> None:
    pipe = build_tello_gst_pipeline_str(TelloConfig())
    assert "udpsrc address=0.0.0.0 port=11111" in pipe
    assert "h264parse" in pipe
    assert "avdec_h264 max-threads=1" in pipe
    assert "video/x-raw,format=RGB" in pipe
    assert "drop=true max-buffers=1 sync=false" in pipe
    assert "rtph264depay" not in pipe
    assert "skip-first-bytes" not in pipe
    assert "alignment=nal" not in pipe  # Unfixed capsfilter causes gstcapsfilter error (-5)


# --- 3. Module 2: Preprocessor ---

def test_letterbox_960x720_to_640x640_roundtrip() -> None:
    meta = compute_letterbox_meta(960, 720, 640, 640)
    assert math.isclose(meta.scale, 640.0 / 960.0, rel_tol=1e-5)
    assert meta.pad_x == 0
    assert meta.pad_y == 80

    prep = LetterboxPreprocessor(PreprocessConfig())
    rgb = np.full((720, 960, 3), 200, dtype=np.uint8)
    pkt = FramePacket(frame_id=1, rx_ns=now_ns(), rgb=rgb, width=960, height=720)
    canvas, m2, gray, _ = prep.process(pkt, slot=0, need_cmc_gray=True)
    assert canvas.shape == (640, 640, 3) and canvas.dtype == np.uint8
    assert int(canvas[0, 0, 0]) == 114  # top pad
    assert int(canvas[320, 320, 0]) == 200  # active image area
    assert gray is not None and gray.shape == (360, 480)

    # Box in model space (320, 240, 340, 260) -> orig space (480, 240, 510, 270)
    orig = unpad_xyxy(np.array([[320.0, 240.0, 340.0, 260.0]], dtype=np.float32), m2)
    assert np.allclose(orig[0], [480.0, 240.0, 510.0, 270.0], atol=1e-3)


# --- 4. Module 3: YOLO26s-P2 4-Head Raw Pre-Thresholding Decoder ---

def test_yolo26s_p2_decoder_extracts_tiny_drone_from_p2_head() -> None:
    shapes = {
        "p2_box": (160, 160, 4),
        "p2_cls": (160, 160, 1),
        "p3_box": (80, 80, 4),
        "p3_cls": (80, 80, 1),
        "p4_box": (40, 40, 4),
        "p4_cls": (40, 40, 1),
        "p5_box": (20, 20, 4),
        "p5_cls": (20, 20, 1),
    }
    specs = infer_head_specs_from_shapes(shapes, input_size=640, strides=[4, 8, 16, 32], num_classes=1)
    assert [s.stride for s in specs] == [4, 8, 16, 32]

    # Fill all 34,000 cells with strong background logit (-10.0)
    outputs = {k: np.full(v, -10.0, dtype=np.float32) for k, v in shapes.items()}
    # Inject a tiny 16x16px drone on P2/4 head at cell (y=60, x=80) -> model center (322, 242)
    outputs["p2_cls"][60, 80, 0] = 2.5  # sigmoid(2.5) ~ 0.924
    outputs["p2_box"][60, 80, :] = [2.0, 2.0, 2.0, 2.0]  # +/- 8 px in 640 space

    meta = compute_letterbox_meta(960, 720, 640, 640)
    dets = decode_yolo26_p2_raw_outputs(
        outputs=outputs,
        head_specs=specs,
        conf_threshold=0.10,
        meta=meta,
        scores_are_logits=True,
        apply_nms=False,
    )
    assert len(dets) == 1
    d = dets[0]
    assert d.score > 0.90
    # Model box [314, 234, 330, 250] -> orig 960x720 [471, 231, 495, 255]
    assert abs(d.x1 - 471.0) < 1.0
    assert abs(d.y1 - 231.0) < 1.0
    assert abs(d.x2 - 495.0) < 1.0
    assert abs(d.y2 - 255.0) < 1.0


def test_yolo26s_p2_native_uint16_zero_dequant_matches_best_hef() -> None:
    """Verifies UINT16 integer pre-thresholding with exact best.hef quant_info from Pi 5."""
    specs = [
        HeadTensorSpec(4, "yolo26s_p2/conv70", "yolo26s_p2/conv73"),
        HeadTensorSpec(8, "yolo26s_p2/conv86", "yolo26s_p2/conv89"),
        HeadTensorSpec(16, "yolo26s_p2/conv101", "yolo26s_p2/conv105"),
        HeadTensorSpec(32, "yolo26s_p2/conv116", "yolo26s_p2/conv119"),
    ]
    qparams = {
        "yolo26s_p2/conv70": QuantParams(0.00044076, 4290.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv73": QuantParams(0.00335594, 32128.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv86": QuantParams(0.00044263, 0.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv89": QuantParams(0.00323907, 32107.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv101": QuantParams(0.00052172, 0.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv105": QuantParams(0.00106178, 32767.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv116": QuantParams(0.00037270, 0.0, np.dtype(np.uint16)),
        "yolo26s_p2/conv119": QuantParams(0.00107707, 31786.0, np.dtype(np.uint16)),
    }
    outputs = {
        "yolo26s_p2/conv70": np.full((160, 160, 4), 4290, dtype=np.uint16),
        "yolo26s_p2/conv73": np.full((160, 160, 1), 10000, dtype=np.uint16),
        "yolo26s_p2/conv86": np.zeros((80, 80, 4), dtype=np.uint16),
        "yolo26s_p2/conv89": np.full((80, 80, 1), 10000, dtype=np.uint16),
        "yolo26s_p2/conv101": np.zeros((40, 40, 4), dtype=np.uint16),
        "yolo26s_p2/conv105": np.full((40, 40, 1), 10000, dtype=np.uint16),
        "yolo26s_p2/conv116": np.zeros((20, 20, 4), dtype=np.uint16),
        "yolo26s_p2/conv119": np.full((20, 20, 1), 10000, dtype=np.uint16),
    }
    # Inject logit +2.5 on P2/4 cell (y=60, x=80) and ltrb=2.0 strides (8px in 640 space)
    outputs["yolo26s_p2/conv73"][60, 80, 0] = int(round(2.5 / 0.00335594 + 32128.0))
    outputs["yolo26s_p2/conv70"][60, 80, :] = int(round(2.0 / 0.00044076 + 4290.0))

    meta = compute_letterbox_meta(960, 720, 640, 640)
    dets = decode_yolo26_p2_quant_outputs(
        outputs=outputs,
        head_specs=specs,
        qparams=qparams,
        conf_threshold=0.10,
        meta=meta,
        apply_nms=True,
    )
    assert len(dets) == 1
    assert dets[0].score > 0.90
    assert abs(dets[0].x1 - 471.0) < 1.0 and abs(dets[0].x2 - 495.0) < 1.0


# --- 5. Module 4: Buffered-IoU, Dynamic-dt KF, SkySafeGatedCMC, Trackers ---

def test_buffered_iou_recovers_tiny_fast_drone_where_standard_iou_is_zero() -> None:
    box_prev = np.array([[100.0, 100.0, 120.0, 118.0]], dtype=np.float32)
    box_curr = np.array([[126.0, 102.0, 146.0, 120.0]], dtype=np.float32)  # 26px jump (> width)
    assert float(iou_batch(box_prev, box_curr)[0, 0]) == 0.0
    assert float(buffered_iou_batch(box_prev, box_curr, expand_ratio=0.4, min_pad_px=14.0)[0, 0]) > 0.25


def test_dynamic_dt_kalman_and_lost_clamping() -> None:
    kf = DynamicDtKalmanFilter()
    m, c = kf.initiate(np.array([100.0, 100.0, 30.0, 20.0]))
    m[4] = 5.0  # vx = 5 px/frame
    m[6] = -3.0  # shrinking vw
    m1, _ = kf.predict(m, c, dt_frames=1.0, is_lost=False)
    m3, _ = kf.predict(m, c, dt_frames=3.0, is_lost=False)
    assert math.isclose(m1[0], 105.0, abs_tol=1e-4)
    assert math.isclose(m3[0], 115.0, abs_tol=1e-4)

    # On lost frames, vw/vh must clamp to 0 so box size stays fixed and vx damps
    ml, _ = kf.predict(m, c, dt_frames=1.0, is_lost=True, lost_vel_damping=0.8)
    assert math.isclose(ml[2], 30.0, abs_tol=1e-4)
    assert ml[4] < 5.0


def test_sky_safe_cmc_gates_off_on_plain_sky_and_huge_target() -> None:
    cmc = SkySafeGatedCMC(CMCConfig(enabled=True), downscale=2)
    sky_frame = np.full((360, 480), 180, dtype=np.uint8)
    r1 = cmc.estimate(sky_frame, (), 960, 720)
    r2 = cmc.estimate(sky_frame, (), 960, 720)
    assert r1.applied is False
    assert r2.applied is False
    assert np.allclose(r2.matrix, IDENTITY_2X3)

    # Huge target (>40% of 960x720) must trip Gate 1
    huge_det = (Detection(0.0, 0.0, 700.0, 600.0, 0.9, 0),)
    r3 = cmc.estimate(sky_frame, huge_det, 960, 720)
    assert r3.applied is False
    assert r3.reason == "gate_target_area_exceeded"


# --- 6. Module 5, 6, 7: One-Euro, Safety Supervisor Fault Injection, End-to-End Pipeline ---

def test_one_euro_filter_reduces_stationary_jitter() -> None:
    rng = np.random.default_rng(123)
    raw = 300.0 + rng.normal(0.0, 3.0, size=100)
    f = OneEuroFilter(min_cutoff_hz=0.8, beta=0.01)
    smoothed = np.array([f.filter(float(v), i / 30.0) for i, v in enumerate(raw)])
    assert float(np.std(smoothed[15:])) < 0.5 * float(np.std(raw[15:]))


def test_safety_supervisor_fault_injection_and_simulator_zeroing() -> None:
    sup = SafetySupervisor(SafetyConfig())
    sim = VirtualDroneFeedbackSimulator(SimulationConfig())
    t0 = now_ns()

    nominal_state = TargetState(
        frame_id=1,
        frame_rx_ns=t0,
        state_ready_ns=t0,
        status=TargetStatus.LOCKED,
        track_id=1,
        bbox_raw_xyxy=(500.0, 340.0, 540.0, 370.0),
        bbox_smooth_xyxy=(500.0, 340.0, 540.0, 370.0),
        center_norm_xy=(0.08, -0.02),
        velocity_px_s=(10.0, 0.0),
        confidence=0.9,
        est_distance_m=3.5,
        distance_reliable=True,
    )
    ok_tel = TelemetrySnapshot(rx_ns=t0, battery_pct=80, temph_c=55)
    dec_ok = sup.evaluate(nominal_state, telemetry=ok_tel, eval_ns=t0 + 20_000_000, require_telemetry=True)
    assert dec_ok.mode == SafetyMode.NOMINAL
    assert dec_ok.allow_sim_control is True

    # Fault 1: Stale frame (600 ms > 500 ms halt threshold)
    dec_stale = sup.evaluate(nominal_state, telemetry=ok_tel, eval_ns=t0 + 600_000_000, require_telemetry=True)
    assert dec_stale.mode == SafetyMode.SAFE_HALT
    out_stale = sim.step(dec_stale)
    assert (out_stale.yaw_cmd_virtual, out_stale.alt_cmd_virtual, out_stale.fwd_cmd_virtual) == (0.0, 0.0, 0.0)

    # Fault 2: Tello ground overheat (temph = 85 C >= 82 C)
    hot_tel = TelemetrySnapshot(rx_ns=t0, battery_pct=80, temph_c=85)
    dec_hot = sup.evaluate(nominal_state, telemetry=hot_tel, eval_ns=t0 + 10_000_000, require_telemetry=True)
    assert dec_hot.mode == SafetyMode.SAFE_HALT
    assert any("overheat" in r for r in dec_hot.reasons)

    # Fault 3: NaN state vs out-of-bounds coasting
    nan_state = TargetState(**{**nominal_state.__dict__, "center_norm_xy": (float("nan"), 0.0)})
    dec_nan = sup.evaluate(nan_state, telemetry=ok_tel, eval_ns=t0 + 10_000_000)
    assert dec_nan.mode == SafetyMode.SAFE_HALT
    assert "invalid_or_nan_target_state" in dec_nan.reasons

    oob_state = TargetState(**{**nominal_state.__dict__, "center_norm_xy": (0.2, 1.65)})
    dec_oob = sup.evaluate(oob_state, telemetry=ok_tel, eval_ns=t0 + 10_000_000)
    assert dec_oob.mode == SafetyMode.SAFE_HALT
    assert "target_out_of_bounds" in dec_oob.reasons
    assert "invalid_or_nan_target_state" not in dec_oob.reasons


def test_end_to_end_pipeline_tracks_agile_tiny_drone() -> None:
    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_yolo26s_p2.yaml")
    cfg.simulation.headless = True
    scenario = SyntheticDroneScenario(num_frames=80, camera_pan_px_per_frame=4.0)
    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    pipe = TrackingPipeline(cfg, detector=detector)

    locked = 0
    seen_ids: set[int] = set()
    base_ns = now_ns()
    for idx in range(scenario.num_frames):
        rgb, gt = scenario.render_frame(idx)
        rx_ns = base_ns + int(idx * (1e9 / 30.0))
        pkt = FramePacket(
            frame_id=idx + 1,
            rx_ns=rx_ns,
            rgb=rgb,
            width=scenario.width,
            height=scenario.height,
        )
        _, dec, sim_out, _ = pipe.process_frame(pkt)
        assert sim_out.metadata["physical_tx"] is False
        if gt is not None and dec.validated_state.status == TargetStatus.LOCKED:
            locked += 1
            if dec.validated_state.track_id is not None:
                seen_ids.add(dec.validated_state.track_id)

    pipe.close()
    assert locked >= 65  # Out of 72 visible frames (8 occluded)
    assert len(seen_ids) <= 2  # High ID stability across agile turns + occlusion


def test_session_logger_writes_log_frames_and_summary(tmp_path: Path) -> None:
    import json
    from tello_tracker.session_logger import SessionLogger

    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_yolo26s_p2.yaml")
    cfg.simulation.headless = True
    scenario = SyntheticDroneScenario(num_frames=30, camera_pan_px_per_frame=3.0)
    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    s_logger = SessionLogger(base_dir=tmp_path, tag="unit_test")
    s_logger.set_metadata("tello_sdk_init", {"command": "ok", "streamon": "ok"})
    pipe = TrackingPipeline(cfg, detector=detector, session_logger=s_logger)

    base_ns = now_ns()
    for idx in range(30):
        rgb, _ = scenario.render_frame(idx)
        rx_ns = base_ns + int(idx * (1e9 / 30.0))
        pipe.stats.update_arrival(rx_ns)
        tel = TelemetrySnapshot(rx_ns=rx_ns, battery_pct=82, temph_c=61, tof_cm=110, height_cm=105)
        pkt = FramePacket(
            frame_id=idx + 1,
            rx_ns=rx_ns,
            rgb=rgb,
            width=scenario.width,
            height=scenario.height,
            telemetry=tel,
        )
        pipe.process_frame(pkt)

    pipe.close()

    assert s_logger.log_path.exists()
    assert s_logger.frames_path.exists()
    assert s_logger.summary_path.exists()

    lines = s_logger.frames_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 30
    first = json.loads(lines[0])
    assert first["frame_id"] == 1
    assert first["tello_tel"]["temph"] == 61
    assert first["sim"]["physical_tx"] is False

    summary = json.loads(s_logger.summary_path.read_text(encoding="utf-8"))
    assert summary["throughput"]["processed_frames"] == 30
    assert summary["metadata"]["tello_sdk_init"]["command"] == "ok"
    assert summary["safety_and_hardware"]["tello_max_temph_c"] == 61
    assert summary["safety_and_hardware"]["tello_min_bat_pct"] == 82


def test_golden_dataset_record_and_benchmark_roundtrip(tmp_path: Path) -> None:
    import importlib.util
    import json
    from tello_tracker.receiver.golden_recorder import GoldenDatasetRecorder

    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_yolo26s_p2.yaml")
    cfg.simulation.headless = True
    scenario = SyntheticDroneScenario(num_frames=25, camera_pan_px_per_frame=3.5)
    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    rec = GoldenDatasetRecorder(base_dir=tmp_path, tag="rt_test", fps=30.0, hef_path="models/best.hef")
    pipe = TrackingPipeline(cfg, detector=detector, golden_recorder=rec)

    base_ns = now_ns()
    for idx in range(25):
        rgb, _ = scenario.render_frame(idx)
        rx_ns = base_ns + int(idx * (1e9 / 30.0))
        tel = TelemetrySnapshot(rx_ns=rx_ns, battery_pct=88, temph_c=60, tof_cm=120, height_cm=120)
        pkt = FramePacket(
            frame_id=idx + 1, rx_ns=rx_ns, rgb=rgb, width=scenario.width, height=scenario.height, telemetry=tel
        )
        pipe.process_frame(pkt)
    pipe.close()

    assert rec.video_path.exists()
    assert rec.detections_path.exists()
    assert rec.telemetry_path.exists()
    assert rec.meta_path.exists()
    meta = json.loads(rec.meta_path.read_text(encoding="utf-8"))
    assert meta["written_frames"] == 25

    # Run Phase-3 benchmark script directly on the recorded Golden Dataset
    spec = importlib.util.spec_from_file_location("bench_mod", ROOT / "scripts" / "benchmark_trackers.py")
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)
    results = bench_mod.run_golden_benchmark(cfg, rec.dataset_dir)
    assert len(results) == 6
    assert (rec.dataset_dir / "benchmark_results.json").exists()
    assert (rec.dataset_dir / "benchmark_report.md").exists()


def test_gstreamer_zero_reencode_tee_pipeline_string(tmp_path: Path) -> None:
    from tello_tracker.receiver.gst_receiver import build_tello_gst_pipeline_str

    cfg = TelloConfig()
    plain = build_tello_gst_pipeline_str(cfg)
    assert "tee name=t" not in plain
    assert "matroskamux" not in plain

    mkv = tmp_path / "raw.mkv"
    tee_pipe = build_tello_gst_pipeline_str(cfg, record_video_path=mkv)
    assert "do-timestamp=true" in tee_pipe
    assert "tee name=t" in tee_pipe
    assert tee_pipe.count("leaky=downstream") == 2
    assert "h264parse config-interval=1 ! matroskamux ! filesink" in tee_pipe
    assert "async=false sync=false" in tee_pipe
    assert "appsink name=sink drop=true max-buffers=1 sync=false" in tee_pipe


def test_receiver_pre_letterbox_ring_buffer_and_pipeline_reuse() -> None:
    cfg = PreprocessConfig(input_width=640, input_height=640, interpolation="linear", offload_to_receiver=True)
    rx_lb = LetterboxPreprocessor(cfg, ring_size=4)
    main_lb = LetterboxPreprocessor(cfg, ring_size=2)

    img = np.full((720, 960, 3), 180, dtype=np.uint8)
    slots = []
    for i in range(4):
        c, meta, ms = rx_lb.letterbox_array(img)
        slots.append(c)
        assert c.shape == (640, 640, 3)
        assert meta.pad_y == 80 and meta.pad_x == 0
        assert ms >= 0.0
    # All 4 ring slots are distinct buffers (zero overwrite race with in-flight NPU DMA)
    assert len({id(s) for s in slots}) == 4

    pkt = FramePacket(
        frame_id=1,
        rx_ns=now_ns(),
        rgb=img,
        width=960,
        height=720,
        letterbox_rgb=slots[0],
        letterbox_meta=meta,
        letterbox_ms=1.2,
    )
    reused, reused_meta, _, main_ms = main_lb.process(pkt, slot=0, need_cmc_gray=False)
    assert reused is slots[0]
    assert reused_meta == meta
    assert main_ms < 2.0


def test_blackbox_sidecar_validate_replay_and_render_roundtrip(tmp_path: Path) -> None:
    import importlib.util
    import json
    import cv2
    from tello_tracker.session_logger import SessionLogger

    cfg = AppConfig.from_yaml(ROOT / "configs" / "flight_follow_indoor.yaml")
    cfg.simulation.headless = True
    scenario = SyntheticDroneScenario(num_frames=20, camera_pan_px_per_frame=2.0, occlusion_range=(99, 100))
    detector = SyntheticDroneDetector(gt_provider=scenario.ground_truth_box)
    s_logger = SessionLogger(
        base_dir=tmp_path, tag="bb_test", config_snapshot={}, enable_blackbox_sidecar=True
    )
    pipe = TrackingPipeline(cfg, detector=detector, session_logger=s_logger)

    # Also write a tiny raw.mkv/video.mp4 to verify offline HUD renderer end-to-end
    vid_path = s_logger.session_dir / "video.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))

    base_ns = now_ns()
    for idx in range(20):
        rgb, _ = scenario.render_frame(idx)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        rx_ns = base_ns + int(idx * (1e9 / 30.0))
        tel = TelemetrySnapshot(rx_ns=rx_ns, battery_pct=85, temph_c=60, tof_cm=110, height_cm=110, yaw_deg=float(idx))
        pkt = FramePacket(
            frame_id=idx + 1, rx_ns=rx_ns, rgb=rgb, width=960, height=720, telemetry=tel
        )
        pipe.process_frame(pkt)
    writer.release()
    pipe.close()

    assert s_logger.detections_path.exists()
    assert s_logger.telemetry_path.exists()
    assert len(s_logger.detections_path.read_text(encoding="utf-8").strip().splitlines()) == 20
    assert len(s_logger.telemetry_path.read_text(encoding="utf-8").strip().splitlines()) == 20

    # 1. Validate replay script
    v_spec = importlib.util.spec_from_file_location("val_mod", ROOT / "scripts" / "validate_replay.py")
    assert v_spec is not None and v_spec.loader is not None
    val_mod = importlib.util.module_from_spec(v_spec)
    v_spec.loader.exec_module(val_mod)
    rep = val_mod.run_validation(s_logger.session_dir, cfg, stage=3, d_target_override=0.14)
    assert rep["kpis"]["frames"] == 20
    assert rep["kpis"]["locked_frames"] >= 15
    assert rep["kpis"]["auto_frames"] >= 10

    # 2. Offline HUD render script
    r_spec = importlib.util.spec_from_file_location("ren_mod", ROOT / "scripts" / "render_flight_video.py")
    assert r_spec is not None and r_spec.loader is not None
    ren_mod = importlib.util.module_from_spec(r_spec)
    r_spec.loader.exec_module(ren_mod)
    out_mp4 = ren_mod.render_session_video(s_logger.session_dir)
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    cap = cv2.VideoCapture(str(out_mp4))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    cap.release()


def test_v22_nsa_kalman_diou_fast_leap_klt_bridge_and_hsv_appearance() -> None:
    """Verifies ISS-002 (NSA-Kalman, DIoU Stage 2.5, KLT Bridge) & ISS-004 (HSV signature)."""
    from tello_tracker.tracker.appearance import appearance_similarity, extract_hsv_signature
    from tello_tracker.tracker.klt_bridge import KLTCoastingBridge
    from tello_tracker.tracker.metrics import diou_batch
    from tello_tracker.tracker.trackers import OCSORT
    from tello_tracker.types import DetectionBatch

    # 1. NSA-Kalman: low-confidence measurement pulls state LESS aggressively than high-conf
    kf = DynamicDtKalmanFilter()
    m0, c0 = kf.initiate(np.array([100.0, 100.0, 40.0, 30.0]))
    mp, cp = kf.predict(m0, c0, dt_frames=1.0)
    m_hi, _ = kf.update(mp, cp, np.array([130.0, 100.0, 40.0, 30.0]), score=0.95, use_nsa=True, nsa_scale=4.0)
    m_lo, _ = kf.update(mp, cp, np.array([130.0, 100.0, 40.0, 30.0]), score=0.15, use_nsa=True, nsa_scale=4.0)
    assert m_hi[0] > m_lo[0] + 2.0

    # 2. DIoU Stage 2.5 Fast-Leap Rescue (non-overlapping fast displacement keeps same track ID!)
    box_a = np.array([[100.0, 300.0, 140.0, 330.0]], dtype=np.float32)
    box_b = np.array([[195.0, 302.0, 235.0, 332.0]], dtype=np.float32)  # 95px jump -> IoU=0, B-IoU=0
    assert float(iou_batch(box_a, box_b)[0, 0]) == 0.0
    assert float(diou_batch(box_a, box_b)[0, 0]) > -0.8

    trk = OCSORT(
        TrackerConfig(
            track_high_thresh=0.35,
            new_track_thresh=0.40,
            use_diou_fast_leap=True,
            fast_leap_max_dist_norm=0.22,
            use_klt_coast_bridge=False,
        ),
        CMCConfig(enabled=False),
    )
    t0 = now_ns()
    tl1 = trk.update(DetectionBatch(1, t0, (Detection(100, 300, 140, 330, 0.80, 0),), 5.0, 0.2), None, 960, 720)
    tid = tl1.tracks[0].track_id
    tl2 = trk.update(
        DetectionBatch(2, t0 + 33_000_000, (Detection(195, 302, 235, 332, 0.78, 0),), 5.0, 0.2), None, 960, 720
    )
    live = [t for t in tl2.tracks if t.time_since_update == 0]
    assert len(live) == 1 and live[0].track_id == tid

    # 3. KLT Coasting Bridge recovers synthetic motion shift inside local ROI
    import cv2

    prev_rgb = np.full((240, 320, 3), 30, dtype=np.uint8)
    curr_rgb = np.full((240, 320, 3), 30, dtype=np.uint8)

    def _draw_textured_drone(img: np.ndarray, cx: int, cy: int) -> None:
        cv2.rectangle(img, (cx - 28, cy - 18), (cx + 28, cy + 18), (210, 210, 210), -1)
        for dx, dy in ((-20, -10), (20, -10), (-20, 10), (20, 10), (0, 0)):
            cv2.circle(img, (cx + dx, cy + dy), 4, (20, 20, 20), -1)
            cv2.line(img, (cx - 24, cy + dy), (cx + 24, cy - dy), (90, 180, 240), 2)

    _draw_textured_drone(prev_rgb, 120, 120)
    _draw_textured_drone(curr_rgb, 138, 110)  # true shift = (+18, -10)
    bridge = KLTCoastingBridge(min_inliers=4)
    res = bridge.estimate_shift(prev_rgb, curr_rgb, np.array([90.0, 100.0, 150.0, 140.0], dtype=np.float32))
    assert res is not None
    dx, dy, n_inl = res
    assert n_inl >= 4
    assert abs(dx - 18.0) < 3.0 and abs(dy - (-10.0)) < 3.0

    # 4. HSV Appearance signature distinguishes red vs blue AND white vs dark drones
    scene = np.zeros((200, 300, 3), dtype=np.uint8)
    scene[40:100, 30:110] = (230, 30, 30)   # Red drone A
    scene[40:100, 180:260] = (30, 50, 235)  # Blue drone B
    scene[120:180, 30:110] = (235, 235, 235)  # White Tello
    scene[120:180, 180:260] = (25, 25, 25)    # Dark carbon drone
    sig_r1 = extract_hsv_signature(scene, np.array([30, 40, 110, 100], dtype=np.float32))
    sig_r2 = extract_hsv_signature(scene, np.array([34, 42, 106, 98], dtype=np.float32))
    sig_b = extract_hsv_signature(scene, np.array([180, 40, 260, 100], dtype=np.float32))
    sig_w = extract_hsv_signature(scene, np.array([30, 120, 110, 180], dtype=np.float32))
    sig_k = extract_hsv_signature(scene, np.array([180, 120, 260, 180], dtype=np.float32))
    assert appearance_similarity(sig_r1, sig_r2) > 0.90
    assert appearance_similarity(sig_r1, sig_b) < 0.20
    assert appearance_similarity(sig_w, sig_k) < 0.20


def test_v22_iss005_evaluate_map_and_mine_hard_negatives(tmp_path: Path) -> None:
    """Verifies ISS-005 COCO mAP@50:95 evaluator and Flight Blackbox hard-negative miner."""
    import importlib.util
    import json
    import cv2

    # 1. evaluate_map.py exact + partial predictions
    e_spec = importlib.util.spec_from_file_location("eval_mod", ROOT / "scripts" / "evaluate_map.py")
    assert e_spec is not None and e_spec.loader is not None
    eval_mod = importlib.util.module_from_spec(e_spec)
    e_spec.loader.exec_module(eval_mod)

    gt = {
        "img1.jpg": np.array([[100.0, 100.0, 200.0, 200.0, 0.0]], dtype=np.float32),
        "img2.jpg": np.array([[300.0, 200.0, 420.0, 300.0, 0.0]], dtype=np.float32),
    }
    perfect = {
        "img1.jpg": np.array([[100.0, 100.0, 200.0, 200.0, 0.95, 0.0]], dtype=np.float32),
        "img2.jpg": np.array([[300.0, 200.0, 420.0, 300.0, 0.90, 0.0]], dtype=np.float32),
    }
    res_perf = eval_mod.evaluate_predictions(gt, perfect)
    assert res_perf["mAP@50"] == pytest.approx(1.0, abs=1e-3)
    assert res_perf["mAP@50:95"] == pytest.approx(1.0, abs=1e-3)
    assert res_perf["at_iou50"]["f1"] == pytest.approx(1.0, abs=1e-3)

    partial = {
        "img1.jpg": np.array(
            [[100.0, 100.0, 200.0, 200.0, 0.90, 0.0], [10.0, 10.0, 50.0, 50.0, 0.80, 0.0]], dtype=np.float32
        ),
        "img2.jpg": np.empty((0, 6), dtype=np.float32),
    }
    res_part = eval_mod.evaluate_predictions(gt, partial)
    assert 0.45 <= res_part["mAP@50"] <= 0.55

    # 2. mine_hard_negatives.py roundtrip on synthetic blackbox session
    m_spec = importlib.util.spec_from_file_location("mine_mod", ROOT / "scripts" / "mine_hard_negatives.py")
    assert m_spec is not None and m_spec.loader is not None
    mine_mod = importlib.util.module_from_spec(m_spec)
    m_spec.loader.exec_module(mine_mod)

    sess = tmp_path / "session_smoke"
    sess.mkdir()
    writer = cv2.VideoWriter(str(sess / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))
    rows = []
    for fid in range(1, 13):
        writer.write(np.full((720, 960, 3), fid * 15, dtype=np.uint8))
        if fid == 3:
            rows.append({"frame_id": fid, "flight": {"mode": "AUTO_FOLLOW"}, "target": {"status": "LOCKED", "conf": 0.70}, "top_dets": [[0, 0, 800, 600, 0.21, 0]]})
        elif fid == 6:
            rows.append({"frame_id": fid, "flight": {"mode": "AUTO_FOLLOW"}, "target": {"status": "LOCKED", "conf": 0.18}, "top_dets": [[400, 300, 500, 380, 0.18, 0]]})
        elif fid == 7:
            rows.append({"frame_id": fid, "flight": {"mode": "FAILSAFE_HOVER"}, "target": {"status": "OCCLUDED", "conf": 0.0}, "top_dets": []})
        else:
            rows.append({"frame_id": fid, "flight": {"mode": "AUTO_FOLLOW"}, "target": {"status": "LOCKED", "conf": 0.80}, "top_dets": [[400, 300, 500, 380, 0.80, 0]]})
    writer.release()
    (sess / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "mined_out"
    summary = mine_mod.mine_session(sess, out_dir, min_stride_frames=1, max_per_category=10, calib_samples=3)
    assert summary["saved_frames"] >= 3
    assert summary["category_counts"]["giant_fp"] == 1
    assert summary["category_counts"]["failsafe_loss"] == 1
    assert summary["category_counts"]["low_conf_blur"] == 1
    assert summary["category_counts"]["calibration"] == 3
    assert (out_dir / "manifest.json").exists()
    assert len(list((out_dir / "images").glob("*.jpg"))) == summary["saved_frames"]
