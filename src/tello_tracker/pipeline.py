"""End-to-end 7-module pipeline orchestrator."""

from __future__ import annotations

from typing import Optional

from tello_tracker.config import AppConfig
from tello_tracker.detector.base import BaseDetector
from tello_tracker.estimation.state_estimator import TargetStateEstimator
from tello_tracker.preprocess.preprocessor import LetterboxPreprocessor
from tello_tracker.receiver.golden_recorder import GoldenDatasetRecorder
from tello_tracker.safety.supervisor import SafetySupervisor
from tello_tracker.session_logger import SessionLogger
from tello_tracker.sim.simulator import VirtualDroneFeedbackSimulator
from tello_tracker.sim.visualizer import TrackingVisualizer
from tello_tracker.timing import JSONLMetricsLogger, LatencyStats, now_ns
from tello_tracker.tracker.trackers import BaseTracker, create_tracker
from tello_tracker.types import FramePacket, SafetyDecision, SimControlOutput, StageTimings, TrackList


class TrackingPipeline:
    """Wires Modules 2-7 cleanly for live streaming, replay, or benchmark execution."""

    def __init__(
        self,
        cfg: AppConfig,
        detector: BaseDetector,
        tracker: Optional[BaseTracker] = None,
        stats: Optional[LatencyStats] = None,
        metrics_logger: Optional[JSONLMetricsLogger] = None,
        session_logger: Optional[SessionLogger] = None,
        golden_recorder: Optional[GoldenDatasetRecorder] = None,
        check_pi_health: bool = False,
        require_telemetry: bool = False,
    ) -> None:
        self.cfg = cfg
        self.preprocessor = LetterboxPreprocessor(cfg.preprocess)
        self.detector = detector
        self.tracker = tracker or create_tracker(
            cfg.tracker, cfg.cmc, downscale=cfg.preprocess.cmc_downscale
        )
        self.estimator = TargetStateEstimator(
            cfg.estimation, frame_w=cfg.tello.frame_width, frame_h=cfg.tello.frame_height
        )
        self.supervisor = SafetySupervisor(cfg.safety, check_pi_health=check_pi_health)
        self.simulator = VirtualDroneFeedbackSimulator(
            cfg.simulation, frame_w=cfg.tello.frame_width, frame_h=cfg.tello.frame_height
        )
        self.visualizer = TrackingVisualizer(
            headless=cfg.simulation.headless, preview_hz=cfg.simulation.preview_hz
        )
        self.stats = stats or LatencyStats(expected_fps=cfg.tello.nominal_fps)
        self.metrics_logger = metrics_logger
        self.session_logger = session_logger
        self.golden_recorder = golden_recorder
        self.require_telemetry = require_telemetry
        self._slot = 0
        self.last_det_batch = None

    def process_frame(
        self, packet: FramePacket, eval_ns: Optional[int] = None
    ) -> tuple[TrackList, SafetyDecision, SimControlOutput, StageTimings]:
        t_proc0 = now_ns()
        slot = self._slot
        self._slot ^= 1

        need_cmc = self.cfg.cmc.enabled and self.cfg.tracker.algorithm.lower() != "bytetrack"
        # Step 1: Preprocess RGB letterbox ONLY first so Hailo-8 NPU starts ASAP
        canvas, meta, _, prep_ms = self.preprocessor.process(
            packet, slot=slot, need_cmc_gray=False
        )

        # Step 2: Launch Hailo-8 async inference (GIL released) & overlap CPU CMC inside NPU window!
        async_handle = self.detector.start_async(canvas)
        precomputed_cmc = None
        if need_cmc:
            gray_cmc = self.preprocessor.make_cmc_gray(packet)
            precomputed_cmc = self.tracker.cmc.estimate(
                gray_cmc, self.tracker.active_mask_boxes(), packet.width, packet.height
            )

        det_batch = self.detector.finish_async(async_handle, meta, packet.frame_id, packet.rx_ns)
        self.last_det_batch = det_batch
        if self.golden_recorder is not None:
            self.golden_recorder.record(packet, det_batch)
        ego_yaw = packet.telemetry.yaw_deg if packet.telemetry is not None else None
        track_list = self.tracker.update(
            det_batch,
            frame_gray=None,
            orig_w=packet.width,
            orig_h=packet.height,
            nominal_fps=self.cfg.tello.nominal_fps,
            precomputed_cmc=precomputed_cmc,
            ego_yaw_deg=ego_yaw,
            frame_rgb=packet.rgb,
        )

        self.estimator.frame_w = packet.width
        self.estimator.frame_h = packet.height
        state = self.estimator.update(track_list)

        t_safe0 = now_ns()
        decision = self.supervisor.evaluate(
            state,
            telemetry=packet.telemetry,
            eval_ns=eval_ns,
            require_telemetry=self.require_telemetry,
        )
        safe_ms = (now_ns() - t_safe0) / 1e6

        t_sim0 = now_ns()
        sim_out = self.simulator.step(decision)
        sim_ms = (now_ns() - t_sim0) / 1e6

        t_done = now_ns()
        # Use rx_ns on real/live frames (includes LatestFrameBuffer wait); fall back to
        # t_proc0 only when offline fast-forward replay synthesizes future timestamps.
        local_e2e_ms = (
            (t_done - packet.rx_ns) / 1e6
            if packet.rx_ns <= t_proc0
            else (t_done - t_proc0) / 1e6
        )
        timings = StageTimings(
            frame_id=packet.frame_id,
            rx_ns=packet.rx_ns,
            decode_ms=packet.decode_ms,
            preprocess_ms=prep_ms,
            infer_ms=det_batch.infer_ms,
            postproc_ms=det_batch.postproc_ms,
            cmc_ms=track_list.cmc.elapsed_ms,
            track_ms=track_list.track_ms,
            estimate_ms=state.est_ms,
            safety_ms=safe_ms,
            sim_ms=sim_ms,
            local_e2e_ms=local_e2e_ms,
        )
        self.stats.record_timings(timings)

        if self.session_logger is not None:
            self.session_logger.record_frame(
                packet=packet,
                det_batch=det_batch,
                track_list=track_list,
                decision=decision,
                sim_out=sim_out,
                timings=timings,
                pi_health=self.supervisor.pi_health,
                app_drops=self.stats.app_drops,
            )

        if self.metrics_logger is not None:
            self.metrics_logger.log(
                {
                    "frame_id": packet.frame_id,
                    "status": state.status.value,
                    "track_id": state.track_id,
                    "safety_mode": decision.mode.value,
                    "cmc_applied": track_list.cmc.applied,
                    "cmc_reason": track_list.cmc.reason,
                    "local_e2e_ms": round(local_e2e_ms, 3),
                    "infer_ms": round(det_batch.infer_ms, 3),
                    "postproc_ms": round(det_batch.postproc_ms, 3),
                    "track_ms": round(track_list.track_ms, 3),
                }
            )

        return track_list, decision, sim_out, timings

    def close(self) -> None:
        if self.golden_recorder is not None:
            self.golden_recorder.close()
        if self.session_logger is not None:
            self.session_logger.finalize(self.stats)
        self.supervisor.close()
        self.visualizer.close()
        self.detector.close()
        if self.metrics_logger is not None:
            self.metrics_logger.close()
