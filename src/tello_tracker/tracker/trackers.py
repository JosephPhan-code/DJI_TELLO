"""Pluggable Drone-to-Drone MOT Trackers: ByteTrack, BoT-SORT (no ReID), and OC-SORT.

All three share the exact same `BaseTracker.update()` contract so Phase 3 can run
fair deterministic side-by-side benchmarks and CMC ablations without rewriting code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Optional
import numpy as np

from tello_tracker.config import CMCConfig, TrackerConfig
from tello_tracker.timing import now_ns
from tello_tracker.tracker.cmc import IDENTITY_2X3, SkySafeGatedCMC
from tello_tracker.tracker.kalman import DynamicDtKalmanFilter, xywh_to_xyxy, xyxy_to_xywh
from tello_tracker.tracker.metrics import buffered_iou_batch, iou_batch, solve_assignment
from tello_tracker.types import CMCResult, Detection, DetectionBatch, Track, TrackList


class _Tracklet:
    """Internal mutable state for one tracked object across frames."""

    def __init__(
        self,
        track_id: int,
        kf: DynamicDtKalmanFilter,
        xyxy: np.ndarray,
        score: float,
        class_id: int,
        frame_id: int,
    ) -> None:
        self.track_id = track_id
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_xywh(xyxy))
        self.score = float(score)
        self.class_id = int(class_id)
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.last_obs_xyxy = xyxy.astype(np.float32, copy=True)
        self.last_obs_frame = frame_id
        # Historical observations for OC-SORT momentum (OCM) & re-update (ORU)
        self.obs_history: deque[tuple[int, np.ndarray]] = deque(maxlen=16)
        self.obs_history.append((frame_id, self.last_obs_xyxy.copy()))
        self.velocity_dir: Optional[np.ndarray] = None  # unit vector [dx, dy]

    @property
    def xyxy(self) -> np.ndarray:
        return xywh_to_xyxy(self.mean[:4])

    def predict(self, dt_frames: float, lost_vel_damping: float) -> None:
        self.mean, self.cov = self.kf.predict(
            self.mean,
            self.cov,
            dt_frames=dt_frames,
            is_lost=(self.time_since_update > 0),
            lost_vel_damping=lost_vel_damping,
        )
        self.age += 1
        self.time_since_update += 1

    def apply_cmc(self, affine_2x3: np.ndarray) -> None:
        self.mean, self.cov = self.kf.apply_affine_cmc(self.mean, self.cov, affine_2x3)
        # Warp last observation center as well so OCR remains aligned under drone yaw
        obs = self.last_obs_xyxy
        cx, cy = 0.5 * (obs[0] + obs[2]), 0.5 * (obs[1] + obs[3])
        w, h = obs[2] - obs[0], obs[3] - obs[1]
        new_c = affine_2x3[:2, :2] @ np.array([cx, cy], dtype=np.float64) + affine_2x3[:2, 2]
        scale = float(np.sqrt(max(1e-6, abs(np.linalg.det(affine_2x3[:2, :2])))))
        nw, nh = max(2.0, w * scale), max(2.0, h * scale)
        self.last_obs_xyxy = np.array(
            [new_c[0] - 0.5 * nw, new_c[1] - 0.5 * nh, new_c[0] + 0.5 * nw, new_c[1] + 0.5 * nh],
            dtype=np.float32,
        )

    def update(
        self,
        xyxy: np.ndarray,
        score: float,
        frame_id: int,
        use_oru: bool = False,
        delta_t: int = 3,
    ) -> None:
        xyxy_f = xyxy.astype(np.float32, copy=True)
        # OC-SORT Observation-Centric Re-Update (ORU): purge accumulated KF drift after coasting
        if use_oru and self.time_since_update > 1:
            gap = max(1, frame_id - self.last_obs_frame)
            prev_xywh = xyxy_to_xywh(self.last_obs_xyxy)
            curr_xywh = xyxy_to_xywh(xyxy_f)
            steps = min(gap, 15)
            # Re-initiate softly from last real observation then step along virtual trajectory
            m, c = self.kf.initiate(prev_xywh)
            for step in range(1, steps + 1):
                alpha = step / float(steps)
                virt_z = (1.0 - alpha) * prev_xywh + alpha * curr_xywh
                m, c = self.kf.predict(m, c, dt_frames=float(gap) / float(steps))
                m, c = self.kf.update(m, c, virt_z)
            self.mean, self.cov = m, c
        else:
            self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xywh(xyxy_f))

        # Compute Observation-Centric Momentum (OCM) direction over ~delta_t frames
        ref_obs = self.obs_history[0][1]
        for f_hist, b_hist in reversed(self.obs_history):
            ref_obs = b_hist
            if frame_id - f_hist >= delta_t:
                break
        c_prev = np.array([0.5 * (ref_obs[0] + ref_obs[2]), 0.5 * (ref_obs[1] + ref_obs[3])])
        c_curr = np.array([0.5 * (xyxy_f[0] + xyxy_f[2]), 0.5 * (xyxy_f[1] + xyxy_f[3])])
        diff = c_curr - c_prev
        norm = float(np.linalg.norm(diff))
        if norm > 1e-3:
            self.velocity_dir = diff / norm

        self.last_obs_xyxy = xyxy_f
        self.last_obs_frame = frame_id
        self.obs_history.append((frame_id, xyxy_f.copy()))
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0

    def to_public(self) -> Track:
        b = self.xyxy
        return Track(
            track_id=self.track_id,
            x1=float(b[0]),
            y1=float(b[1]),
            x2=float(b[2]),
            y2=float(b[3]),
            vx=float(self.mean[4]),
            vy=float(self.mean[5]),
            score=self.score,
            class_id=self.class_id,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
        )


class BaseTracker(ABC):
    """Common interface across ByteTrack, BoT-SORT-noReID, and OC-SORT."""

    def __init__(self, cfg: TrackerConfig, cmc_cfg: CMCConfig, downscale: int = 2) -> None:
        self.cfg = cfg
        self.kf = DynamicDtKalmanFilter()
        self.cmc = SkySafeGatedCMC(cmc_cfg, downscale=downscale)
        self._tracks: list[_Tracklet] = []
        self._next_id = 1
        self._prev_rx_ns: Optional[int] = None
        self._prev_ego_yaw_deg: Optional[float] = None

    def _compute_dt_frames(self, rx_ns: int, nominal_fps: float = 30.0) -> float:
        if self._prev_rx_ns is None:
            self._prev_rx_ns = rx_ns
            return 1.0
        dt_s = max(0.0, (rx_ns - self._prev_rx_ns) / 1e9)
        self._prev_rx_ns = rx_ns
        if dt_s <= 0.0:
            return 1.0
        return float(np.clip(dt_s * nominal_fps, 0.25, 10.0))

    def _apply_imu_yaw_shift(
        self, ego_yaw_deg: Optional[float], orig_w: int, cmc_applied: bool
    ) -> float:
        """Zero-cost horizontal track shift from Tello IMU delta-yaw when optical CMC is OFF."""
        if ego_yaw_deg is None:
            return 0.0
        prev_yaw = self._prev_ego_yaw_deg
        self._prev_ego_yaw_deg = float(ego_yaw_deg)
        if prev_yaw is None or cmc_applied or not self.cfg.use_imu_yaw_compensation:
            return 0.0
        dyaw = ((float(ego_yaw_deg) - prev_yaw + 180.0) % 360.0) - 180.0
        if not (self.cfg.imu_yaw_min_step_deg <= abs(dyaw) <= self.cfg.imu_yaw_max_step_deg):
            return 0.0
        # Camera rotating CW (+dyaw) shifts stationary world targets LEFT (-dx) in image space
        hfov = max(20.0, float(self.cfg.camera_hfov_deg))
        dx_px = -float(orig_w) * (dyaw / hfov)
        for trk in self._tracks:
            trk.mean[0] += dx_px
            trk.last_obs_xyxy[0] += dx_px
            trk.last_obs_xyxy[2] += dx_px
        return dx_px

    def _filter_low_conf_dets(
        self, dets_low: np.ndarray, orig_w: int, orig_h: int
    ) -> np.ndarray:
        """Rejects giant low-confidence background false positives (e.g. >45% frame area)."""
        if dets_low.shape[0] == 0:
            return dets_low
        frame_area = float(max(1, orig_w * orig_h))
        max_area = float(self.cfg.low_det_max_area_ratio) * frame_area
        sanity_conf = float(self.cfg.low_det_sanity_conf)
        w = np.maximum(0.0, dets_low[:, 2] - dets_low[:, 0])
        h = np.maximum(0.0, dets_low[:, 3] - dets_low[:, 1])
        areas = w * h
        keep = (dets_low[:, 4] >= sanity_conf) | (areas <= max_area)
        return dets_low[keep]

    def _apply_low_conf_scale_gate(
        self, cost_matrix: np.ndarray, track_indices: list[int], dets_low: np.ndarray
    ) -> np.ndarray:
        """Prevents low-conf boxes with huge area jumps (>2.2x or <0.45x) from hijacking tracks."""
        if cost_matrix.size == 0:
            return cost_matrix
        max_ratio = max(1.1, float(self.cfg.low_det_max_scale_ratio))
        min_ratio = 1.0 / max_ratio
        sanity_conf = float(self.cfg.low_det_sanity_conf)
        out = cost_matrix.copy()
        det_areas = np.maximum(
            1.0,
            np.maximum(0.0, dets_low[:, 2] - dets_low[:, 0])
            * np.maximum(0.0, dets_low[:, 3] - dets_low[:, 1]),
        )
        for ri, ti in enumerate(track_indices):
            obs = self._tracks[ti].last_obs_xyxy
            obs_area = max(1.0, float(max(0.0, obs[2] - obs[0]) * max(0.0, obs[3] - obs[1])))
            ratios = det_areas / obs_area
            bad = (dets_low[:, 4] < sanity_conf) & ((ratios > max_ratio) | (ratios < min_ratio))
            if np.any(bad):
                out[ri, bad] = 1e6
        return out

    def _iou_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.cfg.use_buffered_iou:
            return buffered_iou_batch(
                a,
                b,
                expand_ratio=self.cfg.biou_expand_ratio,
                min_pad_px=self.cfg.biou_min_pad_px,
            )
        return iou_batch(a, b)

    def _prune_expired(self) -> None:
        self._tracks = [
            t for t in self._tracks if t.time_since_update <= self.cfg.track_buffer_frames
        ]

    def active_mask_boxes(self) -> tuple[Detection, ...]:
        """Returns current predicted track boxes as foreground mask hints for async CMC."""
        out: list[Detection] = []
        for t in self._tracks:
            b = t.xyxy
            out.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), t.score, t.class_id))
        return tuple(out)

    @abstractmethod
    def update(
        self,
        det_batch: DetectionBatch,
        frame_gray: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
        nominal_fps: float = 30.0,
        precomputed_cmc: Optional[CMCResult] = None,
        ego_yaw_deg: Optional[float] = None,
    ) -> TrackList:
        """Advances tracker by one frame and returns active & coasting tracks."""


class ByteTrack(BaseTracker):
    """Two-stage BYTE association (high-score then low-score rescue) + dynamic-dt KF."""

    def __init__(self, cfg: TrackerConfig, cmc_cfg: CMCConfig, downscale: int = 2) -> None:
        # Pure ByteTrack disables CMC unless explicitly enabled via BoT-SORT
        disabled_cmc = CMCConfig(enabled=False)
        super().__init__(cfg, disabled_cmc, downscale=downscale)

    def update(
        self,
        det_batch: DetectionBatch,
        frame_gray: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
        nominal_fps: float = 30.0,
        precomputed_cmc: Optional[CMCResult] = None,
        ego_yaw_deg: Optional[float] = None,
    ) -> TrackList:
        t0 = now_ns()
        dt = self._compute_dt_frames(det_batch.rx_ns, nominal_fps)
        cmc_res = (
            precomputed_cmc
            if precomputed_cmc is not None
            else self.cmc.estimate(frame_gray, det_batch.detections, orig_w, orig_h)
        )

        for trk in self._tracks:
            trk.predict(dt_frames=dt, lost_vel_damping=self.cfg.lost_vel_damping)
            if cmc_res.applied:
                trk.apply_cmc(cmc_res.matrix)
        self._apply_imu_yaw_shift(ego_yaw_deg, orig_w, cmc_res.applied)

        arr = det_batch.to_array()
        high_mask = arr[:, 4] >= self.cfg.track_high_thresh if arr.shape[0] else np.array([], bool)
        low_mask = (
            (arr[:, 4] >= self.cfg.track_low_thresh) & (arr[:, 4] < self.cfg.track_high_thresh)
            if arr.shape[0]
            else np.array([], bool)
        )
        dets_high = arr[high_mask] if arr.shape[0] else np.empty((0, 6), dtype=np.float32)
        dets_low = (
            self._filter_low_conf_dets(arr[low_mask], orig_w, orig_h)
            if arr.shape[0]
            else np.empty((0, 6), dtype=np.float32)
        )

        # Stage 1: High-confidence detections vs all tracks
        trk_boxes = (
            np.stack([t.xyxy for t in self._tracks], axis=0)
            if self._tracks
            else np.empty((0, 4), dtype=np.float32)
        )
        cost1 = 1.0 - self._iou_similarity(trk_boxes, dets_high[:, :4])
        m1, u_trks, u_high = solve_assignment(cost1, max_cost=self.cfg.match_thresh)
        for ti, di in m1:
            self._tracks[ti].update(dets_high[di, :4], float(dets_high[di, 4]), det_batch.frame_id)

        # Stage 2: Remaining unmatched tracks vs low-confidence detections (blur/partial occlusion)
        if u_trks and dets_low.shape[0] > 0:
            rem_boxes = np.stack([self._tracks[i].xyxy for i in u_trks], axis=0)
            cost2 = 1.0 - self._iou_similarity(rem_boxes, dets_low[:, :4])
            cost2 = self._apply_low_conf_scale_gate(cost2, u_trks, dets_low)
            m2, _, _ = solve_assignment(cost2, max_cost=min(0.85, self.cfg.match_thresh + 0.10))
            for ri, di in m2:
                ti = u_trks[ri]
                self._tracks[ti].update(dets_low[di, :4], float(dets_low[di, 4]), det_batch.frame_id)

        # Spawn new tracks from remaining high-confidence detections
        for di in u_high:
            if dets_high[di, 4] >= self.cfg.new_track_thresh:
                self._tracks.append(
                    _Tracklet(
                        track_id=self._next_id,
                        kf=self.kf,
                        xyxy=dets_high[di, :4],
                        score=float(dets_high[di, 4]),
                        class_id=int(dets_high[di, 5]),
                        frame_id=det_batch.frame_id,
                    )
                )
                self._next_id += 1

        self._prune_expired()
        track_ms = (now_ns() - t0) / 1e6
        return TrackList(
            frame_id=det_batch.frame_id,
            rx_ns=det_batch.rx_ns,
            tracks=tuple(t.to_public() for t in self._tracks),
            cmc=cmc_res,
            track_ms=track_ms,
            dt_frames=dt,
        )


class BoTSORTNoReID(ByteTrack):
    """BoT-SORT (no ReID): Direct [x,y,w,h] KF + SkySafeGatedCMC + BYTE 2-stage matching."""

    def __init__(self, cfg: TrackerConfig, cmc_cfg: CMCConfig, downscale: int = 2) -> None:
        BaseTracker.__init__(self, cfg, cmc_cfg, downscale=downscale)


class OCSORT(BaseTracker):
    """Observation-Centric SORT (ORU + OCM + OCR) + Stage-2 blur rescue + optional Gated CMC.

    Recommended primary tracker for agile non-linear Drone-to-Drone trajectories.
    """

    def update(
        self,
        det_batch: DetectionBatch,
        frame_gray: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
        nominal_fps: float = 30.0,
        precomputed_cmc: Optional[CMCResult] = None,
        ego_yaw_deg: Optional[float] = None,
    ) -> TrackList:
        t0 = now_ns()
        dt = self._compute_dt_frames(det_batch.rx_ns, nominal_fps)
        cmc_res = (
            precomputed_cmc
            if precomputed_cmc is not None
            else self.cmc.estimate(frame_gray, det_batch.detections, orig_w, orig_h)
        )

        for trk in self._tracks:
            trk.predict(dt_frames=dt, lost_vel_damping=self.cfg.lost_vel_damping)
            if cmc_res.applied:
                trk.apply_cmc(cmc_res.matrix)
        self._apply_imu_yaw_shift(ego_yaw_deg, orig_w, cmc_res.applied)

        arr = det_batch.to_array()
        high_mask = arr[:, 4] >= self.cfg.track_high_thresh if arr.shape[0] else np.array([], bool)
        low_mask = (
            (arr[:, 4] >= self.cfg.track_low_thresh) & (arr[:, 4] < self.cfg.track_high_thresh)
            if arr.shape[0]
            else np.array([], bool)
        )
        dets_high = arr[high_mask] if arr.shape[0] else np.empty((0, 6), dtype=np.float32)
        dets_low = (
            self._filter_low_conf_dets(arr[low_mask], orig_w, orig_h)
            if arr.shape[0]
            else np.empty((0, 6), dtype=np.float32)
        )

        # Stage 1: Predicted box B-IoU + Observation-Centric Momentum (OCM) angular cost
        trk_boxes = (
            np.stack([t.xyxy for t in self._tracks], axis=0)
            if self._tracks
            else np.empty((0, 4), dtype=np.float32)
        )
        sim1 = self._iou_similarity(trk_boxes, dets_high[:, :4])
        if sim1.size > 0 and self.cfg.ocsort_inertia > 0.0:
            vdc = self._momentum_bonus(self._tracks, dets_high[:, :4])
            cost1 = 1.0 - np.clip(sim1 + self.cfg.ocsort_inertia * vdc, 0.0, 1.0)
        else:
            cost1 = 1.0 - sim1

        m1, u_trks, u_high = solve_assignment(cost1, max_cost=self.cfg.match_thresh)
        for ti, di in m1:
            self._tracks[ti].update(
                dets_high[di, :4],
                float(dets_high[di, 4]),
                det_batch.frame_id,
                use_oru=True,
                delta_t=self.cfg.ocsort_delta_t,
            )

        # Stage 2 (OCR): Observation-Centric Recovery using last REAL observed boxes vs remaining high dets
        if u_trks and u_high:
            last_obs_boxes = np.stack([self._tracks[i].last_obs_xyxy for i in u_trks], axis=0)
            rem_high = dets_high[u_high]
            cost_ocr = 1.0 - self._iou_similarity(last_obs_boxes, rem_high[:, :4])
            m_ocr, u_trks_rel, u_high_rel = solve_assignment(
                cost_ocr, max_cost=min(0.85, self.cfg.match_thresh + 0.10)
            )
            for ri, di_rel in m_ocr:
                ti = u_trks[ri]
                di = u_high[di_rel]
                self._tracks[ti].update(
                    dets_high[di, :4],
                    float(dets_high[di, 4]),
                    det_batch.frame_id,
                    use_oru=True,
                    delta_t=self.cfg.ocsort_delta_t,
                )
            u_trks = [u_trks[i] for i in u_trks_rel]
            u_high = [u_high[i] for i in u_high_rel]

        # Stage 3 (BYTE blur rescue): Remaining tracks vs low-confidence detections
        if u_trks and dets_low.shape[0] > 0:
            rem_boxes = np.stack([self._tracks[i].xyxy for i in u_trks], axis=0)
            cost_low = 1.0 - self._iou_similarity(rem_boxes, dets_low[:, :4])
            cost_low = self._apply_low_conf_scale_gate(cost_low, u_trks, dets_low)
            m_low, _, _ = solve_assignment(cost_low, max_cost=min(0.85, self.cfg.match_thresh + 0.10))
            for ri, di in m_low:
                ti = u_trks[ri]
                self._tracks[ti].update(
                    dets_low[di, :4],
                    float(dets_low[di, 4]),
                    det_batch.frame_id,
                    use_oru=True,
                    delta_t=self.cfg.ocsort_delta_t,
                )

        # Initialize new tracks from remaining high detections
        for di in u_high:
            if dets_high[di, 4] >= self.cfg.new_track_thresh:
                self._tracks.append(
                    _Tracklet(
                        track_id=self._next_id,
                        kf=self.kf,
                        xyxy=dets_high[di, :4],
                        score=float(dets_high[di, 4]),
                        class_id=int(dets_high[di, 5]),
                        frame_id=det_batch.frame_id,
                    )
                )
                self._next_id += 1

        self._prune_expired()
        track_ms = (now_ns() - t0) / 1e6
        return TrackList(
            frame_id=det_batch.frame_id,
            rx_ns=det_batch.rx_ns,
            tracks=tuple(t.to_public() for t in self._tracks),
            cmc=cmc_res,
            track_ms=track_ms,
            dt_frames=dt,
        )

    @staticmethod
    def _momentum_bonus(tracks: list[_Tracklet], det_boxes: np.ndarray) -> np.ndarray:
        """Computes directional cosine consistency bonus in [0, 1] between track velocity and det."""
        bonus = np.zeros((len(tracks), det_boxes.shape[0]), dtype=np.float32)
        det_c = np.stack(
            [0.5 * (det_boxes[:, 0] + det_boxes[:, 2]), 0.5 * (det_boxes[:, 1] + det_boxes[:, 3])],
            axis=1,
        )
        for i, trk in enumerate(tracks):
            if trk.velocity_dir is None:
                continue
            obs = trk.last_obs_xyxy
            obs_c = np.array([0.5 * (obs[0] + obs[2]), 0.5 * (obs[1] + obs[3])], dtype=np.float32)
            vecs = det_c - obs_c
            norms = np.linalg.norm(vecs, axis=1)
            valid = norms > 1e-3
            if not np.any(valid):
                continue
            cos_sim = (vecs[valid] @ trk.velocity_dir.astype(np.float32)) / norms[valid]
            # Convert cosine [-1, 1] to non-negative alignment reward [0, 1]
            bonus[i, valid] = 0.5 * (np.clip(cos_sim, -1.0, 1.0) + 1.0)
        return bonus


def create_tracker(
    tracker_cfg: TrackerConfig, cmc_cfg: CMCConfig, downscale: int = 2
) -> BaseTracker:
    algo = tracker_cfg.algorithm.strip().lower()
    if algo == "bytetrack":
        return ByteTrack(tracker_cfg, cmc_cfg, downscale=downscale)
    if algo == "botsort":
        return BoTSORTNoReID(tracker_cfg, cmc_cfg, downscale=downscale)
    if algo == "ocsort":
        return OCSORT(tracker_cfg, cmc_cfg, downscale=downscale)
    raise ValueError(f"Unsupported tracker algorithm '{tracker_cfg.algorithm}'. Use ocsort|bytetrack|botsort.")
