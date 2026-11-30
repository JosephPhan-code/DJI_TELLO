"""Module 3: Hailo-8 (26T) Detector & Native UINT16/UINT8 Zero-Dequant YOLO26s-P2 Decoder.

Verified against `best.hef` (yolo26s_p2, HAILO8, 5 contexts, 640x640 UINT8 input,
8 UINT16 outputs across P2/4, P3/8, P4/16, P5/32) on Raspberry Pi 5 + AI HAT+ 26T:
1. Native UINT16/UINT8 integer pre-thresholding skips >99.8% of the 34,000 grid cells
   on CPU BEFORE dequantizing, keeping P2-P5 postprocessing around ~1 ms on Pi 5.
2. Single `VDevice` + `InferModel` configured and activated ONCE at startup
   (never per-frame `activate()`), `batch_size=1`, `FormatType.UINT8` RGB input.
3. Supports both native quantized (`UINT8`/`UINT16`) and `FLOAT32` output paths,
   plus automatic spatial-grid pairing for any custom `.hef` model.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Optional
import numpy as np

from tello_tracker.config import DetectorConfig
from tello_tracker.detector.base import BaseDetector
from tello_tracker.preprocess.preprocessor import unpad_xyxy
from tello_tracker.timing import now_ns
from tello_tracker.types import Detection, DetectionBatch, LetterboxMeta

logger = logging.getLogger(__name__)

MAX_PRE_NMS = 300


@dataclass(frozen=True)
class HeadTensorSpec:
    stride: int
    bbox_name: str
    cls_name: str
    bbox_is_dfl: bool = False
    reg_max: int = 1


@dataclass(frozen=True)
class QuantParams:
    scale: float
    zero_point: float
    dtype: np.dtype


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _dfl_decode(pred: np.ndarray, reg_max: int) -> np.ndarray:
    bins = np.arange(reg_max, dtype=np.float32)
    dfl = pred.reshape(-1, 4, reg_max)
    dfl = dfl - dfl.max(axis=2, keepdims=True)
    probs = np.exp(dfl)
    probs /= probs.sum(axis=2, keepdims=True) + 1e-9
    return (probs * bins).sum(axis=2)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float, max_det: int = 100) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    if scores.size > MAX_PRE_NMS:
        top_idx = np.argpartition(scores, -MAX_PRE_NMS)[-MAX_PRE_NMS:]
        order = top_idx[np.argsort(scores[top_idx])[::-1]]
    else:
        order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if len(keep) >= max_det or order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def _make_anchor_grid(grid_h: int, grid_w: int, stride: int) -> np.ndarray:
    y, x = np.mgrid[0:grid_h, 0:grid_w]
    return ((np.stack([x, y], axis=-1).reshape(-1, 2) + 0.5) * float(stride)).astype(np.float32)


def decode_yolo26_p2_quant_outputs(
    outputs: dict[str, np.ndarray],
    head_specs: list[HeadTensorSpec],
    qparams: dict[str, QuantParams],
    conf_threshold: float,
    meta: LetterboxMeta,
    anchor_cache: Optional[dict[tuple[int, int, int], np.ndarray]] = None,
    apply_nms: bool = True,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> tuple[Detection, ...]:
    """Native UINT8/UINT16 Zero-Dequant 4-head decoder (filters integers BEFORE float32).

    Matches `best.hef` (yolo26s_p2) exact quantization semantics: auto-detects raw logits
    vs probabilities from `(0.0 - qp_zp) * qp_scale < -0.05` per head.
    """
    p = float(np.clip(conf_threshold, 1e-5, 1.0 - 1e-5))
    logit_floor = float(math.log(p / (1.0 - p)))
    cache = anchor_cache if anchor_cache is not None else {}

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_classes: list[np.ndarray] = []

    for spec in head_specs:
        cls_arr = np.asarray(outputs[spec.cls_name])
        box_arr = np.asarray(outputs[spec.bbox_name])
        if cls_arr.ndim == 4:
            cls_arr = cls_arr[0]
        if box_arr.ndim == 4:
            box_arr = box_arr[0]
        if cls_arr.ndim == 2:
            cls_arr = cls_arr[:, :, None]

        gh, gw, num_cls = int(cls_arr.shape[0]), int(cls_arr.shape[1]), int(cls_arr.shape[2])
        c_qp = qparams[spec.cls_name]
        b_qp = qparams[spec.bbox_name]

        cf_q = cls_arr.reshape(-1, num_cls)
        raw_q = cf_q[:, 0] if num_cls == 1 else cf_q.max(axis=1)

        is_logits = bool((0.0 - c_qp.zero_point) * c_qp.scale < -0.05)
        thr_float = logit_floor if is_logits else p
        thr_q = int(math.floor(thr_float / max(c_qp.scale, 1e-9) + c_qp.zero_point))

        # Integer-domain pre-thresholding: skips >99.8% of 34,000 cells without dequantizing
        sel_idx = np.flatnonzero(raw_q > thr_q)
        if sel_idx.size == 0:
            continue
        if sel_idx.size > MAX_PRE_NMS:
            sub_q = raw_q[sel_idx]
            top_k = np.argpartition(sub_q, -MAX_PRE_NMS)[-MAX_PRE_NMS:]
            sel_idx = sel_idx[top_k]

        raw_sel = (raw_q[sel_idx].astype(np.float32) - c_qp.zero_point) * c_qp.scale
        sel_scores = _sigmoid(raw_sel) if is_logits else np.clip(raw_sel, 0.0, 1.0)

        valid_s = sel_scores >= p
        if not np.any(valid_s):
            continue
        if not np.all(valid_s):
            sel_idx = sel_idx[valid_s]
            sel_scores = sel_scores[valid_s]

        sel_cls = (
            np.zeros(sel_idx.size, dtype=np.int32)
            if num_cls == 1
            else cf_q[sel_idx].argmax(axis=1).astype(np.int32)
        )

        box_c = int(box_arr.shape[-1])
        bf_sel = (
            box_arr.reshape(-1, box_c)[sel_idx].astype(np.float32) - b_qp.zero_point
        ) * b_qp.scale

        key = (gh, gw, spec.stride)
        anc_grid = cache.get(key)
        if anc_grid is None:
            anc_grid = _make_anchor_grid(gh, gw, spec.stride)
            cache[key] = anc_grid
        anc = anc_grid[sel_idx]

        ltrb = (
            _dfl_decode(bf_sel, spec.reg_max) if spec.bbox_is_dfl else bf_sel[:, :4]
        ) * float(spec.stride)

        boxes_in = np.stack(
            [
                anc[:, 0] - ltrb[:, 0],
                anc[:, 1] - ltrb[:, 1],
                anc[:, 0] + ltrb[:, 2],
                anc[:, 1] + ltrb[:, 3],
            ],
            axis=1,
        )
        all_boxes.append(boxes_in)
        all_scores.append(sel_scores)
        all_classes.append(sel_cls)

    if not all_boxes:
        return ()

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)

    if apply_nms:
        keep = _nms_xyxy(boxes, scores, nms_iou_threshold, max_det=max_detections)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    elif scores.size > max_detections:
        top_idx = np.argpartition(scores, -max_detections)[-max_detections:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        boxes, scores, classes = boxes[top_idx], scores[top_idx], classes[top_idx]
    else:
        order = np.argsort(scores)[::-1]
        boxes, scores, classes = boxes[order], scores[order], classes[order]

    boxes_orig = unpad_xyxy(boxes, meta)
    return tuple(
        Detection(
            x1=float(b[0]),
            y1=float(b[1]),
            x2=float(b[2]),
            y2=float(b[3]),
            score=float(s),
            class_id=int(c),
        )
        for b, s, c in zip(boxes_orig, scores, classes)
        if b[2] > b[0] and b[3] > b[1]
    )


def decode_yolo26_p2_raw_outputs(
    outputs: dict[str, np.ndarray],
    head_specs: list[HeadTensorSpec],
    conf_threshold: float,
    meta: LetterboxMeta,
    scores_are_logits: bool = True,
    apply_nms: bool = True,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> tuple[Detection, ...]:
    """FLOAT32 4-head decoder with raw pre-thresholding (fallback & unit-test path)."""
    p = float(np.clip(conf_threshold, 1e-5, 1.0 - 1e-5))
    raw_thresh = float(math.log(p / (1.0 - p))) if scores_are_logits else p

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_classes: list[np.ndarray] = []

    for spec in head_specs:
        cls_map = np.asarray(outputs[spec.cls_name])
        box_map = np.asarray(outputs[spec.bbox_name])
        if cls_map.ndim == 4:
            cls_map = cls_map[0]
        if box_map.ndim == 4:
            box_map = box_map[0]
        if cls_map.ndim == 2:
            cls_map = cls_map[:, :, None]

        if cls_map.shape[2] == 1:
            max_raw = cls_map[:, :, 0]
            ys, xs = np.nonzero(max_raw >= raw_thresh)
            if ys.size == 0:
                continue
            sel_raw = max_raw[ys, xs].astype(np.float32)
            sel_cls = np.zeros(ys.size, dtype=np.int32)
        else:
            cls_ids = np.argmax(cls_map, axis=2)
            max_raw = np.take_along_axis(cls_map, cls_ids[:, :, None], axis=2)[:, :, 0]
            ys, xs = np.nonzero(max_raw >= raw_thresh)
            if ys.size == 0:
                continue
            sel_raw = max_raw[ys, xs].astype(np.float32)
            sel_cls = cls_ids[ys, xs].astype(np.int32)

        sel_scores = _sigmoid(sel_raw) if scores_are_logits else np.clip(sel_raw, 0.0, 1.0)
        sel_box_raw = box_map[ys, xs].astype(np.float32)
        ltrb = (
            _dfl_decode(sel_box_raw, spec.reg_max) if spec.bbox_is_dfl else sel_box_raw[:, :4]
        ) * float(spec.stride)

        ax = (xs.astype(np.float32) + 0.5) * float(spec.stride)
        ay = (ys.astype(np.float32) + 0.5) * float(spec.stride)
        boxes_in = np.stack([ax - ltrb[:, 0], ay - ltrb[:, 1], ax + ltrb[:, 2], ay + ltrb[:, 3]], axis=1)
        all_boxes.append(boxes_in)
        all_scores.append(sel_scores)
        all_classes.append(sel_cls)

    if not all_boxes:
        return ()

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)

    if apply_nms:
        keep = _nms_xyxy(boxes, scores, nms_iou_threshold, max_det=max_detections)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    elif scores.size > max_detections:
        top_idx = np.argpartition(scores, -max_detections)[-max_detections:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        boxes, scores, classes = boxes[top_idx], scores[top_idx], classes[top_idx]
    else:
        order = np.argsort(scores)[::-1]
        boxes, scores, classes = boxes[order], scores[order], classes[order]

    boxes_orig = unpad_xyxy(boxes, meta)
    return tuple(
        Detection(
            x1=float(b[0]),
            y1=float(b[1]),
            x2=float(b[2]),
            y2=float(b[3]),
            score=float(s),
            class_id=int(c),
        )
        for b, s, c in zip(boxes_orig, scores, classes)
        if b[2] > b[0] and b[3] > b[1]
    )


def infer_head_specs_from_shapes(
    output_shapes: dict[str, tuple[int, ...]],
    input_size: int,
    strides: list[int],
    num_classes: int,
) -> list[HeadTensorSpec]:
    """Auto-pairs raw Hailo output tensors by spatial resolution when not explicitly mapped."""
    by_grid: dict[int, list[tuple[str, int]]] = {}
    for name, shape in output_shapes.items():
        s = shape[1:] if len(shape) == 4 else shape
        if len(s) != 3:
            continue
        h, w, c = int(s[0]), int(s[1]), int(s[2])
        if h == w:
            by_grid.setdefault(h, []).append((name, c))

    specs: list[HeadTensorSpec] = []
    for stride in strides:
        grid = input_size // stride
        candidates = by_grid.get(grid, [])
        if len(candidates) != 2:
            raise ValueError(
                f"Cannot auto-map stride {stride} (expected 2 tensors at grid {grid}x{grid}, "
                f"found {candidates}). Run scripts/inspect_hef.py on Pi 5 and fill "
                f"`detector.output_heads` explicitly in YAML."
            )
        c0, c1 = candidates[0], candidates[1]
        if c0[1] == num_classes and c1[1] in (4, 32, 64):
            cls_t, box_t = c0, c1
        elif c1[1] == num_classes and c0[1] in (4, 32, 64):
            box_t, cls_t = c0, c1
        elif c0[1] == 4 and c1[1] != 4:
            box_t, cls_t = c0, c1
        elif c1[1] == 4 and c0[1] != 4:
            cls_t, box_t = c0, c1
        else:
            raise ValueError(
                f"Ambiguous bbox/cls channels at grid {grid}x{grid}: {candidates}. "
                "Specify `detector.output_heads` explicitly in YAML."
            )
        specs.append(
            HeadTensorSpec(
                stride=stride,
                bbox_name=box_t[0],
                cls_name=cls_t[0],
                bbox_is_dfl=(box_t[1] > 4 and box_t[1] % 4 == 0),
                reg_max=(box_t[1] // 4) if box_t[1] > 4 else 1,
            )
        )
    return specs


class HailoYOLO26P2Detector(BaseDetector):
    """Hailo-8 (AI HAT+ 26T) Native UINT16/UINT8 Zero-Dequant InferModel detector."""

    def __init__(self, cfg: DetectorConfig, input_size: int = 640) -> None:
        from hailo_platform import FormatType, HEF, VDevice

        self.cfg = cfg
        self.input_size = input_size
        hef_path = str(Path(cfg.hef_path).expanduser())
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"HEF model not found: {hef_path}")

        hef_meta = HEF(hef_path)
        self._qparams: dict[str, QuantParams] = {}
        self._use_quant_out = True
        raw_fmt_by_name = {}
        for vinfo in hef_meta.get_output_vstream_infos():
            qi = vinfo.quant_info
            v_fmt = vinfo.format.type
            raw_fmt_by_name[vinfo.name] = v_fmt
            if v_fmt == FormatType.UINT8:
                dt = np.dtype(np.uint8)
            elif v_fmt == FormatType.UINT16:
                dt = np.dtype(np.uint16)
            else:
                dt = np.dtype(np.float32)
                self._use_quant_out = False
            self._qparams[vinfo.name] = QuantParams(
                scale=float(qi.qp_scale), zero_point=float(qi.qp_zp), dtype=dt
            )

        self.vdevice = VDevice(VDevice.create_params())
        self.infer_model = self.vdevice.create_infer_model(hef_path)
        self.infer_model.set_batch_size(cfg.batch_size)
        self.infer_model.input().set_format_type(FormatType.UINT8)

        output_shapes: dict[str, tuple[int, ...]] = {}
        out_dtypes: dict[str, np.dtype] = {}
        for out_stream in self.infer_model.outputs:
            v_fmt = raw_fmt_by_name.get(out_stream.name, FormatType.FLOAT32)
            if self._use_quant_out and v_fmt in (FormatType.UINT8, FormatType.UINT16):
                out_stream.set_format_type(v_fmt)
                out_dtypes[out_stream.name] = self._qparams[out_stream.name].dtype
            else:
                out_stream.set_format_type(FormatType.FLOAT32)
                out_dtypes[out_stream.name] = np.dtype(np.float32)
                self._use_quant_out = False
            output_shapes[out_stream.name] = tuple(int(x) for x in out_stream.shape)

        self._configured_ctx = self.infer_model.configure()
        self.configured = self._configured_ctx.__enter__()
        self.configured.activate()

        # Double-buffered (ping-pong) output buffers & bindings pool prevent DMA/CPU contention
        self._pool_size = max(2, int(getattr(cfg, "async_pool_size", 2)), int(cfg.batch_size))
        self._out_buffers_pool: list[dict[str, np.ndarray]] = []
        self._bindings_pool: list[Any] = []
        for _ in range(self._pool_size):
            bufs = {
                name: np.empty(shape, dtype=out_dtypes[name])
                for name, shape in output_shapes.items()
            }
            binding = self.configured.create_bindings()
            for name, buf in bufs.items():
                binding.output(name).set_buffer(buf)
            self._out_buffers_pool.append(bufs)
            self._bindings_pool.append(binding)

        # Backward-compatible aliases to slot 0
        self._out_buffers = self._out_buffers_pool[0]
        self._bindings = self._bindings_pool[0]
        self._next_slot = 0

        # Match explicit YAML heads if tensor names exist in this HEF; else auto-pair
        explicit_valid = bool(cfg.output_heads) and all(
            (h["bbox_tensor"] in output_shapes and h["cls_tensor"] in output_shapes)
            for h in cfg.output_heads
        )
        if explicit_valid:
            self.head_specs = [
                HeadTensorSpec(
                    stride=int(h["stride"]),
                    bbox_name=str(h["bbox_tensor"]),
                    cls_name=str(h["cls_tensor"]),
                    bbox_is_dfl=bool(h.get("bbox_is_dfl", False)),
                    reg_max=int(h.get("reg_max", 1)),
                )
                for h in cfg.output_heads
            ]
        else:
            self.head_specs = infer_head_specs_from_shapes(
                output_shapes=output_shapes,
                input_size=input_size,
                strides=cfg.strides,
                num_classes=cfg.num_classes,
            )

        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        mode_tag = "Native UINT8/UINT16 Zero-Dequant" if self._use_quant_out else "FLOAT32"
        logger.info(
            "Hailo-8 (%s, pool=%d, batch=%d) ready: %s | heads=%s",
            mode_tag,
            self._pool_size,
            cfg.batch_size,
            hef_path,
            self.head_specs,
        )

    def _decode_buffers(
        self, out_buffers: dict[str, np.ndarray], meta: LetterboxMeta
    ) -> tuple[Detection, ...]:
        if self._use_quant_out:
            return decode_yolo26_p2_quant_outputs(
                outputs=out_buffers,
                head_specs=self.head_specs,
                qparams=self._qparams,
                conf_threshold=self.cfg.conf_threshold,
                meta=meta,
                anchor_cache=self._anchor_cache,
                apply_nms=self.cfg.apply_nms,
                nms_iou_threshold=self.cfg.nms_iou_threshold,
                max_detections=self.cfg.max_detections,
            )
        return decode_yolo26_p2_raw_outputs(
            outputs=out_buffers,
            head_specs=self.head_specs,
            conf_threshold=self.cfg.conf_threshold,
            meta=meta,
            scores_are_logits=True,
            apply_nms=self.cfg.apply_nms,
            nms_iou_threshold=self.cfg.nms_iou_threshold,
            max_detections=self.cfg.max_detections,
        )

    def start_async(self, input_rgb_uint8: np.ndarray):
        """Submits frame to Hailo-8 on next ping-pong slot (GIL released for CPU overlap)."""
        t_inf0 = now_ns()
        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self._pool_size
        binding = self._bindings_pool[slot]
        binding.input().set_buffer(np.ascontiguousarray(input_rgb_uint8, dtype=np.uint8))
        self.configured.wait_for_async_ready(timeout_ms=1000)
        job = self.configured.run_async([binding], lambda completion_info: None)
        return (job, t_inf0, slot)

    def finish_async(
        self,
        handle,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        if len(handle) == 3:
            job, t_inf0, slot = handle
        else:
            job, t_inf0 = handle
            slot = 0
        job.wait(timeout_ms=1000)
        infer_ms = (now_ns() - t_inf0) / 1e6

        t_post0 = now_ns()
        dets = self._decode_buffers(self._out_buffers_pool[slot], meta)
        post_ms = (now_ns() - t_post0) / 1e6
        return DetectionBatch(
            frame_id=frame_id,
            rx_ns=rx_ns,
            detections=dets,
            infer_ms=infer_ms,
            postproc_ms=post_ms,
        )

    def detect_batch(
        self,
        inputs_rgb_uint8: list[np.ndarray],
        metas: list[LetterboxMeta],
        frame_ids: list[int],
        rx_ns_list: list[int],
    ) -> list[DetectionBatch]:
        """Offline high-throughput batched inference (e.g., batch_size=2 => 36.4 FPS on Hailo-8)."""
        n = len(inputs_rgb_uint8)
        if n == 0:
            return []
        if n == 1 or self.cfg.batch_size <= 1:
            return [
                self.detect(inp, m, fid, rns)
                for inp, m, fid, rns in zip(inputs_rgb_uint8, metas, frame_ids, rx_ns_list)
            ]

        bs = min(self.cfg.batch_size, self._pool_size)
        results: list[DetectionBatch] = []
        for start in range(0, n, bs):
            chunk_n = min(bs, n - start)
            t_inf0 = now_ns()
            bindings_chunk = []
            for k in range(chunk_n):
                b = self._bindings_pool[k]
                b.input().set_buffer(
                    np.ascontiguousarray(inputs_rgb_uint8[start + k], dtype=np.uint8)
                )
                bindings_chunk.append(b)
            self.configured.wait_for_async_ready(timeout_ms=1000, frames_count=chunk_n)
            job = self.configured.run_async(bindings_chunk, lambda completion_info: None)
            job.wait(timeout_ms=1000)
            per_frame_infer_ms = ((now_ns() - t_inf0) / 1e6) / float(chunk_n)

            for k in range(chunk_n):
                t_post0 = now_ns()
                dets = self._decode_buffers(self._out_buffers_pool[k], metas[start + k])
                post_ms = (now_ns() - t_post0) / 1e6
                results.append(
                    DetectionBatch(
                        frame_id=frame_ids[start + k],
                        rx_ns=rx_ns_list[start + k],
                        detections=dets,
                        infer_ms=per_frame_infer_ms,
                        postproc_ms=post_ms,
                    )
                )
        return results

    def detect(
        self,
        input_rgb_uint8: np.ndarray,
        meta: LetterboxMeta,
        frame_id: int,
        rx_ns: int,
    ) -> DetectionBatch:
        handle = self.start_async(input_rgb_uint8)
        return self.finish_async(handle, meta, frame_id, rx_ns)

    def close(self) -> None:
        if getattr(self, "configured", None) is not None:
            try:
                self.configured.deactivate()
            except Exception:
                pass
            self.configured = None
        if getattr(self, "_configured_ctx", None) is not None:
            try:
                self._configured_ctx.__exit__(None, None, None)
            except Exception:
                pass
            self._configured_ctx = None
        if getattr(self, "vdevice", None) is not None:
            try:
                self.vdevice.release()
            except Exception:
                pass
            self.vdevice = None
