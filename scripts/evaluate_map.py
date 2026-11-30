#!/usr/bin/env python3
"""Absolute mAP@50 & mAP@50:95 Evaluator for YOLO26s-P2 (.hef on Hailo-8 or cached JSONL) (ISS-005).

Evaluates a standard YOLO validation dataset (`images/` + `labels/*.txt` in normalized xywh)
using COCO 101-point interpolated AP across IoU thresholds `0.50:0.05:0.95`.

Examples:
    # Evaluate compiled Hailo-8 best.hef directly on Raspberry Pi 5:
    python scripts/evaluate_map.py --images /path/to/val/images --labels /path/to/val/labels --hef models/best.hef

    # Unit-test / offline evaluation from precomputed predictions JSON:
    python scripts/evaluate_map.py --images val/images --labels val/labels --preds-json preds.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tello_tracker.tracker.metrics import iou_batch

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Loads YOLO normalized `[cls cx cy w h]` into `(N, 5)` `[x1, y1, x2, y2, cls]` pixels."""
    if not label_path.exists():
        return np.empty((0, 5), dtype=np.float32)
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = float(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        x1 = (cx - 0.5 * bw) * img_w
        y1 = (cy - 0.5 * bh) * img_h
        x2 = (cx + 0.5 * bw) * img_w
        y2 = (cy + 0.5 * bh) * img_h
        rows.append([x1, y1, x2, y2, cls_id])
    return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 5), dtype=np.float32)


def compute_ap_101(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101-point interpolated Average Precision."""
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0001]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_grid = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, recall_grid, side="left")
    ap = float(np.mean(mpre[np.minimum(idx, mpre.size - 1)]))
    return ap


def evaluate_predictions(
    gt_by_image: dict[str, np.ndarray],
    pred_by_image: dict[str, np.ndarray],
    conf_for_pr: float = 0.25,
) -> dict[str, Any]:
    """Computes COCO mAP@50, mAP@50:95, and Precision/Recall/F1 at `conf_for_pr`.

    - `gt_by_image[name]`: `(M, 5)` `[x1, y1, x2, y2, cls]`
    - `pred_by_image[name]`: `(N, 6)` `[x1, y1, x2, y2, score, cls]`
    """
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    total_gt = sum(int(g.shape[0]) for g in gt_by_image.values())
    all_preds: list[tuple[str, float, np.ndarray, int]] = []
    for img_name, preds in pred_by_image.items():
        for row in preds:
            all_preds.append((img_name, float(row[4]), row[:4].astype(np.float32), int(row[5])))
    all_preds.sort(key=lambda x: x[1], reverse=True)

    ap_by_iou: dict[str, float] = {}
    pr_at_50 = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": total_gt}

    for iou_thr in iou_thresholds:
        matched_gt: dict[str, np.ndarray] = {
            name: np.zeros(g.shape[0], dtype=bool) for name, g in gt_by_image.items()
        }
        tp = np.zeros(len(all_preds), dtype=np.float32)
        fp = np.zeros(len(all_preds), dtype=np.float32)

        for idx, (img_name, _sc, box, cls_id) in enumerate(all_preds):
            gts = gt_by_image.get(img_name)
            if gts is None or gts.shape[0] == 0:
                fp[idx] = 1.0
                continue
            cls_mask = gts[:, 4].astype(np.int32) == cls_id
            if not np.any(cls_mask):
                fp[idx] = 1.0
                continue
            cand_indices = np.nonzero(cls_mask)[0]
            ious = iou_batch(box[None, :], gts[cand_indices, :4])[0]
            best_rel = int(np.argmax(ious))
            best_iou = float(ious[best_rel])
            best_gt_idx = int(cand_indices[best_rel])
            if best_iou >= iou_thr and not matched_gt[img_name][best_gt_idx]:
                tp[idx] = 1.0
                matched_gt[img_name][best_gt_idx] = True
            else:
                fp[idx] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(1, total_gt)
        prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
        ap_by_iou[f"AP@{iou_thr:.2f}"] = round(compute_ap_101(rec, prec), 4)

        if abs(iou_thr - 0.50) < 1e-6:
            # Compute P/R/F1 strictly for predictions >= conf_for_pr
            keep_n = sum(1 for p in all_preds if p[1] >= conf_for_pr)
            tp_c = int(tp[:keep_n].sum())
            fp_c = int(fp[:keep_n].sum())
            fn_c = max(0, total_gt - tp_c)
            p_val = tp_c / max(1, tp_c + fp_c)
            r_val = tp_c / max(1, total_gt)
            f1_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
            pr_at_50 = {
                "conf_threshold": conf_for_pr,
                "tp": tp_c,
                "fp": fp_c,
                "fn": fn_c,
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "f1": round(f1_val, 4),
            }

    map50 = ap_by_iou["AP@0.50"]
    map50_95 = round(float(np.mean(list(ap_by_iou.values()))), 4)
    return {
        "num_images": len(gt_by_image),
        "total_gt_boxes": total_gt,
        "total_predictions": len(all_preds),
        "mAP@50": map50,
        "mAP@50:95": map50_95,
        "at_iou50": pr_at_50,
        "ap_by_iou": ap_by_iou,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate absolute mAP@50 / mAP@50:95 for Hailo-8 HEF or JSON preds")
    p.add_argument("--images", required=True, help="Directory of validation images")
    p.add_argument("--labels", required=True, help="Directory of YOLO .txt ground-truth labels")
    p.add_argument("--config", default=str(ROOT / "configs" / "flight_follow_indoor.yaml"))
    p.add_argument("--hef", default="", help="Path to Hailo-8 .hef to evaluate on Pi 5")
    p.add_argument("--preds-json", default="", help="Optional precomputed predictions JSON `{filename: [[x1,y1,x2,y2,sc,cls], ...]}`")
    p.add_argument("--conf-pr", type=float, default=0.25, help="Confidence threshold for P/R/F1 summary")
    p.add_argument("--out-json", default="", help="Optional output JSON report path")
    args = p.parse_args()

    import cv2

    img_dir = Path(args.images)
    lbl_dir = Path(args.labels)
    img_paths = sorted(p_ for p_ in img_dir.iterdir() if p_.suffix.lower() in IMG_EXTS)
    if not img_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")

    gt_map: dict[str, np.ndarray] = {}
    pred_map: dict[str, np.ndarray] = {}

    if args.preds_json:
        raw_preds = json.loads(Path(args.preds_json).read_text(encoding="utf-8"))
        for ip in img_paths:
            img = cv2.imread(str(ip))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt_map[ip.name] = load_yolo_gt_boxes(lbl_dir / f"{ip.stem}.txt", w, h)
            rows = raw_preds.get(ip.name, [])
            pred_map[ip.name] = (
                np.asarray(rows, dtype=np.float32).reshape(-1, 6)
                if rows
                else np.empty((0, 6), dtype=np.float32)
            )
    else:
        from tello_tracker.config import AppConfig
        from tello_tracker.detector.hailo_yolo26_p2 import HailoYOLO26P2Detector
        from tello_tracker.preprocess.preprocessor import LetterboxPreprocessor
        from tello_tracker.timing import now_ns

        cfg = AppConfig.from_yaml(args.config)
        if args.hef:
            cfg.detector.hef_path = args.hef
        cfg.detector.conf_threshold = 0.01  # Low threshold for full PR curve integration
        detector = HailoYOLO26P2Detector(cfg.detector, input_size=cfg.preprocess.input_width)
        preproc = LetterboxPreprocessor(cfg.preprocess)
        try:
            for idx, ip in enumerate(img_paths):
                bgr = cv2.imread(str(ip))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                gt_map[ip.name] = load_yolo_gt_boxes(lbl_dir / f"{ip.stem}.txt", w, h)
                canvas, meta, _ = preproc.letterbox_array(rgb)
                batch = detector.detect(canvas, meta, idx + 1, now_ns())
                pred_map[ip.name] = batch.to_array()
        finally:
            detector.close()

    report = evaluate_predictions(gt_map, pred_map, conf_for_pr=args.conf_pr)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
