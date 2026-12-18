from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import Sample, read_mask
from .detectors import Detector, detector_description
from .imaging import read_image
from .pipeline import InspectionConfig, inspect, inspect_from_score, roi_bounds


def binary_metrics(labels: list[int], decisions: list[str]) -> dict:
    if len(labels) != len(decisions) or not labels:
        raise ValueError("Cần nhãn và dự đoán cùng độ dài, ít nhất một ảnh.")
    if any(label not in (0, 1) for label in labels) or any(d not in ("OK", "NG", "REVIEW") for d in decisions):
        raise ValueError("Nhãn hoặc quyết định không hợp lệ.")
    labels_arr = np.asarray(labels)
    decisions_arr = np.asarray(decisions)
    # REVIEW routes to manual inspection. It is neither an automatic true positive nor a pass.
    tp = int(((labels_arr == 1) & (decisions_arr == "NG")).sum())
    fn = int(((labels_arr == 1) & (decisions_arr == "OK")).sum())
    fp = int(((labels_arr == 0) & (decisions_arr == "NG")).sum())
    tn = int(((labels_arr == 0) & (decisions_arr == "OK")).sum())
    review_ng = int(((labels_arr == 1) & (decisions_arr == "REVIEW")).sum())
    review_ok = int(((labels_arr == 0) & (decisions_arr == "REVIEW")).sum())
    good, bad = int((labels_arr == 0).sum()), int((labels_arr == 1).sum())
    return {
        "images": len(labels), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "review_NG": review_ng, "review_OK": review_ok,
        "auto_recall": tp / bad if bad else None,
        "miss_rate": fn / bad if bad else None,
        "false_reject_rate": fp / good if good else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "review_rate": (review_ng + review_ok) / len(labels),
        "automatic_coverage": (tp + tn + fp + fn) / len(labels),
    }


def mask_counts(prediction: np.ndarray, target: np.ndarray) -> tuple[int, int, int]:
    if prediction.shape != target.shape:
        raise ValueError("Mask đánh giá phải cùng kích thước.")
    p, t = prediction > 0, target > 0
    return int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())


def evaluate(samples: list[Sample], detector: Detector, config: InspectionConfig,
             split: str = "test") -> tuple[dict, pd.DataFrame]:
    selected = [sample for sample in samples if sample.split == split]
    if not selected:
        raise ValueError(f"Tập {split} chưa có ảnh.")
    rows = []
    pixel_tp = pixel_fp = pixel_fn = masks = 0
    for sample in selected:
        started = perf_counter()
        image = read_image(sample.image)
        decoded_ms = (perf_counter() - started) * 1000
        result = inspect(image, detector, config)
        target = read_mask(sample, image.shape)
        iou = None
        if target is not None:
            x, y, w, h = roi_bounds(image.shape, config.roi)
            tp, fp, fn = mask_counts(result.mask[y:y + h, x:x + w], target[y:y + h, x:x + w])
            pixel_tp += tp
            pixel_fp += fp
            pixel_fn += fn
            masks += 1
            # Empty-vs-empty has IoU 1 for display, but pooled IoU below excludes empty pixels.
            iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        rows.append({
            "image": sample.image.name, "group": sample.group, "label": sample.label,
            "decision": result.decision, "regions": len(result.defects),
            "reject_regions": sum(d["reject"] for d in result.defects),
            "max_score": float(result.score.max()), "iou": iou,
            "pipeline_ms": result.timings_ms["total"], "decode_ms": decoded_ms,
            "processing_with_decode_ms": result.timings_ms["total"] + decoded_ms,
            "review_reason": "; ".join(result.review_reasons),
        })
    table = pd.DataFrame(rows)
    metrics = binary_metrics(table.label.tolist(), table.decision.tolist())
    union = pixel_tp + pixel_fp + pixel_fn
    dice_denominator = 2 * pixel_tp + pixel_fp + pixel_fn
    metrics.update({
        "split": split, "algorithm": detector.name, "config": asdict(config),
        "detector": detector_description(detector),
        "masks_evaluated": masks,
        "pixel_iou": pixel_tp / union if union else None,
        "pixel_dice": 2 * pixel_tp / dice_denominator if dice_denominator else None,
        "p50_pipeline_ms": float(table.pipeline_ms.quantile(.5)),
        "p95_pipeline_ms": float(table.pipeline_ms.quantile(.95)),
        "p95_processing_with_decode_ms": float(table.processing_with_decode_ms.quantile(.95)),
        "sequential_images_per_second": 1000 / float(table.processing_with_decode_ms.mean()),
        "timing_scope": "Decode + offline pipeline; excludes camera, UI, PLC and production concurrency.",
    })
    return metrics, table


def sweep_thresholds(samples: list[Sample], detector: Detector, config: InspectionConfig,
                     thresholds: list[float], split: str = "val") -> pd.DataFrame:
    if split != "val":
        raise ValueError("Chỉ chọn ngưỡng trên tập val. Tập test dành cho đánh giá cuối.")
    selected = [sample for sample in samples if sample.split == "val"]
    if not selected or {s.label for s in selected} != {0, 1}:
        raise ValueError("Tập val cần cả ảnh tốt và ảnh lỗi để so sánh ngưỡng.")
    # Compute feature maps once, then reuse them at every threshold.
    candidates = [replace(config, threshold=float(threshold)) for threshold in thresholds]
    predictions: list[list[str]] = [[] for _ in candidates]
    for sample in selected:
        image = read_image(sample.image)
        score = detector.score(image)
        for candidate, decisions in zip(candidates, predictions):
            decisions.append(inspect_from_score(image, score, candidate).decision)
    rows = []
    for threshold, decisions in zip(thresholds, predictions):
        metrics = binary_metrics([sample.label for sample in selected], decisions)
        rows.append({"threshold": float(threshold), **metrics})
    return pd.DataFrame(rows)
