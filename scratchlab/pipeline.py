from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter

import cv2
import numpy as np

from .detectors import Detector
from .imaging import as_gray, quality_stats


@dataclass(frozen=True)
class InspectionConfig:
    threshold: float = 0.12
    min_area_px: int = 6
    reject_length_px: float = 15.0
    reject_width_px: float = 1.0
    mm_per_pixel: float | None = None
    roi: tuple[int, int, int, int] | None = None
    close_gaps: bool = False
    min_focus_variance: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError("Ngưỡng phải trong (0, 1].")
        if self.min_area_px < 1:
            raise ValueError("Diện tích lọc phải ít nhất 1 pixel.")
        if any(not np.isfinite(v) or v < 0 for v in (self.reject_length_px, self.reject_width_px, self.min_focus_variance)):
            raise ValueError("Ngưỡng hình học và độ nét phải hữu hạn và không âm.")
        if self.mm_per_pixel is not None and (not np.isfinite(self.mm_per_pixel) or self.mm_per_pixel <= 0):
            raise ValueError("Tỷ lệ mm/pixel phải dương.")


@dataclass
class InspectionResult:
    decision: str
    score: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
    defects: list[dict]
    review_reasons: list[str]
    quality: dict[str, float]
    timings_ms: dict[str, float]
    config: InspectionConfig
    algorithm: str
    provenance: dict = field(default_factory=dict)

    def report(self) -> dict:
        return {
            "schema_version": 1,
            "algorithm": self.algorithm,
            "provenance": self.provenance,
            "decision": self.decision,
            "image_shape": list(self.mask.shape),
            "config": asdict(self.config),
            "defects": self.defects,
            "review_reasons": self.review_reasons,
            "quality": self.quality,
            "timings_ms": self.timings_ms,
        }


def thin_mask(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, preserving one-pixel paths and branches."""
    binary = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for phase in (0, 1):
            p = [binary[:-2, 1:-1], binary[:-2, 2:], binary[1:-1, 2:], binary[2:, 2:],
                 binary[2:, 1:-1], binary[2:, :-2], binary[1:-1, :-2], binary[:-2, :-2]]
            neighbours = sum(v.astype(np.uint8) for v in p)
            transitions = sum((~p[i] & p[(i + 1) % 8]).astype(np.uint8) for i in range(8))
            if phase == 0:
                condition = ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6])
            else:
                condition = ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
            remove = binary[1:-1, 1:-1] & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & condition
            if remove.any():
                binary[1:-1, 1:-1][remove] = False
                changed = True
        if not changed:
            return binary[1:-1, 1:-1]


def skeleton_length(skeleton: np.ndarray) -> float:
    s = skeleton.astype(bool)
    length = float((s[:, :-1] & s[:, 1:]).sum() + (s[:-1] & s[1:]).sum())
    # A diagonal only contributes when there is no orthogonal route between its endpoints.
    diag_a = s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]
    diag_b = s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]
    length += float(diag_a.sum() + diag_b.sum()) * np.sqrt(2)
    return max(1.0, length + 1.0) if s.any() else 0.0


def roi_bounds(shape: tuple[int, int], roi: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    height, width = shape
    x, y, w, h = roi if roi is not None else (0, 0, width, height)
    if any(not isinstance(v, (int, np.integer)) for v in (x, y, w, h)):
        raise ValueError("ROI phải dùng tọa độ pixel nguyên.")
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise ValueError("ROI nằm ngoài ảnh hoặc có kích thước không hợp lệ.")
    return x, y, w, h


def inspect_from_score(image: np.ndarray, score: np.ndarray, config: InspectionConfig,
                       algorithm: str = "external", score_ms: float = 0.0) -> InspectionResult:
    started = perf_counter()
    gray = as_gray(image)
    if score.shape != gray.shape or not np.isfinite(score).all() or (score < 0).any() or (score > 1).any():
        raise ValueError("Bản đồ điểm phải cùng kích thước ảnh, hữu hạn và trong [0, 1].")
    x0, y0, roi_w, roi_h = roi_bounds(gray.shape, config.roi)
    raw = (score >= config.threshold).astype(np.uint8)
    if config.close_gaps:
        # Zero padding prevents morphology from inventing links across the ROI boundary.
        cropped = np.pad(raw[y0:y0 + roi_h, x0:x0 + roi_w], 1)
        closed = cv2.morphologyEx(cropped, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
        raw = np.zeros_like(raw)
        raw[y0:y0 + roi_h, x0:x0 + roi_w] = closed
    roi_mask = np.zeros_like(raw)
    roi_mask[y0:y0 + roi_h, x0:x0 + roi_w] = 1
    raw &= roi_mask
    number, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    output = np.zeros_like(raw)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    defects = []
    reasons = []
    for label in range(1, number):
        x, y, w, h, area = map(int, stats[label])
        if area < config.min_area_px:
            continue
        local = labels[y:y + h, x:x + w] == label
        length = skeleton_length(thin_mask(local))
        mean_width = max(1.0, area / max(length, 1.0))
        reject = length >= config.reject_length_px and mean_width >= config.reject_width_px
        clipped = x <= x0 or y <= y0 or x + w >= x0 + roi_w or y + h >= y0 + roi_h
        if clipped:
            reasons.append("Vùng nghi ngờ chạm biên ROI/ảnh; có thể chưa quan sát hết vết.")
        defect = {
            "id": len(defects) + 1, "bbox_xywh": [x, y, w, h], "area_px": area,
            "length_px": float(length), "mean_width_px": float(mean_width),
            "peak_score": float(score[y:y + h, x:x + w][local].max()),
            "reject": bool(reject), "clipped": bool(clipped),
        }
        if config.mm_per_pixel is not None:
            defect.update(length_mm=float(length * config.mm_per_pixel),
                          mean_width_mm=float(mean_width * config.mm_per_pixel),
                          area_mm2=float(area * config.mm_per_pixel ** 2))
        defects.append(defect)
        output[y:y + h, x:x + w][local] = 255
        color = (235, 65, 75) if reject else (245, 165, 35)
        part = overlay[y:y + h, x:x + w]
        part[local] = (part[local].astype(float) * .45 + np.array(color) * .55).astype(np.uint8)
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), color, 1)
    quality = quality_stats(gray[y0:y0 + roi_h, x0:x0 + roi_w])
    if config.min_focus_variance and quality["focus_variance"] < config.min_focus_variance:
        reasons.append("Độ nét thấp hơn ngưỡng đã cấu hình.")
    # An unusable or clipped observation always needs review, even if another region exceeds QA limits.
    decision = "REVIEW" if reasons else ("NG" if any(d["reject"] for d in defects) else "OK")
    if config.roi is not None:
        cv2.rectangle(overlay, (x0, y0), (x0 + roi_w - 1, y0 + roi_h - 1), (20, 180, 190), 1)
    post_ms = (perf_counter() - started) * 1000
    return InspectionResult(decision, score, output, overlay, defects, sorted(set(reasons)), quality,
                            {"score": score_ms, "postprocess": post_ms, "total": score_ms + post_ms}, config, algorithm)


def inspect(image: np.ndarray, detector: Detector, config: InspectionConfig) -> InspectionResult:
    started = perf_counter()
    gray = as_gray(image)
    score = detector.score(gray)
    result = inspect_from_score(gray, score, config, detector.name, (perf_counter() - started) * 1000)
    import hashlib
    from .detectors import detector_description
    result.provenance = {"image_sha256": hashlib.sha256(gray.tobytes()).hexdigest(),
                         "detector": detector_description(detector)}
    return result
