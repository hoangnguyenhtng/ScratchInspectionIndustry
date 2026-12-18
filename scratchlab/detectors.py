from __future__ import annotations

import io
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import cv2
import numpy as np

from .imaging import as_gray


class Detector(Protocol):
    name: str

    def score(self, image: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ClassicalDetector:
    kernel_sizes: tuple[int, ...] = (5, 11, 21)
    polarity: str = "both"
    name: str = "classical"

    def __post_init__(self) -> None:
        if not self.kernel_sizes or any(k < 3 or k > 255 or k % 2 == 0 for k in self.kernel_sizes):
            raise ValueError("Kích thước kernel phải là số lẻ trong [3, 255].")
        if self.polarity not in ("both", "bright", "dark"):
            raise ValueError("Polarity phải là both, bright hoặc dark.")

    def score(self, image: np.ndarray) -> np.ndarray:
        gray = as_gray(image)
        response = np.zeros(gray.shape, np.uint8)
        for size in self.kernel_sizes:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            if self.polarity in ("both", "bright"):
                response = np.maximum(response, cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel))
            if self.polarity in ("both", "dark"):
                response = np.maximum(response, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))
        return response.astype(np.float32) / 255.0


def reference_features(image: np.ndarray) -> np.ndarray:
    gray = as_gray(image).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.7)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 4
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 4
    local = smooth - cv2.GaussianBlur(smooth, (0, 0), 4)
    return np.stack((smooth, gx, gy, local), axis=-1)


@dataclass
class NormalReferenceDetector:
    """Aligned, per-pixel feature Gaussian baseline; NOT PatchCore or PaDiM."""

    mean: np.ndarray
    std: np.ndarray
    count: int
    name: str = "normal_reference"

    @classmethod
    def fit(cls, images: Iterable[np.ndarray]) -> "NormalReferenceDetector":
        mean = m2 = None
        count = 0
        for image in images:
            features = reference_features(image)
            if mean is None:
                mean = np.zeros_like(features)
                m2 = np.zeros_like(features)
            if features.shape != mean.shape:
                raise ValueError("Ảnh tốt phải cùng kích thước và đã căn chỉnh.")
            count += 1
            delta = features - mean
            mean += delta / count
            m2 += delta * (features - mean)
        if count < 3:
            raise ValueError("Cần ít nhất 3 ảnh tốt thuộc tập train.")
        # Floors prevent tiny sensor noise producing enormous z-scores.
        std = np.maximum(np.sqrt(m2 / (count - 1)), np.array([3, 2, 2, 2], np.float32))
        return cls(mean, std, count)

    def score(self, image: np.ndarray) -> np.ndarray:
        features = reference_features(image)
        if features.shape != self.mean.shape:
            raise ValueError("Ảnh kiểm tra khác kích thước ảnh tham chiếu. Cần căn chỉnh; chương trình không tự resize.")
        z = np.max(np.abs(features - self.mean) / self.std, axis=-1)
        return (1 - np.exp(-z / 6)).astype(np.float32)

    def to_bytes(self) -> bytes:
        output = io.BytesIO()
        np.savez_compressed(output, mean=self.mean, std=self.std, count=self.count, version=1)
        return output.getvalue()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "NormalReferenceDetector":
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            mean, std = stored["mean"], stored["std"]
            if int(stored["version"]) != 1 or mean.ndim != 3 or mean.shape[-1] != 4 or mean.shape != std.shape:
                raise ValueError("Mô hình tham chiếu không đúng định dạng.")
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Mô hình chứa giá trị không hợp lệ.")
            count = int(stored["count"])
            if count < 3:
                raise ValueError("Mô hình tham chiếu chưa đủ mẫu.")
            return cls(mean.astype(np.float32), std.astype(np.float32), count)


def detector_description(detector: Detector) -> dict:
    if isinstance(detector, ClassicalDetector):
        return {"name": detector.name, "kernel_sizes": list(detector.kernel_sizes), "polarity": detector.polarity}
    if isinstance(detector, NormalReferenceDetector):
        digest = hashlib.sha256(detector.mean.tobytes() + detector.std.tobytes()).hexdigest()
        return {"name": detector.name, "model_sha256": digest, "normal_train_images": detector.count,
                "image_shape": list(detector.mean.shape[:2])}
    return {"name": detector.name, "model_sha256": getattr(detector, "model_sha256", None)}
