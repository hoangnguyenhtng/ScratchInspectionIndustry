from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def as_gray(image: np.ndarray) -> np.ndarray:
    """Return 8-bit gray; preserve a consistent intensity scale across images."""
    if image is None or image.size == 0:
        raise ValueError("Ảnh rỗng hoặc không đọc được.")
    if image.dtype == np.uint16:
        image = (image.astype(np.float32) / 257).round().astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError("Chỉ hỗ trợ ảnh uint8 hoặc uint16; ảnh 16-bit được chia 257.")
    if image.ndim == 3 and image.shape[2] in (3, 4):
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if image.ndim != 2 or min(image.shape) < 8:
        raise ValueError("Ảnh phải có ít nhất 8 × 8 pixel và 1, 3 hoặc 4 kênh.")
    return np.ascontiguousarray(image)


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return as_gray(image)


def read_image(path: str | Path) -> np.ndarray:
    return decode_image(Path(path).read_bytes())


def png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Không mã hóa được PNG.")
    return encoded.tobytes()


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))


def quality_stats(gray: np.ndarray) -> dict[str, float]:
    return {
        "mean_intensity": float(gray.mean()),
        "std_intensity": float(gray.std()),
        "focus_variance": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "saturated_fraction": float(((gray <= 1) | (gray >= 254)).mean()),
    }


def acquisition_plan(fov_mm: float, width_px: int, min_width_mm: float,
                     speed_mm_s: float, blur_budget_px: float) -> dict[str, float]:
    values = (fov_mm, width_px, min_width_mm, blur_budget_px)
    if not all(np.isfinite(v) and v > 0 for v in values) or not np.isfinite(speed_mm_s) or speed_mm_s < 0:
        raise ValueError("Kích thước và ngân sách nhòe phải dương; tốc độ không âm.")
    scale = fov_mm / width_px
    return {
        "mm_per_pixel": scale,
        "pixels_across_scratch": min_width_mm / scale,
        "max_exposure_us": blur_budget_px * scale / speed_mm_s * 1e6 if speed_mm_s else float("inf"),
    }
