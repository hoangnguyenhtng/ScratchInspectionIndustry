from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .imaging import read_image, write_image


@dataclass(frozen=True)
class Sample:
    image: Path
    label: int
    group: str
    split: str
    mask: Path | None = None


def contained_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or relative.drive:
        raise ValueError("Đường dẫn trong manifest phải tương đối với thư mục dữ liệu.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Đường dẫn trong manifest vượt ra ngoài thư mục dữ liệu.")
    if not path.is_file():
        raise ValueError(f"Không tìm thấy tệp: {value}")
    return path


def load_manifest(root: str | Path) -> list[Sample]:
    root = Path(root).resolve()
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        raise ValueError("Thư mục cần có manifest.csv. Xem mẫu trong tài liệu hoặc tạo dữ liệu demo.")
    table = pd.read_csv(manifest, dtype=str, keep_default_na=False).fillna("")
    required = {"image", "label", "group", "split"}
    if not required.issubset(table.columns):
        raise ValueError("Manifest cần các cột image,label,group,split và cột mask tùy chọn.")
    if table.empty:
        raise ValueError("Manifest chưa có ảnh.")
    samples = []
    group_splits: dict[str, str] = {}
    seen_images: set[Path] = set()
    for index, row in table.iterrows():
        label, split, group = row["label"].strip(), row["split"].strip(), row["group"].strip()
        if label not in ("0", "1") or split not in ("train", "val", "test") or not group:
            raise ValueError(f"Dòng {index + 2}: label cần là 0/1, split là train/val/test, group không được rỗng.")
        if group in group_splits and group_splits[group] != split:
            raise ValueError(f"Rò rỉ dữ liệu: group '{group}' xuất hiện ở nhiều tập.")
        group_splits[group] = split
        image = contained_path(root, row["image"])
        if image in seen_images:
            raise ValueError(f"Ảnh lặp trong manifest: {row['image']}")
        seen_images.add(image)
        mask_text = row.get("mask", "").strip()
        samples.append(Sample(image, int(label), group, split, contained_path(root, mask_text) if mask_text else None))
    return samples


def read_mask(sample: Sample, shape: tuple[int, int], required: bool = False) -> np.ndarray | None:
    if sample.mask is None:
        if sample.label == 0:
            return np.zeros(shape, np.uint8)
        if required:
            raise ValueError(f"Ảnh lỗi cần mask để huấn luyện segmentation: {sample.image.name}")
        return None
    image = cv2.imdecode(np.frombuffer(sample.mask.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Không đọc được mask: {sample.mask.name}")
    mask = np.any(image[..., :3] > 0, axis=-1) if image.ndim == 3 else image > 0
    if mask.shape != shape:
        raise ValueError(f"Mask khác kích thước ảnh: {sample.image.name}")
    if sample.label == 1 and not mask.any():
        raise ValueError(f"Ảnh NG có mask rỗng: {sample.image.name}")
    return mask.astype(np.uint8)


def save_annotation(root: str | Path, sample: Sample, mask: np.ndarray, label: int) -> Path:
    """Save only after an explicit UI action; retain a copy of the prior manifest."""
    from datetime import datetime

    root = Path(root).resolve()
    if label not in (0, 1) or mask.shape != read_image(sample.image).shape:
        raise ValueError("Nhãn hoặc kích thước mask không hợp lệ.")
    if label == 1 and not mask.any():
        raise ValueError("Nhãn NG cần một vùng xước trong mask.")
    table = pd.read_csv(root / "manifest.csv", dtype=str, keep_default_na=False)
    relative = sample.image.resolve().relative_to(root).as_posix()
    matches = table.image.str.replace("\\", "/", regex=False) == relative
    if matches.sum() != 1:
        raise ValueError("Không xác định được dòng ảnh cần cập nhật trong manifest.")
    mask = (mask > 0).astype(np.uint8) * 255
    signature = hashlib.sha256(relative.encode() + mask.tobytes()).hexdigest()[:12]
    annotation_name = f"annotations/{sample.image.stem}_{signature}.png"
    destination = (root / annotation_name).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Thư mục annotations vượt ra ngoài bộ dữ liệu.")
    write_image(destination, mask)
    backup = root / f"manifest.backup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
    backup.write_bytes((root / "manifest.csv").read_bytes())
    table.loc[matches, "mask"] = annotation_name
    table.loc[matches, "label"] = str(label)
    temporary = root / "manifest.csv.tmp"
    table.to_csv(temporary, index=False, encoding="utf-8")
    temporary.replace(root / "manifest.csv")
    return backup


def audit_dataset(samples: list[Sample]) -> dict:
    """Verify image/mask semantics and exact decoded-image leakage between splits."""
    hashes: dict[str, tuple[str, str]] = {}
    dimensions = set()
    mask_count = 0
    for sample in samples:
        image = read_image(sample.image)
        dimensions.add(image.shape)
        digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if digest in hashes and hashes[digest][0] != sample.split:
            raise ValueError(f"Ảnh trùng nội dung ở nhiều tập: {sample.image.name} và {hashes[digest][1]}")
        hashes[digest] = sample.split, sample.image.name
        read_mask(sample, image.shape)
        mask_count += int(sample.mask is not None)
    return {
        "images": len(samples), "explicit_masks": mask_count,
        "dimensions": [list(shape) for shape in sorted(dimensions)],
        "splits": {split: {"OK": sum(s.label == 0 and s.split == split for s in samples),
                           "NG": sum(s.label == 1 and s.split == split for s in samples)}
                   for split in ("train", "val", "test")},
    }


def create_demo(root: str | Path, seed: int = 42) -> Path:
    """Synthetic learning data, with independent products in each split."""
    root = Path(root)
    manifest = root / "manifest.csv"
    if manifest.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    h, w = 256, 384
    yy, xx = np.mgrid[:h, :w]
    counter = 0
    for split, good_count, bad_count in (("train", 24, 12), ("val", 8, 6), ("test", 10, 6)):
        for label, count in ((0, good_count), (1, bad_count)):
            for i in range(count):
                counter += 1
                background = 140 + xx / w * 22 + yy / h * 8 + 2 * np.sin(yy / 2.7)
                background = background + rng.normal(0, 1.8, (h, w)) + rng.uniform(-4, 4)
                # Harmless, short marks teach the distinction between visible marks and the QA rule.
                image = np.clip(background, 0, 255).astype(np.uint8)
                for _ in range(3):
                    cx, cy = int(rng.integers(15, w - 15)), int(rng.integers(15, h - 15))
                    cv2.circle(image, (cx, cy), 1, int(rng.integers(125, 170)), -1)
                mask = np.zeros((h, w), np.uint8)
                if label:
                    start = (int(rng.integers(25, 150)), int(rng.integers(35, 130)))
                    middle = (start[0] + int(rng.integers(30, 65)), start[1] + int(rng.integers(-20, 35)))
                    end = (middle[0] + int(rng.integers(35, 95)), middle[1] + int(rng.integers(5, 60)))
                    points = np.array([start, middle, end], np.int32)
                    thickness = int(rng.integers(1, 4))
                    cv2.polylines(mask, [points], False, 255, thickness, cv2.LINE_8)
                    image[mask > 0] = 55 if i % 2 == 0 else 235
                name = f"{counter:04d}_{'NG' if label else 'OK'}.png"
                image_name, mask_name = f"images/{split}/{name}", f"masks/{split}/{name}"
                write_image(root / image_name, image)
                write_image(root / mask_name, mask)
                rows.append({"image": image_name, "mask": mask_name, "label": label,
                             "group": f"product_{counter:04d}", "split": split})
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "mask", "label", "group", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return root
