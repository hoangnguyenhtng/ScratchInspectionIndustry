"""Optional, locally trained U-Net. No downloaded weights or internet access."""
from __future__ import annotations

import copy
import hashlib
import io
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .dataset import Sample, read_mask
from .imaging import as_gray, read_image


def local_contrast(image: np.ndarray) -> np.ndarray:
    """Fixed-scale background subtraction; no per-image min/max normalization."""
    gray = image.astype(np.float32)
    return np.clip((gray - cv2.GaussianBlur(gray, (0, 0), 3)) / 64, -3, 3)


class DoubleConv(nn.Sequential):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    def __init__(self, base: int = 8):
        super().__init__()
        self.enc1 = DoubleConv(1, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.bridge = DoubleConv(base * 4, base * 8)
        self.dec3 = DoubleConv(base * 12, base * 4)
        self.dec2 = DoubleConv(base * 6, base * 2)
        self.dec1 = DoubleConv(base * 3, base)
        self.output = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.bridge(F.max_pool2d(c, 2))
        d = self.dec3(torch.cat([F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c], 1))
        d = self.dec2(torch.cat([F.interpolate(d, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        d = self.dec1(torch.cat([F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return self.output(d)


class PatchDataset(Dataset):
    def __init__(self, samples: list[Sample], training: bool, size: int = 128, seed: int = 42):
        self.samples, self.training, self.size, self.seed, self.epoch = samples, training, size, seed, 0
        # Validate annotations once before starting an expensive training job.
        for sample in samples:
            read_mask(sample, read_image(sample.image).shape, required=True)

    def __len__(self):
        return len(self.samples) * (2 if self.training else 1)

    def __getitem__(self, index):
        sample = self.samples[index % len(self.samples)]
        image = read_image(sample.image)
        mask = read_mask(sample, image.shape, required=True)
        size = self.size
        ph, pw = max(0, size - image.shape[0]), max(0, size - image.shape[1])
        image = np.pad(local_contrast(image), ((0, ph), (0, pw)), mode="reflect")
        mask = np.pad(mask, ((0, ph), (0, pw)))
        rng = np.random.default_rng(self.seed + index + self.epoch * 100003)
        h, w = image.shape
        # Half of training crops on a defective image include an annotated pixel.
        if self.training and mask.any() and index >= len(self.samples):
            yy, xx = np.where(mask)
            k = int(rng.integers(len(yy)))
            y, x = int(np.clip(yy[k] - size // 2, 0, h - size)), int(np.clip(xx[k] - size // 2, 0, w - size))
        else:
            y, x = int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1))
        image, mask = image[y:y + size, x:x + size], mask[y:y + size, x:x + size]
        if self.training and rng.random() < .5:
            image, mask = np.fliplr(image), np.fliplr(mask)
        return (torch.from_numpy(image.astype(np.float32).copy()[None]),
                torch.from_numpy(mask.astype(np.float32).copy()[None]))


def segmentation_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=torch.tensor(10., device=logits.device))
    probabilities = logits.sigmoid()
    if not targets.any():
        return bce
    dice = (2 * (probabilities * targets).sum() + 1) / (probabilities.sum() + targets.sum() + 1)
    return bce + 1 - dice


def train_unet(samples: list[Sample], output: str | Path, epochs: int = 6,
               progress: Callable[[dict], None] | None = None, seed: int = 42) -> dict:
    train = [s for s in samples if s.split == "train"]
    val = [s for s in samples if s.split == "val"]
    if not train or not val or not any(s.label for s in train) or not any(s.label for s in val):
        raise ValueError("U-Net cần tập train và val, mỗi tập có ít nhất một ảnh lỗi có mask.")
    if not 1 <= epochs <= 100:
        raise ValueError("Số epoch phải trong [1, 100].")
    if {s.group for s in train} & {s.group for s in val}:
        raise ValueError("Group train và val bị trùng.")
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    train_data, val_data = PatchDataset(train, True, seed=seed), PatchDataset(val, False, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_data, batch_size=8, shuffle=True, generator=generator)
    validation = DataLoader(val_data, batch_size=8, shuffle=False)
    model = TinyUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best_loss, best_state, best_epoch = [], float("inf"), None, 0
    for epoch in range(epochs):
        train_data.epoch = epoch
        model.train()
        losses = []
        for images, targets in loader:
            optimizer.zero_grad()
            loss = segmentation_loss(model(images), targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val_losses = [float(segmentation_loss(model(images), targets)) for images, targets in validation]
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": float(np.mean(val_losses))}
        history.append(row)
        if row["val_loss"] < best_loss:
            best_loss, best_state, best_epoch = row["val_loss"], copy.deepcopy(model.state_dict()), epoch + 1
        if progress:
            progress(row)
    metadata = {"schema_version": 1, "architecture": "tiny_unet_v1", "base": 8, "seed": seed,
                "epochs": epochs, "best_epoch": best_epoch, "history": history,
                "train_groups": sorted({s.group for s in train}), "val_groups": sorted({s.group for s in val}),
                "patch_size": 128, "validation_scope": "fixed validation crops; final evaluation uses full-image tiled inference"}
    metadata["input_transform"] = "local_contrast_v1"
    metadata["loss"] = "weighted_bce_10_plus_batch_dice; empty-target batches use BCE only"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "metadata": metadata}, output)
    return metadata


class UNetDetector:
    name = "tiny_unet"

    def __init__(self, model: TinyUNet, metadata: dict):
        self.model, self.metadata = model.eval(), metadata

    @classmethod
    def from_bytes(cls, data: bytes) -> "UNetDetector":
        try:
            checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, EOFError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError("Không đọc được checkpoint. Cần tệp .pt do ứng dụng huấn luyện và xuất ra.") from exc
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("metadata"), dict) or "state_dict" not in checkpoint:
            raise ValueError("Checkpoint thiếu metadata hoặc trọng số.")
        metadata = checkpoint["metadata"]
        if metadata.get("architecture") != "tiny_unet_v1" or metadata.get("base") != 8:
            raise ValueError("Checkpoint không phải Tiny U-Net của ứng dụng.")
        model = TinyUNet()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        detector = cls(model, metadata)
        detector.model_sha256 = hashlib.sha256(data).hexdigest()
        return detector

    def score(self, image: np.ndarray) -> np.ndarray:
        gray = as_gray(image)
        h, w = gray.shape
        tile, overlap = 256, 32
        source = local_contrast(gray) if self.metadata.get("input_transform") == "local_contrast_v1" else gray.astype(np.float32) / 255
        halo = 32
        ph, pw = max(0, tile - h - 2 * halo), max(0, tile - w - 2 * halo)
        padded = np.pad(source, ((halo, halo + ph), (halo, halo + pw)), mode="reflect")
        height, width = padded.shape

        def starts(length):
            points = list(range(0, max(1, length - tile + 1), tile - overlap))
            return sorted(set(points + [length - tile]))

        accumulation = np.zeros(padded.shape, np.float32)
        weights = np.zeros_like(accumulation)
        blend = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32), .01)
        coordinates = [(y, x) for y in starts(height) for x in starts(width)]
        with torch.inference_mode():
            for index in range(0, len(coordinates), 4):
                group = coordinates[index:index + 4]
                tiles = np.stack([padded[y:y + tile, x:x + tile] for y, x in group]).astype(np.float32)[:, None]
                scores = self.model(torch.from_numpy(tiles)).sigmoid().numpy()[:, 0]
                for (y, x), score in zip(group, scores):
                    accumulation[y:y + tile, x:x + tile] += score * blend
                    weights[y:y + tile, x:x + tile] += blend
        return np.clip(accumulation[halo:halo + h, halo:halo + w] / weights[halo:halo + h, halo:halo + w], 0, 1)
