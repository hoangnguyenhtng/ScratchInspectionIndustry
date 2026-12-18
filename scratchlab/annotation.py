from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import streamlit.components.v1 as components

from .imaging import png_bytes

_component = components.declare_component("scratch_mask_editor", path=str(Path(__file__).parent / "mask_editor"))


def mask_editor(image: np.ndarray, initial_mask: np.ndarray, image_id: str) -> np.ndarray | None:
    value = _component(
        image="data:image/png;base64," + base64.b64encode(png_bytes(image)).decode(),
        mask="data:image/png;base64," + base64.b64encode(png_bytes(initial_mask.astype(np.uint8) * 255)).decode(),
        image_id=image_id, key="mask_editor", default=None,
    )
    if value is None or value.get("image_id") != image_id:
        return None
    encoded = value["mask_png"].split(",", 1)[1]
    raw = cv2.imdecode(np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.shape != image.shape:
        raise ValueError("Mask từ trình vẽ không đúng kích thước ảnh.")
    return (raw > 0).astype(np.uint8)
