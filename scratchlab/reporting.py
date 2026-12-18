from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import pandas as pd

from .imaging import png_bytes
from .pipeline import InspectionResult


def inspection_files(result: InspectionResult) -> dict[str, bytes]:
    import numpy as np
    score_file = io.BytesIO()
    np.save(score_file, result.score, allow_pickle=False)
    return {
        "report.json": json.dumps(result.report(), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        "mask.png": png_bytes(result.mask),
        "overlay.png": png_bytes(cv2.cvtColor(result.overlay, cv2.COLOR_RGB2BGR)),
        "score.png": png_bytes((result.score * 255).round().astype("uint8")),
        "score.npy": score_file.getvalue(),
        "regions.csv": pd.DataFrame(result.defects).to_csv(index=False).encode("utf-8-sig"),
    }


def inspection_zip(result: InspectionResult) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in inspection_files(result).items():
            archive.writestr(name, data)
    return output.getvalue()


def save_inspection(result: InspectionResult, output: str | Path) -> None:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in inspection_files(result).items():
        (directory / name).write_bytes(data)
