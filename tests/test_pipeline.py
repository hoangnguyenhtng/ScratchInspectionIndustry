import io
import json
import zipfile

import cv2
import numpy as np
import pytest

from scratchlab.detectors import ClassicalDetector, NormalReferenceDetector
from scratchlab.imaging import acquisition_plan
from scratchlab.pipeline import InspectionConfig, inspect, inspect_from_score, skeleton_length, thin_mask
from scratchlab.reporting import inspection_zip


def test_detects_thin_bright_and_dark_scratches_without_background_rejection():
    background = np.full((128, 192), 140, np.uint8)
    detector = ClassicalDetector()
    assert inspect(background, detector, InspectionConfig()).decision == "OK"
    for color in [35, 235]:
        image = background.copy()
        cv2.line(image, (20, 35), (155, 80), color, 1)
        result = inspect(image, detector, InspectionConfig())
        assert result.decision == "NG"
        assert len(result.defects) == 1
        assert result.defects[0]["length_px"] > 130


def test_short_mark_is_detected_but_accepted_by_qa_rule():
    image = np.full((64, 64), 140, np.uint8)
    image[30, 20:28] = 230
    result = inspect(image, ClassicalDetector(), InspectionConfig(reject_length_px=15))
    assert len(result.defects) == 1
    assert result.decision == "OK"
    assert not result.defects[0]["reject"]


def test_roi_exclusion_and_clipped_scratch_route_to_review():
    image = np.full((80, 120), 130, np.uint8)
    image[40, 10:100] = 250
    detector = ClassicalDetector()
    assert inspect(image, detector, InspectionConfig(roi=(0, 0, 120, 30))).decision == "OK"
    result = inspect(image, detector, InspectionConfig(roi=(20, 20, 60, 40)))
    assert result.decision == "REVIEW"
    assert result.defects[0]["clipped"]


def test_known_pixel_geometry_and_physical_scaling():
    image = np.full((32, 64), 120, np.uint8)
    score = np.zeros(image.shape, np.float32)
    score[15, 10:40] = 1
    result = inspect_from_score(image, score, InspectionConfig(mm_per_pixel=.02))
    defect = result.defects[0]
    assert defect["length_px"] == pytest.approx(30)
    assert defect["length_mm"] == pytest.approx(.6)
    assert defect["mean_width_mm"] == pytest.approx(.02)
    diagonal = np.eye(12, dtype=bool)
    assert skeleton_length(thin_mask(diagonal)) == pytest.approx(11 * np.sqrt(2) + 1)


def test_focus_gate_and_invalid_score_never_silently_pass():
    image = np.full((32, 64), 120, np.uint8)
    assert inspect(image, ClassicalDetector(), InspectionConfig(min_focus_variance=1)).decision == "REVIEW"
    with pytest.raises(ValueError, match="ROI"):
        inspect(image, ClassicalDetector(), InspectionConfig(roi=(0, 0, 100, 100)))
    with pytest.raises(ValueError, match="điểm"):
        inspect_from_score(image, np.full(image.shape, np.nan), InspectionConfig())


def test_reference_roundtrip_and_unaligned_dimensions():
    rng = np.random.default_rng(7)
    normals = [np.clip(140 + rng.normal(0, 1, (64, 96)), 0, 255).astype(np.uint8) for _ in range(5)]
    model = NormalReferenceDetector.fit(normals)
    loaded = NormalReferenceDetector.from_bytes(model.to_bytes())
    np.testing.assert_allclose(model.score(normals[0]), loaded.score(normals[0]))
    scratched = normals[0].copy()
    scratched[30, 15:80] = 245
    assert model.score(scratched)[30, 30] > model.score(normals[0])[30, 30] + .5
    with pytest.raises(ValueError, match="kích thước"):
        model.score(np.zeros((64, 95), np.uint8))


def test_report_archive_is_self_contained_and_keeps_float_scores():
    image = np.full((32, 64), 120, np.uint8)
    result = inspect(image, ClassicalDetector(), InspectionConfig())
    with zipfile.ZipFile(io.BytesIO(inspection_zip(result))) as archive:
        report = json.loads(archive.read("report.json"))
        assert report["decision"] == "OK"
        assert report["provenance"]["detector"]["kernel_sizes"] == [5, 11, 21]
        np.testing.assert_equal(np.load(io.BytesIO(archive.read("score.npy")), allow_pickle=False), result.score)
        assert {"mask.png", "overlay.png", "regions.csv"}.issubset(archive.namelist())


def test_acquisition_budget_matches_units():
    plan = acquisition_plan(100, 5000, .1, 200, .5)
    assert plan["mm_per_pixel"] == .02
    assert plan["pixels_across_scratch"] == 5
    assert plan["max_exposure_us"] == pytest.approx(50)
