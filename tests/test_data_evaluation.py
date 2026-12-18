import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scratchlab.dataset import Sample, audit_dataset, create_demo, load_manifest, read_mask, save_annotation
from scratchlab.detectors import ClassicalDetector
from scratchlab.evaluation import binary_metrics, evaluate, sweep_thresholds
from scratchlab.imaging import read_image, write_image
from scratchlab.pipeline import InspectionConfig


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = create_demo(tmp_path_factory.mktemp("demo"))
    return root, load_manifest(root)


def test_demo_has_independent_groups_and_consistent_masks(demo):
    _, samples = demo
    report = audit_dataset(samples)
    assert report["images"] == 66
    assert report["splits"]["test"] == {"OK": 10, "NG": 6}


def test_no_group_can_leak_across_splits(demo, tmp_path):
    root, _ = demo
    table = pd.read_csv(root / "manifest.csv")
    table.loc[table.split == "test", "group"] = table.iloc[0].group
    table.to_csv(tmp_path / "manifest.csv", index=False)
    # Paths must resolve before group validation; use a manifest in the existing root and restore it.
    original = (root / "manifest.csv").read_bytes()
    try:
        table.to_csv(root / "manifest.csv", index=False)
        with pytest.raises(ValueError, match="group"):
            load_manifest(root)
    finally:
        (root / "manifest.csv").write_bytes(original)


def test_exact_decoded_image_leak_is_rejected(demo):
    _, samples = demo
    first = samples[0]
    duplicate = Sample(first.image, first.label, "other_product", "test", first.mask)
    with pytest.raises(ValueError, match="trùng nội dung"):
        audit_dataset([first, duplicate])


def test_manifest_blocks_path_traversal(tmp_path):
    outside = tmp_path / "outside.png"
    write_image(outside, np.zeros((16, 16), np.uint8))
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "manifest.csv").write_text("image,label,group,split\n../outside.png,0,g,train\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ngoài"):
        load_manifest(root)


def test_review_is_not_counted_as_an_automatic_detection():
    metrics = binary_metrics([1, 1, 1, 0, 0, 0], ["NG", "OK", "REVIEW", "NG", "OK", "REVIEW"])
    assert metrics["auto_recall"] == pytest.approx(1 / 3)
    assert metrics["miss_rate"] == pytest.approx(1 / 3)
    assert metrics["false_reject_rate"] == pytest.approx(1 / 3)
    assert metrics["review_rate"] == pytest.approx(1 / 3)
    assert binary_metrics([0], ["OK"])["auto_recall"] is None


def test_known_demo_errors_and_pixel_masks_are_evaluated(demo):
    _, samples = demo
    metrics, table = evaluate(samples, ClassicalDetector(), InspectionConfig())
    assert metrics["TP"] == 6 and metrics["TN"] == 10
    assert metrics["FN"] == 0 and metrics["FP"] == 0
    assert metrics["pixel_iou"] > .95
    assert len(table) == 16
    assert metrics["p95_processing_with_decode_ms"] > 0


def test_threshold_selection_only_uses_validation(demo):
    _, samples = demo
    with pytest.raises(ValueError, match="val"):
        sweep_thresholds(samples, ClassicalDetector(), InspectionConfig(), [.1], split="test")
    result = sweep_thresholds(samples, ClassicalDetector(), InspectionConfig(), [.12, .99])
    assert result.iloc[0].auto_recall == 1
    assert result.iloc[1].miss_rate == 1


def test_accepted_visible_mark_can_have_positive_segmentation_mask(tmp_path):
    root = tmp_path
    image = np.full((16, 32), 120, np.uint8)
    write_image(root / "image.png", image)
    (root / "manifest.csv").write_text("image,label,group,split\nimage.png,0,g,train\n", encoding="utf-8")
    sample = load_manifest(root)[0]
    mask = np.zeros(image.shape, np.uint8)
    mask[5, 8:12] = 1
    backup = save_annotation(root, sample, mask, 0)
    assert backup.is_file()
    updated = load_manifest(root)[0]
    np.testing.assert_array_equal(read_mask(updated, image.shape), mask)
