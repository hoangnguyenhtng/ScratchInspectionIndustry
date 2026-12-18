import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scratchlab.dataset import create_demo, load_manifest
from scratchlab.deep import PatchDataset, TinyUNet, UNetDetector, train_unet


def test_tiled_inference_preserves_resolution_and_blends_seams():
    torch.set_num_threads(2)
    model = TinyUNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    detector = UNetDetector(model, {})
    image = np.full((273, 501), 120, np.uint8)
    output = detector.score(image)
    assert output.shape == image.shape
    np.testing.assert_allclose(output, .5, atol=1e-6)
    assert detector.score(np.zeros((16, 19), np.uint8)).shape == (16, 19)


def test_supervised_training_checkpoint_and_inference(tmp_path):
    root = create_demo(tmp_path / "data")
    samples = load_manifest(root)
    selected = []
    for split in ("train", "val"):
        for label in (0, 1):
            selected.extend([s for s in samples if s.split == split and s.label == label][:2])
    checkpoint = tmp_path / "model.pt"
    metadata = train_unet(selected, checkpoint, epochs=1)
    assert metadata["best_epoch"] == 1
    assert np.isfinite(metadata["history"][0]["val_loss"])
    detector = UNetDetector.from_bytes(checkpoint.read_bytes())
    assert detector.metadata["input_transform"] == "local_contrast_v1"
    output = detector.score(np.full((128, 192), 120, np.uint8))
    assert output.shape == (128, 192)
    assert np.isfinite(output).all() and output.min() >= 0 and output.max() <= 1


def test_targeted_training_crop_observes_each_annotated_defect(tmp_path):
    samples = [s for s in load_manifest(create_demo(tmp_path / "data")) if s.split == "train"]
    dataset = PatchDataset(samples, True)
    for index, sample in enumerate(samples):
        if sample.label:
            _, mask = dataset[index + len(samples)]
            assert mask.any(), sample.image.name


def test_invalid_checkpoint_is_reported_as_a_user_error():
    with pytest.raises(ValueError, match="checkpoint"):
        UNetDetector.from_bytes(b"not a model")
