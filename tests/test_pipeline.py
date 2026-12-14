import json
from pathlib import Path
import numpy as np
import pytest

import app


def test_class_names_valid():
    class_path = Path("saved_models/class_names.json")
    assert class_path.exists(), "File saved_models/class_names.json tidak ditemukan"

    with open(class_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    assert isinstance(classes, list)
    assert len(classes) == 29
    assert "A" in classes and "nothing" in classes and "space" in classes


def test_bbox_and_roi_helpers():
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

    crop, (x1, y1, x2, y2) = app.crop_center_roi(dummy_img, roi_ratio=0.65)
    assert crop.shape[0] == crop.shape[1]
    assert 0 <= x1 < x2 <= 640
    assert 0 <= y1 < y2 <= 480

    bx1, by1, bx2, by2 = app.make_square_bbox(100, 120, 220, 260, 640, 480, pad_ratio=0.12)
    assert 0 <= bx1 < bx2 <= 640
    assert 0 <= by1 < by2 <= 480


def test_preprocess_for_model_shape_and_range():
    dummy_rgb = np.random.randint(0, 256, size=(240, 240, 3), dtype=np.uint8)
    tensor, gray_200, brightness, contrast = app.preprocess_for_model(
        dummy_rgb, is_bgr=False, use_clahe=True, target_size=(200, 200)
    )

    assert tensor.shape == (1, 200, 200, 1)
    assert tensor.dtype == np.float32
    assert gray_200.shape == (200, 200)
    assert 0.0 <= brightness <= 255.0
    assert contrast >= 0.0


def test_end_to_end_single_prediction():
    model_path = Path("saved_models/asl_best_model.keras")
    if not model_path.exists():
        pytest.skip("Model file belum tersedia di environment lokal")

    model = app.load_asl_model(str(model_path))
    class_names = app.load_class_names("saved_models/class_names.json")
    dummy_rgb = np.random.randint(0, 256, size=(200, 200, 3), dtype=np.uint8)

    result = app.predict_single(
        model=model,
        class_names=class_names,
        img=dummy_rgb,
        is_bgr=False,
        use_clahe=True,
    )

    assert result["label"] in class_names
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_3"]) == 3
    assert result["latency_ms"] >= 0.0