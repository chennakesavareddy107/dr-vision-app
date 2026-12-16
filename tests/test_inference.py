"""Automated test suite for DR Vision backend, model loading, inference, Grad-CAM, and reporting."""
import json
import os
import sys
from pathlib import Path

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.config import (
    CLASS_NAMES_DISPLAY,
    CLASS_NAMES_SHORT,
    MODEL_CHECKPOINT_PATH,
    MODEL_CONFIG_PATH,
)
from backend.app.main import app
from backend.app.model_loader import model_manager
from backend.app.inference import inference_engine


def test_01_checkpoint_and_config_exist():
    """Verify that checkpoint and configuration exist in expected locations."""
    assert MODEL_CHECKPOINT_PATH.exists(), f"Missing checkpoint: {MODEL_CHECKPOINT_PATH}"
    assert MODEL_CONFIG_PATH.exists(), f"Missing config: {MODEL_CONFIG_PATH}"
    assert MODEL_CHECKPOINT_PATH.stat().st_size > 500_000_000, "Checkpoint file size is unexpectedly small."


def test_02_model_loading_and_architecture():
    """Verify that model loads strictly with pretrained=False and matches the hybrid architecture."""
    model_manager.load_model()
    assert model_manager.is_loaded, f"Model failed to load: {model_manager.loading_error}"
    assert model_manager.model is not None

    model = model_manager.get_model()
    assert model.cnn is not None, "ConvNeXt V2 branch is missing from model."
    assert model.swin is not None, "Swin Transformer branch is missing from model."
    assert model.fusion is not None, "Gated feature fusion is missing from model."
    assert model.classifier.out_features == 5, f"Expected 5 output classes, got {model.classifier.out_features}"


def test_03_api_health_endpoint():
    """Verify /api/health endpoint returns model status and device."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["inference_available"] is True


def test_04_api_model_info():
    """Verify /api/model-info returns 5 classes and correct metadata."""
    client = TestClient(app)
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True
    assert data["num_classes"] == 5
    assert len(data["class_labels"]) == 5
    for i, item in enumerate(data["class_labels"]):
        assert item["grade"] == i
        assert item["short_name"] == CLASS_NAMES_SHORT[i]
        assert item["display_name"] == CLASS_NAMES_DISPLAY[i]


def test_05_inference_on_sample_images():
    """Test full inference pipeline on genuine fundus samples."""
    inference_engine.initialize()
    test_samples_dir = PROJECT_ROOT / "test_samples"

    samples = [
        ("grade_0_no_dr.png", 0),
        ("grade_1_mild.png", 1),
        ("grade_2_moderate.png", 2),
        ("grade_3_severe.png", 3),
        ("grade_4_proliferative.png", 4)
    ]

    for filename, expected_grade in samples:
        sample_path = test_samples_dir / filename
        assert sample_path.exists(), f"Sample image {sample_path} not found"

        bgr = cv2.imread(str(sample_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        result = inference_engine.analyze_image(
            rgb_image=rgb,
            original_filename=filename,
            file_size_bytes=sample_path.stat().st_size
        )

        assert "analysis_id" in result
        assert result["predicted_grade"] in range(5)

        # Check probabilities
        probs = result["probabilities"]
        assert len(probs) == 5
        prob_sum = sum(p["probability"] for p in probs)
        assert abs(prob_sum - 1.0) < 0.01, f"Probabilities do not sum to 1.0: {prob_sum}"

        # Verify predicted grade has highest probability
        pred_idx = result["predicted_grade"]
        for p in probs:
            assert probs[pred_idx]["probability"] >= p["probability"]

        # Verify Preprocessing stages were produced
        stages = result["preprocessing_stages"]
        assert len(stages) >= 4

        # Verify Grad-CAM outputs
        gc = result["gradcam"]
        assert "combined_overlay" in gc
        assert "convnext_overlay" in gc
        assert "swin_overlay" in gc
        assert "comparison" in gc

        # Verify PDF report was generated
        analysis_id = result["analysis_id"]
        pdf_path = PROJECT_ROOT / "storage" / "analyses" / analysis_id / "report.pdf"
        assert pdf_path.exists(), f"PDF report not found at {pdf_path}"
        assert pdf_path.stat().st_size > 10_000, "PDF report size is unexpectedly small"

        print(f"Sample {filename} -> Predicted Grade {result['predicted_grade']} ({result['predicted_short_name']}) with {result['confidence_percentage']:.2f}% confidence [PASSED]")


def test_06_invalid_image_handling():
    """Verify that corrupt or invalid files return HTTP 400."""
    client = TestClient(app)

    # Empty file
    resp = client.post("/api/analyze", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400

    # Corrupt text as image
    resp = client.post("/api/analyze", files={"file": ("corrupt.png", b"NOT AN IMAGE", "image/png")})
    assert resp.status_code == 400

    # Unsupported format
    resp = client.post("/api/analyze", files={"file": ("script.py", b"print('hello')", "text/x-python")})
    assert resp.status_code == 400


if __name__ == "__main__":
    pytest.main(["-v", __file__])
