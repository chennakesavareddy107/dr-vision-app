"""Inference engine coordinating preprocessing, hybrid model forward pass, and Grad-CAM."""
from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import torch

from backend.app.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES_DISPLAY,
    CLASS_NAMES_SHORT,
    DEVICE,
)
from backend.app.gradcam_service import GradCAMService
from backend.app.model_loader import model_manager
from backend.app.preprocessing import PreprocessingPipeline
from backend.app.report_service import report_service
from backend.app.storage import storage_manager

logger = logging.getLogger("dr_vision.inference")


class InferenceEngine:
    def __init__(self):
        self.device = DEVICE
        self.model_mgr = model_manager
        self._pipeline: PreprocessingPipeline = None
        self._gradcam_service: GradCAMService = None

    def initialize(self):
        """Initializes model and sub-services."""
        self.model_mgr.load_model()
        if self.model_mgr.is_loaded:
            cfg = self.model_mgr.get_config()
            self._pipeline = PreprocessingPipeline(cfg)
            self._gradcam_service = GradCAMService(self.model_mgr.get_model(), self.device)
            logger.info("InferenceEngine initialized successfully.")
        else:
            logger.warning(f"InferenceEngine initialized in degraded state: {self.model_mgr.loading_error}")

    def analyze_image(
        self,
        rgb_image: np.ndarray,
        original_filename: str,
        file_size_bytes: int
    ) -> Dict[str, Any]:
        """
        Executes complete analysis pipeline for an uploaded retinal fundus image:
        1. Allocates a unique analysis directory
        2. Saves original uploaded image
        3. Generates and saves intermediate preprocessing stages
        4. Prepares normalized tensor
        5. Performs model forward pass with real trained weights
        6. Computes softmax probabilities over all 5 DR classes
        7. Generates genuine Grad-CAM heatmaps and overlays
        8. Generates PDF report
        9. Persists and returns complete structured analysis result
        """
        if not self.model_mgr.is_loaded:
            raise RuntimeError(
                f"Model is not loaded. Cannot perform inference. Error: {self.model_mgr.loading_error}"
            )

        model = self.model_mgr.get_model()
        h, w = rgb_image.shape[:2]

        # 1. Allocate unique analysis directory
        analysis_dir, analysis_id = storage_manager.create_analysis_dir()
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 2. Save original uploaded image
        orig_path = analysis_dir / "original.png"
        cv2.imwrite(str(orig_path), cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))

        # 3 & 4. Preprocessing stages & tensor preparation
        preproc_dir = analysis_dir / "preprocessing"
        input_tensor, preprocessed_rgb, stage_paths = self._pipeline.process_with_stages(
            rgb_image=rgb_image,
            save_dir=preproc_dir
        )

        # 5 & 6. Real Model Forward Pass
        model.eval()
        x = input_tensor.to(self.device)
        with torch.no_grad():
            logits, ordinal_logits = model(x)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        predicted_grade = int(probabilities.argmax())
        confidence = float(probabilities[predicted_grade])
        confidence_pct = confidence * 100.0

        # Construct 5-class probability list
        prob_items = []
        for grade_idx in range(5):
            prob_val = float(probabilities[grade_idx])
            prob_items.append({
                "grade": grade_idx,
                "short_name": CLASS_NAMES_SHORT[grade_idx],
                "display_name": CLASS_NAMES_DISPLAY[grade_idx],
                "description": CLASS_DESCRIPTIONS[grade_idx],
                "probability": prob_val,
                "percentage": round(prob_val * 100.0, 2),
            })

        # 7. Genuine Grad-CAM Generation
        gradcam_dir = analysis_dir / "gradcam"
        gradcam_paths = self._gradcam_service.generate_gradcam(
            input_tensor=input_tensor,
            preprocessed_rgb=preprocessed_rgb,
            target_class=predicted_grade,
            save_dir=gradcam_dir,
            original_rgb=rgb_image
        )

        gate_convnext = None
        if gradcam_paths and "gate" in gradcam_paths:
            gate_convnext = round(float(gradcam_paths["gate"]), 3)

        # Build relative URLs for frontend display
        base_url = f"/api/analysis/{analysis_id}/images"

        preproc_stage_descriptions = [
            ("01_original.png", "1. Original Fundus", "Uploaded retinal fundus image preserving full color spectrum."),
            ("02_fov_crop.png", "2. FOV Crop & Square Pad", "Automatic retina boundary detection removing irrelevant black borders."),
            ("03_resized.png", "3. Geometric Resizing", "Bilinear/area resampling to exact model input size (384x384)."),
            ("04_ben_graham.png", "4. Ben Graham Illumination", "Gaussian local-mean subtraction normalizing lighting and enhancing vessel contrast."),
            ("05_circular_mask.png", "5. Inscribed Circular Mask", "Retinal field boundary isolation suppressing perimeter noise."),
            ("06_final_input.png", "6. Final Model Input", "Enhanced retinal photograph provided directly to the hybrid backbones.")
        ]

        preprocessing_stages_list = []
        for filename, title, desc in preproc_stage_descriptions:
            if (preproc_dir / filename).exists():
                preprocessing_stages_list.append({
                    "stage_id": filename.split(".")[0],
                    "name": title,
                    "description": desc,
                    "image_url": f"{base_url}/preprocessing/{filename}"
                })

        gradcam_obj = {
            "convnext_heatmap": f"{base_url}/gradcam/convnext_heatmap.png",
            "convnext_overlay": f"{base_url}/gradcam/convnext_overlay.png",
            "swin_heatmap": f"{base_url}/gradcam/swin_heatmap.png",
            "swin_overlay": f"{base_url}/gradcam/swin_overlay.png",
            "combined_heatmap": f"{base_url}/gradcam/combined_heatmap.png",
            "combined_overlay": f"{base_url}/gradcam/combined_overlay.png",
            "comparison": f"{base_url}/gradcam/comparison.png",
            "gate_weight_convnext": gate_convnext
        }

        # Structured result response
        analysis_result = {
            "analysis_id": analysis_id,
            "timestamp": timestamp_str,
            "filename": original_filename,
            "original_image_url": f"{base_url}/root/original.png",
            "image_width": w,
            "image_height": h,
            "file_size_bytes": file_size_bytes,
            "predicted_grade": predicted_grade,
            "predicted_short_name": CLASS_NAMES_SHORT[predicted_grade],
            "predicted_display_name": CLASS_NAMES_DISPLAY[predicted_grade],
            "predicted_description": CLASS_DESCRIPTIONS[predicted_grade],
            "confidence": confidence,
            "confidence_percentage": round(confidence_pct, 2),
            "probabilities": prob_items,
            "preprocessing_stages": preprocessing_stages_list,
            "gradcam": gradcam_obj,
            "report_url": f"/api/analysis/{analysis_id}/report"
        }

        # 8. Persist result.json
        storage_manager.save_json(analysis_id, analysis_result)

        # 9. Generate PDF report
        pdf_path = analysis_dir / "report.pdf"
        try:
            report_service.generate_pdf_report(analysis_result, pdf_path)
            logger.info(f"Report generated successfully: {pdf_path}")
        except Exception as e:
            logger.exception(f"PDF report generation failed: {e}")

        return analysis_result


# Singleton instance
inference_engine = InferenceEngine()
