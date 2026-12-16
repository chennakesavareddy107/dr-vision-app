"""Exact inference-time preprocessing pipeline matching model training."""
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms as T

from backend.app.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NOTEBOOKS_DIR,
)

# Import exact PreprocConfig and functions from notebooks/preprocessing.py
import sys
if str(NOTEBOOKS_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR.resolve()))

from preprocessing import PreprocConfig, crop_fundus, graham, _circle_mask


class PreprocessingPipeline:
    """Manages exact preprocessing transformations and intermediate stage captures."""

    def __init__(self, cfg_dict: Dict):
        preproc_opts = cfg_dict.get("preproc", {})
        self.image_size = cfg_dict.get("image_size", 384)
        self.pre_cfg = PreprocConfig(
            image_size=self.image_size,
            crop_border=preproc_opts.get("crop_border", True),
            circular_mask=preproc_opts.get("circular_mask", True),
            illumination_norm=preproc_opts.get("illumination_norm", True),
            clahe=preproc_opts.get("clahe", False),
            clahe_clip=preproc_opts.get("clahe_clip", 2.0),
            clahe_grid=preproc_opts.get("clahe_grid", 8),
            border_tol=preproc_opts.get("border_tol", 10),
            graham_sigma_frac=preproc_opts.get("graham_sigma_frac", 0.03),
        )

        self.tensor_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    def process_with_stages(
        self,
        rgb_image: np.ndarray,
        save_dir: Path
    ) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Path]]:
        """
        Executes the exact preprocessing pipeline on the uploaded fundus image.
        Saves each intermediate stage to save_dir.

        Returns:
            tensor: Normalized PyTorch tensor (1, 3, image_size, image_size)
            final_rgb: Preprocessed uint8 RGB image (image_size, image_size, 3)
            stage_paths: Dict mapping stage_key to Path
        """
        save_dir.mkdir(parents=True, exist_ok=True)
        stage_paths = {}

        # Stage 1: Original image
        original_rgb = rgb_image.copy()
        p1 = save_dir / "01_original.png"
        cv2.imwrite(str(p1), cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR))
        stage_paths["original"] = p1

        # Stage 2: Field of view crop / border removal + square padding
        if self.pre_cfg.crop_border:
            cropped = crop_fundus(original_rgb, self.pre_cfg.border_tol)
        else:
            s = max(original_rgb.shape[:2])
            c = np.zeros((s, s, 3), original_rgb.dtype)
            y0, x0 = (s - original_rgb.shape[0]) // 2, (s - original_rgb.shape[1]) // 2
            c[y0:y0 + original_rgb.shape[0], x0:x0 + original_rgb.shape[1]] = original_rgb
            cropped = c

        p2 = save_dir / "02_fov_crop.png"
        cv2.imwrite(str(p2), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
        stage_paths["fov_crop"] = p2

        # Stage 3: Resizing to model dimensions (384x384)
        interp = cv2.INTER_AREA if cropped.shape[0] > self.pre_cfg.image_size else cv2.INTER_CUBIC
        resized = cv2.resize(cropped, (self.pre_cfg.image_size, self.pre_cfg.image_size), interpolation=interp)
        p3 = save_dir / "03_resized.png"
        cv2.imwrite(str(p3), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
        stage_paths["resized"] = p3

        # Stage 4: Ben Graham illumination normalization (local-mean subtraction)
        current = resized
        bg_val = 0
        if self.pre_cfg.illumination_norm:
            sigma = max(1.0, self.pre_cfg.graham_sigma_frac * self.pre_cfg.image_size)
            current = graham(current, sigma)
            bg_val = 128
            p4 = save_dir / "04_ben_graham.png"
            cv2.imwrite(str(p4), cv2.cvtColor(current, cv2.COLOR_RGB2BGR))
            stage_paths["ben_graham"] = p4

        # Stage 5: Inscribed circular retina mask
        if self.pre_cfg.circular_mask:
            m = _circle_mask(self.pre_cfg.image_size)
            current = current.copy()
            current[~m] = bg_val
            p5 = save_dir / "05_circular_mask.png"
            cv2.imwrite(str(p5), cv2.cvtColor(current, cv2.COLOR_RGB2BGR))
            stage_paths["circular_mask"] = p5

        final_rgb = current.copy()
        p_final = save_dir / "06_final_input.png"
        cv2.imwrite(str(p_final), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
        stage_paths["final"] = p_final

        # Convert to model input tensor
        tensor = self.tensor_transform(final_rgb).unsqueeze(0)
        return tensor, final_rgb, stage_paths
