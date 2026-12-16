"""Model loader singleton for DR Vision."""
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from backend.app.config import (
    DEVICE,
    MODEL_CHECKPOINT_PATH,
    MODEL_CONFIG_PATH,
    MODELS_DIR,
    NOTEBOOKS_DIR,
)

# Ensure models and notebooks are in sys.path
for path_dir in (MODELS_DIR, NOTEBOOKS_DIR):
    str_path = str(path_dir.resolve())
    if str_path not in sys.path:
        sys.path.insert(0, str_path)

from hybrid_model import HybridDRClassifier, build_model_from_cfg

logger = logging.getLogger("dr_vision.model_loader")


class ModelManager:
    """Singleton holding the trained hybrid ConvNeXt V2 + Swin Transformer model."""
    _instance: Optional["ModelManager"] = None

    def __init__(self):
        self.model: Optional[HybridDRClassifier] = None
        self.config: Optional[Dict[str, Any]] = None
        self.device: torch.device = DEVICE
        self.is_loaded: bool = False
        self.loading_error: Optional[str] = None
        self.checkpoint_metadata: Dict[str, Any] = {}

    @classmethod
    def get_instance(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = ModelManager()
        return cls._instance

    def load_model(self) -> None:
        """
        Loads the trained model checkpoint strictly.
        Rebuilds HybridDRClassifier using the exact configuration stored in checkpoint/config.json,
        loads trained state_dict, and puts model into eval mode.
        """
        logger.info(f"Initiating DR Vision model load on device: {self.device}")

        # Check checkpoint existence
        if not MODEL_CHECKPOINT_PATH.exists():
            err = f"Model checkpoint not found at: {MODEL_CHECKPOINT_PATH.resolve()}"
            logger.error(err)
            self.loading_error = err
            self.is_loaded = False
            return

        # Check config existence
        if not MODEL_CONFIG_PATH.exists():
            err = f"Model config not found at: {MODEL_CONFIG_PATH.resolve()}"
            logger.error(err)
            self.loading_error = err
            self.is_loaded = False
            return

        try:
            logger.info(f"Loading checkpoint weights from {MODEL_CHECKPOINT_PATH.name}...")
            checkpoint = torch.load(
                str(MODEL_CHECKPOINT_PATH),
                map_location="cpu",
                weights_only=False
            )

            # Retrieve configuration
            if isinstance(checkpoint, dict) and "configuration" in checkpoint:
                self.config = checkpoint["configuration"]
            else:
                with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as f:
                    self.config = json.load(f)

            # Store metadata
            if isinstance(checkpoint, dict):
                for meta_key in ("epoch", "best_accuracy", "best_qwk", "best_macro_f1", "class_mapping"):
                    if meta_key in checkpoint:
                        self.checkpoint_metadata[meta_key] = checkpoint[meta_key]

            # Rebuild hybrid architecture matching training configuration
            # pretrained=False ensures we do not attempt online downloads; all weights come from checkpoint
            logger.info("Reconstructing HybridDRClassifier architecture from configuration...")
            model = build_model_from_cfg(self.config, pretrained=False)

            # Extract state dict
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif isinstance(checkpoint, dict):
                state_dict = checkpoint
            elif isinstance(checkpoint, nn.Module):
                state_dict = checkpoint.state_dict()
            else:
                raise ValueError(f"Unrecognized checkpoint format: {type(checkpoint)}")

            # Load weights strictly
            logger.info("Applying checkpoint weights (strict=True)...")
            load_result = model.load_state_dict(state_dict, strict=True)
            logger.info(f"Weights loaded successfully: {load_result}")

            # Move to target device and set to eval
            model.to(self.device)
            model.eval()

            self.model = model
            self.is_loaded = True
            self.loading_error = None

            total_params = sum(p.numel() for p in model.parameters())
            logger.info(
                f"Model loaded and ready! Mode: {self.config.get('model_mode')}, "
                f"CNN: {self.config.get('cnn_size')}, Swin: {self.config.get('swin_size')}, "
                f"Total Parameters: {total_params:,}, Device: {self.device}"
            )

        except Exception as e:
            err = f"Failed to load model checkpoint: {str(e)}"
            logger.exception(err)
            self.loading_error = err
            self.model = None
            self.is_loaded = False

    def get_model(self) -> HybridDRClassifier:
        """Returns the loaded model, or raises RuntimeError if not loaded."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError(
                f"DR Vision model is not ready for inference. Loading error: {self.loading_error}"
            )
        return self.model

    def get_config(self) -> Dict[str, Any]:
        """Returns the model configuration dictionary."""
        if self.config is None:
            if MODEL_CONFIG_PATH.exists():
                with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as f:
                    self.config = json.load(f)
            else:
                raise RuntimeError("Model configuration not found.")
        return self.config


# Singleton accessor
model_manager = ModelManager.get_instance()
