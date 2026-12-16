"""Application configuration settings for DR Vision."""
import os
from pathlib import Path
import torch

# Base directory paths
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Paths to trained model checkpoint and config
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
MODEL_CHECKPOINT_PATH = CHECKPOINTS_DIR / "best_hybrid_model.pth"
MODEL_CONFIG_PATH = CHECKPOINTS_DIR / "best_config.json"

# Models and notebooks directories (for imports)
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Storage directory for analysis artifacts
STORAGE_DIR = PROJECT_ROOT / "storage" / "analyses"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Frontend directory
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Sample images directory
TEST_SAMPLES_DIR = PROJECT_ROOT / "test_samples"

# Device configuration
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = get_device()

# Diabetic Retinopathy 5-Class Definitions
CLASS_NAMES_SHORT = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

CLASS_NAMES_DISPLAY = {
    0: "No Diabetic Retinopathy",
    1: "Mild Non-Proliferative Diabetic Retinopathy",
    2: "Moderate Non-Proliferative Diabetic Retinopathy",
    3: "Severe Non-Proliferative Diabetic Retinopathy",
    4: "Proliferative Diabetic Retinopathy"
}

CLASS_DESCRIPTIONS = {
    0: "No signs of diabetic retinopathy detected in the fundus examination.",
    1: "Microaneurysms only. Early retinal vascular changes requiring regular monitoring.",
    2: "More than microaneurysms but less than severe NPDR (cotton wool spots, hard exudates).",
    3: "Severe NPDR (4-2-1 rule: hemorrhages in all 4 quadrants, venous beading, or IRMA).",
    4: "Neovascularization and/or vitreous/preretinal hemorrhage. Urgent ophthalmologist care indicated."
}

# Image normalization parameters matching training
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Security and validation
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
MIN_IMAGE_DIMENSION = 64
MAX_IMAGE_DIMENSION = 8192
