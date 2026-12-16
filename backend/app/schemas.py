"""Pydantic schemas for DR Vision API requests and responses."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    inference_available: bool
    model_name: str
    checkpoint_exists: bool


class ClassProbabilityItem(BaseModel):
    grade: int
    short_name: str
    display_name: str
    description: str
    probability: float
    percentage: float


class ModelInfoResponse(BaseModel):
    ready: bool
    architecture: str
    num_classes: int
    class_labels: List[ClassProbabilityItem]
    image_size: int
    fusion_mode: str
    device: str


class PreprocessingStageItem(BaseModel):
    stage_id: str
    name: str
    description: str
    image_url: str


class GradCAMImages(BaseModel):
    convnext_heatmap: str
    convnext_overlay: str
    swin_heatmap: str
    swin_overlay: str
    combined_heatmap: str
    combined_overlay: str
    comparison: str
    gate_weight_convnext: Optional[float] = None


class AnalysisResultResponse(BaseModel):
    analysis_id: str
    timestamp: str
    filename: str
    original_image_url: str
    image_width: int
    image_height: int
    file_size_bytes: int
    predicted_grade: int
    predicted_short_name: str
    predicted_display_name: str
    predicted_description: str
    confidence: float
    confidence_percentage: float
    probabilities: List[ClassProbabilityItem]
    preprocessing_stages: List[PreprocessingStageItem]
    gradcam: GradCAMImages
    report_url: str


class SampleImageItem(BaseModel):
    id: str
    filename: str
    display_name: str
    ground_truth_grade: int
    ground_truth_label: str
    url: str
