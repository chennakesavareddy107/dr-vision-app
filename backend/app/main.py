"""FastAPI application for DR Vision Diabetic Retinopathy Grading."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES_DISPLAY,
    CLASS_NAMES_SHORT,
    DEVICE,
    FRONTEND_DIR,
    TEST_SAMPLES_DIR,
)
from backend.app.image_validation import validate_image_upload
from backend.app.inference import inference_engine
from backend.app.model_loader import model_manager
from backend.app.schemas import (
    AnalysisResultResponse,
    HealthResponse,
    ModelInfoResponse,
    SampleImageItem,
)
from backend.app.storage import storage_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("dr_vision.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes trained model and services on startup."""
    logger.info("Starting DR Vision application...")
    inference_engine.initialize()
    yield
    logger.info("Shutting down DR Vision application.")


app = FastAPI(
    title="DR Vision",
    description="Diabetic Retinopathy 5-Class Grading using Hybrid ConvNeXt V2 + Swin Transformer Deep Learning",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local cross-origin development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint indicating model readiness and hardware accelerator."""
    return HealthResponse(
        status="healthy" if model_manager.is_loaded else "degraded",
        model_loaded=model_manager.is_loaded,
        device=str(model_manager.device),
        inference_available=model_manager.is_loaded,
        model_name="ConvNeXt V2 + Swin Transformer Hybrid",
        checkpoint_exists=Path("checkpoints/best_hybrid_model.pth").exists(),
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
async def model_info():
    """Provides essential model information and 5-class clinical grading labels."""
    cfg = model_manager.get_config() if model_manager.is_loaded else {}
    labels = []
    for g in range(5):
        labels.append({
            "grade": g,
            "short_name": CLASS_NAMES_SHORT[g],
            "display_name": CLASS_NAMES_DISPLAY[g],
            "description": CLASS_DESCRIPTIONS[g],
            "probability": 0.0,
            "percentage": 0.0,
        })

    return ModelInfoResponse(
        ready=model_manager.is_loaded,
        architecture="ConvNeXt V2 Tiny + Swin Transformer Tiny (Learned Gated Fusion)",
        num_classes=5,
        class_labels=labels,
        image_size=cfg.get("image_size", 384),
        fusion_mode=cfg.get("fusion", "gated"),
        device=str(model_manager.device),
    )


@app.post("/api/analyze", response_model=AnalysisResultResponse)
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyzes an uploaded retinal fundus image:
    1. Validates format, decodability, and resolution
    2. Runs exact preprocessing matching model training
    3. Executes real forward pass on the trained hybrid model
    4. Computes genuine 5-class probabilities
    5. Computes genuine Grad-CAM visual evidence
    6. Generates downloadable PDF clinical research report
    """
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Inference model is unavailable: {model_manager.loading_error}"
        )

    try:
        content = await file.read()
        rgb_img, safe_filename, width, height = validate_image_upload(file, content)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Image decoding failed unexpectedly.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read image: {str(e)}"
        )

    try:
        result = inference_engine.analyze_image(
            rgb_image=rgb_img,
            original_filename=safe_filename,
            file_size_bytes=len(content)
        )
        return result
    except Exception as e:
        logger.exception(f"Inference pipeline execution error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference pipeline error: {str(e)}"
        )


@app.get("/api/analysis/{analysis_id}", response_model=AnalysisResultResponse)
async def get_analysis(analysis_id: str):
    """Retrieves stored analysis results for a specific analysis ID."""
    storage_manager.validate_id(analysis_id)
    return storage_manager.load_json(analysis_id)


@app.get("/api/analysis/{analysis_id}/images/{category}/{filename}")
async def get_analysis_image(analysis_id: str, category: str, filename: str):
    """Securely serves image artifacts associated with an analysis session."""
    img_path = storage_manager.resolve_image_path(analysis_id, category, filename)
    return FileResponse(
        img_path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"}
    )


@app.get("/api/analysis/{analysis_id}/report")
async def download_report(analysis_id: str):
    """Generates and serves the downloadable PDF clinical research report."""
    import traceback as _tb
    storage_manager.validate_id(analysis_id)
    analysis_dir = storage_manager.get_analysis_dir(analysis_id)
    pdf_path = analysis_dir / "report.pdf"

    if not pdf_path.exists():
        # Generate on-demand if missing
        analysis_data = storage_manager.load_json(analysis_id)
        from backend.app.report_service import report_service
        try:
            report_service.generate_pdf_report(analysis_data, pdf_path)
        except Exception as exc:
            _tb.print_exc()
            logger.error(f"PDF generation failed for {analysis_id}: {exc}")
            raise HTTPException(status_code=500, detail=f"PDF generation failed: {exc}")

    filename = f"DR_Vision_Report_{analysis_id[:8]}.pdf"
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.get("/api/samples", response_model=List[SampleImageItem])
async def list_sample_images():
    """Lists authentic sample retinal fundus images for each DR grade."""
    samples = [
        {"id": "sample_0", "filename": "grade_0_no_dr.png", "display_name": "Grade 0: Normal Retina", "ground_truth_grade": 0, "ground_truth_label": "No Diabetic Retinopathy"},
        {"id": "sample_1", "filename": "grade_1_mild.png", "display_name": "Grade 1: Mild NPDR", "ground_truth_grade": 1, "ground_truth_label": "Mild Non-Proliferative DR"},
        {"id": "sample_2", "filename": "grade_2_moderate.png", "display_name": "Grade 2: Moderate NPDR", "ground_truth_grade": 2, "ground_truth_label": "Moderate Non-Proliferative DR"},
        {"id": "sample_3", "filename": "grade_3_severe.png", "display_name": "Grade 3: Severe NPDR", "ground_truth_grade": 3, "ground_truth_label": "Severe Non-Proliferative DR"},
        {"id": "sample_4", "filename": "grade_4_proliferative.png", "display_name": "Grade 4: Proliferative DR", "ground_truth_grade": 4, "ground_truth_label": "Proliferative Diabetic Retinopathy"},
    ]
    out = []
    for s in samples:
        path = TEST_SAMPLES_DIR / s["filename"]
        if path.exists():
            out.append({**s, "url": f"/api/samples/{s['filename']}"})
    return out


@app.get("/api/samples/{filename}")
async def get_sample_image(filename: str):
    """Serves a test sample fundus image."""
    safe_name = os.path.basename(filename)
    path = (TEST_SAMPLES_DIR / safe_name).resolve()
    if not path.is_relative_to(TEST_SAMPLES_DIR.resolve()) or not path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(path, media_type="image/png")


# ============================================================================
# Static Files & Frontend Routing
# ============================================================================

# Serve index.html at root
@app.get("/")
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html")


@app.get("/results.html")
async def serve_results():
    results_path = FRONTEND_DIR / "results.html"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Frontend results.html not found.")
    return FileResponse(results_path, media_type="text/html")

# Mount static assets (css, js, assets)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    if (FRONTEND_DIR / "css").exists():
        app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
    if (FRONTEND_DIR / "js").exists():
        app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
