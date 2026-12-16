# DR Vision — Diabetic Retinopathy 5-Class Grading Web Application

An academic and clinical research web application for five-class diabetic retinopathy (DR) grading built with Python, FastAPI, Vanilla HTML5/CSS3/JavaScript, and a hybrid deep learning model combining **ConvNeXt V2** and **Swin Transformer** with learned gated feature fusion.

---

## 1. System Overview

- **Frontend:** Pure HTML5, CSS3, and Vanilla JavaScript (No React, Vue, or frontend frameworks). Designed with a restrained, clean medical research aesthetic.
- **Backend:** Python with FastAPI and Uvicorn.
- **Deep Learning Model:** PyTorch + `timm` with exact model reconstruction (`HybridDRClassifier`) and strict checkpoint weight loading.
- **Explainability:** Genuine Grad-CAM visual evidence computed on both ConvNeXt V2 (Stage 4) and Swin Transformer (Stage 4) backbones, blended via learned gated combination.
- **Preprocessing:** Authentic 5-stage transformation pipeline matching model training (FOV Crop, Square Padding, Resizing to 384×384, Ben Graham illumination normalization, Inscribed circular mask).
- **Reporting:** Downloadable clinical research PDF report generated via ReportLab containing all quantitative metrics, preprocessing proofs, and Grad-CAM overlays.

---

## 2. Model Architecture & Checkpoint Details

| Component | Specification |
|---|---|
| **CNN Backbone** | ConvNeXt V2 Tiny (`convnextv2_tiny.fcmae_ft_in22k_in1k`) |
| **Transformer Backbone** | Swin Transformer Tiny (`swin_tiny_patch4_window7_224` adapted to 384px with window 12) |
| **Feature Fusion** | Learned Gated Combination with Sigmoid weighting |
| **Projection Dimension** | 512 dimensions |
| **Input Dimensions** | 384 × 384 × 3 |
| **Normalization** | ImageNet Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]` |
| **Output Classes** | 5 classes (Grade 0 to Grade 4) |
| **Checkpoint Path** | `checkpoints/best_hybrid_model.pth` (~683 MB) |
| **Configuration Path** | `checkpoints/best_config.json` |

### Five-Class Grading Scheme

| Grade | Disease Stage | Clinical Findings |
|:---:|:---|:---|
| **Grade 0** | No Diabetic Retinopathy | Normal retina, no microvascular lesions |
| **Grade 1** | Mild NPDR | Microaneurysms only |
| **Grade 2** | Moderate NPDR | Microaneurysms, hard exudates, cotton wool spots |
| **Grade 3** | Severe NPDR | 4-2-1 rule: hemorrhages in 4 quadrants, venous beading in 2+, IRMA |
| **Grade 4** | Proliferative DR | Neovascularization (NVD/NVE) or vitreous hemorrhage |

---

## 3. Project Directory Structure

```
DR_Vision_App_Files1/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI application & routing
│   │   ├── config.py                # Configuration and constant paths
│   │   ├── model_loader.py          # Singleton model reconstructor & loader
│   │   ├── inference.py             # Inference orchestration & probability computation
│   │   ├── preprocessing.py         # Exact inference preprocessing & intermediate stage saves
│   │   ├── gradcam_service.py       # True ConvNeXt + Swin Grad-CAM engine
│   │   ├── report_service.py        # PDF report generator (ReportLab)
│   │   ├── image_validation.py      # Image security, sanitization & dimension validation
│   │   ├── schemas.py               # Pydantic models for API typing
│   │   └── storage.py               # Analysis sessions and artifact persistence
│   └── requirements.txt
│
├── frontend/
│   ├── index.html                   # Page 1: Fundus upload, drag-and-drop & sample tests
│   ├── results.html                 # Page 2: Diagnosis, 5-class bars, preprocessing & Grad-CAM
│   ├── css/
│   │   └── style.css                # Restrained, professional medical styling
│   └── js/
│       ├── upload.js                # Upload logic, validation & sample trigger
│       └── results.js               # Results renderer, zoom modal & report downloader
│
├── checkpoints/
│   ├── best_hybrid_model.pth        # Trained weights
│   └── best_config.json             # Trained hyperparameter configuration
│
├── models/
│   └── hybrid_model.py              # Hybrid ConvNeXt V2 + Swin architecture
│
├── notebooks/
│   ├── preprocessing.py             # Original preprocessing reference
│   ├── dataset.py                   # Dataset reference & normalization constants
│   └── evaluation.py                # Evaluation reference
│
├── test_samples/                    # Authentic retinal fundus images (Grades 0 to 4)
│   ├── grade_0_no_dr.png
│   ├── grade_1_mild.png
│   ├── grade_2_moderate.png
│   ├── grade_3_severe.png
│   └── grade_4_proliferative.png
│
├── storage/                         # Local analysis runs & generated reports
│   └── analyses/
│
├── tests/
│   ├── test_inference.py            # Comprehensive test suite
│   └── run_tests.py                 # Standalone test runner
│
├── run.bat                          # One-click Windows launch script
├── run.sh                           # Cross-platform startup script
├── requirements.txt                 # Python dependencies
└── README.md                        # Documentation
```

---

## 4. Quick Startup (Windows)

### Option A: Double-Click Batch File

Double-click `run.bat` in the project root. The script will:
1. Verify Python availability.
2. Confirm the checkpoint file `checkpoints/best_hybrid_model.pth`.
3. Start the FastAPI Uvicorn server on `http://127.0.0.1:8000`.
4. Automatically open your web browser.

### Option B: Command Line

1. Open PowerShell or Command Prompt in the project folder.
2. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
4. Open your browser and navigate to:
   ```
   http://127.0.0.1:8000
   ```

---

## 5. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check, device information & model status |
| `GET` | `/api/model-info` | Architecture metadata & 5 DR class definitions |
| `POST` | `/api/analyze` | Multipart fundus image upload & full inference pipeline |
| `GET` | `/api/analysis/{id}` | Retrieve stored analysis session JSON |
| `GET` | `/api/analysis/{id}/images/{cat}/{file}` | Securely serve preprocessing / Grad-CAM images |
| `GET` | `/api/analysis/{id}/report` | Download high-resolution archival PDF report |
| `GET` | `/api/samples` | List authentic validation sample fundus images |
| `GET` | `/api/samples/{file}` | Retrieve sample fundus image file |

---

## 6. Running the Automated Tests

To execute the test suite validating model loading, 5-class forward passes, Grad-CAM generation, and report generation:

```bash
python tests/run_tests.py
```

All 6 test suites verify:
1. Checkpoint and configuration integrity.
2. Exact hybrid model architecture reconstruction and strict state dict loading.
3. Health check and model readiness endpoints.
4. Model info and 5-class metadata.
5. End-to-end inference and Grad-CAM generation across all 5 clinical stages.
6. Input security, image validation, and error handling.

---

## 7. Clinical & Legal Disclaimer

DR Vision is an investigational software platform intended exclusively for educational, academic, and clinical research evaluation. The algorithmic predictions and Grad-CAM saliency maps are computational estimates and **do not constitute a medical diagnosis**. Clinical diagnosis, patient management, and therapeutic interventions must always be established by a licensed ophthalmologist or retinal physician.
