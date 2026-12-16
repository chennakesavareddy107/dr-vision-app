"""Helper utilities and context builder for the Jinja2/Playwright PDF report."""
import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

logger = logging.getLogger("dr_vision.report_helpers")

# ----------------------------------------------------------------------------
# Clinical label constants (must match render_report.py reference renderer)
# ----------------------------------------------------------------------------
LABELS = [
    "No diabetic retinopathy",
    "Mild non-proliferative",
    "Moderate non-proliferative",
    "Severe non-proliferative",
    "Proliferative",
]

IMPRESSION = [
    "No diabetic retinopathy detected on this image.",
    "Features consistent with mild non-proliferative diabetic retinopathy.",
    "Features consistent with moderate non-proliferative diabetic retinopathy.",
    "Features consistent with severe non-proliferative diabetic retinopathy.",
    "Features consistent with proliferative diabetic retinopathy.",
]


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

def short(name: str, head: int = 10, tail: int = 10) -> str:
    """Shorten a long filename for display: keeps head+tail chars with ellipsis."""
    if len(name) <= head + tail + 1:
        return name
    return name[:head] + "\u2026" + name[-tail:]


def data_uri(path: Path, max_w: int = 1200, quality: int = 88) -> str:
    """
    Load an image, optionally downscale to max_w, encode as JPEG base64 data URI.
    Returns an empty string if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        logger.warning(f"Image not found for report embedding: {path}")
        return ""
    try:
        im = Image.open(path).convert("RGB")
        if im.width > max_w:
            new_h = round(im.height * max_w / im.width)
            im = im.resize((max_w, new_h), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as exc:
        logger.error(f"Failed to encode image {path}: {exc}")
        return ""


# ----------------------------------------------------------------------------
# Context builder
# ----------------------------------------------------------------------------

def build_report_context(
    analysis_data: Dict[str, Any],
    analysis_dir: Path,
    patient: Optional[Dict[str, Any]] = None,
    facility: str = "",
) -> Dict[str, Any]:
    """
    Builds the Jinja2 template context from the stored analysis result dict
    and the on-disk analysis directory.

    Args:
        analysis_data:  The result dict (from result.json / inference output).
        analysis_dir:   Absolute path to storage/{analysis_id}/ directory.
        patient:        Optional patient metadata dict. Left blank if None.
        facility:       Optional facility/hospital name string.

    Returns:
        A dict ready to be passed as **ctx to env.get_template().render().
    """
    analysis_dir = Path(analysis_dir)
    grade: int = analysis_data.get("predicted_grade", 0)

    # Probabilities list expected by template: [{grade, label, pct, pct_str}, ...]
    probs = []
    for p in analysis_data.get("probabilities", []):
        g = p["grade"]
        prob_val: float = p.get("probability", 0.0)
        pct = round(prob_val * 100, 2)
        probs.append({
            "grade": g,
            "label": LABELS[g] if g < len(LABELS) else f"Grade {g}",
            "pct": pct,
            "pct_str": f"{pct:.2f}",
        })

    # Gate weight: stored as float in gradcam dict
    gate_raw = None
    if analysis_data.get("gradcam"):
        gate_raw = analysis_data["gradcam"].get("gate_weight_convnext")
    gate_str = f"{gate_raw:.2f}" if gate_raw is not None else "n/a"

    # Confidence (probability of predicted class, as percentage string)
    conf_pct: float = analysis_data.get("confidence_percentage",
                                        analysis_data.get("confidence", 0.0) * 100)
    confidence_str = f"{conf_pct:.1f}"

    # Report date — use the stored timestamp, reformatted if possible
    raw_ts: str = analysis_data.get("timestamp", "")
    try:
        from datetime import datetime
        dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S")
        report_date = dt.strftime("%d %b %Y")
    except Exception:
        report_date = raw_ts or "—"

    # Image paths on disk
    gradcam_dir = analysis_dir / "gradcam"
    imgs = {
        "original": data_uri(analysis_dir / "original.png"),
        "cnn":      data_uri(gradcam_dir / "convnext_overlay.png"),
        "swin":     data_uri(gradcam_dir / "swin_overlay.png"),
        "fusion":   data_uri(gradcam_dir / "combined_overlay.png"),
    }

    filename_full: str = analysis_data.get("filename", "")
    w = analysis_data.get("image_width", 0)
    h = analysis_data.get("image_height", 0)

    return dict(
        facility=facility,
        dept_line="",
        report_no=analysis_data.get("analysis_id", "")[:8].upper(),
        analysis_id=analysis_data.get("analysis_id", ""),
        report_date=report_date,
        patient=patient or {},
        filename_full=filename_full,
        filename_short=short(filename_full),
        dims=f"{w} \u00d7 {h} px",
        grade=grade,
        grade_label=LABELS[grade] if grade < len(LABELS) else f"Grade {grade}",
        confidence=confidence_str,
        impression=IMPRESSION[grade] if grade < len(IMPRESSION) else "",
        probs=probs,
        gate=gate_str,
        imgs=imgs,
    )

