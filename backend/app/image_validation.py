"""Image validation and sanitization for fundus uploads."""
import io
import os
from typing import Tuple
from PIL import Image
import cv2
import numpy as np
from fastapi import HTTPException, UploadFile, status

from backend.app.config import (
    ALLOWED_EXTENSIONS,
    MAX_IMAGE_SIZE_BYTES,
    MIN_IMAGE_DIMENSION,
    MAX_IMAGE_DIMENSION,
)


def validate_image_upload(file: UploadFile, content: bytes) -> Tuple[np.ndarray, str, int, int]:
    """
    Validates uploaded fundus image file.
    Checks:
    - Non-empty content
    - Maximum size
    - Extension / filename safety
    - Real image header decoding (PIL)
    - Valid RGB OpenCV array decoding
    - Dimensions within valid range
    - Not a blank / single-color corrupted image

    Returns (rgb_image_array, sanitized_filename, width, height)
    Raises HTTPException(400) on validation error.
    """
    if not content or len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please provide a valid retinal fundus image."
        )

    if len(content) > MAX_IMAGE_SIZE_BYTES:
        max_mb = MAX_IMAGE_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File size exceeds maximum allowed limit of {max_mb} MB."
        )

    # Sanitize filename to prevent directory traversal
    raw_filename = file.filename or "uploaded_image.png"
    safe_filename = os.path.basename(raw_filename).replace("\\", "").replace("/", "")
    ext = os.path.splitext(safe_filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    # Validate image decoding with PIL to detect format corruption
    try:
        with Image.open(io.BytesIO(content)) as pil_img:
            pil_img.verify()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File could not be decoded as a valid image: {str(e)}"
        )

    # Decode image pixels with OpenCV
    np_arr = np.frombuffer(content, np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image content could not be decoded. The file may be corrupt."
        )

    h, w = bgr.shape[:2]

    if w < MIN_IMAGE_DIMENSION or h < MIN_IMAGE_DIMENSION:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image resolution ({w}x{h}) is too low for retinal analysis. Minimum size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels."
        )

    if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image resolution ({w}x{h}) exceeds maximum supported size ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})."
        )

    # Check for blank / uniform flat color
    std_dev = np.std(bgr)
    if std_dev < 1.0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image appears to be blank or completely uniform. Please upload a genuine fundus photograph."
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, safe_filename, w, h
