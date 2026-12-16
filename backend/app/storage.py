"""Storage manager for DR Vision analysis sessions and artifacts."""
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional
import cv2
import numpy as np
from fastapi import HTTPException, status

from backend.app.config import STORAGE_DIR

UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


class StorageManager:
    def __init__(self, base_dir: Path = STORAGE_DIR):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_analysis_dir(self, analysis_id: Optional[str] = None) -> Tuple_Path_Id:
        """Creates analysis folder and subdirectories for preprocessing and gradcam."""
        if not analysis_id:
            analysis_id = str(uuid.uuid4())
        else:
            self.validate_id(analysis_id)

        analysis_path = self.base_dir / analysis_id
        analysis_path.mkdir(parents=True, exist_ok=True)
        (analysis_path / "preprocessing").mkdir(parents=True, exist_ok=True)
        (analysis_path / "gradcam").mkdir(parents=True, exist_ok=True)
        return analysis_path, analysis_id

    def validate_id(self, analysis_id: str) -> str:
        """Validates that analysis_id is a clean UUID without traversal elements."""
        if not analysis_id or not UUID_PATTERN.match(analysis_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid analysis ID format."
            )
        return analysis_id

    def get_analysis_dir(self, analysis_id: str) -> Path:
        """Returns the path to an existing analysis directory."""
        self.validate_id(analysis_id)
        path = (self.base_dir / analysis_id).resolve()
        if not path.is_relative_to(self.base_dir.resolve()) or not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Analysis session '{analysis_id}' not found."
            )
        return path

    def save_image_rgb(self, path: Path, rgb_img: np.ndarray) -> None:
        """Saves RGB numpy array as PNG image."""
        path.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)

    def save_json(self, analysis_id: str, data: Dict[str, Any]) -> Path:
        """Saves result dictionary as result.json."""
        analysis_dir = self.get_analysis_dir(analysis_id)
        json_path = analysis_dir / "result.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return json_path

    def load_json(self, analysis_id: str) -> Dict[str, Any]:
        """Loads result.json for an analysis ID."""
        analysis_dir = self.get_analysis_dir(analysis_id)
        json_path = analysis_dir / "result.json"
        if not json_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Analysis data for '{analysis_id}' not found."
            )
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def resolve_image_path(self, analysis_id: str, category: str, filename: str) -> Path:
        """Safely resolves an image path within an analysis folder, preventing path traversal."""
        analysis_dir = self.get_analysis_dir(analysis_id)

        # Sanitize category and filename
        safe_cat = os.path.basename(category).replace("\\", "").replace("/", "")
        safe_file = os.path.basename(filename).replace("\\", "").replace("/", "")

        if safe_cat in ("", "root", "."):
            target_file = analysis_dir / safe_file
        else:
            target_file = analysis_dir / safe_cat / safe_file

        target_file = target_file.resolve()
        if not target_file.is_relative_to(analysis_dir.resolve()) or not target_file.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image file '{filename}' in category '{category}' not found."
            )
        return target_file


# Helper type annotation
from typing import Tuple
Tuple_Path_Id = Tuple[Path, str]

# Singleton instance
storage_manager = StorageManager()
