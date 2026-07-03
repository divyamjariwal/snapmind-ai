"""
Image Loader Module

Responsible for:
1. Validating image files.
2. Saving images.
3. Returning image path.

Author: Divyam
Project: SnapMind AI
"""

from pathlib import Path
from uuid import uuid4
import shutil

from config.settings import DATA_DIR


class ImageLoader:
    """
    Handles image upload and storage.
    """

    def __init__(self):
        self.upload_dir = DATA_DIR / "screenshots"

        self.allowed_extensions = {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp"
        }

    def save_image(self, image_path: Path) -> Path:
        """
        Save image with a unique filename.
        """

        self._validate_image(image_path)

        unique_name = f"{uuid4()}{image_path.suffix}"

        destination = self.upload_dir / unique_name

        shutil.copy(image_path, destination)

        return destination

    def _validate_image(self, image_path: Path) -> None:

        if image_path.suffix.lower() not in self.allowed_extensions:
            raise ValueError("Unsupported image format.")