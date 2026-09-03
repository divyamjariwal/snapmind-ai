from pathlib import Path
from uuid import uuid4


class ImageLoader:

    def __init__(self):

        self.upload_directory = Path("data/screenshots")

        self.allowed_extensions = {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp"
        }

        self.upload_directory.mkdir(parents=True, exist_ok=True)

    def save_image(self, uploaded_files):

        extension = Path(uploaded_files.name).suffix.lower()

        if extension not in self.allowed_extensions:
            raise ValueError("Unsupported image format.")

        filename = f"{uuid4()}{extension}"

        save_path = self.upload_directory / filename

        with open(save_path, "wb") as file:
            file.write(uploaded_files.getbuffer())

        return save_path