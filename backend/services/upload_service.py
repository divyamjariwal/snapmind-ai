from backend.ingestion.image_loader import ImageLoader
from backend.ingestion.ocr import OCRProcessor
from backend.ingestion.image_caption import ImageCaptioner

from backend.llm.screenshot_analyzer import ScreenshotAnalyzer

from backend.utils.metadata_manager import MetadataManager
from backend.services.indexing_service import IndexingService
import shutil

class UploadService:

    def __init__(self):

        self.image_loader = ImageLoader()

        self.ocr = OCRProcessor()

        self.captioner = ImageCaptioner()

        self.analyzer = ScreenshotAnalyzer()

        self.metadata_manager = MetadataManager()

        self.indexing_service = IndexingService()

    def process_upload(self, uploaded_files):

        # Step 1
        image_path = self.image_loader.save_image(uploaded_files)

        # Step 2
        ocr_text = self.ocr.extract_text(image_path)

        # Step 3
        image_caption = self.captioner.generate(image_path)

        # Step 4
        metadata = self.analyzer.analyze(
            ocr_text,
            image_caption,
        )

        # Step 5
        metadata_path = self.metadata_manager.save(
            image_path=image_path,
            ocr_text=ocr_text,
            image_caption=image_caption,
            metadata=metadata,
        )

        shutil.rmtree("data/chroma_db", ignore_errors=True)

        self.indexing_service = IndexingService()

        self.indexing_service.index_single(metadata_path)

        return {
            "image_path": image_path,
            "ocr_text": ocr_text,
            "image_caption": image_caption,
            "metadata": metadata,
        }