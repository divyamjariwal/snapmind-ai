from backend.ingestion.image_loader import ImageLoader
from backend.ingestion.ocr import OCRProcessor
from backend.llm.screenshot_analyzer import ScreenshotAnalyzer


class UploadService:

    def __init__(self):

        self.image_loader = ImageLoader()
        self.ocr = OCRProcessor()
        self.analyzer = ScreenshotAnalyzer()

    def process_upload(self, uploaded_file):

        # Step 1 : Save Image
        image_path = self.image_loader.save_image(uploaded_file)

        # Step 2 : OCR
        ocr_text = self.ocr.extract_text(image_path)

        # Step 3 : AI Analysis
        metadata = self.analyzer.analyze(ocr_text)

        return {
            "image_path": image_path,
            "ocr_text": ocr_text,
            "metadata": metadata,
        }