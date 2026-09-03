from backend.llm.groq_client import GroqClient
from backend.llm.prompt_templates import (
    SCREENSHOT_ANALYZER_PROMPT,
    parser,
)


class ScreenshotAnalyzer:
    """
    Analyze a screenshot using OCR text and image caption.
    """

    def __init__(self):

        llm = GroqClient().get_llm()

        self.chain = (
            SCREENSHOT_ANALYZER_PROMPT
            | llm
            | parser
        )

    def analyze(
        self,
        ocr_text: str,
        image_caption: str,
    ):

        return self.chain.invoke(
            {
                "ocr_text": ocr_text,
                "image_caption": image_caption,
            }
        )