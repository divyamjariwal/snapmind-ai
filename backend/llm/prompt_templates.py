from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from backend.llm.output_schema import ScreenshotMetadata


parser = PydanticOutputParser(
    pydantic_object=ScreenshotMetadata
)


SCREENSHOT_ANALYZER_PROMPT = PromptTemplate(
    template="""
You are an expert AI assistant that analyzes screenshots.

The following text was extracted from a screenshot using OCR.

OCR TEXT:
{ocr_text}

{format_instructions}

Understand the screenshot and return meaningful structured information.
""",
    input_variables=["ocr_text"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)