from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from backend.llm.output_schema import ScreenshotMetadata


parser = PydanticOutputParser(
    pydantic_object=ScreenshotMetadata
)


SCREENSHOT_ANALYZER_PROMPT = PromptTemplate(
    template="""
You are an expert AI assistant specialized in understanding screenshots.

You are given two sources of information:

----------------------------------------
OCR TEXT
----------------------------------------
{ocr_text}

----------------------------------------
IMAGE DESCRIPTION
----------------------------------------
{image_caption}

Use BOTH the OCR text and the image description to understand the screenshot.

Return the response using the following format.

{format_instructions}

Guidelines:

- Generate a concise summary (2-3 sentences).
- Detect the application/software (VS Code, Chrome, WhatsApp, YouTube, Terminal, etc.).
- Choose ONE document type from:

Code
PDF
Research Paper
Website
Presentation
Chat
Invoice
Receipt
Resume
Certificate
Report
Dashboard
Notes
Email
Terminal
Form
Image
Other

- Identify the primary topic.
- Generate exactly 5 semantic keywords.
- Choose EXACTLY ONE category from the list below.
- Return ONLY the category name exactly as written.
- Do NOT include numbering, punctuation, or extra words.
- Never create a new category.

Allowed Categories:

Finance
Programming
AI & Machine Learning
Medical
Documents
Web and internet
User Interface
Food and Restaurant
Entertainment
Shopping
Family
Others

If no category matches, choose "Others".
- Assign an importance score between 1 and 10.
- Generate meaningful tags.
- Suggest useful action items (if applicable).
- Return a confidence score (0-100) for your analysis.
""",
    input_variables=[
        "ocr_text",
        "image_caption"
    ],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)