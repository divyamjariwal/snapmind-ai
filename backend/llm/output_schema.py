from typing import List

from pydantic import BaseModel, Field


class ScreenshotMetadata(BaseModel):
    """
    Structured output returned by the LLM.
    """

    summary: str = Field(
        description="A concise summary of the screenshot."
    )

    category: str = Field(
        description="High-level category of the screenshot."
    )

    document_type: str = Field(
        description="Type of screenshot."
    )

    importance: int = Field(
        ge=1,
        le=10,
        description="Importance score from 1 to 10."
    )

    tags: List[str] = Field(
        description="Important keywords."
    )

    action_items: List[str] = Field(
        description="Suggested actions."
    )