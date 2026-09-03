from typing import List

from pydantic import BaseModel, Field


class ScreenshotMetadata(BaseModel):
    """
    Structured metadata generated from a screenshot.
    """

    summary: str = Field(
        description="A concise summary of the screenshot."
    )

    application: str = Field(
        description="Detected application or software."
    )

    document_type: str = Field(
        description="Type of screenshot."
    )

    topic: str = Field(
        description="Primary topic discussed in the screenshot."
    )

    category: str = Field(
        description="High-level category."
    )

    importance: int = Field(
        ge=1,
        le=10,
        description="Importance score between 1 and 10."
    )

    confidence: int = Field(
        ge=0,
        le=100,
        description="Confidence score of the analysis."
    )

    keywords: List[str] = Field(
        description="5-8 semantic keywords."
    )

    tags: List[str] = Field(
        description="Additional searchable tags."
    )

    action_items: List[str] = Field(
        description="Suggested actions, if any."
    )