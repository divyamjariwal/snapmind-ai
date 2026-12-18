import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()


class GroqClient:
    """
    Initializes and provides a LangChain ChatGroq model.
    """

    DEFAULT_MODEL = "openai/gpt-oss-120b"  # llama-3.3-70b-versatile was retired by Groq

    def __init__(self, model: str | None = None):

        # Override per call, or globally with GROQ_MODEL in .env
        self.model_name = model or os.getenv("GROQ_MODEL") or self.DEFAULT_MODEL

        self.llm = ChatGroq(
            model=self.model_name,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
        )

    def get_llm(self):
        return self.llm