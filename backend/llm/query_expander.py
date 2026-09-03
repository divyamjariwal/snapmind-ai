from backend.llm.groq_client import GroqClient
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


QUERY_EXPANSION_PROMPT = PromptTemplate.from_template(
"""
You are an intelligent semantic search assistant for a Screenshot Knowledge Engine.

Your task is to expand the user's query to improve semantic retrieval.

For every query generate:

1. Original query
2. Synonyms
3. Related concepts
4. Alternative phrases
5. Domain-specific keywords
6. Common abbreviations (if any)

Rules:
- Preserve the original query.
- Add only highly relevant terms.
- Maximum 15 keywords/phrases.
- No numbering.
- No bullet points.
- Return a single comma-separated line.
- Do NOT explain anything.

Examples:

User Query:
gate score

Output:
gate score, GATE Result, GATE Exam, scorecard, marks, qualifying marks, AIR, All India Rank, Computer Science, CS Result, exam result, candidate score

User Query:
docker

Output:
docker, container, docker desktop, docker compose, image, containerization, kubernetes, devops, dockerfile, volume

User Query:
cnn

Output:
cnn, convolutional neural network, deep learning, computer vision, image classification, feature extraction, neural network, pytorch, tensorflow

User Query:
{query}
"""
)


class QueryExpander:

    def __init__(self):

        llm = GroqClient().get_llm()

        self.chain = (
            QUERY_EXPANSION_PROMPT
            | llm
            | StrOutputParser()
        )

    def expand(self, query: str):

        return self.chain.invoke(
            {
                "query": query
            }
        )