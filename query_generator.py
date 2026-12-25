from typing import List

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import MODEL


class MultiQuery(BaseModel):
    queries: List[str] = Field(
        min_length=5,
        max_length=5,
        description=(
            "Exactly 5 short standalone search queries. "
            "Each query must be suitable for vector search "
            "and must not contain an answer or explanation."
        )
    )


llm = ChatGoogleGenerativeAI(
    model=MODEL
)

query_generator = llm.with_structured_output(MultiQuery)

MULTI_QUERY_PROMPT = """
You are a search-query generator for a vector database.

Your ONLY task is to generate search queries.

DO NOT answer the user's question.

DO NOT explain anything.

DO NOT summarize anything.

DO NOT include bullet points, explanations, or answers.

Generate exactly 5 short alternative search queries.

Each query must:
- Be a single search query.
- Be no longer than 12 words.
- Preserve the user's original information need.
- Use different terminology or phrasing.
- Contain important technical keywords.
- Be suitable for semantic/vector search.

Example:

User question:
How is authentication implemented?

Correct output:

1. JWT authentication implementation
2. Spring Security authentication configuration
3. authentication filter implementation
4. application security configuration
5. login authentication flow

Incorrect output:

"Authentication is implemented using JWT..."

User question:
{question}
"""


def generate_queries(question: str) -> List[str]:

    result = query_generator.invoke(
        MULTI_QUERY_PROMPT.format(
            question=question
        )
    )

    queries = [question.strip()]

    for query in result.queries:

        query = query.strip()

        if query and query not in queries:
            queries.append(query)

    return queries[:6]