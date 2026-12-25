from enum import Enum
from typing import List

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import MODEL
from prompts import QUERY_CLASSIFICATION_PROMPT


class QueryType(str, Enum):
    POLICY = "POLICY"
    CODE = "CODE"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    GENERAL = "GENERAL"
    COMPARISON = "COMPARISON"


class Department(str, Enum):
    ENGINEERING = "ENGINEERING"
    HR = "HR"
    FINANCE = "FINANCE"
    PRODUCT = "PRODUCT"
    SALES = "SALES"
    GENERAL = "GENERAL"


class QueryClassification(BaseModel):

    type: QueryType

    department: Department

    needs_multiple_sources: bool

    search_terms: List[str] = Field(
        default_factory=list
    )


llm = ChatGoogleGenerativeAI(
    model=MODEL
)


classifier = llm.with_structured_output(
    QueryClassification
)


def classify_query(query: str):

    prompt = QUERY_CLASSIFICATION_PROMPT.format(
        query=query
    )

    return classifier.invoke(prompt)