from enum import Enum
from typing import List

from pydantic import BaseModel, Field

from llm import make_structured_llm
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


classifier = make_structured_llm(QueryClassification)


def classify_query(query: str):

    prompt = QUERY_CLASSIFICATION_PROMPT.format(
        query=query
    )

    return classifier.invoke(prompt)