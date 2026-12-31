"""Creates the language models, so the rest of the code doesn't depend on a provider."""

from __future__ import annotations

from config import MODEL


def make_llm(model: str = MODEL):
    """A chat model. Names starting with "claude" use Anthropic, others Google Gemini."""
    if model.startswith("claude"):
        from langchain_anthropic import ChatAnthropic

        # Thinking counts towards max_tokens, so leave it room. These are short,
        # well-defined tasks, for which low effort is enough.
        return ChatAnthropic(
            model=model, max_tokens=8000, max_retries=4,
            output_config={"effort": "low"},
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model)


def make_structured_llm(schema, model: str = MODEL):
    """A chat model that answers with the given Pydantic class."""
    llm = make_llm(model)
    if model.startswith("claude") and "haiku" not in model:
        # Newer Opus and Sonnet models reject the forced tool call used by default.
        return llm.with_structured_output(schema, method="json_schema")
    return llm.with_structured_output(schema)
