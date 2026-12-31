"""Streamlit version of the web app, for Streamlit Community Cloud.

Run it with:  streamlit run streamlit_app.py
"""

import os
import re
import threading
import time
import uuid
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

EXAMPLES = [
    "What are the five pillars of the AWS Well-Architected Framework?",
    "How can a data producer stop sharing a piece of data?",
    "Which statuses and priorities can a task have?",
]

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon=":material/menu_book:")


@st.cache_resource(show_spinner="Starting up. The first start can take a few minutes.")
def load_engine() -> dict:
    # The RAG reads its settings from the environment when it is imported.
    os.chdir(Path(__file__).parent)
    os.environ.setdefault("RAG_LOG_TO_FILE", "false")
    try:
        for name, value in st.secrets.items():
            if isinstance(value, (str, int, float)):
                os.environ.setdefault(name, str(value))
    except StreamlitSecretNotFoundError:
        pass  # running locally with a .env file

    import bm25
    import chatbot
    from sources import Limits, describe_documents

    return {
        "run_rag": chatbot.run_rag,
        "documents": describe_documents(bm25.documents),
        "limits": Limits(
            int(os.getenv("WEB_QUESTIONS_PER_MINUTE", "6")),
            int(os.getenv("WEB_QUESTIONS_PER_DAY", "200")),
        ),
        "at_once": threading.BoundedSemaphore(int(os.getenv("WEB_QUESTIONS_AT_ONCE", "2"))),
    }


def show_text(text: str) -> None:
    """Show Markdown, but keep dollar signs from being read as formulas."""
    parts = re.split(r"(```.*?```|`[^`]*`)", text, flags=re.DOTALL)
    st.markdown("".join(p if p.startswith("`") else p.replace("$", r"\$") for p in parts))


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    count = f"{len(sources)} passage{'s' if len(sources) != 1 else ''}"
    with st.expander(f"{count} given to the model", type="compact"):
        for source in sources:
            icon = ":material/code:" if source["kind"] == "code" else ":material/description:"
            label = ", ".join(filter(None, [source["title"], source["place"]]))
            with st.expander(label, icon=icon):
                if source["kind"] == "code":
                    st.code(source["text"], language=source["language"], wrap_lines=True)
                else:
                    st.text(source["text"])


def answer(question: str, history: list[dict]) -> dict:
    """Returns a message to store. Problems come back as text for the visitor."""
    from langchain_core.messages import AIMessage, HumanMessage

    from sources import LimitReached, describe_sources, is_rate_limit

    def problem(text: str) -> dict:
        return {"role": "assistant", "text": text, "sources": [], "failed": True}

    try:
        engine["limits"].check(st.session_state.visitor)
    except LimitReached as exc:
        return problem(str(exc))
    past = [
        (HumanMessage if message["role"] == "user" else AIMessage)(content=message["text"])
        for message in history
    ]
    if not engine["at_once"].acquire(timeout=30):
        return problem("The assistant is busy. Try again in a moment.")
    try:
        result = engine["run_rag"](question, past)
    except Exception as exc:
        from logging_config import get_logger

        get_logger("rag.streamlit").exception("chat_failed")
        if is_rate_limit(exc):
            return problem("The model's request limit is reached. Try again in a minute.")
        return problem("Something went wrong while answering. Please try again.")
    finally:
        engine["at_once"].release()
    return {
        "role": "assistant",
        "text": result["answer"],
        "sources": describe_sources(result["reranked_documents"]),
        "failed": bool((result.get("security") or {}).get("blocked")),
    }


def usable_history(messages: list[dict]) -> list[dict]:
    """The last five exchanges that got a real answer."""
    pairs = [
        pair for pair in zip(messages[::2], messages[1::2]) if not pair[1]["failed"]
    ]
    return [message for pair in pairs[-5:] for message in pair]


engine = load_engine()
state = st.session_state
state.setdefault("messages", [])
state.setdefault("visitor", uuid.uuid4().hex)

with st.sidebar:
    st.title("Knowledge Assistant", anchor=False)
    if st.button("New chat", icon=":material/add:", width="stretch"):
        state.messages = []
    st.subheader("Answers come from", anchor=False)
    for document in engine["documents"]:
        st.markdown(f"{document['title']}  \n:small[:gray[{document['detail']}]]")
    st.caption("Questions are sent to an AI provider. Don't enter private information.")

typed = st.chat_input("Ask about the documents or code", max_chars=1000, submit_mode="disable")
question = (typed or state.pop("chosen", "")).strip()

if not state.messages and not question:
    st.header("What would you like to know?", anchor=False)
    st.markdown("Every answer is based on the indexed documents, and lists the passages it was given.")

    def choose(text: str) -> None:
        state.chosen = text

    for example in EXAMPLES:
        st.button(example, on_click=choose, args=(example,), width="stretch")

for message in state.messages:
    with st.chat_message(message["role"]):
        show_text(message["text"])
        show_sources(message.get("sources", []))

if question:
    with st.chat_message("user"):
        show_text(question)
    with st.chat_message("assistant"):
        with st.status(":shimmer[Searching the documents]", type="compact") as status:
            started = time.perf_counter()
            reply = answer(question, usable_history(state.messages))
            seconds = time.perf_counter() - started
            status.update(
                label=f"Answered in {seconds:.1f} seconds" if not reply["failed"] else "No answer",
                state="error" if reply["failed"] else "complete",
            )
        show_text(reply["text"])
        show_sources(reply["sources"])
    state.messages += [{"role": "user", "text": question}, reply]
