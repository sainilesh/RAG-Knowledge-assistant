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

SAMPLES, OWN = "Sample documents", "Your own files"
FILE_TYPES = [
    "pdf", "txt", "md", "zip", "py", "java", "js", "jsx", "ts", "tsx", "c", "h", "cpp",
    "hpp", "cs", "go", "rs", "kt", "php", "rb", "swift", "dart", "scala", "sh", "sql",
    "html", "css", "json", "yaml", "yml", "toml", "xml",
]

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon=":material/menu_book:")


def use_allowed_cores() -> None:
    """Hosts show all of their cores, and starting a thread for each is very slow."""
    import torch

    torch.set_num_threads(min(os.cpu_count() or 1, int(os.getenv("WEB_THREADS", "2"))))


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

    use_allowed_cores()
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
        "upload_limits": Limits(2, int(os.getenv("WEB_UPLOADS_PER_DAY", "60")), "upload"),
        "at_once": threading.BoundedSemaphore(int(os.getenv("WEB_QUESTIONS_AT_ONCE", "2"))),
    }


def show_text(text: str) -> None:
    """Show Markdown, but no formulas and no images.

    Dollar signs are usually prices. An image would be loaded from any address,
    so text hidden in an uploaded file could use one to send the chat elsewhere.
    """
    parts = re.split(r"(```.*?```|`[^`]*`)", text, flags=re.DOTALL)
    st.markdown("".join(
        p if p.startswith("`") else p.replace("$", r"\$").replace("![", r"!\[") for p in parts
    ))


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


def answer(question: str, history: list[dict], own_files) -> dict:
    """Returns a message to store. Problems come back as text for the visitor."""
    from langchain_core.messages import AIMessage, HumanMessage

    from sources import LimitReached, describe_sources, rate_limit_message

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
        search = {"search": own_files.search} if own_files else {}
        result = engine["run_rag"](question, past, **search)
    except Exception as exc:
        from logging_config import get_logger

        get_logger("rag.streamlit").exception("chat_failed")
        if message := rate_limit_message(exc):
            return problem(message)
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


def add_files(uploads: list, link: str) -> None:
    """Index the visitor's files for this visit only."""
    from sources import LimitReached
    from uploads import ONE_AT_A_TIME, PrivateIndex, UploadError, download_repository, read_uploads, read_zip

    bar = st.progress(0.0, "Reading the files")
    try:
        engine["upload_limits"].check(st.session_state.visitor)
        if not ONE_AT_A_TIME.acquire(blocking=False):
            bar.progress(0.0, "Waiting for another visitor's files to finish")
            if not ONE_AT_A_TIME.acquire(timeout=120):
                raise UploadError("The app is busy with other files. Try again in a minute.")
        try:
            if link:
                bar.progress(0.0, "Downloading the repository")
                title, data = download_repository(link)
                files = read_zip(data, strip_top_folder=True)
                del data
            else:
                title = uploads[0].name if len(uploads) == 1 else f"{len(uploads)} files"
                files = read_uploads([(upload.name, upload.getvalue()) for upload in uploads])
            bar.progress(0.0, "Splitting the files into passages")
            index = PrivateIndex(
                title, files,
                lambda share: bar.progress(share, f"Indexing: {share:.0%}"),
            )
        finally:
            ONE_AT_A_TIME.release()
    except (UploadError, LimitReached) as exc:
        bar.empty()
        st.error(str(exc))
        return
    except Exception:
        from logging_config import get_logger

        get_logger("rag.streamlit").exception("upload_failed")
        bar.empty()
        st.error("Those files could not be indexed. Try others.")
        return
    st.session_state.own_files = index
    st.session_state.chats[OWN] = []
    st.rerun()


def upload_form() -> None:
    st.header("Ask about your own files", anchor=False)
    st.markdown("Add documents, code, a zip, or a public GitHub repository.")
    with st.form("upload", border=False):
        uploads = st.file_uploader(
            "Files", type=FILE_TYPES, accept_multiple_files=True, max_upload_size=20
        )
        link = st.text_input(
            "Or a GitHub link", placeholder="https://github.com/owner/repository", max_chars=300
        ).strip()
        added = st.form_submit_button("Index the files", type="primary")
    st.caption(
        "Only you can search these files. They are kept in memory and removed after you leave. "
        "Passages from them are sent to Google Gemini, so don't add anything confidential."
    )
    if added:
        if uploads and link:
            st.error("Choose either files or a GitHub link, not both.")
        elif uploads or link:
            add_files(uploads, link)
        else:
            st.error("Choose a file or enter a GitHub link first.")


engine = load_engine()
state = st.session_state
state.setdefault("chats", {SAMPLES: [], OWN: []})
state.setdefault("own_files", None)
state.setdefault("visitor", uuid.uuid4().hex)

# In the page itself, because phones hide the sidebar.
scope = st.segmented_control(
    "Ask about", [SAMPLES, OWN], default=SAMPLES, required=True, label_visibility="collapsed"
)
own_files = state.own_files if scope == OWN else None
messages = state.chats[scope]

with st.sidebar:
    st.title("Knowledge Assistant", anchor=False)
    if st.button("New chat", icon=":material/add:", width="stretch"):
        messages.clear()
    st.subheader("Answers come from", anchor=False)
    if scope == SAMPLES:
        for document in engine["documents"]:
            st.markdown(f"{document['title']}  \n:small[:gray[{document['detail']}]]")
    elif own_files:
        st.text(own_files.title)
        st.caption(f"{own_files.files} files, {len(own_files.chunks)} passages")
        if st.button("Remove and add others", width="stretch"):
            state.own_files = None
            messages.clear()
            st.rerun()
    else:
        st.caption("No files added yet.")
    st.caption("Questions are sent to an AI provider. Don't enter private information.")

if scope == OWN and not own_files:
    upload_form()
    st.stop()

typed = st.chat_input(
    "Ask about your files" if own_files else "Ask about the documents or code",
    max_chars=1000, submit_mode="disable",
)
question = (typed or state.pop("chosen", "")).strip()

if own_files and not own_files.complete:
    st.info(
        f"This was too large to index completely. Answers use {own_files.files} of "
        f"{own_files.files_found} files, {len(own_files.chunks)} passages in total."
    )
if not messages and not question:
    if own_files:
        st.header("Your files are ready", anchor=False)
        st.markdown("Ask anything about them. Every answer lists the passages it was given.")
    else:
        st.header("What would you like to know?", anchor=False)
        st.markdown("Every answer is based on the indexed documents, and lists the passages it was given.")

        def choose(text: str) -> None:
            state.chosen = text

        for example in EXAMPLES:
            st.button(example, on_click=choose, args=(example,), width="stretch")

for message in messages:
    with st.chat_message(message["role"]):
        show_text(message["text"])
        show_sources(message.get("sources", []))

if question:
    with st.chat_message("user"):
        show_text(question)
    with st.chat_message("assistant"):
        with st.status(":shimmer[Searching the documents]", type="compact") as status:
            started = time.perf_counter()
            reply = answer(question, usable_history(messages), own_files)
            seconds = time.perf_counter() - started
            status.update(
                label=f"Answered in {seconds:.1f} seconds" if not reply["failed"] else "No answer",
                state="error" if reply["failed"] else "complete",
            )
        show_text(reply["text"])
        show_sources(reply["sources"])
    messages += [{"role": "user", "text": question}, reply]
