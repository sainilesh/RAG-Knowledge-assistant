"""Web app for the RAG: serves the chat page and answers its questions.

Run it with:  uvicorn server:app --port 7860
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import Counter, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from logging_config import get_logger

logger = get_logger("rag.server")

WEB = Path(__file__).with_name("web")

# The page is public and every question uses the owner's Gemini quota.
QUESTIONS_PER_MINUTE = int(os.getenv("WEB_QUESTIONS_PER_MINUTE", "6"))  # per visitor
QUESTIONS_PER_DAY = int(os.getenv("WEB_QUESTIONS_PER_DAY", "200"))  # everyone together
AT_ONCE = threading.BoundedSemaphore(int(os.getenv("WEB_QUESTIONS_AT_ONCE", "2")))


class Engine:
    """Loads the models in the background, so the page opens straight away."""

    def __init__(self) -> None:
        self.state: Literal["loading", "ready", "failed"] = "loading"
        self.documents: list[dict] = []

    def load(self) -> None:
        try:
            import bm25
            import chatbot

            self.run_rag = chatbot.run_rag
            self.documents = describe_documents(bm25.documents)
            self.state = "ready"
        except Exception:
            logger.exception("startup_failed")
            self.state = "failed"


engine = Engine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=engine.load, daemon=True).start()
    yield


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan, docs_url=None, redoc_url=None)


# --- limits ---------------------------------------------------------------


class Limits:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._visitors: dict[str, deque] = defaultdict(deque)
        self._today: deque = deque()

    def check(self, visitor: str) -> None:
        now = time.time()
        with self._lock:
            for key in [k for k, times in self._visitors.items() if now - times[-1] > 60]:
                del self._visitors[key]
            while self._today and now - self._today[0] > 86400:
                self._today.popleft()
            recent = [t for t in self._visitors.get(visitor, ()) if now - t < 60]
            if len(recent) >= QUESTIONS_PER_MINUTE:
                raise HTTPException(429, "You're asking very quickly. Wait a minute, then try again.")
            if len(self._today) >= QUESTIONS_PER_DAY:
                raise HTTPException(429, "Today's question limit is used up. Please come back tomorrow.")
            self._visitors[visitor] = deque([*recent, now])
            self._today.append(now)


limits = Limits()


# --- sources --------------------------------------------------------------


def file_name(source: str) -> str:
    # The index was built on Windows, so split on both kinds of slash.
    return re.split(r"[\\/]", source)[-1]


def title_of(metadata: dict) -> str:
    if metadata.get("content_type") in ("code", "codebase_overview"):
        return metadata.get("relative_path") or "Codebase overview"
    name = re.sub(r"\.pdf$", "", file_name(str(metadata.get("source", "Unknown"))))
    name = re.sub(r"[-_]+", " ", name)
    return name[:1].upper() + name[1:]


def describe_source(document) -> dict:
    metadata = document.metadata
    kind = metadata.get("content_type")
    place, text = "", document.page_content
    if kind == "code":
        place = f"lines {int(metadata['start_line'])}-{int(metadata['end_line'])}"
        text = text.split("SOURCE CODE:\n", 1)[-1]
    elif metadata.get("page") is not None:
        # Text pages are counted from 0, diagram pages from 1.
        place = f"page {int(metadata['page']) + (kind != 'diagram')}"
    return {
        "title": title_of(metadata),
        "place": place,
        "kind": kind if kind in ("code", "diagram") else "text",
        "text": text.strip()[:2500],
    }


def describe_sources(documents: list) -> list[dict]:
    """One entry per distinct passage: the index holds some pages twice."""
    seen, sources = set(), []
    for document in documents:
        source = describe_source(document)
        key = " ".join(source["text"].split())
        if key and key not in seen:
            seen.add(key)
            sources.append(source)
    return sources


def describe_documents(documents: list) -> list[dict]:
    names, code_files = Counter(), set()
    for document in documents:
        metadata = document.metadata
        if metadata.get("security_status") != "safe":
            continue
        if metadata.get("content_type") == "code":
            code_files.add(metadata["relative_path"])
        elif metadata.get("content_type") == "text":
            names[title_of(metadata)] += 1
    found = [
        {"title": name, "kind": "text", "detail": f"{count} passages"}
        for name, count in sorted(names.items())
    ]
    if code_files:
        found.append({"title": "Source code", "kind": "code", "detail": f"{len(code_files)} files"})
    return found


# --- routes ---------------------------------------------------------------


class Message(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=8000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(default_factory=list, max_length=10)


@app.get("/api/status")
def status() -> dict:
    return {"state": engine.state, "documents": engine.documents}


@app.post("/api/chat")
def chat(body: Question, request: Request) -> dict:
    from langchain_core.messages import AIMessage, HumanMessage

    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Type a question first.")
    if engine.state != "ready":
        raise HTTPException(503, "The assistant is still starting. Try again in a moment.")
    limits.check(request.client.host if request.client else "unknown")
    history = [
        (HumanMessage if message.role == "user" else AIMessage)(content=message.text)
        for message in body.history
    ]
    if not AT_ONCE.acquire(timeout=30):
        raise HTTPException(503, "The assistant is busy. Try again in a moment.")
    started = time.perf_counter()
    try:
        result = engine.run_rag(question, history)
    except Exception as exc:
        logger.exception("chat_failed")
        if "RESOURCE_EXHAUSTED" in str(exc) or "429" in str(exc):
            raise HTTPException(429, "Gemini's request limit is reached. Try again in a minute.") from None
        raise HTTPException(502, "Something went wrong while answering. Please try again.") from None
    finally:
        AT_ONCE.release()
    return {
        "answer": result["answer"],
        "blocked": bool((result.get("security") or {}).get("blocked")),
        "sources": describe_sources(result["reranked_documents"]),
        "seconds": round(time.perf_counter() - started, 1),
    }


@app.get("/{name:path}")
def page(name: str) -> FileResponse:
    files = {"": "index.html", "app.js": "app.js", "style.css": "style.css"}
    if name not in files:
        raise HTTPException(404, "Not found")
    return FileResponse(WEB / files[name], headers={
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors *",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-cache",
    })
