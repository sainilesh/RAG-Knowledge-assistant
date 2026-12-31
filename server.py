"""Web app for the RAG: serves the chat page and answers its questions.

Run it with:  uvicorn server:app --port 7860
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from logging_config import get_logger
from sources import LimitReached, Limits, describe_documents, describe_sources, is_rate_limit

logger = get_logger("rag.server")

WEB = Path(__file__).with_name("web")

# The page is public and every question uses the owner's API credit.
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


limits = Limits(QUESTIONS_PER_MINUTE, QUESTIONS_PER_DAY)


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
    try:
        limits.check(request.client.host if request.client else "unknown")
    except LimitReached as exc:
        raise HTTPException(429, str(exc)) from None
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
        if is_rate_limit(exc):
            raise HTTPException(429, "The model's request limit is reached. Try again in a minute.") from None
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
