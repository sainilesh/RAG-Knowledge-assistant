"""What the web pages show about the index, and how often visitors may ask."""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, defaultdict, deque


class LimitReached(Exception):
    """The message is written for the visitor."""


class Limits:
    """Every question costs the owner money, and the page may be public."""

    def __init__(self, per_minute: int, per_day: int, what: str = "question") -> None:
        self.per_minute, self.per_day, self.what = per_minute, per_day, what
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
            if len(recent) >= self.per_minute:
                raise LimitReached("That was very quick. Wait a minute, then try again.")
            if len(self._today) >= self.per_day:
                raise LimitReached(f"Today's {self.what} limit is used up. Please come back tomorrow.")
            self._visitors[visitor] = deque([*recent, now])
            self._today.append(now)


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
        "language": metadata.get("language") if kind == "code" else None,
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


def rate_limit_message(error: Exception) -> str | None:
    """What to tell the visitor when the model's own limit stopped the answer."""
    text = str(error)
    if getattr(error, "status_code", None) != 429 and "RESOURCE_EXHAUSTED" not in text:
        return None
    if "PerDay" in text:
        return "The model's daily limit is used up. Please come back tomorrow."
    return "The model's request limit is reached. Try again in a minute."
