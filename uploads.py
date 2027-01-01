"""Lets a visitor ask about their own files or repository.

Everything stays in memory and belongs to one visitor: nothing is written to
Pinecone or to the shared keyword index. Uploads come from strangers, so sizes
are limited before anything is unpacked or parsed.
"""

from __future__ import annotations

import io
import re
import stat
import tempfile
import threading
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy
import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from bm25 import tokenize
from Ingestion.code_processor import (
    IGNORED_DIRECTORIES,
    IGNORED_FILENAMES,
    fallback_line_chunks,
    language_for_file,
    process_code_file,
)
from vectorstore import fuse, get_embeddings

MB = 1024 * 1024
MAX_DOWNLOAD = 100 * MB  # a repository as a zip, which often holds many images
MAX_ZIP = 20 * MB  # a zip that a visitor uploads
MAX_UNPACKED = 40 * MB  # everything read out of one zip
MAX_PDF = 20 * MB
MAX_PDF_PAGES = 300
MAX_TEXT = 300_000  # bytes of one code or text file; larger ones are mostly generated
MAX_ENTRIES = 20_000  # files listed in one zip
MAX_CHUNKS = 300  # about 90 seconds of work on two processor cores
BATCH = 8

TEXT_TYPES = {".txt", ".rst"}
LOCK_FILES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "composer.lock", "packages.lock.json",
}
SETTINGS = {"json", "yaml", "toml", "xml", "html", "css", "sql"}

GITHUB = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]{1,39})/([A-Za-z0-9._-]{1,100}?)"
    r"(?:\.git)?(?:/tree/([A-Za-z0-9._/-]{1,200}?))?/?"
)

# Downloads use much memory and indexing much processor time, so visitors take turns.
ONE_AT_A_TIME = threading.Lock()


class UploadError(Exception):
    """The message is written for the visitor."""


# --- reading ---------------------------------------------------------------


def download_repository(link: str) -> tuple[str, bytes]:
    """Fetch a public GitHub repository. Only ever contacts GitHub."""
    match = GITHUB.fullmatch(link.strip())
    if not match or set(match[2]) <= {"."} or ".." in (match[3] or ""):
        raise UploadError("Enter a GitHub link like https://github.com/owner/repository")
    owner, name, branch = match.groups()
    url = f"https://codeload.github.com/{owner}/{name}/zip/{branch or 'HEAD'}"
    data = bytearray()
    try:
        with requests.get(url, stream=True, timeout=20, allow_redirects=False) as response:
            if response.status_code == 404:
                raise UploadError("GitHub has no public repository at that link.")
            if response.status_code != 200:
                raise UploadError("GitHub did not send the repository. Try again later.")
            for part in response.iter_content(64 * 1024):
                data += part
                if len(data) > MAX_DOWNLOAD:
                    raise UploadError(f"That repository is larger than {MAX_DOWNLOAD // MB} MB.")
    except requests.RequestException:
        raise UploadError("GitHub could not be reached. Try again later.") from None
    return f"{owner}/{name}", bytes(data)


def wanted(path: PurePosixPath) -> bool:
    if any(part in IGNORED_DIRECTORIES for part in path.parts[:-1]):
        return False
    if path.name in IGNORED_FILENAMES or path.name in LOCK_FILES:
        return False
    if path.name.lower().startswith(".env"):
        return False
    if path.name.endswith((".min.js", ".min.css")):
        return False
    kind = path.suffix.lower()
    return kind == ".pdf" or kind in TEXT_TYPES or language_for_file(Path(path.name)) is not None


def size_limit(name: str) -> int:
    return MAX_PDF if name.lower().endswith(".pdf") else MAX_TEXT


def read_zip(data: bytes, strip_top_folder: bool) -> dict[str, bytes]:
    """The useful files in a zip, by path. Never writes a path from the zip to disk."""
    files: dict[str, bytes] = {}
    total = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ENTRIES:
                raise UploadError("That zip holds too many files.")
            for entry in entries:
                path = PurePosixPath(entry.filename.replace("\\", "/"))
                if strip_top_folder:
                    path = PurePosixPath(*path.parts[1:])
                if (
                    entry.is_dir() or not path.parts or path.is_absolute()
                    or ".." in path.parts or ":" in str(path)
                    or stat.S_ISLNK(entry.external_attr >> 16) or not wanted(path)
                ):
                    continue
                limit = size_limit(path.name)
                with archive.open(entry) as file:
                    # The size stated in the zip can be a lie, so count while reading.
                    content = file.read(limit + 1)
                if len(content) > limit:
                    continue
                total += len(content)
                if total > MAX_UNPACKED:
                    raise UploadError(f"That zip holds more than {MAX_UNPACKED // MB} MB of files.")
                files[str(path)] = content
    except UploadError:
        raise
    except Exception:  # damaged, encrypted or using an unknown compression
        raise UploadError("That zip can't be opened.") from None
    return files


def read_uploads(uploads: list[tuple[str, bytes]]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name, content in uploads:
        name = PurePosixPath(name.replace("\\", "/")).name
        if name.lower().endswith(".zip"):
            if len(content) > MAX_ZIP:
                raise UploadError(f"{name} is larger than {MAX_ZIP // MB} MB.")
            files.update(read_zip(content, strip_top_folder=False))
        elif not wanted(PurePosixPath(name)):
            raise UploadError(f"{name} is not a type of file this can read.")
        elif len(content) > size_limit(name):
            size = size_limit(name)
            raise UploadError(
                f"{name} is larger than {f'{size // MB} MB' if size >= MB else f'{size // 1000} KB'}."
            )
        else:
            files[name] = content
    return files


# --- splitting into chunks --------------------------------------------------

# Short enough for the embedding model, which reads 512 tokens.
SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1400, chunk_overlap=200, add_start_index=True
)


def text_chunks(name: str, text: str, page_starts: list[int] | None = None) -> list[Document]:
    chunks = SPLITTER.split_documents([Document(page_content=text)]) if text.strip() else []
    for index, chunk in enumerate(chunks):
        start = chunk.metadata.pop("start_index", 0)
        chunk.metadata.update(
            source=name, content_type="text", chunk_id=f"{name}#{index}",
        )
        if page_starts:
            chunk.metadata["page"] = sum(begin <= start for begin in page_starts) - 1
    return chunks


def pdf_chunks(name: str, content: bytes) -> list[Document]:
    import fitz

    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise UploadError(f"{name} is protected with a password.")
            pages = [pdf[number].get_text() for number in range(min(len(pdf), MAX_PDF_PAGES))]
    except UploadError:
        raise
    except Exception:
        raise UploadError(f"{name} can't be read as a PDF.") from None
    # Joined before splitting, so a list that continues on the next page stays together.
    starts, text = [], ""
    for page in pages:
        starts.append(len(text))
        text += page + "\n"
    if not text.strip():
        raise UploadError(f"{name} has no text in it. Scanned pages can't be read.")
    return text_chunks(name, text, starts)


def code_chunks(name: str, content: bytes, folder: Path) -> list[Document]:
    # The parser works on files. Our own file name is used, never the visitor's.
    path = folder / f"file{PurePosixPath(name).suffix.lower()}"
    if language_for_file(path) is None:  # known by its full name, e.g. Dockerfile
        path = folder / PurePosixPath(name).name
    path.write_bytes(content)
    chunks = process_code_file(path, folder, "upload")
    if chunks and chunks[0].metadata["has_parse_errors"] and not chunks[0].metadata["node_types"]:
        # Without a parser the chunks are 80 lines, more than the model can read.
        source = content.decode("utf-8", "replace")
        language = chunks[0].metadata["language"]
        chunks = [
            Document(
                page_content=f"SOURCE CODE:\n{part['content']}",
                metadata={
                    "content_type": "code", "language": language,
                    "start_line": part["start_line"] + 1, "end_line": part["end_line"] + 1,
                },
            )
            for part in fallback_line_chunks(source, chunk_size_lines=40)
            if part["content"].strip()
        ]
    for index, chunk in enumerate(chunks):
        code = chunk.page_content.split("SOURCE CODE:\n", 1)[-1]
        symbols = ", ".join(chunk.metadata.get("symbols") or [])
        chunk.page_content = (
            f"FILE: {name}\n" + (f"SYMBOLS: {symbols}\n" if symbols else "")
            + f"SOURCE CODE:\n{code}"
        )
        chunk.metadata.update(relative_path=name, source=name, chunk_id=f"{name}#{index}")
    return chunks


def split_files(files: dict[str, bytes]) -> tuple[list[Document], int]:
    """Chunks up to the limit, and how many files they cover."""
    def order(name: str) -> tuple:
        # What gets in first when a repository is over the limit.
        language = language_for_file(Path(name))
        if name.lower().endswith(".pdf"):
            return 2, name
        if language in SETTINGS:
            return 3, name
        return (1 if language in (None, "markdown") else 0), name

    chunks: list[Document] = []
    used = 0
    with tempfile.TemporaryDirectory() as folder:
        for name in sorted(files, key=order):
            if len(chunks) >= MAX_CHUNKS:
                break
            content = files[name]
            kind = PurePosixPath(name).suffix.lower()
            try:
                if kind == ".pdf":
                    found = pdf_chunks(name, content)
                elif b"\x00" in content:
                    found = []
                elif kind in TEXT_TYPES or kind == ".md":
                    found = text_chunks(name, content.decode("utf-8", "replace"))
                else:
                    found = code_chunks(name, content, Path(folder))
            except UploadError:
                if len(files) == 1:
                    raise
                continue  # one unreadable file shouldn't stop the others
            if found:
                chunks += found
                used += 1
    return chunks, used


# --- the private index -------------------------------------------------------


class PrivateIndex:
    """One visitor's files. Searches like the shared index, but in memory."""

    def __init__(
        self, title: str, files: dict[str, bytes],
        progress: Callable[[float], None] = lambda _: None,
    ) -> None:
        if not files:
            raise UploadError("There are no files in there that this can read.")
        chunks, self.files = split_files(files)
        if not chunks:
            raise UploadError("There is no readable text in there.")
        self.title, self.files_found = title, len(files)
        self.complete = len(chunks) <= MAX_CHUNKS and self.files == len(files)
        self.chunks = chunks[:MAX_CHUNKS]

        texts = [chunk.page_content for chunk in self.chunks]
        # Texts of similar length together: a batch takes as long as its longest text.
        by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors: list = [None] * len(texts)
        for start in range(0, len(texts), BATCH):
            batch = by_length[start : start + BATCH]
            found = get_embeddings().embed_documents([texts[i] for i in batch])
            for i, vector in zip(batch, found):
                vectors[i] = vector
            progress(min(1.0, (start + BATCH) / len(texts)))
        self._vectors = numpy.array(vectors, dtype="float32")
        words = [tokenize(text) for text in texts]
        self._bm25 = BM25Okapi(words) if any(words) else None

    def _ranked(self, scores, count: int, above: float | None = None) -> list[Document]:
        best = numpy.argsort(-scores, kind="stable")[:count]
        return [
            self.chunks[i].model_copy(deep=True) for i in best
            if above is None or scores[i] > above
        ]

    def search(self, query: str, vector_k: int = 10, bm25_k: int = 10, **_) -> list[Document]:
        """Same result as vectorstore.hybrid_search."""
        vector = numpy.array(get_embeddings().embed_query(query), dtype="float32")
        by_meaning = self._ranked(self._vectors @ vector, vector_k)
        by_words = []
        if self._bm25:
            by_words = self._ranked(self._bm25.get_scores(tokenize(query)), bm25_k, above=0)
        return fuse(by_meaning, by_words)
